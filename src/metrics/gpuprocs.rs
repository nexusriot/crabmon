//! Which process is using the GPU, for the GPU% and GPUMEM columns.
//!
//! Two sources. Linux DRM drivers (AMD, Intel, and others) keep a tally for
//! every open of the device and show it in `/proc/<pid>/fdinfo/<fd>`; see
//! the kernel's `drm-usage-stats`. NVIDIA's own driver does not, and
//! `nvidia-smi pmon` is asked instead, where `[gpu] nvidia_smi` allows it.
//!
//! The first means looking at every descriptor of every process, so it is
//! opt-in (`[procs] gpu`) and done on a thread of its own every
//! [`INTERVAL`], never in front of a sample.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, Instant};

use super::command::Runner;
use super::periodic::Periodic;

/// How often each source is read. The figures cover the time between.
pub const INTERVAL: Duration = Duration::from_secs(2);

/// One process's use of the GPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuUse {
    /// Share of the busiest engine — 3D, copy, video — of the busiest GPU.
    /// Not a sum: a video call at 40% decode and 40% 3D has more left over
    /// than one figure of 80% would say.
    pub percent: Option<f32>,
    /// Bytes on the card, or for a GPU without memory of its own, of the
    /// machine's memory held for it.
    pub mem: Option<u64>,
}

/// What a source found, by pid. A process it could not look at is not there.
pub type Found = HashMap<u32, GpuUse>;

/// One client's counters, out of one `fdinfo` file.
#[derive(Debug, Clone, Default, PartialEq)]
struct Client {
    /// The device and the client's number on it. The same one may be open
    /// through several descriptors and in several processes.
    key: (String, u64),
    /// Busy nanoseconds and capacity by engine.
    engines: BTreeMap<String, (u64, u64)>,
    /// Busy and total cycles by engine, which is how Intel's `xe` counts.
    cycles: BTreeMap<String, (u64, u64)>,
    /// Bytes by region, by how well the figure says what is really held.
    resident: BTreeMap<String, u64>,
    memory: BTreeMap<String, u64>,
    total: BTreeMap<String, u64>,
}

impl Client {
    fn parse(text: &str) -> Option<Client> {
        let mut c = Client::default();
        let (mut driver, mut device, mut id) = ("", "", None);
        for line in text.lines() {
            let Some((name, value)) = line.split_once(':') else { continue };
            let Some(name) = name.strip_prefix("drm-") else { continue };
            let value = value.trim();
            let figure = || value.split_whitespace().next()?.parse::<u64>().ok();
            if name == "driver" {
                driver = value;
            } else if name == "pdev" {
                device = value;
            } else if name == "client-id" {
                id = figure();
            } else if let Some(engine) = name.strip_prefix("engine-capacity-") {
                if let Some(n) = figure().filter(|n| *n > 0) {
                    c.engines.entry(engine.into()).or_default().1 = n;
                }
            } else if let Some(engine) = name.strip_prefix("engine-") {
                if let Some(ns) = figure() {
                    c.engines.entry(engine.into()).or_default().0 = ns;
                }
            } else if let Some(engine) = name.strip_prefix("total-cycles-") {
                if let Some(n) = figure() {
                    c.cycles.entry(engine.into()).or_default().1 = n;
                }
            } else if let Some(engine) = name.strip_prefix("cycles-") {
                if let Some(n) = figure() {
                    c.cycles.entry(engine.into()).or_default().0 = n;
                }
            } else {
                for (prefix, into) in [
                    ("resident-", &mut c.resident),
                    ("memory-", &mut c.memory),
                    ("total-", &mut c.total),
                ] {
                    if let Some(region) = name.strip_prefix(prefix)
                        && let Some(bytes) = parse_bytes(value)
                    {
                        into.insert(region.into(), bytes);
                    }
                }
            }
        }
        // Without a number there is no telling one client from another.
        let device = if device.is_empty() { driver } else { device };
        c.key = (device.to_string(), id?);
        Some(c)
    }

    fn bytes(&self) -> Option<u64> {
        let by_region = [&self.resident, &self.memory, &self.total]
            .into_iter()
            .find(|regions| !regions.is_empty())?;
        let on_card = |name: &str| name.starts_with("vram") || name.starts_with("local");
        let card = by_region.keys().any(|name| on_card(name));
        Some(by_region.iter().filter(|(n, _)| !card || on_card(n)).map(|(_, b)| b).sum())
    }

    /// Percent of each engine's time since `before`, `elapsed` ago.
    fn busy(&self, before: Option<&Client>, elapsed: Duration) -> Vec<(String, f64)> {
        let ns = elapsed.as_nanos().max(1) as f64;
        let was = |map: fn(&Client) -> &BTreeMap<String, (u64, u64)>, name: &str| {
            before.and_then(|b| map(b).get(name).copied()).unwrap_or_default()
        };
        let mut out = Vec::new();
        for (name, (busy, capacity)) in &self.engines {
            let spent = busy.saturating_sub(was(|c| &c.engines, name).0) as f64;
            out.push((name.clone(), spent * 100.0 / ns / (*capacity).max(1) as f64));
        }
        for (name, (busy, total)) in &self.cycles {
            let (busy_was, total_was) = was(|c| &c.cycles, name);
            let whole = total.saturating_sub(total_was) as f64;
            if whole > 0.0 {
                let spent = busy.saturating_sub(busy_was) as f64;
                out.push((name.clone(), spent * 100.0 / whole));
            }
        }
        out
    }
}

/// `2316 KiB`, `4 MiB`, or a bare number of bytes.
fn parse_bytes(s: &str) -> Option<u64> {
    let mut words = s.split_whitespace();
    let n: u64 = words.next()?.parse().ok()?;
    let unit = match words.next() {
        None => 1,
        Some("KiB") => 1 << 10,
        Some("MiB") => 1 << 20,
        Some("GiB") => 1 << 30,
        Some(_) => return None,
    };
    n.checked_mul(unit)
}

/// Reads the tallies the kernel keeps, remembering the last ones.
#[derive(Default)]
pub struct FdinfoReader {
    before: HashMap<(String, u64), Client>,
    read_at: Option<Instant>,
}

impl FdinfoReader {
    pub fn read(&mut self, proc_root: &Path) -> Found {
        let mut found = Found::new();
        // Who holds each client, and its counters.
        let mut held: HashMap<(String, u64), (u32, Client)> = HashMap::new();
        for entry in std::fs::read_dir(proc_root).into_iter().flatten().flatten() {
            let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
                continue;
            };
            // Another user's: unknown, and so left out.
            let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else { continue };
            found.insert(pid, GpuUse { percent: Some(0.0), mem: Some(0) });
            for fd in fds.flatten() {
                let on_gpu = std::fs::read_link(fd.path())
                    .is_ok_and(|target| target.starts_with("/dev/dri"));
                if !on_gpu {
                    continue;
                }
                let info = entry.path().join("fdinfo").join(fd.file_name());
                let Some(client) =
                    std::fs::read_to_string(info).ok().and_then(|text| Client::parse(&text))
                else {
                    continue;
                };
                // Counted once however often it is open. Where two processes
                // hold it, one opened it for the other: a display server for
                // a program, a browser for its GPU process. The one it was
                // opened for is the later of the two, and does the drawing.
                match held.entry(client.key.clone()) {
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        if e.get().0 < pid {
                            e.insert((pid, client));
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert((pid, client));
                    }
                }
            }
        }

        let now = Instant::now();
        let elapsed = self.read_at.replace(now).map(|at| now.duration_since(at));
        // By process, device and engine: a process with ten clients on one
        // engine is using all ten's worth of it.
        let mut engines: HashMap<(u32, String, String), f64> = HashMap::new();
        let mut mem: HashMap<u32, Option<u64>> = HashMap::new();
        let mut silent: HashSet<u32> = HashSet::new();
        for (key, (pid, client)) in &held {
            let sum = mem.entry(*pid).or_insert(Some(0));
            *sum = sum.zip(client.bytes()).map(|(a, b)| a.saturating_add(b));
            let busy = elapsed.map(|e| client.busy(self.before.get(key), e)).unwrap_or_default();
            // Not every driver keeps time, and none has a rate at first.
            if busy.is_empty() {
                silent.insert(*pid);
            }
            for (engine, percent) in busy {
                *engines.entry((*pid, key.0.clone(), engine)).or_default() += percent;
            }
        }
        for (pid, mem) in mem {
            let of_it = engines.iter().filter(|((p, ..), _)| *p == pid).map(|(_, v)| *v);
            let busiest = of_it.fold(0.0f64, f64::max).min(100.0) as f32;
            let unknown = busiest == 0.0 && silent.contains(&pid);
            found.insert(pid, GpuUse { percent: (!unknown).then_some(busiest), mem });
        }
        self.before = held.into_iter().map(|(key, (_, client))| (key, client)).collect();
        found
    }
}

/// Read `nvidia-smi pmon -c 1 -s um`. Its columns have come and gone from
/// one driver to the next, so they are found by the names above them. `None`
/// when it is not that table at all.
pub fn parse_pmon(text: &str) -> Option<Found> {
    let mut columns: Option<Vec<&str>> = None;
    let mut found = Found::new();
    for line in text.lines() {
        if let Some(header) = line.trim_start().strip_prefix('#') {
            let names: Vec<&str> = header.split_whitespace().collect();
            if columns.is_none() && names.contains(&"pid") {
                columns = Some(names);
            }
            continue;
        }
        let Some(columns) = &columns else { continue };
        let words: Vec<&str> = line.split_whitespace().collect();
        let figure = |name: &str| {
            let at = columns.iter().position(|c| *c == name)?;
            words.get(at)?.parse::<u64>().ok()
        };
        // `-` where a GPU has no processes.
        let Some(pid) = figure("pid").and_then(|p| u32::try_from(p).ok()) else { continue };
        let busy = ["sm", "enc", "dec", "jpg", "ofa"].into_iter().filter_map(figure).max();
        let mem = figure("fb").and_then(|mb| mb.checked_mul(1 << 20));
        let seen = found.entry(pid).or_default();
        // The same process on two cards.
        seen.percent =
            [seen.percent, busy.map(|b| b.min(100) as f32)].into_iter().flatten().reduce(f32::max);
        seen.mem = match (seen.mem, mem) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            (a, b) => a.or(b),
        };
    }
    columns.map(|_| found)
}

/// Ask the NVIDIA driver. `None` when it does not answer.
pub fn read_nvidia() -> Option<Found> {
    ask_nvidia(&mut Runner::default())
}

fn ask_nvidia(runner: &mut Runner) -> Option<Found> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(["pmon", "-c", "1", "-s", "um"]);
    let done = runner.run(cmd, None, Duration::from_secs(10), 256 * 1024).ok()?;
    parse_pmon(&done.stdout).filter(|_| done.code == Some(0))
}

/// The two sources, each on a thread of its own.
pub struct GpuProcs {
    drm: Periodic<Found>,
    nvidia: Option<Periodic<Option<Found>>>,
}

impl GpuProcs {
    pub fn start(nvidia: bool) -> GpuProcs {
        let mut reader = FdinfoReader::default();
        let read = move || {
            // The first has nothing to compare with, so it is two.
            if reader.read_at.is_none() {
                reader.read(Path::new("/proc"));
                std::thread::sleep(Duration::from_millis(500));
            }
            reader.read(Path::new("/proc"))
        };
        let mut runner = Runner::default();
        GpuProcs {
            drm: Periodic::spawn("gpu-procs", INTERVAL, read),
            nvidia: nvidia
                .then(|| Periodic::spawn("gpu-pmon", INTERVAL, move || ask_nvidia(&mut runner))),
        }
    }

    /// What was found last, waiting a little for the first of it.
    pub fn latest(&self) -> Latest {
        Latest {
            drm: self.drm.latest().unwrap_or_default(),
            nvidia: self.nvidia.as_ref().and_then(|w| w.latest()).flatten(),
        }
    }
}

/// One reading of both sources.
#[derive(Debug, Clone, Default)]
pub struct Latest {
    pub drm: Found,
    /// `None` where NVIDIA's driver was not asked or did not answer.
    pub nvidia: Option<Found>,
}

impl Latest {
    pub fn of(&self, pid: u32) -> GpuUse {
        let drm = self.drm.get(&pid).copied().unwrap_or_default();
        let Some(nvidia) = &self.nvidia else { return drm };
        // It lists everyone's processes, so one it leaves out uses none.
        let none = GpuUse { percent: Some(0.0), mem: Some(0) };
        let nvidia = nvidia.get(&pid).copied().unwrap_or(none);
        // Nothing on one GPU and unknown on the other is unknown.
        let percent = match (drm.percent, nvidia.percent) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b).filter(|v| *v > 0.0),
        };
        let mem = match (drm.mem, nvidia.mem) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            (a, b) => a.or(b).filter(|v| *v > 0),
        };
        GpuUse { percent, mem }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const I915: &str = "pos:\t0\nflags:\t02100002\ndrm-driver:\ti915\ndrm-client-id:\t46\n\
        drm-pdev:\t0000:00:02.0\ndrm-total-system0:\t2316 KiB\ndrm-shared-system0:\t0\n\
        drm-resident-system0:\t1024 KiB\ndrm-resident-stolen-system0:\t1 MiB\n\
        drm-engine-render:\t500000000 ns\ndrm-engine-video:\t0 ns\n\
        drm-engine-capacity-video:\t2\n";

    /// A `/proc` of links and files: (pid, fd, what it is open on, fdinfo).
    fn proc_with(tag: &str, open: &[(u32, u32, &str, &str)]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("crabmon-gpup-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (pid, fd, target, info) in open {
            let dir = root.join(pid.to_string());
            std::fs::create_dir_all(dir.join("fd")).unwrap();
            std::fs::create_dir_all(dir.join("fdinfo")).unwrap();
            std::os::unix::fs::symlink(target, dir.join("fd").join(fd.to_string())).unwrap();
            std::fs::write(dir.join("fdinfo").join(fd.to_string()), info).unwrap();
        }
        root
    }

    fn client(id: u32, render_ns: u64) -> String {
        format!(
            "drm-driver:\ti915\ndrm-client-id:\t{id}\ndrm-pdev:\t0000:00:02.0\n\
             drm-resident-system0:\t1 MiB\ndrm-engine-render:\t{render_ns} ns\n"
        )
    }

    #[test]
    fn an_intel_client_is_read_as_the_kernel_writes_it() {
        let c = Client::parse(I915).unwrap();
        assert_eq!(c.key, ("0000:00:02.0".to_string(), 46));
        assert_eq!(c.engines["render"], (500_000_000, 0));
        assert_eq!(c.engines["video"], (0, 2));
        assert_eq!(c.bytes(), Some(2 << 20), "what is resident, not what is mapped");
        assert!(Client::parse("pos:\t0\nflags:\t02\n").is_none());
    }

    #[test]
    fn an_amd_client_counts_the_memory_on_the_card() {
        let c = Client::parse(
            "drm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-pdev:\t0000:0b:00.0\n\
             drm-memory-vram:\t4096 KiB\ndrm-memory-gtt: \t99999 KiB\n\
             drm-engine-gfx:\t123 ns\n",
        )
        .unwrap();
        assert_eq!(c.bytes(), Some(4 << 20));
        assert_eq!(c.engines["gfx"].0, 123);
    }

    #[test]
    fn an_engine_counted_in_cycles_is_a_share_of_its_own_total() {
        let at = |busy, total| {
            Client::parse(&format!(
                "drm-driver:\txe\ndrm-client-id:\t1\ndrm-cycles-rcs:\t{busy}\n\
                 drm-total-cycles-rcs:\t{total}\n"
            ))
            .unwrap()
        };
        let busy = at(150, 3000).busy(Some(&at(100, 2800)), Duration::from_secs(9));
        assert_eq!(busy, [("rcs".to_string(), 25.0)]);
    }

    #[test]
    fn half_an_engine_is_half_however_many_there_are_of_it() {
        let before = Client::parse(I915).unwrap();
        let mut now = before.clone();
        now.engines.get_mut("render").unwrap().0 += 500_000_000;
        now.engines.get_mut("video").unwrap().0 += 1_000_000_000;
        let busy = now.busy(Some(&before), Duration::from_secs(1));
        assert_eq!(busy, [("render".to_string(), 50.0), ("video".to_string(), 50.0)]);
    }

    #[test]
    fn a_client_open_many_times_is_counted_once_for_whoever_it_was_opened_for() {
        let (shared, own) = (client(1, 0), client(2, 0));
        let root = proc_with(
            "dup",
            &[
                (10, 3, "/dev/dri/renderD128", &shared),
                (20, 3, "/dev/dri/renderD128", &shared),
                (20, 4, "/dev/dri/renderD128", &shared),
                (20, 5, "/dev/dri/card0", &own),
                (30, 1, "/dev/null", "pos:\t0\n"),
            ],
        );
        let mut r = FdinfoReader::default();
        let first = r.read(&root);
        assert_eq!(first[&20].mem, Some(2 << 20), "two clients, not three descriptors");
        assert_eq!(first[&10].mem, Some(0));
        assert_eq!(first[&20].percent, None, "one reading is not yet a rate");
        assert_eq!(first[&30], GpuUse { percent: Some(0.0), mem: Some(0) });

        // As if a second had passed, half of it spent drawing.
        for fd in [3, 4] {
            std::fs::write(root.join(format!("20/fdinfo/{fd}")), client(1, 500_000_000)).unwrap();
        }
        r.read_at = Some(Instant::now() - Duration::from_secs(1));
        let second = r.read(&root);
        let busy = second[&20].percent.unwrap();
        assert!((40.0..=50.1).contains(&busy), "{busy}");
        assert_eq!(second[&10].percent, Some(0.0));
        let _ = std::fs::remove_dir_all(&root);
    }

    const PMON: &str = "\
# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command 
# Idx           #    C/G      %      %      %      %      %      %     MB     MB    name 
    0       2401     G     16      5      -      -      -      -     45      0    Xorg           
    0       9000     C      -      -      -      -      -      -   2048      0    python
    1       9000     C      7      0      -     30      -      -   1024      0    python
    2          -     -      -      -      -      -      -      -      -      -    -              
";

    #[test]
    fn nvidia_is_read_by_the_names_of_its_columns() {
        let found = parse_pmon(PMON).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[&2401], GpuUse { percent: Some(16.0), mem: Some(45 << 20) });
        assert_eq!(found[&9000], GpuUse { percent: Some(30.0), mem: Some(3072 << 20) });
        // An older driver, with fewer of them.
        let old = "# gpu  pid  type  fb  sm  mem  enc  dec  command\n 0  5  C  10  3  1  -  -  x\n";
        assert_eq!(parse_pmon(old).unwrap()[&5].percent, Some(3.0));
        assert_eq!(parse_pmon("NVIDIA-SMI has failed\n"), None);
    }

    #[test]
    fn what_one_source_does_not_know_is_not_called_nothing() {
        let some = |percent, mem| GpuUse { percent, mem };
        let latest = |nvidia| Latest {
            drm: HashMap::from([(1, some(Some(5.0), Some(10))), (2, some(Some(0.0), Some(0)))]),
            nvidia,
        };
        let both = latest(Some(HashMap::from([
            (1, some(Some(2.0), Some(1))),
            (2, some(None, Some(3))),
            (9, some(Some(80.0), Some(7))),
        ])));
        assert_eq!(both.of(1), some(Some(5.0), Some(11)));
        assert_eq!(both.of(2), some(None, Some(3)));
        assert_eq!(both.of(9), some(Some(80.0), Some(7)), "another user's, seen by NVIDIA only");
        assert_eq!(both.of(8), GpuUse::default(), "another user's, which may be on the other GPU");
        assert_eq!(latest(None).of(2), some(Some(0.0), Some(0)));
    }
}
