//! Disk space held by files that have been deleted but are still in use.
//!
//! `rm` removes a name. The blocks stay until the last process with the file
//! open, or mapped, lets go — so a log rotated away under a daemon that was
//! never told goes on filling the disk where neither `ls` nor `du` can see
//! it, and `df` and `du` disagree by however much it has written since.
//!
//! Finding them takes one `readlink` per open descriptor on the machine and a
//! look at each process's mappings, so it runs on a thread of its own and far
//! less often than a sample.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Files listed, largest first. The totals count all of them.
pub const MAX_LISTED: usize = 50;

/// One file with no name left and something still holding it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeletedFile {
    /// What it was called, as the process holding it saw it.
    pub path: String,
    /// The mount whose space it is using.
    pub mount: String,
    /// What it occupies, which for a sparse file is not its length.
    pub bytes: u64,
    /// The process holding it; the lowest-numbered of several.
    pub pid: u32,
    pub process: String,
    /// How many processes hold it. All of them have to let go.
    pub holders: usize,
    /// The descriptor in `pid`, or `None` where it is only mapped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fd: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MountTotal {
    pub mount: String,
    pub bytes: u64,
    pub files: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeletedSample {
    pub files: Vec<DeletedFile>,
    /// Every file, not only those listed; most bytes first.
    pub mounts: Vec<MountTotal>,
    /// Processes whose open files could not be read, which without root is
    /// every other user's. With any, the figures are a lower bound.
    pub unreadable: usize,
}

impl DeletedSample {
    pub fn total(&self) -> u64 {
        self.mounts.iter().map(|m| m.bytes).sum()
    }

    pub fn on(&self, mount: &str) -> u64 {
        self.mounts.iter().find(|m| m.mount == mount).map_or(0, |m| m.bytes)
    }

    /// What a `deleted` rule measures: one mount, or all of them.
    pub fn measure(&self, target: &str) -> u64 {
        match target {
            "" => self.total(),
            mount => self.on(mount),
        }
    }

    /// Whether what `mount` is losing is worth a mention beside its gauge: a
    /// hundredth of it, or a gigabyte. A library replaced by an upgrade is
    /// always there and never the answer.
    pub fn notable(&self, mount: &str, size: u64) -> Option<u64> {
        let bytes = self.on(mount);
        (bytes > 0 && (bytes >= 1 << 30 || bytes >= size / 100)).then_some(bytes)
    }

    /// Build from what was found, one entry per file.
    fn from_files(mut files: Vec<DeletedFile>, unreadable: usize) -> DeletedSample {
        let mut mounts: BTreeMap<&str, (u64, usize)> = BTreeMap::new();
        for f in &files {
            let entry = mounts.entry(&f.mount).or_default();
            entry.0 += f.bytes;
            entry.1 += 1;
        }
        let mut mounts: Vec<MountTotal> = mounts
            .into_iter()
            .map(|(mount, (bytes, files))| MountTotal { mount: mount.into(), bytes, files })
            .collect();
        mounts.sort_by_key(|m| std::cmp::Reverse(m.bytes));
        files.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.path.cmp(&b.path)));
        files.truncate(MAX_LISTED);
        DeletedSample { files, mounts, unreadable }
    }
}

/// A line of `/proc/<pid>/mountinfo`.
#[derive(Debug, Clone, PartialEq)]
struct Mount {
    id: u64,
    /// `major:minor` of the filesystem, the same for each place it is mounted.
    dev: String,
    /// Whether the filesystem's own root is what is mounted here, rather
    /// than a directory of it bound somewhere.
    whole: bool,
    point: String,
    fs: String,
    options: String,
}

/// `\040` and friends, which is how the kernel writes a space in a path.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let octal = b.get(i + 1..i + 4).filter(|d| {
            b[i] == b'\\'
                && (b'0'..=b'3').contains(&d[0])
                && d.iter().all(|c| (b'0'..=b'7').contains(c))
        });
        match octal {
            Some(d) => {
                out.push((d[0] - b'0') * 64 + (d[1] - b'0') * 8 + (d[2] - b'0'));
                i += 4;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_mountinfo(text: &str) -> Vec<Mount> {
    text.lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let left: Vec<&str> = left.split(' ').collect();
            let mut right = right.split(' ');
            let fs = right.next()?.to_string();
            Some(Mount {
                id: left.first()?.parse().ok()?,
                dev: left.get(2)?.to_string(),
                whole: *left.get(3)? == "/",
                point: unescape(left.get(4)?),
                fs,
                options: right.nth(1).unwrap_or("").to_string(),
            })
        })
        .collect()
}

/// The mount `path` is on: the deepest one above it, and of several stacked
/// on one point the last, which hides the others.
fn mount_above<'a>(mounts: &'a [Mount], path: &str) -> Option<&'a Mount> {
    let covers = |m: &&Mount| {
        path.strip_prefix(m.point.as_str())
            .is_some_and(|rest| m.point == "/" || rest.is_empty() || rest.starts_with('/'))
    };
    mounts.iter().filter(covers).max_by_key(|m| m.point.len())
}

/// Space on these is memory, and is counted as such already.
fn in_memory(fs: &str) -> bool {
    matches!(fs, "tmpfs" | "ramfs" | "devtmpfs" | "hugetlbfs" | "devpts" | "proc" | "sysfs")
}

/// Where in *this* mount namespace the space of a file on `m` is.
///
/// A container's file is on the container's own overlay, which has no size of
/// its own: what it uses is wherever the overlay's upper directory is.
fn host_mount(m: &Mount, own: &[Mount]) -> String {
    if m.fs == "overlay"
        && let Some(upper) = m.options.split(',').find_map(|o| o.strip_prefix("upperdir="))
        && let Some(under) = mount_above(own, &unescape(upper))
        && under.dev != m.dev
    {
        return host_mount(under, own);
    }
    own.iter()
        .filter(|o| o.dev == m.dev)
        // A bind mount of one directory is not where its space is counted.
        .min_by_key(|o| (!o.whole, o.point.len()))
        .map_or_else(|| "(not mounted here)".into(), |o| o.point.clone())
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeletedSettings {
    pub interval: Duration,
}

#[cfg(target_os = "linux")]
mod scan {
    use super::*;
    use std::fs;
    use std::io::{BufRead, BufReader, Read};
    use std::os::unix::fs::MetadataExt;
    use std::path::{Path, PathBuf};

    const GONE: &str = " (deleted)";

    /// Bytes of one process's maps read; tens of thousands of mappings.
    const MAX_MAPS: u64 = 16 << 20;

    struct Scan {
        /// By device and inode, with the last process counted as a holder:
        /// one process can hold a file by many descriptors.
        found: HashMap<(u64, u64), (DeletedFile, u32)>,
        own: Vec<Mount>,
    }

    /// A process being looked at.
    struct Holder {
        pid: u32,
        dir: PathBuf,
        name: Option<String>,
        mounts: Option<Vec<Mount>>,
    }

    impl Holder {
        fn mounts(&mut self) -> &[Mount] {
            let dir = &self.dir;
            self.mounts.get_or_insert_with(|| {
                parse_mountinfo(&fs::read_to_string(dir.join("mountinfo")).unwrap_or_default())
            })
        }
    }

    impl Scan {
        /// `link` is a `/proc` link that leads to the file itself, name or no
        /// name; `target` is what it reads as.
        fn consider(&mut self, holder: &mut Holder, link: &Path, target: &str, fd: Option<u32>) {
            let Some(path) = target.strip_suffix(GONE).filter(|p| p.starts_with('/')) else {
                return;
            };
            // The kernel's own memory-backed files are not on any disk.
            if path.starts_with("/memfd:") || path.starts_with("/SYSV") {
                return;
            }
            let Ok(meta) = fs::metadata(link) else { return };
            // A name ending in "(deleted)", or a second hard link: either
            // way the space is where somebody can find it.
            if !meta.is_file() || meta.nlink() > 0 {
                return;
            }
            if let Some((known, last)) = self.found.get_mut(&(meta.dev(), meta.ino())) {
                if std::mem::replace(last, holder.pid) != holder.pid {
                    known.holders += 1;
                }
                return;
            }
            let id = fd.and_then(|fd| {
                let info = fs::read_to_string(holder.dir.join(format!("fdinfo/{fd}"))).ok()?;
                info.lines().find_map(|l| l.strip_prefix("mnt_id:"))?.trim().parse::<u64>().ok()
            });
            let dev = format!("{}:{}", libc::major(meta.dev()), libc::minor(meta.dev()));
            let mounts = holder.mounts();
            // A sandboxed process sees almost none of the mount table, so
            // ours is asked too.
            let by_id = |m: &&Mount| Some(m.id) == id;
            let on = mounts
                .iter()
                .find(by_id)
                .or_else(|| self.own.iter().find(by_id))
                .or_else(|| self.own.iter().find(|m| m.dev == dev))
                .or_else(|| mounts.iter().find(|m| m.dev == dev))
                // btrfs and its like give files a device number no mount has,
                // which leaves the path to go by. Elsewhere, no match means
                // the filesystem is no longer mounted, and the path would
                // name whatever is there now.
                .or_else(|| (libc::major(meta.dev()) == 0).then(|| mount_above(mounts, path))?);
            if on.is_some_and(|m| in_memory(&m.fs)) {
                return;
            }
            let mount =
                on.map_or_else(|| "(not mounted here)".into(), |m| host_mount(m, &self.own));
            let process = holder.name.get_or_insert_with(|| {
                fs::read_to_string(holder.dir.join("comm")).unwrap_or_default().trim_end().into()
            });
            let file = DeletedFile {
                path: path.to_string(),
                mount,
                bytes: meta.blocks() * 512,
                pid: holder.pid,
                process: process.clone(),
                holders: 1,
                fd,
            };
            self.found.insert((meta.dev(), meta.ino()), (file, holder.pid));
        }

        /// Files mapped and no longer open: a library replaced by an upgrade,
        /// or a database that closes the descriptor once it has its mapping.
        fn mapped(&mut self, holder: &mut Holder) {
            let Ok(maps) = fs::File::open(holder.dir.join("maps")) else { return };
            // One file is mapped in several pieces.
            let mut seen = std::collections::HashSet::new();
            let mut lines = BufReader::new(maps.take(MAX_MAPS));
            let mut line = Vec::new();
            while lines.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                let text = String::from_utf8_lossy(&line);
                let text = text.trim_end_matches('\n');
                if text.ends_with(GONE) {
                    let mut fields = text.splitn(6, ' ');
                    let range = fields.next().unwrap_or("");
                    let file = (fields.nth(2), fields.next());
                    let target = fields.next().unwrap_or("").trim_start().to_string();
                    if seen.insert(format!("{file:?}")) {
                        let link = holder.dir.join("map_files").join(range);
                        self.consider(holder, &link, &target, None);
                    }
                }
                line.clear();
            }
        }
    }

    pub fn scan(proc: &Path) -> DeletedSample {
        let own = fs::read_to_string(proc.join("self/mountinfo")).unwrap_or_default();
        let mut scan = Scan { found: HashMap::new(), own: parse_mountinfo(&own) };
        let mut pids: Vec<u32> = fs::read_dir(proc)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_str()?.parse().ok())
            .collect();
        pids.sort_unstable();
        let mut unreadable = 0;
        for pid in pids {
            let dir = proc.join(pid.to_string());
            let mut holder = Holder { pid, dir, name: None, mounts: None };
            let fds = match fs::read_dir(holder.dir.join("fd")) {
                Ok(fds) => fds,
                Err(e) => {
                    // One that has just exited is not one that was hidden.
                    unreadable += usize::from(e.kind() == std::io::ErrorKind::PermissionDenied);
                    continue;
                }
            };
            for entry in fds.flatten().take(crate::metrics::fds::MAX_FDS_COUNTED) {
                let Some(fd) = entry.file_name().to_str().and_then(|n| n.parse().ok()) else {
                    continue;
                };
                let link = entry.path();
                if let Ok(target) = fs::read_link(&link) {
                    scan.consider(&mut holder, &link, &target.to_string_lossy(), Some(fd));
                }
            }
            // Readable without the privilege `map_files` wants.
            let exe = holder.dir.join("exe");
            if let Ok(target) = fs::read_link(&exe) {
                scan.consider(&mut holder, &exe, &target.to_string_lossy(), None);
            }
            scan.mapped(&mut holder);
        }
        DeletedSample::from_files(
            scan.found.into_values().map(|(file, _)| file).collect(),
            unreadable,
        )
    }
}

/// Look now.
#[cfg(target_os = "linux")]
pub fn scan() -> DeletedSample {
    scan::scan(std::path::Path::new("/proc"))
}

/// Scans every so often on a thread of its own, and hands out the last one.
pub struct DeletedWatcher {
    shared: std::sync::Arc<(std::sync::Mutex<Option<DeletedSample>>, std::sync::Condvar)>,
    /// Dropped with the watcher, which is how the thread learns to stop.
    _stop: std::sync::mpsc::Sender<()>,
}

impl DeletedWatcher {
    /// How long the first sample waits for a first scan, so `--once` has one.
    const FIRST_WAIT: Duration = Duration::from_secs(2);

    #[cfg(target_os = "linux")]
    pub fn spawn(settings: DeletedSettings) -> DeletedWatcher {
        Self::spawn_with(settings, scan)
    }

    pub fn spawn_with(
        settings: DeletedSettings,
        scan: impl Fn() -> DeletedSample + Send + 'static,
    ) -> DeletedWatcher {
        let shared = std::sync::Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let worker = shared.clone();
        let _ = std::thread::Builder::new().name("crabmon-deleted".into()).spawn(move || {
            loop {
                let found = scan();
                if let Ok(mut latest) = worker.0.lock() {
                    *latest = Some(found);
                }
                worker.1.notify_all();
                match stopped.recv_timeout(settings.interval) {
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    _ => break,
                }
            }
        });
        DeletedWatcher { shared, _stop: stop }
    }

    /// The last scan, waiting a little for the first. `None` if there has
    /// been none: a filesystem that does not answer can hold one up.
    pub fn latest(&self) -> Option<DeletedSample> {
        let latest = self.shared.0.lock().ok()?;
        if latest.is_some() {
            return latest.clone();
        }
        self.shared.1.wait_timeout(latest, Self::FIRST_WAIT).ok()?.0.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOST: &str = "\
22 1 253:0 / / rw,relatime shared:1 - ext4 /dev/mapper/root rw
23 22 0:5 / /dev rw - devtmpfs udev rw
24 22 0:25 / /dev/shm rw - tmpfs tmpfs rw
30 22 8:17 / /srv/my\\040data rw - xfs /dev/sdb1 rw
31 22 253:0 /home/x /bound rw - ext4 /dev/mapper/root rw
40 22 0:60 / /var/lib/docker/overlay2/a/merged rw - overlay overlay rw,lowerdir=/l,upperdir=/var/lib/docker/overlay2/a/diff,workdir=/w
41 22 0:61 / /big/merged rw - overlay overlay rw,upperdir=/srv/my\\040data/up,workdir=/w
";

    #[test]
    fn a_files_space_is_found_on_the_mount_that_has_it() {
        let own = parse_mountinfo(HOST);
        assert_eq!(own.len(), 7);
        let at = |path: &str| host_mount(mount_above(&own, path).unwrap(), &own);
        assert_eq!(at("/var/log/syslog"), "/");
        assert_eq!(at("/srv/my data/x"), "/srv/my data");
        assert_eq!(at("/srv/my database"), "/", "a prefix of a name is not a parent");
        assert_eq!(at("/bound/x"), "/", "a bind mount is not where the space is");
        assert_eq!(at("/var/lib/docker/overlay2/a/merged/log"), "/", "nor is a container's root");
        assert_eq!(at("/big/merged/x"), "/srv/my data");
        assert!(in_memory(&mount_above(&own, "/dev/shm/x").unwrap().fs));
        let elsewhere = Mount { dev: "9:9".into(), ..own[0].clone() };
        assert_eq!(host_mount(&elsewhere, &own), "(not mounted here)");
        // An overlay whose upper directory is on itself must not go round.
        let looped = parse_mountinfo("1 0 0:9 / / rw - overlay o rw,upperdir=/up,workdir=/w\n");
        assert_eq!(host_mount(&looped[0], &looped), "/");
    }

    #[test]
    fn escapes_in_mount_points_are_undone_and_others_left_alone() {
        assert_eq!(unescape("/a\\040b\\134c"), "/a b\\c");
        assert_eq!(unescape("/a\\9\\0"), "/a\\9\\0");
        assert_eq!(unescape("/a\\777"), "/a\\777", "not a byte");
    }

    #[test]
    fn totals_count_every_file_and_the_list_keeps_the_largest() {
        let files: Vec<_> = (0..80)
            .map(|n| DeletedFile {
                path: format!("/f{n}"),
                mount: if n % 2 == 0 { "/" } else { "/var" }.into(),
                bytes: n << 20,
                ..Default::default()
            })
            .collect();
        let all: u64 = files.iter().map(|f| f.bytes).sum();
        let s = DeletedSample::from_files(files, 3);
        assert_eq!((s.files.len(), s.files[0].bytes), (MAX_LISTED, 79 << 20));
        assert_eq!(s.total(), all);
        assert_eq!(s.measure("/") + s.measure("/var"), all);
        assert_eq!(s.measure("/nowhere"), 0);
        assert_eq!(s.mounts[0].mount, "/var");
        assert_eq!(s.notable("/", 1 << 40), Some(s.on("/")), "over a gigabyte");
        assert_eq!(s.notable("/nowhere", 0), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_deleted_file_is_found_while_it_is_held_and_not_after() {
        use std::io::Write;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        let name = |s: &str| dir.join(format!("crabmon-deleted-{s}-{}", std::process::id()));
        let find = |s: &str| {
            let want = name(s).display().to_string();
            scan().files.into_iter().find(|f| f.path == want)
        };
        let make = |s: &str| {
            let mut f = std::fs::File::create(name(s)).unwrap();
            // Random enough that no filesystem stores it as nothing.
            let bytes: Vec<u8> = (0u64..1 << 21).map(|i| ((i * i) >> 7) as u8).collect();
            f.write_all(&bytes).unwrap();
            f.sync_all().unwrap();
            f
        };
        let held = make("held");
        assert!(find("held").is_none(), "it still has a name");
        std::fs::remove_file(name("held")).unwrap();
        let got = find("held").expect("deleted and open");
        assert!(got.bytes >= 1 << 21, "{got:?}");
        assert_eq!((got.pid, got.holders), (std::process::id(), 1));
        assert!(got.mount.starts_with('/'), "{got:?}");
        // Two more processes, each with it open twice. Found on a real host:
        // the second and later ones were counted once per descriptor.
        let twice = || held.try_clone().unwrap();
        let mut others = [(); 2].map(|()| {
            let mut c = std::process::Command::new("sleep");
            c.arg("60").stdin(twice()).stdout(twice()).spawn().unwrap()
        });
        let holders = find("held").map(|f| f.holders);
        for c in &mut others {
            c.kill().unwrap();
            c.wait().unwrap();
        }
        assert_eq!(holders, Some(3));
        drop(held);
        assert!(find("held").is_none());

        // A second name keeps the space where it can be found.
        let linked = make("linked");
        std::fs::hard_link(name("linked"), name("other")).unwrap();
        std::fs::remove_file(name("linked")).unwrap();
        assert!(find("linked").is_none());
        std::fs::remove_file(name("other")).unwrap();
        drop(linked);

        // And a name is not evidence.
        let odd = dir.join(format!("crabmon-odd-{} (deleted)", std::process::id()));
        let file = std::fs::File::create(&odd).unwrap();
        let stem = odd.display().to_string().replace(" (deleted)", "");
        assert!(!scan().files.iter().any(|f| f.path == stem));
        drop(file);
        std::fs::remove_file(odd).unwrap();
    }

    #[test]
    fn a_scan_that_hangs_does_not_hold_up_a_sample() {
        let settings = DeletedSettings { interval: Duration::from_secs(60) };
        let slow = DeletedWatcher::spawn_with(settings, || {
            std::thread::sleep(Duration::from_secs(30));
            DeletedSample::default()
        });
        let start = std::time::Instant::now();
        assert_eq!(slow.latest(), None);
        assert!(start.elapsed() < Duration::from_secs(10));
    }
}
