//! The mounted filesystems, how full each is, and whether each still works.
//!
//! `statvfs` on a network filesystem whose server has gone away does not
//! fail: it waits, for as long as the server is gone. Asked in line with a
//! sample, one dead mount froze every panel. So the asking is done on another
//! thread with a deadline. A mount that misses it keeps its thread, which is
//! left waiting for the answer, and the others go on with a new one: one
//! thread per mount that is stuck, however long it stays so.
//!
//! The list itself comes from `/proc/self/mounts`, which never waits for
//! anybody. It also says which filesystems are read-only, and one that was
//! writable and is not any more has usually hit an error: ext4 and others
//! stop accepting writes to protect what is there, and the usage gauge goes
//! on looking normal.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

/// How long one mount is waited for before the rest go on without it.
const PATIENCE: Duration = Duration::from_millis(100);
/// The most a sample waits for all of them.
const BUDGET: Duration = Duration::from_millis(400);
/// How long without an answer before a mount is called unresponsive. A disk
/// waking up or a busy server takes a second; nothing healthy takes longer.
const UNRESPONSIVE: Duration = Duration::from_secs(2);

/// What `statvfs` says about a filesystem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Space {
    pub total: u64,
    pub available: u64,
    pub inodes: u64,
    pub inodes_free: u64,
}

/// One line of `/proc/self/mounts`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Entry {
    pub device: String,
    pub mount: String,
    pub fs: String,
    pub read_only: bool,
    /// The filesystem says itself that it stopped after an error.
    pub shut_down: bool,
}

/// One filesystem, as a sample carries it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mount {
    pub entry: Entry,
    pub kind: String,
    pub removable: bool,
    pub space: Space,
    /// It stopped accepting writes, rather than never having done so.
    pub turned_read_only: bool,
    /// Seconds since the figures were true, where it no longer answers.
    pub stale_secs: Option<u64>,
}

/// Whether a filesystem is one people think of as a disk. Kernel interfaces
/// and memory are not, nor are images that are read-only and full by nature.
fn is_disk(e: &Entry) -> bool {
    let pseudo = matches!(
        e.fs.as_str(),
        "rootfs"
            | "sysfs"
            | "proc"
            | "devtmpfs"
            | "cgroup"
            | "cgroup2"
            | "pstore"
            | "squashfs"
            | "rpc_pipefs"
            | "iso9660"
            | "devpts"
            | "hugetlbfs"
            | "mqueue"
            | "tmpfs"
            | "autofs"
            | "nsfs"
    );
    let under = |dir: &str| Path::new(&e.mount).starts_with(dir);
    !(pseudo
        || under("/sys")
        || under("/proc")
        || (under("/run") && !under("/run/media"))
        || e.device.starts_with("sunrpc"))
}

/// `/proc/self/mounts`, disks only, one entry per mount point: of several
/// stacked on one, the last, which is the one a path leads to.
pub fn parse_mounts(text: &str) -> Vec<Entry> {
    let mut out: Vec<Entry> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split(' ');
        let (Some(device), Some(mount), Some(fs), Some(options)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let has = |name: &str| options.split(',').any(|o| o == name);
        // Newer kernels stop an ext4 without marking it read-only, and say so
        // in an option of its own; XFS has always done it that way.
        let shut_down = has("emergency_ro") || has("shutdown");
        let entry = Entry {
            device: super::deleted::unescape(device),
            mount: super::deleted::unescape(mount),
            fs: fs.to_string(),
            read_only: has("ro") || shut_down,
            shut_down,
        };
        if !is_disk(&entry) {
            continue;
        }
        match out.iter_mut().find(|e| e.mount == entry.mount) {
            Some(under) => *under = entry,
            None => out.push(entry),
        }
    }
    out
}

/// The mount points `/etc/fstab` wants writable, with their filesystem type.
/// One that is read-only when crabmon starts did not start that way.
fn meant_writable(fstab: &str) -> HashSet<(String, String)> {
    fstab
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let (_, mount, fs) = (fields.next()?, fields.next()?, fields.next()?);
            let options = fields.next().unwrap_or("defaults");
            let writable = !options.split(',').any(|o| o == "ro" || o == "noauto");
            writable.then(|| (super::deleted::unescape(mount), fs.to_string()))
        })
        .collect()
}

type Probe = Arc<dyn Fn(&str) -> Option<Space> + Send + Sync>;

/// A thread asking about one mount at a time.
struct Worker {
    ask: mpsc::Sender<String>,
    answers: mpsc::Receiver<Option<Space>>,
}

impl Worker {
    fn spawn(probe: Probe) -> Option<Worker> {
        let (ask, asked) = mpsc::channel::<String>();
        let (answer, answers) = mpsc::channel();
        std::thread::Builder::new()
            .name("crabmon-mounts".into())
            .spawn(move || {
                for mount in asked {
                    if answer.send(probe(&mount)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Worker { ask, answers })
    }
}

/// A mount that has not answered, and the thread waiting for it to.
struct Stuck {
    since: Instant,
    worker: Worker,
}

pub struct MountReader {
    probe: Probe,
    worker: Option<Worker>,
    stuck: HashMap<String, Stuck>,
    /// The last answer about each mount, and when it came.
    figures: HashMap<String, (Space, Instant)>,
    /// Kind of disk and whether it is removable, by device.
    kinds: HashMap<String, (String, bool)>,
    /// Mounts seen writable, or that ought to be, by mount point and type.
    writable: HashSet<(String, String)>,
}

impl Default for MountReader {
    fn default() -> Self {
        let mut reader = Self::with_probe(Arc::new(statvfs));
        reader.writable =
            meant_writable(&std::fs::read_to_string("/etc/fstab").unwrap_or_default());
        reader
    }
}

impl MountReader {
    pub fn with_probe(probe: Probe) -> MountReader {
        MountReader {
            probe,
            worker: None,
            stuck: HashMap::new(),
            figures: HashMap::new(),
            kinds: HashMap::new(),
            writable: HashSet::new(),
        }
    }

    /// Every filesystem now. `None` where there is no list to read.
    pub fn sample(&mut self) -> Option<Vec<Mount>> {
        let text = super::procfs::read("/proc/self/mounts").ok()?;
        let entries = parse_mounts(&text)
            .into_iter()
            .filter(|e| !super::sysinfo_source::is_container_overlay(&e.mount, &e.fs))
            .collect();
        Some(self.measure(entries))
    }

    pub fn measure(&mut self, entries: Vec<Entry>) -> Vec<Mount> {
        self.forget(&entries);
        let start = Instant::now();
        for e in &entries {
            if self.stuck.contains_key(&e.mount) || start.elapsed() >= BUDGET {
                continue;
            }
            self.ask(&e.mount);
        }
        entries.into_iter().filter_map(|e| self.describe(e)).collect()
    }

    /// Take the answers that have come in late, and let go of mounts that are
    /// no longer there.
    fn forget(&mut self, entries: &[Entry]) {
        let figures = &mut self.figures;
        self.stuck.retain(|mount, stuck| match stuck.worker.answers.try_recv() {
            Ok(space) => {
                if let Some(space) = space {
                    figures.insert(mount.clone(), (space, Instant::now()));
                }
                false
            }
            // Unmounted by force, the wait ends by itself; until then the
            // thread is still there and still counts.
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => false,
        });
        let live: HashSet<&str> = entries.iter().map(|e| e.mount.as_str()).collect();
        self.figures.retain(|mount, _| live.contains(mount.as_str()));
    }

    fn ask(&mut self, mount: &str) {
        let since = Instant::now();
        let Some(worker) = self.worker.take().or_else(|| Worker::spawn(self.probe.clone())) else {
            return;
        };
        if worker.ask.send(mount.to_string()).is_err() {
            return;
        }
        match worker.answers.recv_timeout(PATIENCE) {
            Ok(space) => {
                self.worker = Some(worker);
                if let Some(space) = space {
                    self.figures.insert(mount.to_string(), (space, Instant::now()));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.stuck.insert(mount.to_string(), Stuck { since, worker });
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {}
        }
    }

    fn describe(&mut self, entry: Entry) -> Option<Mount> {
        let known = self.figures.get(&entry.mount).copied();
        let waited = self.stuck.get(&entry.mount).map(|s| s.since.elapsed());
        let stale_secs = match (waited, known) {
            (Some(w), Some((_, at))) if w >= UNRESPONSIVE => Some(at.elapsed().as_secs()),
            // Never answered at all: there is nothing to show but that.
            (Some(w), None) => Some(w.as_secs()),
            _ => None,
        };
        // Refused, rather than unanswered: another user's FUSE mount, say.
        if known.is_none() && stale_secs.is_none() {
            return None;
        }
        let id = (entry.mount.clone(), entry.fs.clone());
        if !entry.read_only {
            self.writable.insert(id.clone());
        }
        let turned_read_only = entry.read_only && (entry.shut_down || self.writable.contains(&id));
        let (kind, removable) = self
            .kinds
            .entry(entry.device.clone())
            .or_insert_with(|| (disk_kind(&entry.device), is_removable(&entry.device)))
            .clone();
        let space = known.map(|(space, _)| space).unwrap_or_default();
        Some(Mount { entry, kind, removable, space, turned_read_only, stale_secs })
    }

    /// Threads waiting on mounts that do not answer.
    pub fn waiting(&self) -> usize {
        self.stuck.len()
    }
}

#[cfg(unix)]
fn statvfs(mount: &str) -> Option<Space> {
    let path = std::ffi::CString::new(mount).ok()?;
    // SAFETY: `statvfs` fills the struct or returns non-zero; the path is a
    // valid NUL-terminated C string for the duration of the call.
    let mut buf: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut buf) } != 0 {
        return None;
    }
    let block = buf.f_frsize as u64;
    Some(Space {
        total: block.saturating_mul(buf.f_blocks as u64),
        available: block.saturating_mul(buf.f_bavail as u64),
        inodes: buf.f_files as u64,
        inodes_free: buf.f_ffree as u64,
    })
    // A filesystem with no size is a kernel interface nobody has listed yet.
    .filter(|s| s.total > 0)
}

#[cfg(not(unix))]
fn statvfs(_mount: &str) -> Option<Space> {
    None
}

/// `HDD`, `SSD` or `Unknown(-1)`, the words sysinfo uses elsewhere.
fn disk_kind(device: &str) -> String {
    let rotational = || {
        // A network filesystem's device is not a path on this machine.
        let real = device.starts_with('/').then(|| std::fs::canonicalize(device).ok())??;
        let block = Path::new("/sys/class/block").join(real.file_name()?).canonicalize().ok()?;
        let whole = if block.join("partition").exists() { block.parent()? } else { &block };
        std::fs::read_to_string(whole.join("queue/rotational")).ok()
    };
    match rotational().as_deref().map(str::trim) {
        Some("1") => "HDD".into(),
        Some("0") => "SSD".into(),
        _ => "Unknown(-1)".into(),
    }
}

fn is_removable(device: &str) -> bool {
    std::fs::read_dir("/dev/disk/by-id")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("usb-"))
        .any(|e| e.path().canonicalize().is_ok_and(|p| p == Path::new(device)))
}

/// Set by a test probe to make a mount stop answering.
#[doc(hidden)]
pub fn blocking_probe(stuck: Arc<AtomicBool>, which: &'static str, space: Space) -> Probe {
    Arc::new(move |mount| {
        while mount == which && stuck.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Some(space)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: Space = Space { total: 100, available: 40, inodes: 10, inodes_free: 5 };

    fn entry(mount: &str, read_only: bool) -> Entry {
        Entry {
            device: "/dev/x".into(),
            mount: mount.into(),
            fs: "ext4".into(),
            read_only,
            shut_down: false,
        }
    }

    #[test]
    fn one_mount_that_does_not_answer_holds_up_no_other_and_recovers() {
        let stuck = Arc::new(AtomicBool::new(false));
        let mut r = MountReader::with_probe(blocking_probe(stuck.clone(), "/nfs", SPACE));
        let list = || vec![entry("/nfs", false), entry("/", false), entry("/home", false)];
        assert!(r.measure(list()).iter().all(|m| m.space == SPACE && m.stale_secs.is_none()));

        stuck.store(true, Ordering::Relaxed);
        let start = Instant::now();
        let now = r.measure(list());
        assert_eq!(now.len(), 3, "the others are still measured in the same sample");
        assert!(start.elapsed() < BUDGET);
        // Only the sample that finds it out waits at all.
        let start = Instant::now();
        for _ in 0..50 {
            r.measure(list());
        }
        assert!(start.elapsed() < Duration::from_millis(500), "{:?}", start.elapsed());
        assert_eq!(r.waiting(), 1, "one thread for the mount, not one per sample");

        // Its last figures stay, said to be old once it is really stuck.
        r.stuck.get_mut("/nfs").unwrap().since = Instant::now() - UNRESPONSIVE;
        r.figures.get_mut("/nfs").unwrap().1 = Instant::now() - Duration::from_secs(90);
        let now = r.measure(list());
        assert_eq!((now[0].stale_secs, now[0].space), (Some(90), SPACE));
        assert_eq!((now[1].stale_secs, now[2].stale_secs), (None, None));

        stuck.store(false, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(50));
        let now = r.measure(list());
        assert_eq!((now[0].stale_secs, r.waiting()), (None, 0));
    }

    #[test]
    fn a_mount_that_never_answered_is_listed_and_one_that_refuses_is_not() {
        let stuck = Arc::new(AtomicBool::new(true));
        let mut r = MountReader::with_probe(blocking_probe(stuck.clone(), "/nfs", SPACE));
        let now = r.measure(vec![entry("/nfs", false)]);
        assert_eq!((now[0].stale_secs, now[0].space), (Some(0), Space::default()));
        stuck.store(false, Ordering::Relaxed);

        let mut r = MountReader::with_probe(Arc::new(|_| None));
        assert!(r.measure(vec![entry("/private", false)]).is_empty());
    }

    #[test]
    fn turning_read_only_is_trouble_and_having_been_so_is_not() {
        let mut r = MountReader::with_probe(Arc::new(|_| Some(SPACE)));
        let turned = |r: &mut MountReader, e: Entry| r.measure(vec![e])[0].turned_read_only;
        assert!(!turned(&mut r, entry("/image", true)));
        assert!(!turned(&mut r, entry("/data", false)));
        assert!(turned(&mut r, entry("/data", true)));
        assert!(!turned(&mut r, entry("/data", false)), "remounted writable");
        // The filesystem's own word for it needs no history.
        let dead = Entry { shut_down: true, ..entry("/late", true) };
        assert!(turned(&mut r, dead));

        // Started after it happened: fstab knows how it should be.
        r.writable = meant_writable(
            "# / was on /dev/sda1\nUUID=1 / ext4 errors=remount-ro 0 1\nUUID=2 /ro xfs ro 0 0\n",
        );
        assert!(turned(&mut r, entry("/", true)));
        assert!(!turned(&mut r, Entry { fs: "xfs".into(), ..entry("/ro", true) }));
    }

    #[test]
    fn the_list_leaves_out_what_is_not_a_disk() {
        let found = parse_mounts(
            "proc /proc proc rw 0 0\n\
             /dev/sda1 / ext4 rw,relatime,errors=remount-ro 0 0\n\
             tmpfs /run tmpfs rw 0 0\n\
             /dev/loop1 /snap/core/1 squashfs ro 0 0\n\
             /dev/sdb1 /run/media/me/usb\\040stick vfat rw 0 0\n\
             systemd-1 /srv autofs rw 0 0\n\
             nas:/export /srv nfs4 rw,hard 0 0\n\
             /dev/sdc1 /runtime xfs rw,shutdown 0 0\n\
             /dev/sdd1 /var ext4 ro,emergency_ro 0 0\n",
        );
        let names: Vec<&str> = found.iter().map(|e| e.mount.as_str()).collect();
        assert_eq!(names, ["/", "/run/media/me/usb stick", "/srv", "/runtime", "/var"]);
        assert!(!found[0].read_only, "errors=remount-ro is an intention, not a state");
        assert_eq!(found[2].fs, "nfs4");
        assert!(found[3].shut_down && found[4].shut_down && found[4].read_only);
    }
}
