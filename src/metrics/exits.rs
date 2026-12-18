//! Every process that exits, from the kernel's per-exit accounting.
//!
//! A table sampled once a second cannot show a process that lived for 30
//! milliseconds, and a shell loop, a health check or a build can start
//! thousands of those a minute: the machine is busy and the table shows
//! nothing using it. The fork counter in `/proc/stat` says *that* it is
//! happening; the parents a sample happens to catch sometimes say who.
//!
//! The kernel's taskstats interface says exactly: a listener registered for
//! a set of CPUs is sent one record per task as it exits on them, with its
//! name, user and system time, lifetime, exit status and parent. That is
//! read here on a thread of its own, summed by command name between samples,
//! and kept for a trailing [`WINDOW`] so the popup (`X`) can say "`git` ran
//! 3,000 times in the last minute, from `bash` (4121), for 41 s of CPU".
//!
//! Registering needs `CAP_NET_ADMIN` (root, in practice) in the host's own
//! user and PID namespaces, and a kernel built with `CONFIG_TASKSTATS`, which
//! every mainstream distribution's is. Anywhere else the reason is reported
//! instead, and the header's fork rate is all there is.
//!
//! Threads exit too, one record each. Since taskstats version 12 a record
//! says which process it belonged to and whether it was that process's last
//! task (`AGROUP`): a process is counted once, at its last task, with the CPU
//! of the threads that went before it. Older kernels say neither, and every
//! record counts as a process.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// How far back the popup's figures reach.
pub const WINDOW: Duration = Duration::from_secs(60);
/// Commands kept per sample, most frequent first.
pub const MAX_GROUPS: usize = 15;
/// A process that lived less than this is very likely never to have been in
/// a sampled table at all.
pub const SHORT_LIVED: Duration = Duration::from_secs(1);
/// Distinct command names summed between two samples. A machine running
/// processes with random names (`tmp.XyZ123`) must not grow without bound;
/// the rest are summed as one group.
const MAX_NAMES: usize = 512;
/// The name the overflow is summed under.
pub const OTHER: &str = "(others)";
/// Parents remembered per command between two samples.
const MAX_PARENTS: usize = 16;

/// What the kernel says about one exited task.
#[derive(Debug, Clone, PartialEq)]
pub struct ExitRecord {
    pub pid: u32,
    /// The process the task belonged to; `None` before taskstats 12.
    pub tgid: Option<u32>,
    pub ppid: u32,
    pub uid: u32,
    pub name: String,
    /// User plus system time, microseconds.
    pub cpu_us: u64,
    /// Wall time from start to exit, microseconds: of the whole process for
    /// the last task of one (taskstats 12), of this task otherwise.
    pub life_us: u64,
    /// The wait status: `exit(3)` is `3 << 8`, a SIGSEGV is 11.
    pub status: u32,
    /// The last task of its process, or a kernel too old to say (every
    /// record then counts as a process).
    pub last_of_process: bool,
}

impl ExitRecord {
    /// A non-zero exit or a fatal signal.
    pub fn failed(&self) -> bool {
        self.status != 0
    }
}

/// The processes that exited over the trailing window, by command.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExitSample {
    /// Seconds the totals and groups cover: [`WINDOW`], or less until
    /// crabmon has been running that long.
    pub window_secs: f64,
    /// Processes that exited per second, over this sample's interval.
    pub exited_ps: f64,
    /// ...of which failed, per second.
    pub failed_ps: f64,
    /// Processes that exited in the window.
    pub exited: u64,
    /// ...of which lived less than [`SHORT_LIVED`].
    pub short_lived: u64,
    /// ...of which exited non-zero or on a signal.
    pub failed: u64,
    /// CPU seconds they used between them.
    pub cpu_secs: f64,
    /// Times in the window the kernel dropped records because they came in
    /// faster than they were read. The counts are then low.
    pub overflows: u64,
    /// The most frequent commands, most exits first.
    pub groups: Vec<ExitGroup>,
    /// Since crabmon started counting, for an exporter's counters: exits,
    /// short-lived exits, failed exits, and their CPU seconds.
    pub totals: ExitTotals,
}

/// Running totals since the reader started; see `ExitSample::totals`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExitTotals {
    pub exited: u64,
    pub short_lived: u64,
    pub failed: u64,
    pub cpu_secs: f64,
}

/// One command's exits over the window.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExitGroup {
    pub name: String,
    pub exited: u64,
    pub short_lived: u64,
    pub failed: u64,
    pub cpu_secs: f64,
    /// Mean lifetime, seconds.
    pub mean_life_secs: f64,
    /// The parent that started most of them, when it is known.
    pub parent_pid: Option<u32>,
    /// That parent's name, if it was in the sample's table.
    pub parent_name: String,
    /// The wait status of the last failure, to tell `exit 1` from SIGSEGV.
    pub last_failure: Option<u32>,
}

/// What an `exits` alert rule can follow; see `ExitSample::get`.
pub const EXIT_SERIES: [&str; 3] = ["all", "short", "failed"];

impl ExitSample {
    /// An alert series, per second over the window: `all` (or nothing),
    /// `short` or `failed`.
    pub fn get(&self, series: &str) -> Option<(f64, &'static str)> {
        let n = match series {
            "" | "all" => self.exited,
            "short" => self.short_lived,
            "failed" => self.failed,
            _ => return None,
        };
        (self.window_secs > 0.0).then(|| (n as f64 / self.window_secs, "/s"))
    }
}

/// `exit 1`, `SIGKILL`, `signal 77`: a wait status as a person says it.
pub fn status_text(status: u32) -> String {
    let signal = status & 0x7f;
    if signal == 0 {
        return format!("exit {}", (status >> 8) & 0xff);
    }
    let name = match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        11 => "SIGSEGV",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        24 => "SIGXCPU",
        25 => "SIGXFSZ",
        _ => return format!("signal {signal}"),
    };
    name.to_string()
}

/// Sums for one command between two samples.
#[derive(Debug, Clone, Default)]
struct Acc {
    exited: u64,
    short_lived: u64,
    failed: u64,
    cpu_us: u64,
    life_us: u64,
    /// Parent PID → children seen exiting, and the parent's name as read
    /// when the first of them exited.
    parents: HashMap<u32, (u64, String)>,
    last_failure: Option<u32>,
}

impl Acc {
    fn merge(&mut self, other: &Acc) {
        self.exited += other.exited;
        self.short_lived += other.short_lived;
        self.failed += other.failed;
        self.cpu_us += other.cpu_us;
        self.life_us += other.life_us;
        for (pid, (n, name)) in &other.parents {
            let e = self.parents.entry(*pid).or_default();
            e.0 += n;
            if e.1.is_empty() {
                e.1.clone_from(name);
            }
        }
        if other.last_failure.is_some() {
            self.last_failure = other.last_failure;
        }
    }
}

/// What the reading thread has collected since the last sample.
#[derive(Debug, Default)]
struct Interval {
    groups: HashMap<String, Acc>,
    exited: u64,
    overflows: u64,
}

/// Turns task records into per-process exits. Owned by the reading thread.
#[derive(Debug)]
struct Folder {
    /// CPU of threads that have exited, by process, waiting for the
    /// process's last task, with when the first of them came.
    threads: HashMap<u32, (u64, Instant)>,
    seen: u64,
    /// A parent's name, read the moment its first child of a sample exits.
    /// Waiting for the sample would lose it whenever the parent is gone by
    /// then: the shell running a loop, a cron job, a build step. One read
    /// per parent per sample, however many children it runs.
    comm_of: fn(u32) -> Option<String>,
}

impl Default for Folder {
    fn default() -> Self {
        Self { threads: HashMap::new(), seen: 0, comm_of }
    }
}

fn comm_of(pid: u32) -> Option<String> {
    if !cfg!(target_os = "linux") || pid == 0 {
        return None;
    }
    let comm = super::procfs::read(format!("/proc/{pid}/comm")).ok()?;
    Some(comm.trim_end_matches('\n').to_string()).filter(|c| !c.is_empty())
}

/// Threads of a process still running are forgotten after this long: a
/// server's worker pool turns over forever, and its process may never exit.
const THREAD_CPU_KEPT: Duration = Duration::from_secs(120);
const MAX_PENDING_PROCESSES: usize = 65_536;

impl Folder {
    fn fold(&mut self, r: ExitRecord, now: Instant, into: &mut Interval) {
        self.seen += 1;
        if self.seen.is_multiple_of(4096) || self.threads.len() > MAX_PENDING_PROCESSES {
            self.threads.retain(|_, (_, at)| now.duration_since(*at) < THREAD_CPU_KEPT);
        }
        let tgid = r.tgid.unwrap_or(r.pid);
        if !r.last_of_process {
            let e = self.threads.entry(tgid).or_insert((0, now));
            e.0 += r.cpu_us;
            return;
        }
        let threads_cpu = self.threads.remove(&tgid).map_or(0, |(cpu, _)| cpu);
        let full = into.groups.len() >= MAX_NAMES && !into.groups.contains_key(&r.name);
        let acc =
            into.groups.entry(if full { OTHER.to_string() } else { r.name.clone() }).or_default();
        acc.exited += 1;
        acc.short_lived += u64::from(r.life_us < SHORT_LIVED.as_micros() as u64);
        if r.failed() {
            acc.failed += 1;
            acc.last_failure = Some(r.status);
        }
        acc.cpu_us += r.cpu_us + threads_cpu;
        acc.life_us += r.life_us;
        if let Some(e) = acc.parents.get_mut(&r.ppid) {
            e.0 += 1;
        } else if acc.parents.len() < MAX_PARENTS {
            let name = (self.comm_of)(r.ppid).unwrap_or_default();
            acc.parents.insert(r.ppid, (1, name));
        }
        into.exited += 1;
    }
}

/// The trailing window, one bucket per sample.
#[derive(Debug, Default)]
struct Window {
    buckets: VecDeque<(Instant, HashMap<String, Acc>, u64)>,
    started: Option<Instant>,
    totals: ExitTotals,
}

impl Window {
    /// Add this sample's interval and sum the window. `name_of` names a
    /// parent PID from the sample's own table.
    fn push(
        &mut self,
        now: Instant,
        interval: Interval,
        secs: f64,
        name_of: &dyn Fn(u32) -> Option<String>,
    ) -> ExitSample {
        let started = *self.started.get_or_insert(now);
        let per_sec = |n: u64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
        let exited_ps = per_sec(interval.exited);
        let failed_ps = per_sec(interval.groups.values().map(|a| a.failed).sum());
        for acc in interval.groups.values() {
            self.totals.exited += acc.exited;
            self.totals.short_lived += acc.short_lived;
            self.totals.failed += acc.failed;
            self.totals.cpu_secs += acc.cpu_us as f64 / 1e6;
        }
        self.buckets.push_back((now, interval.groups, interval.overflows));
        while self.buckets.front().is_some_and(|(at, ..)| now.duration_since(*at) > WINDOW) {
            self.buckets.pop_front();
        }
        let mut sum: HashMap<&str, Acc> = HashMap::new();
        let mut overflows = 0;
        for (_, groups, lost) in &self.buckets {
            overflows += lost;
            for (name, acc) in groups {
                sum.entry(name.as_str()).or_default().merge(acc);
            }
        }
        let mut out = ExitSample {
            window_secs: now.duration_since(started).min(WINDOW).as_secs_f64().max(secs),
            exited_ps,
            failed_ps,
            overflows,
            totals: self.totals,
            ..Default::default()
        };
        for acc in sum.values() {
            out.exited += acc.exited;
            out.short_lived += acc.short_lived;
            out.failed += acc.failed;
            out.cpu_secs += acc.cpu_us as f64 / 1e6;
        }
        let mut groups: Vec<(&str, Acc)> = sum.into_iter().collect();
        groups.sort_by(|a, b| {
            b.1.exited.cmp(&a.1.exited).then(b.1.cpu_us.cmp(&a.1.cpu_us)).then(a.0.cmp(b.0))
        });
        groups.truncate(MAX_GROUPS);
        out.groups = groups
            .into_iter()
            .map(|(name, acc)| {
                let parent = acc
                    .parents
                    .iter()
                    .max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.0.cmp(a.0)))
                    .filter(|(pid, _)| **pid != 0);
                let parent_pid = parent.map(|(pid, _)| *pid);
                // The table's name where the parent is still in it (tidied,
                // as the table shows it); the one read at exit where not.
                let parent_name = parent
                    .and_then(|(pid, (_, read))| {
                        name_of(*pid).or_else(|| (!read.is_empty()).then(|| read.clone()))
                    })
                    .unwrap_or_default();
                ExitGroup {
                    name: name.to_string(),
                    exited: acc.exited,
                    short_lived: acc.short_lived,
                    failed: acc.failed,
                    cpu_secs: acc.cpu_us as f64 / 1e6,
                    mean_life_secs: acc.life_us as f64 / 1e6 / acc.exited.max(1) as f64,
                    parent_name,
                    parent_pid,
                    last_failure: acc.last_failure,
                }
            })
            .collect();
        out
    }
}

/// Reads exits on a thread of its own; sampled with [`ExitReader::sample`].
pub struct ExitReader {
    shared: Option<std::sync::Arc<std::sync::Mutex<Interval>>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    window: Window,
    /// Why nothing is read, when nothing is.
    unavailable: Option<String>,
}

impl std::fmt::Debug for ExitReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExitReader").field("unavailable", &self.unavailable).finish()
    }
}

impl Drop for ExitReader {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl ExitReader {
    /// A reader that reads nothing, saying why.
    pub fn off(why: impl Into<String>) -> Self {
        Self {
            shared: None,
            stop: Default::default(),
            window: Window::default(),
            unavailable: Some(why.into()),
        }
    }

    /// Register with the kernel and start reading, or say why not.
    pub fn start() -> Self {
        #[cfg(target_os = "linux")]
        {
            match netlink::Listener::register() {
                Ok(listener) => {
                    let shared = std::sync::Arc::new(std::sync::Mutex::new(Interval::default()));
                    let stop: std::sync::Arc<std::sync::atomic::AtomicBool> = Default::default();
                    let (to, stopping) = (shared.clone(), stop.clone());
                    let spawned = std::thread::Builder::new()
                        .name("crabmon-exits".into())
                        .spawn(move || listener.run(&to, &stopping));
                    match spawned {
                        Ok(_) => Self {
                            shared: Some(shared),
                            stop,
                            window: Window::default(),
                            unavailable: None,
                        },
                        Err(e) => Self::off(format!("could not start a thread: {e}")),
                    }
                }
                Err(why) => Self::off(why),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self::off("per-exit accounting is Linux-only")
        }
    }

    /// Whether exits can be heard here: register and let go at once. For
    /// `--doctor`, which must not leave a thread behind.
    pub fn probe() -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            netlink::Listener::register().map(drop)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err("per-exit accounting is Linux-only".into())
        }
    }

    /// The window as of now, and why there is none when there is none.
    pub fn sample(
        &mut self,
        secs: f64,
        name_of: &dyn Fn(u32) -> Option<String>,
    ) -> (Option<ExitSample>, Option<String>) {
        let Some(shared) = &self.shared else { return (None, self.unavailable.clone()) };
        let interval = match shared.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(p) => std::mem::take(&mut *p.into_inner()),
        };
        (Some(self.window.push(Instant::now(), interval, secs, name_of)), None)
    }
}

// --- netlink wire format, kept free of sockets so it can be tested anywhere.

const NLMSG_HDRLEN: usize = 16;
const GENL_HDRLEN: usize = 4;
const NLMSG_ERROR: u16 = 2;
const NLMSG_DONE: u16 = 3;
const GENL_ID_CTRL: u16 = 0x10;
const CTRL_CMD_GETFAMILY: u8 = 3;
const CTRL_ATTR_FAMILY_ID: u16 = 1;
const CTRL_ATTR_FAMILY_NAME: u16 = 2;
const TASKSTATS_CMD_GET: u8 = 1;
const TASKSTATS_CMD_ATTR_REGISTER_CPUMASK: u16 = 3;
const TASKSTATS_TYPE_PID: u16 = 1;
const TASKSTATS_TYPE_STATS: u16 = 3;
const TASKSTATS_TYPE_AGGR_PID: u16 = 4;
/// Nested and byte-order bits of an attribute type.
const NLA_TYPE_MASK: u16 = 0x3fff;
const AGROUP: u8 = 0x20;

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_ne_bytes(b.get(at..at + 2)?.try_into().ok()?))
}
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_ne_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_ne_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// One netlink message: header, then the generic-netlink header and
/// attributes given.
fn message(kind: u16, flags: u16, seq: u32, cmd: u8, attrs: &[(u16, &[u8])]) -> Vec<u8> {
    let mut m = vec![0u8; NLMSG_HDRLEN];
    m.extend_from_slice(&[cmd, 1, 0, 0]);
    for (kind, payload) in attrs {
        let len = 4 + payload.len();
        m.extend_from_slice(&(len as u16).to_ne_bytes());
        m.extend_from_slice(&kind.to_ne_bytes());
        m.extend_from_slice(payload);
        m.resize(align4(m.len()), 0);
    }
    let len = m.len() as u32;
    m[0..4].copy_from_slice(&len.to_ne_bytes());
    m[4..6].copy_from_slice(&kind.to_ne_bytes());
    m[6..8].copy_from_slice(&flags.to_ne_bytes());
    m[8..12].copy_from_slice(&seq.to_ne_bytes());
    m
}

/// The attributes in `b`, as (type, payload).
fn attrs(mut b: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    std::iter::from_fn(move || {
        let len = u16_at(b, 0)? as usize;
        let kind = u16_at(b, 2)? & NLA_TYPE_MASK;
        if len < 4 || len > b.len() {
            return None;
        }
        let payload = &b[4..len];
        b = b.get(align4(len)..).unwrap_or(&[]);
        Some((kind, payload))
    })
}

/// The netlink messages in one datagram, as (type, body after the header).
fn messages(mut b: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    std::iter::from_fn(move || {
        let len = u32_at(b, 0)? as usize;
        let kind = u16_at(b, 4)?;
        if len < NLMSG_HDRLEN || len > b.len() {
            return None;
        }
        let body = &b[NLMSG_HDRLEN..len];
        b = b.get(align4(len)..).unwrap_or(&[]);
        Some((kind, body))
    })
}

/// The error an `NLMSG_ERROR` carries: 0 for an acknowledgement.
fn error_of(body: &[u8]) -> Option<i32> {
    u32_at(body, 0).map(|e| e as i32)
}

/// The family id in a reply to `CTRL_CMD_GETFAMILY`.
fn family_id(body: &[u8]) -> Option<u16> {
    attrs(body.get(GENL_HDRLEN..)?)
        .find(|(kind, _)| *kind == CTRL_ATTR_FAMILY_ID)
        .and_then(|(_, v)| u16_at(v, 0))
}

/// `struct taskstats`, as far as it is used. Offsets are the kernel's, which
/// only ever appends; a record too short for a field goes without it.
fn parse_taskstats(b: &[u8]) -> Option<ExitRecord> {
    let version = u16_at(b, 0)?;
    let flag = *b.get(8)?;
    let name_bytes = b.get(80..112)?;
    let name_len = name_bytes.iter().position(|c| *c == 0).unwrap_or(name_bytes.len());
    let name = String::from_utf8_lossy(&name_bytes[..name_len]).into_owned();
    let v12 = version >= 12 && b.len() >= 384;
    let life_us = match v12 {
        // The whole process's walltime, for its last task.
        true if flag & AGROUP != 0 => u64_at(b, 376)?,
        _ => u64_at(b, 144)?,
    };
    Some(ExitRecord {
        pid: u32_at(b, 128)?,
        tgid: if v12 { u32_at(b, 368) } else { None },
        ppid: u32_at(b, 132)?,
        uid: u32_at(b, 120)?,
        name,
        cpu_us: u64_at(b, 152)?.saturating_add(u64_at(b, 160)?),
        life_us,
        status: u32_at(b, 4)?,
        last_of_process: !v12 || flag & AGROUP != 0,
    })
}

/// The exit records in one datagram from the taskstats family.
fn parse_exits(datagram: &[u8], family: u16) -> Vec<ExitRecord> {
    let mut out = Vec::new();
    for (kind, body) in messages(datagram) {
        if kind != family {
            continue;
        }
        let Some(top) = body.get(GENL_HDRLEN..) else { continue };
        // One `AGGR_PID` per task. An `AGGR_TGID` follows the last task of a
        // multi-threaded process, with delay totals but no CPU or name; the
        // `AGROUP` task record already says all that is used here.
        for (kind, nested) in attrs(top) {
            if kind != TASKSTATS_TYPE_AGGR_PID {
                continue;
            }
            let mut pid = None;
            let mut record = None;
            for (kind, v) in attrs(nested) {
                match kind {
                    TASKSTATS_TYPE_PID => pid = u32_at(v, 0),
                    TASKSTATS_TYPE_STATS => record = parse_taskstats(v),
                    _ => {}
                }
            }
            if let Some(mut r) = record {
                r.pid = pid.unwrap_or(r.pid);
                out.push(r);
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
mod netlink {
    use super::*;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    const AF_NETLINK: libc::c_int = 16;
    const NETLINK_GENERIC: libc::c_int = 16;
    const SOL_SOCKET: libc::c_int = 1;
    const SO_RCVBUF: libc::c_int = 8;
    const SO_RCVBUFFORCE: libc::c_int = 33;
    const SO_RCVTIMEO: libc::c_int = 20;
    const NLM_F_REQUEST: u16 = 1;
    const NLM_F_ACK: u16 = 4;
    /// Records arrive in a burst when a build finishes; four megabytes holds
    /// about ten thousand of them.
    const RECEIVE_BUFFER: libc::c_int = 4 << 20;

    #[repr(C)]
    struct SockaddrNl {
        family: libc::sa_family_t,
        pad: u16,
        pid: u32,
        groups: u32,
    }

    pub(super) struct Listener {
        fd: OwnedFd,
        family: u16,
    }

    fn set_int(fd: &OwnedFd, option: libc::c_int, value: libc::c_int) -> bool {
        // SAFETY: the fd is open; the option value is a live c_int of the
        // size passed.
        unsafe {
            libc::setsockopt(
                fd.as_raw_fd(),
                SOL_SOCKET,
                option,
                (&value as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            ) == 0
        }
    }

    fn send(fd: &OwnedFd, m: &[u8]) -> io::Result<()> {
        // SAFETY: the buffer is live for the call and its length is passed.
        let n = unsafe { libc::send(fd.as_raw_fd(), m.as_ptr().cast(), m.len(), 0) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    fn recv(fd: &OwnedFd, buf: &mut [u8]) -> io::Result<usize> {
        // SAFETY: the buffer is live and writable for the length passed.
        let n = unsafe { libc::recv(fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len(), 0) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(n as usize) }
    }

    /// The reply to a request: its first message that is not noise, or the
    /// error it carried.
    fn reply(fd: &OwnedFd, buf: &mut [u8]) -> Result<(u16, Vec<u8>), i32> {
        for _ in 0..16 {
            let n = recv(fd, buf).map_err(|e| e.raw_os_error().unwrap_or(libc::EIO))?;
            for (kind, body) in messages(&buf[..n]) {
                match kind {
                    NLMSG_ERROR => match error_of(body) {
                        Some(0) => return Ok((kind, Vec::new())),
                        Some(e) => return Err(-e),
                        None => return Err(libc::EIO),
                    },
                    NLMSG_DONE => {}
                    _ => return Ok((kind, body.to_vec())),
                }
            }
        }
        Err(libc::EIO)
    }

    fn possible_cpus() -> String {
        std::fs::read_to_string("/sys/devices/system/cpu/possible")
            .map(|s| s.trim().to_string())
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let n = std::thread::available_parallelism().map_or(1, |n| n.get());
                format!("0-{}", n.saturating_sub(1))
            })
    }

    impl Listener {
        pub(super) fn register() -> Result<Self, String> {
            // SAFETY: plain socket creation; the result is checked.
            let raw = unsafe {
                libc::socket(AF_NETLINK, libc::SOCK_RAW | libc::SOCK_CLOEXEC, NETLINK_GENERIC)
            };
            if raw < 0 {
                return Err(format!("no generic netlink socket: {}", io::Error::last_os_error()));
            }
            // SAFETY: `raw` is a fresh descriptor nothing else owns.
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            let addr = SockaddrNl { family: AF_NETLINK as _, pad: 0, pid: 0, groups: 0 };
            // SAFETY: the address is a live sockaddr_nl of the size passed.
            let bound = unsafe {
                libc::bind(
                    fd.as_raw_fd(),
                    (&addr as *const SockaddrNl).cast(),
                    std::mem::size_of::<SockaddrNl>() as libc::socklen_t,
                )
            };
            if bound != 0 {
                return Err(format!("netlink bind failed: {}", io::Error::last_os_error()));
            }
            if !set_int(&fd, SO_RCVBUFFORCE, RECEIVE_BUFFER) {
                set_int(&fd, SO_RCVBUF, RECEIVE_BUFFER);
            }
            let timeout = libc::timeval { tv_sec: 1, tv_usec: 0 };
            // SAFETY: the value is a live timeval of the size passed.
            unsafe {
                libc::setsockopt(
                    fd.as_raw_fd(),
                    SOL_SOCKET,
                    SO_RCVTIMEO,
                    (&timeout as *const libc::timeval).cast(),
                    std::mem::size_of::<libc::timeval>() as libc::socklen_t,
                );
            }

            let mut buf = vec![0u8; 8192];
            let ask = message(
                GENL_ID_CTRL,
                NLM_F_REQUEST,
                1,
                CTRL_CMD_GETFAMILY,
                &[(CTRL_ATTR_FAMILY_NAME, b"TASKSTATS\0")],
            );
            send(&fd, &ask).map_err(|e| format!("netlink request failed: {e}"))?;
            let family = match reply(&fd, &mut buf) {
                Ok((GENL_ID_CTRL, body)) => family_id(&body),
                Ok(_) => None,
                Err(libc::ENOENT) => {
                    return Err("this kernel has no per-exit accounting (CONFIG_TASKSTATS)".into());
                }
                Err(e) => {
                    return Err(format!(
                        "taskstats lookup failed: {}",
                        io::Error::from_raw_os_error(e)
                    ));
                }
            }
            .ok_or("taskstats lookup came back without a family id")?;

            let mut mask = possible_cpus().into_bytes();
            mask.push(0);
            let register = message(
                family,
                NLM_F_REQUEST | NLM_F_ACK,
                2,
                TASKSTATS_CMD_GET,
                &[(TASKSTATS_CMD_ATTR_REGISTER_CPUMASK, &mask)],
            );
            send(&fd, &register).map_err(|e| format!("taskstats request failed: {e}"))?;
            match reply(&fd, &mut buf) {
                Ok(_) => Ok(Self { fd, family }),
                Err(libc::EPERM) => Err("needs root (CAP_NET_ADMIN) to hear about exits".into()),
                // Refused outside the host's user and PID namespaces.
                Err(libc::EINVAL) => {
                    Err("not available in a container: needs the host's PID namespace".into())
                }
                Err(e) => Err(format!("taskstats refused: {}", io::Error::from_raw_os_error(e))),
            }
        }

        pub(super) fn run(self, to: &Arc<Mutex<Interval>>, stop: &AtomicBool) {
            let mut buf = vec![0u8; 64 * 1024];
            let mut folder = Folder::default();
            while !stop.load(Ordering::Relaxed) {
                match recv(&self.fd, &mut buf) {
                    Ok(n) => {
                        let records = parse_exits(&buf[..n], self.family);
                        if records.is_empty() {
                            continue;
                        }
                        let now = Instant::now();
                        let mut into = match to.lock() {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        for r in records {
                            folder.fold(r, now, &mut into);
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(libc::ENOBUFS) => {
                        if let Ok(mut g) = to.lock() {
                            g.overflows += 1;
                        }
                    }
                    Err(e) if matches!(e.raw_os_error(), Some(libc::EAGAIN | libc::EINTR)) => {}
                    Err(_) => return,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `struct taskstats` laid out as the kernel lays out version 14.
    fn stats(
        pid: u32,
        tgid: u32,
        name: &str,
        cpu_us: u64,
        life_us: u64,
        status: u32,
        flag: u8,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 432];
        b[0..2].copy_from_slice(&14u16.to_ne_bytes());
        b[4..8].copy_from_slice(&status.to_ne_bytes());
        b[8] = flag;
        b[80..80 + name.len()].copy_from_slice(name.as_bytes());
        b[120..124].copy_from_slice(&1000u32.to_ne_bytes());
        b[128..132].copy_from_slice(&pid.to_ne_bytes());
        b[132..136].copy_from_slice(&77u32.to_ne_bytes());
        b[144..152].copy_from_slice(&(life_us / 2).to_ne_bytes());
        b[152..160].copy_from_slice(&(cpu_us / 4).to_ne_bytes());
        b[160..168].copy_from_slice(&(cpu_us - cpu_us / 4).to_ne_bytes());
        b[368..372].copy_from_slice(&tgid.to_ne_bytes());
        b[376..384].copy_from_slice(&life_us.to_ne_bytes());
        b
    }

    fn datagram(family: u16, records: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for r in records {
            let pid = u32::from_ne_bytes(r[128..132].try_into().unwrap());
            let mut nested = Vec::new();
            for (kind, payload) in [
                (TASKSTATS_TYPE_PID, pid.to_ne_bytes().to_vec()),
                (TASKSTATS_TYPE_STATS, r.clone()),
            ] {
                nested.extend_from_slice(&((4 + payload.len()) as u16).to_ne_bytes());
                nested.extend_from_slice(&kind.to_ne_bytes());
                nested.extend_from_slice(&payload);
                nested.resize(align4(nested.len()), 0);
            }
            out.extend(message(family, 0, 0, 2, &[(TASKSTATS_TYPE_AGGR_PID | 0x8000, &nested)]));
        }
        out
    }

    #[test]
    fn a_record_is_read_at_the_kernels_offsets() {
        let d = datagram(27, &[stats(4242, 4242, "git", 3000, 20_000, 1 << 8, AGROUP)]);
        let got = parse_exits(&d, 27);
        assert_eq!(
            got,
            vec![ExitRecord {
                pid: 4242,
                tgid: Some(4242),
                ppid: 77,
                uid: 1000,
                name: "git".into(),
                cpu_us: 3000,
                life_us: 20_000,
                status: 256,
                last_of_process: true,
            }]
        );
        assert!(got[0].failed());
        // Another family's messages are not exits.
        assert!(parse_exits(&d, 28).is_empty());
        // Truncated anywhere: no panic, no record.
        for cut in 0..d.len() {
            let _ = parse_exits(&d[..cut], 27);
        }
    }

    #[test]
    fn an_old_kernels_record_counts_every_task_as_a_process() {
        let mut old = stats(10, 0, "sh", 100, 5000, 0, 0);
        old[0..2].copy_from_slice(&11u16.to_ne_bytes());
        old.truncate(368);
        let r = parse_taskstats(&old).unwrap();
        assert!(r.last_of_process && r.tgid.is_none());
        assert_eq!(r.life_us, 2500, "its own elapsed time, the only one there is");
    }

    #[test]
    fn threads_cpu_is_added_to_their_process_which_is_counted_once() {
        let now = Instant::now();
        let mut folder = Folder::default();
        let mut interval = Interval::default();
        let rec = |pid, tgid, cpu, flag| {
            parse_taskstats(&stats(pid, tgid, "make", cpu, 2_000_000, 0, flag)).unwrap()
        };
        folder.fold(rec(11, 10, 500, 0), now, &mut interval);
        folder.fold(rec(12, 10, 700, 0), now, &mut interval);
        assert_eq!(interval.exited, 0, "a thread is not a process");
        folder.fold(rec(10, 10, 300, AGROUP), now, &mut interval);
        assert_eq!(interval.exited, 1);
        let acc = &interval.groups["make"];
        assert_eq!((acc.exited, acc.cpu_us, acc.short_lived), (1, 1500, 0));
        assert!(folder.threads.is_empty());
    }

    #[test]
    fn the_window_sums_by_command_and_forgets_what_is_older() {
        let t0 = Instant::now();
        let mut folder = Folder { comm_of: |_| None, ..Default::default() };
        let mut w = Window::default();
        let names = |pid: u32| (pid == 77).then(|| "bash".to_string());
        let mut first = Interval::default();
        for i in 0..30 {
            let failed = if i % 10 == 0 { 11 } else { 0 };
            folder.fold(
                parse_taskstats(&stats(100 + i, 100 + i, "curl", 20_000, 30_000, failed, AGROUP))
                    .unwrap(),
                t0,
                &mut first,
            );
        }
        folder.fold(
            parse_taskstats(&stats(9, 9, "backup", 4_000_000, 5_000_000, 0, AGROUP)).unwrap(),
            t0,
            &mut first,
        );
        let s = w.push(t0, first, 1.0, &names);
        assert_eq!((s.exited, s.short_lived, s.failed), (31, 30, 3));
        assert!((s.exited_ps - 31.0).abs() < 1e-9);
        assert!((s.failed_ps - 3.0).abs() < 1e-9);
        assert!((s.cpu_secs - 4.6).abs() < 1e-9, "{}", s.cpu_secs);
        let curl = &s.groups[0];
        assert_eq!((curl.name.as_str(), curl.exited, curl.failed), ("curl", 30, 3));
        assert_eq!((curl.parent_pid, curl.parent_name.as_str()), (Some(77), "bash"));
        assert_eq!(curl.last_failure.map(status_text).as_deref(), Some("SIGSEGV"));
        assert!((curl.mean_life_secs - 0.03).abs() < 1e-9);
        assert_eq!(s.groups[1].name, "backup");

        // A quiet minute later the first interval has left the window.
        let s = w.push(t0 + Duration::from_secs(30), Interval::default(), 1.0, &names);
        assert_eq!(s.exited, 31);
        assert_eq!(s.exited_ps, 0.0);
        let s = w.push(t0 + WINDOW + Duration::from_secs(1), Interval::default(), 1.0, &names);
        assert_eq!((s.exited, s.groups.len()), (0, 0));
        // The running totals do not forget.
        assert_eq!((s.totals.exited, s.totals.short_lived, s.totals.failed), (31, 30, 3));
        assert!((s.window_secs - WINDOW.as_secs_f64()).abs() < 1e-9);
    }

    /// Round 1 on a VPS: the shell running a loop had exited by the next
    /// sample, and its children's parent had no name.
    #[test]
    fn a_parent_gone_by_the_sample_keeps_the_name_it_had_at_the_exit() {
        let t0 = Instant::now();
        let mut folder =
            Folder { comm_of: |pid| (pid == 77).then(|| "loop.sh".into()), ..Default::default() };
        let mut interval = Interval::default();
        for i in 0..3 {
            let r = parse_taskstats(&stats(200 + i, 200 + i, "true", 10, 10, 0, AGROUP)).unwrap();
            folder.fold(r, t0, &mut interval);
        }
        let s = Window::default().push(t0, interval, 1.0, &|_| None);
        assert_eq!(
            (s.groups[0].parent_pid, s.groups[0].parent_name.as_str()),
            (Some(77), "loop.sh")
        );
        // ...and the live table's name, where the parent is still in it.
        let mut interval = Interval::default();
        folder.fold(
            parse_taskstats(&stats(300, 300, "true", 10, 10, 0, AGROUP)).unwrap(),
            t0,
            &mut interval,
        );
        let s = Window::default().push(t0, interval, 1.0, &|_| Some("bash".into()));
        assert_eq!(s.groups[0].parent_name, "bash");
    }

    #[test]
    fn random_names_are_capped_into_one_group() {
        let now = Instant::now();
        let mut folder = Folder::default();
        let mut interval = Interval::default();
        for i in 0..(MAX_NAMES as u32 + 50) {
            let name = format!("tmp{i}");
            folder.fold(
                parse_taskstats(&stats(i + 1, i + 1, &name, 1, 1, 0, AGROUP)).unwrap(),
                now,
                &mut interval,
            );
        }
        assert_eq!(interval.groups.len(), MAX_NAMES + 1);
        assert_eq!(interval.groups[OTHER].exited, 50);
        assert_eq!(interval.exited, MAX_NAMES as u64 + 50);
    }

    #[test]
    fn alert_series_are_rates_over_the_window() {
        let s = ExitSample {
            window_secs: 60.0,
            exited: 600,
            short_lived: 540,
            failed: 6,
            ..Default::default()
        };
        assert_eq!(s.get(""), Some((10.0, "/s")));
        assert_eq!(s.get("all"), Some((10.0, "/s")));
        assert_eq!(s.get("short"), Some((9.0, "/s")));
        assert_eq!(s.get("failed"), Some((0.1, "/s")));
        assert_eq!(s.get("curl"), None);
        assert_eq!(ExitSample::default().get("all"), None, "no window yet is not zero");
        for series in EXIT_SERIES {
            assert!(s.get(series).is_some(), "{series}");
        }
    }

    #[test]
    fn statuses_read_as_a_person_says_them() {
        assert_eq!(status_text(0), "exit 0");
        assert_eq!(status_text(2 << 8), "exit 2");
        assert_eq!(status_text(9), "SIGKILL");
        assert_eq!(status_text(0x80 | 6), "SIGABRT", "a core dump is still the signal");
        assert_eq!(status_text(40), "signal 40");
    }

    #[test]
    fn a_family_lookup_reply_yields_its_id() {
        let reply = message(
            GENL_ID_CTRL,
            0,
            1,
            1,
            &[(CTRL_ATTR_FAMILY_NAME, b"TASKSTATS\0"), (CTRL_ATTR_FAMILY_ID, &23u16.to_ne_bytes())],
        );
        let (kind, body) = messages(&reply).next().unwrap();
        assert_eq!((kind, family_id(body)), (GENL_ID_CTRL, Some(23)));
    }

    /// As root on a host this runs for real: a child that exits is heard of.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_that_exits_is_heard_of_when_allowed() {
        let mut reader = ExitReader::start();
        if let Some(why) = &reader.unavailable {
            eprintln!("skipped: {why}");
            return;
        }
        std::process::Command::new("sh").args(["-c", "exit 3"]).status().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let (sample, why) = reader.sample(1.0, &|_| None);
        assert!(why.is_none());
        let sample = sample.unwrap();
        let sh = sample.groups.iter().find(|g| g.name == "sh").expect("sh is listed");
        assert!(sh.failed >= 1 && sh.last_failure == Some(3 << 8), "{sh:?}");
        assert_eq!(sh.parent_pid, Some(std::process::id()));
    }
}
