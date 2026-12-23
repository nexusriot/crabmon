//! Kernel events: OOM kills, crashes and IO errors, from `/dev/kmsg`.
//!
//! "Which process got OOM-killed at three in the morning" is the question a
//! system monitor is asked after the fact, and it was the one thing crabmon
//! could not answer at all: the dashboard shows memory *now*, and the process
//! that was killed is by definition no longer in the table. The kernel says
//! exactly what happened and when, and nothing was reading it.
//!
//! Only the lines worth waking someone for are kept — the kernel log is
//! mostly device enumeration — and only their classification and text, so a
//! recording carries them without carrying a megabyte of ring buffer.
//!
//! `/dev/kmsg` is root-only on most distributions (`kernel.dmesg_restrict=1`),
//! so the panel has to degrade to saying why rather than to showing nothing,
//! which reads as "nothing has gone wrong".

use serde::{Deserialize, Serialize};

/// What a kernel line is about. Only the kinds worth interrupting someone
/// for; everything else is dropped at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    /// The OOM killer chose a victim.
    OomKill,
    /// A process died on a bad address.
    Segfault,
    /// A block device or filesystem reported a failure.
    IoError,
    /// The kernel itself hit something it did not expect.
    Oops,
    /// A task has been waiting in the kernel for minutes, usually for a disk.
    HungTask,
    /// A CPU ran in the kernel for so long that nothing else could.
    Lockup,
    /// The processor or memory reported an error of its own.
    MachineCheck,
    /// A network cable, port or switch went away.
    LinkDown,
}

impl EventKind {
    pub fn key_name(self) -> &'static str {
        match self {
            EventKind::OomKill => "oom",
            EventKind::Segfault => "segfault",
            EventKind::IoError => "io-error",
            EventKind::Oops => "oops",
            EventKind::HungTask => "hung-task",
            EventKind::Lockup => "lockup",
            EventKind::MachineCheck => "machine-check",
            EventKind::LinkDown => "link-down",
        }
    }

    /// How the panel labels it, short enough for a narrow side column.
    pub fn label(self) -> &'static str {
        match self {
            EventKind::OomKill => "OOM",
            EventKind::Segfault => "SEGV",
            EventKind::IoError => "I/O",
            EventKind::Oops => "OOPS",
            EventKind::HungTask => "HUNG",
            EventKind::Lockup => "LOCK",
            EventKind::MachineCheck => "MCE",
            EventKind::LinkDown => "LINK",
        }
    }
}

/// Every kind, so the docs can be checked against the code.
pub const ALL_EVENT_KINDS: [EventKind; 8] = [
    EventKind::OomKill,
    EventKind::Segfault,
    EventKind::IoError,
    EventKind::Oops,
    EventKind::HungTask,
    EventKind::Lockup,
    EventKind::MachineCheck,
    EventKind::LinkDown,
];

/// An event as it is written. A crabmon from before a kind existed cannot
/// read a frame with that kind in it, so `kind` is always one of the first
/// four, the nearest, and `exact` says what it really was.
#[derive(Serialize, Deserialize)]
struct Written {
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exact: Option<String>,
    seq: u64,
    monotonic_us: u64,
    text: String,
    pid: Option<u32>,
    process: Option<String>,
}

impl From<KernelEvent> for Written {
    fn from(e: KernelEvent) -> Written {
        let (kind, exact) = match e.kind {
            EventKind::OomKill => ("oomkill", None),
            EventKind::Segfault => ("segfault", None),
            EventKind::IoError => ("ioerror", None),
            EventKind::Oops => ("oops", None),
            EventKind::LinkDown => ("ioerror", Some(e.kind.key_name())),
            _ => ("oops", Some(e.kind.key_name())),
        };
        Written {
            kind: kind.into(),
            exact: exact.map(Into::into),
            seq: e.seq,
            monotonic_us: e.monotonic_us,
            text: e.text,
            pid: e.pid,
            process: e.process,
        }
    }
}

impl From<Written> for KernelEvent {
    fn from(w: Written) -> KernelEvent {
        let exact = w.exact.as_deref();
        let kind = ALL_EVENT_KINDS.into_iter().find(|k| Some(k.key_name()) == exact);
        KernelEvent {
            kind: kind.unwrap_or(match w.kind.as_str() {
                "oomkill" => EventKind::OomKill,
                "segfault" => EventKind::Segfault,
                "ioerror" => EventKind::IoError,
                _ => EventKind::Oops,
            }),
            seq: w.seq,
            monotonic_us: w.monotonic_us,
            text: w.text,
            pid: w.pid,
            process: w.process,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(into = "Written", from = "Written")]
pub struct KernelEvent {
    pub kind: EventKind,
    /// The kernel's sequence number, which is what makes "have I seen this
    /// one" answerable across reads.
    pub seq: u64,
    /// Microseconds since boot, as the kernel stamps it.
    pub monotonic_us: u64,
    /// The message, trimmed of its metadata.
    pub text: String,
    /// The process the line is about, where it names one.
    pub pid: Option<u32>,
    pub process: Option<String>,
}

impl KernelEvent {
    /// Seconds before `uptime_secs` that this happened, for "11 minutes ago".
    pub fn age_secs(&self, uptime_secs: u64) -> u64 {
        uptime_secs.saturating_sub(self.monotonic_us / 1_000_000)
    }

    /// The cgroup an OOM kill happened in — the last part of the
    /// `task_memcg=` path the cgroup-aware kill line carries, such as
    /// `cm3-oom.service` or `docker-<id>.scope`.
    pub fn memcg(&self) -> Option<&str> {
        let path = self.text.split(',').find_map(|f| {
            f.trim().strip_prefix("task_memcg=").or_else(|| f.trim().strip_prefix("oom_memcg="))
        })?;
        path.rsplit('/').find(|p| !p.is_empty())
    }
}

/// Events kept per sample, and in a recording.
///
/// A machine with a failing disk can emit thousands of IO errors a second.
/// Keeping all of them would put the ring buffer in every frame of a
/// recording; the question being asked is "is this happening", which the
/// newest handful answers.
pub const MAX_EVENTS: usize = 64;

/// Classify one kernel message, or `None` if it is not worth reporting.
///
/// Matching on text is unavoidable — the kernel has no structured form of
/// "this is an OOM kill" — so the patterns are the ones that have been
/// spelled the same way for a very long time, and anything unrecognised is
/// simply not an event rather than a guess.
pub fn classify(message: &str) -> Option<EventKind> {
    let m = message.to_ascii_lowercase();
    // "Out of memory: Killed process 4242 (firefox)" and the cgroup-aware
    // "oom-kill:constraint=...,task=firefox,pid=4242".
    if m.contains("out of memory: kill") || m.starts_with("oom-kill:") || m.contains("oom_reaper:")
    {
        return Some(EventKind::OomKill);
    }
    if m.contains("segfault at") || m.contains("general protection fault") {
        return Some(EventKind::Segfault);
    }
    // Ahead of the oopses: "BUG: soft lockup" is one of these.
    if m.contains("soft lockup - cpu")
        || m.contains("hard lockup on cpu")
        || m.contains("self-detected stall")
        || m.contains("detected stalls on cpus")
    {
        return Some(EventKind::Lockup);
    }
    if m.starts_with("info: task ") && m.contains(" blocked for more than ") {
        return Some(EventKind::HungTask);
    }
    // The tag every hardware error report carries. Its lines after the first
    // begin with a space or say what the first one was about.
    if m.contains("[hardware error]: machine check")
        || m.contains("[hardware error]: hardware error from")
        || m.contains("machine check exception")
    {
        return Some(EventKind::MachineCheck);
    }
    // A SATA port with nothing in it is "link down" at every boot.
    if (m.contains("link is down") || m.contains("nic link is down") || m.ends_with(": link down"))
        && !m.starts_with("ata")
    {
        return Some(EventKind::LinkDown);
    }
    if m.contains("kernel panic")
        || m.contains("oops:")
        || m.contains("bug: kernel")
        || m.contains("call trace:")
    {
        return Some(EventKind::Oops);
    }
    if m.contains("i/o error")
        || m.contains("ext4-fs error")
        || m.contains("xfs ") && m.contains("error")
        || m.contains("critical medium error")
        || m.contains("critical target error")
        || m.contains("ata bus error")
    {
        return Some(EventKind::IoError);
    }
    None
}

/// Pull the process name and pid out of a message that names one.
///
/// Three spellings cover everything the kernel emits here:
/// `Killed process 4242 (firefox)`, `task=firefox,pid=4242`, and
/// `firefox[4242]: segfault at …`.
pub fn subject(message: &str) -> (Option<u32>, Option<String>) {
    // `INFO: task jbd2/sda1-8:312 blocked for more than 120 seconds.`
    if let Some(rest) = message.strip_prefix("INFO: task ")
        && let Some((who, _)) = rest.split_once(" blocked for more than ")
        && let Some((name, pid)) = who.rsplit_once(':')
    {
        return (pid.parse().ok(), Some(name.to_string()));
    }
    // `watchdog: BUG: soft lockup - CPU#3 stuck for 22s! [kworker/3:1:812]`
    if message.contains("soft lockup - CPU")
        && let Some((_, rest)) = message.rsplit_once('[')
        && let Some((name, pid)) = rest.trim_end_matches(']').rsplit_once(':')
    {
        return (pid.parse().ok(), Some(name.to_string()));
    }
    // Neither is about a process, whatever is in their brackets.
    if matches!(classify(message), Some(EventKind::MachineCheck | EventKind::LinkDown)) {
        return (None, None);
    }
    // `task=name,pid=1234`
    if let Some(rest) = message.split("task=").nth(1) {
        let name = rest.split(',').next().unwrap_or("").trim().to_string();
        let pid = message
            .split("pid=")
            .nth(1)
            .and_then(|r| r.trim_start().split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|d| d.parse().ok());
        if !name.is_empty() {
            return (pid, Some(name));
        }
    }
    // `Killed process 4242 (firefox)`
    if let Some(rest) = message.split("process ").nth(1) {
        let mut it = rest.splitn(2, ' ');
        let pid: Option<u32> = it.next().and_then(|d| d.trim().parse().ok());
        let name = it
            .next()
            .and_then(|r| r.trim().strip_prefix('('))
            .and_then(|r| r.split(')').next())
            .map(|n| n.to_string());
        if pid.is_some() {
            return (pid, name);
        }
    }
    // `firefox[4242]: segfault at 0`
    if let Some(open) = message.find('[') {
        let name = message[..open].trim();
        let digits: String =
            message[open + 1..].chars().take_while(|c| c.is_ascii_digit()).collect();
        if !name.is_empty() && !digits.is_empty() && !name.contains(' ') {
            return (digits.parse().ok(), Some(name.to_string()));
        }
    }
    (None, None)
}

/// Parse one `/dev/kmsg` record: `prio,seq,timestamp_us,flags;message`.
///
/// Returns `None` for a record that is malformed or not worth reporting,
/// which is the overwhelming majority of a kernel log.
pub fn parse_record(record: &str) -> Option<KernelEvent> {
    let (header, rest) = record.split_once(';')?;
    let mut fields = header.split(',');
    let _priority: u32 = fields.next()?.trim().parse().ok()?;
    let seq: u64 = fields.next()?.trim().parse().ok()?;
    let monotonic_us: u64 = fields.next()?.trim().parse().ok()?;
    // Continuation lines (`\n key=value`) carry structured detail nothing
    // here reads.
    let text = rest.split('\n').next().unwrap_or(rest).trim().to_string();
    let kind = classify(&text)?;
    let (pid, process) = subject(&text);
    Some(KernelEvent { kind, seq, monotonic_us, text, pid, process })
}

/// Why the kernel log could not be read, phrased for someone looking at an
/// empty panel.
pub fn unreadable_reason(err: &std::io::Error) -> String {
    match err.kind() {
        std::io::ErrorKind::PermissionDenied => {
            // Short enough to fit a side panel at its narrowest.
            "needs root or dmesg_restrict=0".to_string()
        }
        std::io::ErrorKind::NotFound => "no /dev/kmsg on this kernel".to_string(),
        _ => err.to_string(),
    }
}

/// Follows `/dev/kmsg`, keeping the events worth reporting.
///
/// Opening the device starts at the oldest record the ring still holds, which
/// is what makes an OOM kill from twenty minutes ago visible the moment
/// crabmon starts — the case this exists for.
pub struct KmsgReader {
    #[cfg(target_os = "linux")]
    file: Option<std::fs::File>,
    /// Why it cannot be read, when it cannot.
    pub error: Option<String>,
    /// Newest-last, bounded by `MAX_EVENTS`.
    events: Vec<KernelEvent>,
    /// Highest sequence number already taken, so a record is never counted
    /// twice if the device hands it over again.
    last_seq: Option<u64>,
    /// Events seen since the last `take_new`, for the alert rules.
    new_since: Vec<KernelEvent>,
    /// Records left of an OOM-killer report in progress. The report dumps a
    /// `Call Trace:` of the allocation that triggered it, which is not a
    /// kernel oops, and was counted as one on every OOM kill.
    oom_report_left: usize,
    /// The same for the trace that follows a hung task or a lockup.
    stall_report_left: usize,
}

/// How many records an OOM-killer report can run to: the trace, the memory
/// statistics and the task table. A report whose kill line never comes stops
/// suppressing call traces after this many.
const OOM_REPORT_RECORDS: usize = 400;

/// And how many come between a hung task or a lockup and its call trace: the
/// kernel version, the hint about the timeout, and the registers.
const STALL_REPORT_RECORDS: usize = 60;

/// Records read in one drain. Opening the device replays the whole ring, and
/// a sample is not the place to spend an unbounded number of syscalls.
///
/// Linux-only, like the reading it bounds: on a platform with no `/dev/kmsg`
/// an ungated constant is dead code, and CI builds every target with
/// `-D warnings`.
#[cfg(target_os = "linux")]
const MAX_RECORDS_PER_DRAIN: usize = 8192;

impl Default for KmsgReader {
    fn default() -> Self {
        KmsgReader::closed()
    }
}

impl KmsgReader {
    /// A reader that will never produce anything, for platforms without a
    /// kernel log and for tests.
    pub fn closed() -> KmsgReader {
        KmsgReader {
            #[cfg(target_os = "linux")]
            file: None,
            error: None,
            events: Vec::new(),
            last_seq: None,
            new_since: Vec::new(),
            oom_report_left: 0,
            stall_report_left: 0,
        }
    }

    #[cfg(target_os = "linux")]
    pub fn open() -> KmsgReader {
        use std::os::unix::fs::OpenOptionsExt;

        let mut reader = KmsgReader::closed();
        match std::fs::OpenOptions::new()
            .read(true)
            // Non-blocking: a drained device must return rather than parking
            // the sampler until the next kernel message, which on a healthy
            // machine could be hours.
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/kmsg")
        {
            Ok(file) => reader.file = Some(file),
            Err(e) => reader.error = Some(unreadable_reason(&e)),
        }
        reader
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open() -> KmsgReader {
        let mut reader = KmsgReader::closed();
        reader.error = Some("kernel events are Linux-only".into());
        reader
    }

    pub fn is_available(&self) -> bool {
        self.error.is_none()
    }

    /// Everything kept, newest last.
    pub fn events(&self) -> &[KernelEvent] {
        &self.events
    }

    /// Events seen since this was last called. The alert rules ask this
    /// question — "has anything been killed *since the last sample*" — which
    /// the accumulated list cannot answer.
    pub fn take_new(&mut self) -> Vec<KernelEvent> {
        std::mem::take(&mut self.new_since)
    }

    /// Accept a record as though it had been read from the device. The IO and
    /// the bookkeeping are separated so the latter can be driven from a test.
    pub fn accept(&mut self, record: &str) {
        let text = record.split_once(';').map_or("", |(_, t)| t);
        let line = text.split('\n').next().unwrap_or(text);
        if line.contains("invoked oom-killer") {
            self.oom_report_left = OOM_REPORT_RECORDS;
        } else {
            self.oom_report_left = self.oom_report_left.saturating_sub(1);
        }
        self.stall_report_left = self.stall_report_left.saturating_sub(1);
        let Some(event) = parse_record(record) else { return };
        if self.last_seq.is_some_and(|seen| event.seq <= seen) {
            return;
        }
        self.last_seq = Some(event.seq);
        if matches!(event.kind, EventKind::HungTask | EventKind::Lockup) {
            self.stall_report_left = STALL_REPORT_RECORDS;
        }
        // The trace inside another report, not an oops of its own.
        if event.kind == EventKind::Oops
            && (self.oom_report_left > 0 || self.stall_report_left > 0)
            && event.text.to_ascii_lowercase().contains("call trace:")
        {
            return;
        }
        if event.kind == EventKind::OomKill {
            self.oom_report_left = 0;
            // One kill is logged twice — `oom-kill:...task=x,pid=N` and then
            // `Killed process N (x)` — and was counted twice. The pid ties
            // the pair together; a different victim is a different kill.
            let same_kill = self.events.last().is_some_and(|prev| {
                prev.kind == EventKind::OomKill
                    && prev.pid.is_some()
                    && prev.pid == event.pid
                    && event.seq.saturating_sub(prev.seq) <= 4
            });
            if same_kill {
                return;
            }
        }
        self.new_since.push(event.clone());
        self.events.push(event);
        let overflow = self.events.len().saturating_sub(MAX_EVENTS);
        if overflow > 0 {
            self.events.drain(..overflow);
        }
        let overflow = self.new_since.len().saturating_sub(MAX_EVENTS);
        if overflow > 0 {
            self.new_since.drain(..overflow);
        }
    }

    /// Read whatever the kernel has said since the last call.
    #[cfg(target_os = "linux")]
    pub fn drain(&mut self) {
        use std::io::Read;

        let Some(mut file) = self.file.take() else { return };
        // One record per read, as the device defines it. The file is taken
        // out of `self` for the loop so the records can be handed straight
        // to `accept`, and put back unless the device itself failed.
        let mut buf = [0u8; 8192];
        let mut records: Vec<String> = Vec::new();
        let mut keep = true;
        for _ in 0..MAX_RECORDS_PER_DRAIN {
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => records.push(String::from_utf8_lossy(&buf[..n]).into_owned()),
                // Caught up.
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                // The records we had not read yet were overwritten. That is
                // not a failure: the next read resumes at the oldest one the
                // ring still holds.
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => continue,
                Err(e) => {
                    self.error = Some(unreadable_reason(&e));
                    keep = false;
                    break;
                }
            }
        }
        if keep {
            self.file = Some(file);
        }
        for record in records {
            self.accept(&record);
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn drain(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sequence a memory-cgroup OOM kill really logs, from a 7.0 kernel:
    /// the trigger, an allocation trace, statistics, and the kill — twice.
    const OOM_REPORT: [&str; 6] = [
        "4,5000,100,-;python3 invoked oom-killer: gfp_mask=0xcc0(GFP_KERNEL), order=0, oom_score_adj=0",
        "4,5001,100,-;Call Trace:",
        "4,5002,100,-; oom_kill_process.cold+0x8/0xac",
        "6,5003,100,-;Memory cgroup stats for /system.slice/cm3-oom.service:",
        "3,5004,100,-;oom-kill:constraint=CONSTRAINT_MEMCG,nodemask=(null),cpuset=cm3-oom.service,mems_allowed=0,oom_memcg=/system.slice/cm3-oom.service,task_memcg=/system.slice/cm3-oom.service,task=python3,pid=396716,uid=0",
        "3,5005,100,-;Memory cgroup out of memory: Killed process 396716 (python3) total-vm:223496kB, anon-rss:30548kB",
    ];

    /// Real messages, and beside each the one most like it that is not one.
    #[test]
    fn a_kind_older_crabmons_lack_is_written_as_the_nearest_they_have() {
        for kind in ALL_EVENT_KINDS {
            let event = KernelEvent {
                kind,
                seq: 1,
                monotonic_us: 2,
                text: "t".into(),
                pid: None,
                process: None,
            };
            let json = serde_json::to_value(&event).unwrap();
            let written = json["kind"].as_str().unwrap();
            assert!(["oomkill", "segfault", "ioerror", "oops"].contains(&written), "{json}");
            assert_eq!(serde_json::from_value::<KernelEvent>(json).unwrap(), event);
        }
        // One from a crabmon newer than this.
        let newer = r#"{"kind":"oops","exact":"meltdown","seq":1,"monotonic_us":2,"text":"t"}"#;
        assert_eq!(serde_json::from_str::<KernelEvent>(newer).unwrap().kind, EventKind::Oops);
    }

    #[test]
    fn each_kind_of_trouble_is_told_from_its_nearest_neighbour() {
        use EventKind::*;
        for (message, kind) in [
            ("INFO: task jbd2/sda1-8:312 blocked for more than 120 seconds.", Some(HungTask)),
            ("INFO: lockdep is turned off.", None),
            ("Future hung task reports are suppressed, see sysctl kernel.hung_task_warnings", None),
            ("watchdog: BUG: soft lockup - CPU#3 stuck for 22s! [kworker/3:1:812]", Some(Lockup)),
            ("NMI watchdog: Watchdog detected hard LOCKUP on cpu 2", Some(Lockup)),
            ("rcu: INFO: rcu_preempt self-detected stall on CPU", Some(Lockup)),
            ("NMI watchdog: Enabled. Permanently consumes one hw-PMU counter.", None),
            ("rcu: \tOffload RCU callbacks from CPUs: (none).", None),
            ("mce: [Hardware Error]: Machine check events logged", Some(MachineCheck)),
            (
                "{1}[Hardware Error]: Hardware error from APEI Generic Hardware Error Source: 0",
                Some(MachineCheck),
            ),
            ("{1}[Hardware Error]:  section_type: memory error", None),
            ("mce: CPU0: Thermal monitoring enabled (TM1)", None),
            ("e1000e 0000:00:1f.6 eno1: NIC Link is Down", Some(LinkDown)),
            ("r8169 0000:30:00.0 enp48s0: Link is Down", Some(LinkDown)),
            ("mlx5_core 0000:3b:00.0 ens1f0: Link down", Some(LinkDown)),
            ("r8169 0000:30:00.0 enp48s0: Link is Up - 1Gbps/Full", None),
            ("ata3: SATA link down (SStatus 0 SControl 300)", None),
            ("IPv6: ADDRCONF(NETDEV_UP): eth0: link is not ready", None),
            ("BUG: kernel NULL pointer dereference, address: 0000000000000008", Some(Oops)),
        ] {
            assert_eq!(classify(message), kind, "{message}");
        }
    }

    #[test]
    fn a_stalled_task_is_named_and_its_trace_is_not_an_oops() {
        let mut r = KmsgReader::closed();
        r.accept("3,1,5,-;INFO: task jbd2/sda1-8:312 blocked for more than 120 seconds.");
        r.accept("3,2,5,-;      Not tainted 6.8.0 #1");
        r.accept("3,3,5,-;Call Trace:");
        r.accept("0,4,6,-;watchdog: BUG: soft lockup - CPU#3 stuck for 22s! [kworker/3:1:812]");
        r.accept("0,5,6,-;Call Trace:");
        let seen: Vec<_> = r.events().iter().map(|e| (e.process.as_deref(), e.pid)).collect();
        assert_eq!(seen, [(Some("jbd2/sda1-8"), Some(312)), (Some("kworker/3:1"), Some(812))]);
        // One long afterwards is.
        for seq in 6..80 {
            r.accept(&format!("6,{seq},7,-;usb 1-1: new device"));
        }
        r.accept("3,80,8,-;Call Trace:");
        assert_eq!(r.events().len(), 3);
        r.accept("3,81,9,-;e1000e 0000:00:1f.6 eno1: NIC Link is Down");
        assert_eq!((r.events()[3].pid, r.events()[3].kind), (None, EventKind::LinkDown));
    }

    #[test]
    fn an_oom_report_is_one_kill_and_no_oops() {
        let mut r = KmsgReader::closed();
        for record in OOM_REPORT {
            r.accept(record);
        }
        let kinds: Vec<_> = r.events().iter().map(|e| (e.kind, e.pid)).collect();
        assert_eq!(kinds, [(EventKind::OomKill, Some(396_716))], "{:?}", r.events());

        // A second victim right after is a second kill, and a call trace
        // outside any OOM report is still an oops.
        r.accept("3,5006,100,-;Memory cgroup out of memory: Killed process 396717 (python3) total-vm:1kB");
        r.accept("4,5100,100,-;Call Trace:");
        let kinds: Vec<_> = r.events().iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [EventKind::OomKill, EventKind::OomKill, EventKind::Oops]);
    }

    /// Real lines, as the kernels that emit them spell them.
    const OOM_CLASSIC: &str = "4,1234,1234567890,-;Out of memory: Killed process 4242 (firefox) \
         total-vm:8000000kB, anon-rss:4000000kB";
    const OOM_CGROUP: &str = "4,1235,1234567891,-;oom-kill:constraint=CONSTRAINT_MEMCG,\
         nodemask=(null),cpuset=/,mems_allowed=0,oom_memcg=/docker/abc,task=postgres,pid=991";
    const SEGV: &str =
        "6,1236,1234567892,-;firefox[4242]: segfault at 0 ip 00007f0 sp 00007ff error 4";
    const IO_ERR: &str = "3,1237,1234567893,-;blk_update_request: I/O error, dev sda, sector 123";
    const BORING: &str = "6,1238,1234567894,-;usb 1-4: new high-speed USB device number 7";

    #[test]
    fn the_lines_worth_waking_someone_for_are_recognised() {
        assert_eq!(parse_record(OOM_CLASSIC).unwrap().kind, EventKind::OomKill);
        assert_eq!(parse_record(OOM_CGROUP).unwrap().kind, EventKind::OomKill);
        assert_eq!(parse_record(SEGV).unwrap().kind, EventKind::Segfault);
        assert_eq!(parse_record(IO_ERR).unwrap().kind, EventKind::IoError);
    }

    /// A kernel log is mostly device enumeration. Reporting it as events
    /// would bury the one line that matters.
    #[test]
    fn ordinary_kernel_chatter_is_not_an_event() {
        assert!(parse_record(BORING).is_none());
        assert!(classify("EXT4-fs (sda1): mounted filesystem with ordered data mode").is_none());
        assert!(classify("systemd[1]: Started Daily apt download activities.").is_none());
    }

    /// The victim's name is the entire point of the line.
    #[test]
    fn an_oom_kill_names_its_victim_in_either_spelling() {
        let classic = parse_record(OOM_CLASSIC).unwrap();
        assert_eq!(classic.pid, Some(4242));
        assert_eq!(classic.process.as_deref(), Some("firefox"));

        let cgroup = parse_record(OOM_CGROUP).unwrap();
        assert_eq!(cgroup.pid, Some(991));
        assert_eq!(cgroup.process.as_deref(), Some("postgres"));

        let segv = parse_record(SEGV).unwrap();
        assert_eq!(segv.pid, Some(4242));
        assert_eq!(segv.process.as_deref(), Some("firefox"));
    }

    #[test]
    fn a_malformed_record_is_dropped_rather_than_guessed_at() {
        assert!(parse_record("").is_none());
        assert!(parse_record("no semicolon here").is_none());
        assert!(parse_record("x,y,z;Out of memory: Killed process 1 (init)").is_none());
    }

    #[test]
    fn a_record_is_never_counted_twice() {
        let mut r = KmsgReader::closed();
        r.accept(OOM_CLASSIC);
        r.accept(OOM_CLASSIC);
        assert_eq!(r.events().len(), 1);
        r.accept(OOM_CGROUP);
        assert_eq!(r.events().len(), 2);
    }

    /// A failing disk can emit thousands of these a second, and every one
    /// would otherwise land in every frame of a recording.
    #[test]
    fn the_kept_list_is_bounded() {
        let mut r = KmsgReader::closed();
        for seq in 0..(MAX_EVENTS * 3) {
            r.accept(&format!("3,{seq},{seq}000,-;blk_update_request: I/O error, dev sda"));
        }
        assert_eq!(r.events().len(), MAX_EVENTS);
        assert_eq!(r.take_new().len(), MAX_EVENTS);
        assert!(r.take_new().is_empty(), "the new-since list is drained by reading it");
    }

    #[test]
    fn new_events_are_only_new_once() {
        let mut r = KmsgReader::closed();
        r.accept(OOM_CLASSIC);
        assert_eq!(r.take_new().len(), 1);
        assert!(r.take_new().is_empty());
        r.accept(SEGV);
        assert_eq!(r.take_new().len(), 1);
    }

    #[test]
    fn an_age_is_measured_against_the_hosts_uptime() {
        let e = parse_record(OOM_CLASSIC).unwrap();
        // Stamped at 1234.56 s since boot, on a host up for 2000 s.
        assert_eq!(e.age_secs(2000), 2000 - 1234);
        // A stamp in the future — a recording replayed on another host —
        // saturates rather than wrapping.
        assert_eq!(e.age_secs(0), 0);
    }

    #[test]
    fn an_unreadable_device_explains_itself() {
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert!(unreadable_reason(&denied).contains("dmesg_restrict"));
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert!(unreadable_reason(&missing).contains("/dev/kmsg"));
    }

    /// Opening the real device must never panic, whatever it answers.
    #[test]
    fn opening_the_real_device_is_safe() {
        let mut r = KmsgReader::open();
        r.drain();
        // Either it worked, or it said why. Never both, never neither.
        assert_eq!(r.is_available(), r.error.is_none());
    }
}
