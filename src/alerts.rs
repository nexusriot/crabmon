//! Threshold alerts. A rule fires only after its condition has held for
//! `for_secs`, which keeps a single busy frame from lighting up the status bar.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::filter;
use crate::metrics::Snapshot;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlertKind {
    #[default]
    Cpu,
    /// Memory in use, in percent. `target` narrows it to memory no process
    /// is charged with: `slab` (kernel objects that cannot be reclaimed),
    /// `pagetables`, `hugepages` (the reserved pool) or `kernel` (everything
    /// the kernel holds and cannot give back).
    Mem,
    Swap,
    Load,
    Disk,
    Temp,
    Gpu,
    /// Pressure-stall percentage. `target` names the resource and the line:
    /// `cpu`, `mem`, `io`, or one of those suffixed `.full`.
    Psi,
    /// Busiest block device's utilisation. Unlike `disk`, which is capacity,
    /// this is the figure that says the device is the bottleneck.
    Io,
    /// Aggregate network throughput in bytes per second.
    Net,
    /// The closest any process is to its own descriptor limit. Needs
    /// `[procs] fds`.
    Fd,
    /// How many processes match `query`. With `below`, this is how you alert
    /// on something having *stopped*.
    Proc,
    /// Growth of a series over time rather than its level: "this process's
    /// RSS has risen by 200 MB in the last ten minutes".
    ///
    /// `target` names the series — `mem`, `swap` or one of the `mem` kind's
    /// targets, such as `slab`, for the machine — or a
    /// `query` selects processes and the worst grower among them is the one
    /// measured. `threshold` is in bytes and `over_secs` is the window.
    Trend,
    /// How close a container or unit is to *its own* cgroup memory limit,
    /// as a percentage.
    ///
    /// `target` names a container id or a unit; empty means whichever is
    /// closest to its limit. The host's memory gauge cannot ask this: a
    /// container at 98% of a 512 MB limit is about to be OOM-killed on a
    /// machine showing 30% memory used.
    Cgroup,
    /// Seconds until a filesystem is full at the rate it is filling.
    ///
    /// `target` names a mount; empty means whichever will fill first. Use
    /// `below`, since the alarming direction is *less* time: "under three
    /// hours" is `threshold = 10800` with `below = true`.
    FillIn,
    /// Kernel events in the current sample. `target` names a kind — `oom`,
    /// `segfault`, `io-error`, `oops` — and an empty target counts all of
    /// them.
    ///
    /// This is the rule nothing else could express: every other kind
    /// measures a level, and "a process was killed twenty minutes ago"
    /// leaves no level behind to measure. Memory is back to normal by the
    /// time anyone looks, which is exactly why the kill went unexplained.
    Kernel,
    /// Share of CPU time spent in one mode, in percent. `target` names it —
    /// `user`, `system`, `iowait`, `steal`, `irq`, `softirq`, `nice`, `idle`
    /// — and an empty target is everything but idle.
    ///
    /// `cpu` cannot ask what this asks: a VPS losing 30% of its time to the
    /// hypervisor reads as a quiet machine there, and so does one whose
    /// processes are all waiting on a disk.
    Cputime,
    /// Paging, from `/proc/vmstat`. `target` is `swapin`, `swapout` or
    /// `swap` (both; the default), in bytes per second, or `majfault`, in
    /// faults per second.
    ///
    /// The rate, not the level: `swap` fires on a machine holding pages it
    /// will never touch again, and this fires on one that is thrashing.
    Vm,
    /// Share of CPU-quota periods a container or unit spent throttled over
    /// the last interval, in percent. `target` names one by id, unit or
    /// container name; empty means whichever is throttled most.
    ///
    /// Average CPU against a quota cannot see this: the quota is enforced per
    /// 100 ms period, so a service at 40% of its quota on average can still
    /// be stalled in a third of its periods, and every stall is latency.
    Throttle,
    /// OOM kills within the rule's window (`over_secs`, default 300). An
    /// empty `target` counts the whole machine, from the kernel's own
    /// counter, which needs no root where `kernel` rules need `/dev/kmsg`;
    /// a container or unit name counts kills inside that cgroup only — the
    /// container killed at its own limit on a host with memory to spare.
    OomKill,
    /// TCP health. `target` names the figure: `retrans` (percent of
    /// segments sent; the default), `listendrops`, `resets` or `failed` (per
    /// second), `closewait`, `timewait` or `estab` (counts), or `conntrack`
    /// (percent of the connection-tracking table in use, all protocols).
    Tcp,
    /// How many md arrays, ZFS pools or btrfs filesystems are degraded,
    /// rebuilding or failed. `target` names one; empty counts them all.
    ///
    /// A mirror that has lost a disk keeps serving everything, so no other
    /// rule can see it — and the time until the second disk fails is the
    /// only time anybody can act in.
    Storage,
    /// systemd services in trouble. `target` names the figure: `crashloop`
    /// (units restarting in a loop; the default), `failed`, or `restarts`
    /// (the most automatic restarts any unit has had within `[units]
    /// window_secs`). `query` names a unit — `nginx` or `nginx.service` —
    /// and empty means every unit.
    ///
    /// A crash-looping service has no process most of the time, so a `proc`
    /// rule watching for it flickers instead of holding.
    Unit,
    /// Battery state. `target` names the figure: `percent` (the lowest
    /// charge; the default), `health` (lowest design-capacity share),
    /// `remaining` (seconds until the first battery to empty does),
    /// `draw` (watts being drawn), `cycles` or `temp`.
    ///
    /// Written with `below` for charge, health and remaining time — "under
    /// 15%" is `threshold = 15` with `below = true` — because a flat battery
    /// is the alarming direction. Quiet on a machine with no battery.
    Battery,
    /// The board's own health, for a Raspberry Pi and its relatives.
    /// `target` names the figure: `throttled` (conditions in effect now:
    /// undervoltage, frequency cap, throttling, temperature limit; the
    /// default), `undervoltage` (1 while the supply is sagging), `sinceboot`
    /// (conditions seen at any point since boot) or `clock` (current clock
    /// as a percentage of its ceiling, for use with `below`).
    ///
    /// An undervolted Pi does not crash, it slows down, and nothing else
    /// crabmon measures says why: CPU use and temperature both look fine.
    Soc,
    /// How far a series has strayed from its own recent behaviour, in
    /// standard deviations. `target` names the series — `cpu`, `mem`,
    /// `swap`, `load`, `io`, `net` or `temp` — and the window (`/30m`) is how
    /// much history defines "normal".
    ///
    /// A level rule needs somebody to know the right number in advance, and
    /// for a machine that idles at 3% and runs a nightly job at 60% there is
    /// not one: 80% is routine at three in the morning and an incident at
    /// noon. This asks "is this unusual *for this machine*", which needs no
    /// threshold tuned per host. `threshold` is the z-score; a drop below
    /// normal is `threshold = -3` with `below = true`.
    Anomaly,
    /// Processes exiting per second, averaged over the last minute, from
    /// the kernel's per-exit accounting (`[procs] exits`, root, Linux).
    ///
    /// `target` is `all` (the default), `short` for those that lived under
    /// a second, or `failed` for those that exited non-zero or on a signal:
    /// `exits:failed>1` is a crash loop outside systemd, which no unit
    /// rule sees and no sampled table shows.
    Exits,
    /// Bytes of disk held by files that were deleted and are still in use
    /// (`[deleted]`). `target` is a mount point; empty is all of them.
    ///
    /// The space `df` counts and `du` cannot find. It comes back only when
    /// the process holding the file closes it or restarts.
    Deleted,
    /// The machine's clock. `target` is `unsynced` (1 while nothing is
    /// keeping it; the default), `error` (seconds it could be wrong by) or
    /// `offset` (seconds of correction still to be made).
    Clock,
    /// The worst NUMA node. `target` is `mem` (percent of its memory in use;
    /// the default), `cpu` (percent) or `spill` (bytes per second that had to
    /// be allocated on another node), and `mem.1` names node 1. Quiet on a
    /// machine with one node.
    Numa,
    /// How many mounts have stopped working: turned read-only, or no longer
    /// answering. `target` is a mount point; empty is all of them.
    ///
    /// Neither shows in how full a filesystem is, which goes on looking
    /// normal while every write to it fails.
    Mount,
    /// Percent of a kernel-wide ceiling in use. `target` is `files`, `pids`
    /// or `threads`; empty is whichever is nearest its limit.
    Limits,
    /// Percent of a listener's accept queue in use (`[listen]`). `target` is
    /// a port or a program; empty is the fullest. At 100 the kernel drops new
    /// connections.
    Listen,
    /// Packets lost outside TCP, per second. `target` is `udp` (datagrams
    /// that found their socket's buffer full) or `softnet` (dropped before
    /// any protocol saw them); empty is both.
    Loss,
    /// Percent of a container or unit's limit on processes and threads in
    /// use. `target` names one, as for `cgroup`; empty is the worst.
    PidLimit,
    /// What the hardware reports against itself. `target` is `ecc`
    /// (corrected memory errors), `uncorrected`, `throttle` (times a CPU
    /// slowed down for its temperature in the last minute) or `fan` (fans
    /// that have stopped); empty adds them all up.
    Hardware,
    /// systemd timers that are late: past their next run by more than
    /// `[units] timer_grace_secs`. `target` names one; empty counts them.
    Timer,
    /// A number from a `[[metric]]` command. `target` is the metric, or
    /// `metric/value` where the command names several; of several it is the
    /// largest, or with `below` the smallest.
    Custom,
    /// Whether a `[[probe]]` finds its service up: 1 or 0, so written with
    /// `below` and a threshold of 1. `target` names one; empty is all.
    Probe,
    /// How long a probed service took to answer, in milliseconds. One that
    /// did not answer has no latency: `Probe` is the rule for that.
    Latency,
    /// Days left on a probed service's certificate, for use with `below`.
    Cert,
}

/// Every kind a rule can be, so the docs can be checked against the code
/// rather than against a hand-maintained list — the same reason `ALL_SORTS`
/// and `ALL_GROUPINGS` exist.
pub const ALL_ALERT_KINDS: [AlertKind; 41] = [
    AlertKind::Cpu,
    AlertKind::Mem,
    AlertKind::Swap,
    AlertKind::Load,
    AlertKind::Disk,
    AlertKind::Temp,
    AlertKind::Gpu,
    AlertKind::Psi,
    AlertKind::Io,
    AlertKind::Net,
    AlertKind::Fd,
    AlertKind::Proc,
    AlertKind::Trend,
    AlertKind::FillIn,
    AlertKind::Cgroup,
    AlertKind::Kernel,
    AlertKind::Cputime,
    AlertKind::Vm,
    AlertKind::Throttle,
    AlertKind::OomKill,
    AlertKind::Tcp,
    AlertKind::Storage,
    AlertKind::Unit,
    AlertKind::Battery,
    AlertKind::Soc,
    AlertKind::Anomaly,
    AlertKind::Exits,
    AlertKind::Deleted,
    AlertKind::Clock,
    AlertKind::Numa,
    AlertKind::Mount,
    AlertKind::Limits,
    AlertKind::Listen,
    AlertKind::Loss,
    AlertKind::PidLimit,
    AlertKind::Hardware,
    AlertKind::Timer,
    AlertKind::Custom,
    AlertKind::Probe,
    AlertKind::Latency,
    AlertKind::Cert,
];

impl AlertKind {
    /// The spelling `kind = "..."` takes, which is also what serde writes.
    pub fn key_name(self) -> &'static str {
        match self {
            AlertKind::Cpu => "cpu",
            AlertKind::Mem => "mem",
            AlertKind::Swap => "swap",
            AlertKind::Load => "load",
            AlertKind::Disk => "disk",
            AlertKind::Temp => "temp",
            AlertKind::Gpu => "gpu",
            AlertKind::Psi => "psi",
            AlertKind::Io => "io",
            AlertKind::Net => "net",
            AlertKind::Fd => "fd",
            AlertKind::Proc => "proc",
            AlertKind::Trend => "trend",
            AlertKind::FillIn => "fillin",
            AlertKind::Cgroup => "cgroup",
            AlertKind::Kernel => "kernel",
            AlertKind::Cputime => "cputime",
            AlertKind::Vm => "vm",
            AlertKind::Throttle => "throttle",
            AlertKind::OomKill => "oomkill",
            AlertKind::Tcp => "tcp",
            AlertKind::Storage => "storage",
            AlertKind::Unit => "unit",
            AlertKind::Battery => "battery",
            AlertKind::Soc => "soc",
            AlertKind::Anomaly => "anomaly",
            AlertKind::Exits => "exits",
            AlertKind::Deleted => "deleted",
            AlertKind::Clock => "clock",
            AlertKind::Numa => "numa",
            AlertKind::Mount => "mount",
            AlertKind::Limits => "limits",
            AlertKind::Listen => "listen",
            AlertKind::Loss => "loss",
            AlertKind::PidLimit => "pidlimit",
            AlertKind::Hardware => "hardware",
            AlertKind::Timer => "timer",
            AlertKind::Custom => "custom",
            AlertKind::Probe => "probe",
            AlertKind::Latency => "latency",
            AlertKind::Cert => "cert",
        }
    }
}

/// How much a rule matters, which decides who hears about it (`min_severity`
/// in `[[notify]]`) and how loudly the interface shows it.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    #[default]
    Warning,
    Critical,
}

impl Severity {
    pub fn key_name(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Critical => "critical",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AlertRule {
    pub name: String,
    pub kind: AlertKind,
    /// Percent for cpu/cputime/mem/swap/disk/gpu/psi/io/fd/throttle, degrees
    /// for temp, bytes per second for net and vm (faults per second for
    /// `vm:majfault`), a count for proc, kernel, oomkill and storage, the target's own
    /// unit for tcp, absolute for load.
    pub threshold: f64,
    /// Recovery margin in the measurement's unit; zero preserves the firing boundary.
    #[serde(default)]
    pub hysteresis: f64,
    #[serde(default)]
    pub for_secs: u64,
    /// The window `trend`, `fillin` and `oomkill` rules measure over, in
    /// seconds. Ignored by every other kind. 0 means `DEFAULT_TREND_WINDOW`.
    ///
    /// Distinct from `for_secs`, which is how long the *answer* has to hold
    /// before the rule fires: a leak alert wants both — measured over ten
    /// minutes, and still true two minutes later.
    #[serde(default)]
    pub over_secs: u64,
    /// Fire when the measurement is *strictly under* the threshold instead of
    /// at or over it.
    ///
    /// Without this there is no way to say "fewer than one nginx", which is
    /// the condition anyone actually wants to be paged about. The comparison
    /// is strict where the default is inclusive, so `threshold = 1` on a
    /// `proc` rule means "none running" rather than "one or fewer".
    #[serde(default)]
    pub below: bool,
    /// Restricts disk rules to a mount point, temp rules to a sensor prefix,
    /// psi rules to a resource, net rules to an interface and fd rules to a
    /// process name.
    #[serde(default)]
    pub target: String,
    /// The filter query a `proc` rule counts matches of. Ignored by every
    /// other kind.
    #[serde(default)]
    pub query: String,
    /// Watch each mount, container, unit, sensor, interface or process on its
    /// own, with a state and a page of its own, instead of only the worst.
    #[serde(default)]
    pub each: bool,
    /// `info`, `warning` (the default) or `critical`.
    #[serde(default)]
    pub severity: Severity,
    /// Say it again this often while it keeps firing. 0, the default, says it
    /// once.
    #[serde(default)]
    pub repeat_secs: u64,
    /// Shell command run once when the alert becomes active.
    #[serde(default)]
    pub command: String,
    /// Shell command run once when it recovers. Without this an alert fires,
    /// pages someone, and never says it is over.
    #[serde(default)]
    pub command_clear: String,
}

impl AlertRule {
    /// Whether it is measured from the process list, so that a host sending a
    /// summary would leave it with nothing to read.
    pub fn reads_processes(&self) -> bool {
        match self.kind {
            AlertKind::Proc | AlertKind::Fd => true,
            AlertKind::Trend => !self.query.is_empty(),
            _ => false,
        }
    }
}

/// A hook the engine wants run, and everything it should be told about why.
///
/// A hook used to be a bare command string. That made the command the only
/// place the context could live, so every rule needed its own —
/// `command = "page-oncall 'cpu is high'"` — and even then the hook could not
/// say what the measurement was or find the recording written beside it. The
/// command is still exactly what the config says; the context is handed over
/// in the child's environment, so one `page-oncall` script serves every rule.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HookCall {
    /// The command line from `command` or `command_clear`, unchanged.
    pub command: String,
    pub rule: String,
    pub kind: AlertKind,
    pub value: f64,
    pub threshold: f64,
    /// False for the recovery hook: the same rule, saying it is over.
    pub firing: bool,
    /// The one-line description, as the status bar and the `!` popup show it.
    pub message: String,
    /// Wall-clock time of the sample that caused this.
    pub at_unix: u64,
    /// The host the rule is about. The fleet target when crabmon is watching
    /// several, and this machine's own name otherwise — a page that does not
    /// say which machine is a page somebody has to answer twice.
    pub host: String,
    /// The flight recording this firing opened, and the readable summary
    /// beside it. Empty unless `[record] flight` is on and this is the
    /// crossing that triggered a dump.
    pub dump: String,
    pub summary: String,
    /// Evidence the rule itself can give: for a `unit` rule, the last lines
    /// of the failing unit's journal. Empty for every other kind.
    pub detail: String,
    pub severity: Severity,
    /// Which mount, container or process an `each` rule is about. Empty for
    /// every other rule.
    pub subject: String,
    /// For a reminder, how many seconds it has been firing.
    pub reminder: Option<u64>,
}

/// OOM kills in a group crabmon has no cgroup for any more.
///
/// A service OOM-killed at its own `MemoryMax` usually dies between two
/// samples, and when its unit fails systemd removes the cgroup — so the
/// group's own `memory.events` was never read, and a rule naming it measured
/// nothing for exactly the kill it was written for. Found by OOM-killing a
/// real transient unit. Two other witnesses remain: the kernel's kill line,
/// which names the cgroup (`task_memcg=`, readable with `/dev/kmsg`), and
/// systemd, which keeps the unit failed with `Result=oom-kill` (no root
/// needed). `None` when neither can say, rather than zero.
fn oom_kills_after_the_cgroup_is_gone(snap: &Snapshot, name: &str, window: u64) -> Option<u64> {
    let names = |group: &str| {
        group == name
            || group.strip_suffix(".service") == Some(name)
            || (name.len() >= 12 && group.contains(name))
    };
    let from_kernel = (snap.kernel_unreadable.is_none()).then(|| {
        snap.kernel
            .iter()
            .filter(|e| e.kind == crate::metrics::kmsg::EventKind::OomKill)
            .filter(|e| e.age_secs(snap.host.uptime_secs) <= window)
            .filter(|e| e.memcg().is_some_and(names))
            .count() as u64
    });
    let from_unit = snap.units_unreadable.is_none().then(|| {
        snap.units
            .iter()
            .filter(|u| names(&u.name) && u.state == crate::metrics::units::UnitState::Failed)
            .filter(|u| u.result == "oom-kill")
            .count() as u64
    });
    match (from_kernel, from_unit) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(0).max(b.unwrap_or(0))),
    }
}

/// The variables a hook is run with.
///
/// Every one is always set, empty where it does not apply, so a hook written
/// with `set -u` does not have to guess which of them exist. All are plain
/// strings: a shell should not have to parse anything to use them.
pub const HOOK_VARS: [&str; 14] = [
    "CRABMON_RULE",
    "CRABMON_KIND",
    "CRABMON_STATE",
    "CRABMON_VALUE",
    "CRABMON_THRESHOLD",
    "CRABMON_MESSAGE",
    "CRABMON_HOST",
    "CRABMON_AT",
    "CRABMON_DUMP",
    "CRABMON_SUMMARY",
    "CRABMON_DETAIL",
    "CRABMON_SEVERITY",
    "CRABMON_SUBJECT",
    "CRABMON_REMINDER",
];

impl HookCall {
    /// A bare command with no context, for callers that have none to give.
    pub fn bare(command: &str) -> HookCall {
        HookCall { command: command.to_string(), firing: true, ..Default::default() }
    }

    /// The rule and, for an `each` rule, which of its subjects.
    pub fn key(&self) -> String {
        alert_key(&self.rule, &self.subject)
    }

    /// `(name, value)` pairs for the child's environment, in `HOOK_VARS` order.
    pub fn env(&self) -> Vec<(&'static str, String)> {
        vec![
            ("CRABMON_RULE", self.rule.clone()),
            ("CRABMON_KIND", self.kind.key_name().to_string()),
            ("CRABMON_STATE", if self.firing { "firing" } else { "cleared" }.to_string()),
            ("CRABMON_VALUE", hook_number(self.value)),
            ("CRABMON_THRESHOLD", hook_number(self.threshold)),
            ("CRABMON_MESSAGE", self.message.clone()),
            ("CRABMON_HOST", self.host.clone()),
            ("CRABMON_AT", self.at_unix.to_string()),
            ("CRABMON_DUMP", self.dump.clone()),
            ("CRABMON_SUMMARY", self.summary.clone()),
            ("CRABMON_DETAIL", self.detail.clone()),
            ("CRABMON_SEVERITY", self.severity.key_name().to_string()),
            ("CRABMON_SUBJECT", self.subject.clone()),
            ("CRABMON_REMINDER", self.reminder.map(|s| s.to_string()).unwrap_or_default()),
        ]
    }
}

/// A measurement as a hook should see it: parseable, and not claiming
/// precision the measurement does not have.
///
/// `{}` on an `f64` holding an `f32` percentage prints `23.076923370361328`,
/// seventeen digits of which about three are real — and a hook that echoes it
/// into a chat message says so. Byte counts stay whole, because they are.
pub fn hook_number(value: f64) -> String {
    match value.fract() == 0.0 {
        true => format!("{value:.0}"),
        false => format!("{value:.3}"),
    }
}

/// `disk-full:/var`: how one subject of an `each` rule is named in a silence,
/// a note and a dump. A rule without one is just its name.
pub fn alert_key(rule: &str, subject: &str) -> String {
    if subject.is_empty() { rule.to_string() } else { format!("{rule}:{subject}") }
}

/// A rule that is currently over threshold and past its hold time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActiveAlert {
    pub name: String,
    pub message: String,
    pub value: f64,
    pub threshold: f64,
    /// Why it pages nobody right now — `silenced until 14:05 UTC`, or a
    /// maintenance window — when it does not.
    pub silenced: Option<String>,
    pub severity: Severity,
    /// See `HookCall::subject`.
    pub subject: String,
}

impl ActiveAlert {
    pub fn key(&self) -> String {
        alert_key(&self.name, &self.subject)
    }
}

#[derive(Debug, Clone, Default)]
struct Tracked {
    last_active: Option<ActiveAlert>,
    /// Monotonic seconds at which the condition first held.
    over_since: Option<u64>,
    fired: bool,
    /// Whether hooks and notifications were last told it is firing. Apart
    /// from `fired` only across a silence.
    announced: bool,
    /// What the firing message named, for the recovery message: by the
    /// time a failed unit is reset it has left the snapshot, and "recovered"
    /// on its own does not say what did.
    subject: String,
    /// Wall-clock time it fired and was last told to anybody. These outlive a
    /// restart, which a monotonic clock does not.
    fired_unix: u64,
    told_unix: u64,
    last_value: f64,
}

impl Tracked {
    /// Whether there is anything here worth keeping.
    fn is_idle(&self) -> bool {
        self.over_since.is_none() && !self.fired && !self.announced
    }
}

/// One alert that has fired, as it is kept across a restart.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedAlert {
    /// `AlertRule::fingerprint`: an edited rule is a new rule.
    pub rule: String,
    /// For a person reading the file; matching is by `rule`.
    pub name: String,
    pub subject: String,
    pub fired: bool,
    pub announced: bool,
    pub about: String,
    pub fired_unix: u64,
    pub told_unix: u64,
}

/// Something allowed in a burst, and then only so often. What another host
/// sends decides how much there is to say and to run, and it can change every
/// name in it with each frame.
#[derive(Debug, Default, Clone)]
pub(crate) struct Budget {
    /// How many are used up, and when that was so.
    used: f64,
    at: u64,
}

impl Budget {
    /// How many of `n` are allowed at `now` seconds, of `burst` at once and
    /// `a_minute` in the long run.
    pub(crate) fn take(&mut self, n: usize, now: u64, burst: usize, a_minute: usize) -> usize {
        let back = now.saturating_sub(self.at) as f64 * a_minute as f64 / 60.0;
        self.used = (self.used - back).max(0.0);
        self.at = now;
        let allowed = n.min((burst as f64 - self.used).max(0.0) as usize);
        self.used += allowed as f64;
        allowed
    }
}

/// What evaluating produced, gathered while the rule state is borrowed.
#[derive(Default)]
struct Outcome {
    active: Vec<ActiveAlert>,
    events: Vec<AlertEvent>,
    calls: Vec<HookCall>,
    fired: Vec<String>,
}

/// A rule crossing into or out of its alarm state.
#[derive(Debug, Clone, PartialEq)]
pub struct AlertEvent {
    pub name: String,
    pub fired: bool,
    /// Wall-clock time of the snapshot that caused the transition, for display.
    pub at_unix: u64,
    pub value: f64,
    /// It happened inside a silence, so nobody was paged for it then.
    pub silenced: bool,
    /// Process-wide order of transitions, assigned when recorded, so the
    /// events timeline can tell what it has not seen yet even across an
    /// engine replaced by a reload, a replay seek or a fleet host switch.
    pub seq: u64,
    /// What it was about, where the rule says: ` (sdb degraded)`,
    /// ` (api.service)`. Empty otherwise.
    pub subject: String,
}

static TRANSITIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn push_notice(notices: &mut Vec<HookCall>, call: HookCall) {
    if notices.len() >= MAX_HISTORY {
        notices.remove(0);
    }
    notices.push(call);
}

/// Transitions kept for the `!` popup. Enough to cover a night, small enough
/// that a flapping rule cannot grow the process without bound.
pub const MAX_HISTORY: usize = 200;

#[derive(Debug, Default)]
pub struct AlertEngine {
    pub rules: Vec<AlertRule>,
    /// Per-rule state, positionally aligned with `rules`.
    ///
    /// Keyed by position rather than by name because nothing makes names
    /// unique. Two rules called the same thing — the obvious pair being one
    /// over a threshold and one under it, now that `below` exists — shared a
    /// `fired` flag, so each cleared the other's every refresh and the hook
    /// command re-spawned on every single sample.
    ///
    /// Each rule's state is by subject: one entry, under the empty name, for
    /// an ordinary rule, and one for each mount or process that is over its
    /// threshold for an `each` rule.
    state: Vec<BTreeMap<String, Tracked>>,
    /// `AlertRule::fingerprint` of each rule, made unique for a rule written
    /// twice.
    prints: Vec<String>,
    /// `each` rules with more subjects in trouble than are kept apart.
    capped: Vec<bool>,
    /// Per `each` rule, what its messages and hooks are held to, and whether
    /// that has been said.
    budgets: Vec<(Budget, bool)>,
    /// Something happened that nobody would otherwise be told about.
    pending_notes: Vec<String>,
    /// `proc` rules' queries, parsed once. Re-parsing a regex per rule per
    /// refresh is not free, and a query that fails to parse must be inert
    /// rather than an error on every frame.
    queries: Vec<Option<filter::Filter>>,
    /// Hooks the engine wants run, with the context each should be told;
    /// drained by the caller, which is what runs them.
    pending_commands: Vec<HookCall>,
    /// Every transition, hook or no hook, for `[[notify]]`. Bounded by
    /// `MAX_HISTORY` so a caller that never drains it — `--watch`, a test —
    /// does not grow without limit.
    pending_notices: Vec<HookCall>,
    /// Rules that have just gone active, for the flight recorder. Kept apart
    /// from `pending_commands` because a rule with no hook still wants its
    /// dump — the hook is for paging someone, the dump is the evidence.
    pending_fired: Vec<String>,
    /// Newest-last transitions, bounded by `MAX_HISTORY`.
    history: Vec<AlertEvent>,
    /// Series behind the `trend` rules. Kept by the engine rather than by
    /// the TUI so that a leak is detected identically under `--serve
    /// --alerts` and `--stream --alerts`, where there is no `App` at all.
    trends: TrendTracker,
    /// `[[silence]]` windows from the config.
    pub windows: Vec<crate::silence::SilenceWindow>,
    /// Silences set from the interface, which the interface keeps and
    /// hands to every engine it runs.
    pub muted: Vec<crate::silence::Muted>,
    /// The fleet target this engine is about, for a window naming hosts;
    /// the snapshot's hostname is matched as well.
    pub host: String,
}

impl AlertEngine {
    /// Missing observations cannot establish a continuous hold. Already
    /// firing rules retain their state until a real recovery is observed.
    pub fn interrupt(&mut self) {
        for state in self.state.iter_mut().flat_map(|s| s.values_mut()) {
            if !state.fired {
                state.over_since = None;
            }
        }
    }

    pub fn new(rules: Vec<AlertRule>) -> Self {
        let state = vec![BTreeMap::new(); rules.len()];
        let mut prints: Vec<String> = Vec::with_capacity(rules.len());
        for rule in &rules {
            let print = rule.fingerprint();
            let twins = prints.iter().filter(|p| p.split('+').next() == Some(&print)).count();
            prints.push(if twins == 0 { print } else { format!("{print}+{twins}") });
        }
        let capped = vec![false; rules.len()];
        let budgets = vec![Default::default(); rules.len()];
        let queries = rules
            .iter()
            // `trend` rules carry a query for the same reason `proc` rules
            // do — it selects the processes being measured — so it has to be
            // parsed here too, or the rule silently measures the machine
            // instead of the processes it named.
            .map(|r| {
                matches!(r.kind, AlertKind::Proc | AlertKind::Trend)
                    .then(|| filter::parse_headless(&r.query).ok())
                    .flatten()
            })
            .collect();
        Self {
            rules,
            state,
            prints,
            capped,
            budgets,
            pending_notes: Vec::new(),
            queries,
            pending_commands: Vec::new(),
            pending_notices: Vec::new(),
            pending_fired: Vec::new(),
            history: Vec::new(),
            trends: TrendTracker::default(),
            windows: Vec::new(),
            muted: Vec::new(),
            host: String::new(),
        }
    }

    /// Evaluate every rule against `snap`. `now_secs` is a monotonic clock,
    /// injected so the hold-time logic is testable.
    pub fn evaluate(&mut self, snap: &Snapshot, now_secs: u64) -> Vec<ActiveAlert> {
        self.observe_trends(snap);
        let mut out = Outcome::default();
        for i in 0..self.rules.len() {
            let mut states = std::mem::take(&mut self.state[i]);
            let query = self.queries.get(i).and_then(|q| q.as_ref());
            if cached_input(&self.rules[i], snap, query) {
                // Keep the displayed alarm, but never page, resolve or advance
                // a hold on the strength of the previous sweep.
                for (subject, st) in &states {
                    if let Some(mut held) = st.last_active.clone() {
                        held.silenced = self.silence_note_for(&held.name, subject, snap);
                        out.active.push(held);
                    }
                }
            } else if self.rules[i].each {
                let before = out.calls.len();
                self.evaluate_each(i, &mut states, snap, now_secs, &mut out);
                self.hold_to_budget(i, now_secs, before, &mut out.calls);
            } else if let Some(reading) = measure(&self.rules[i], snap, query, Some(&self.trends)) {
                let st = states.entry(String::new()).or_default();
                self.step(i, "", reading, st, snap, now_secs, &mut out);
            }
            self.state[i] = states;
        }
        // Worst first, which is the order anybody short of time reads in.
        // Stable, so rules of one severity stay in the config's order.
        out.active.sort_by_key(|a| std::cmp::Reverse(a.severity));
        for call in out.calls {
            if !call.command.is_empty() {
                self.pending_commands.push(call.clone());
            }
            push_notice(&mut self.pending_notices, call);
        }
        self.pending_fired.extend(out.fired);
        self.record(out.events);
        out.active
    }

    /// Enough for every subject of a rule to fire and recover at once.
    const CALLS_AT_ONCE: usize = 2 * crate::subjects::MAX_SUBJECTS;
    const CALLS_A_MINUTE: usize = 20;

    /// Drop the calls from `before` on that are more than rule `i` may make.
    fn hold_to_budget(&mut self, i: usize, now: u64, before: usize, calls: &mut Vec<HookCall>) {
        let new = calls.len() - before;
        let (budget, said) = &mut self.budgets[i];
        let allowed = budget.take(new, now, Self::CALLS_AT_ONCE, Self::CALLS_A_MINUTE);
        calls.truncate(before + allowed);
        if allowed < new && !*said {
            self.pending_notes.push(format!(
                "{}: more to say than {} at once and {} a minute; the rest are only listed here",
                self.rules[i].name,
                Self::CALLS_AT_ONCE,
                Self::CALLS_A_MINUTE
            ));
        }
        if new > 0 {
            *said = allowed < new;
        }
    }

    /// One pass of an `each` rule: every subject on its own, then those that
    /// were in trouble and are no longer there at all.
    fn evaluate_each(
        &mut self,
        i: usize,
        states: &mut BTreeMap<String, Tracked>,
        snap: &Snapshot,
        now_secs: u64,
        out: &mut Outcome,
    ) {
        let rule = &self.rules[i];
        let query = self.queries.get(i).and_then(|q| q.as_ref());
        let measured = crate::subjects::measure(rule, snap, query, &self.trends);
        let Some((readings, unit)) = measured else {
            // Not read, so nothing is known to have changed.
            for (subject, st) in states.iter() {
                if let Some(mut held) = st.last_active.clone() {
                    held.silenced = self.silence_note_for(&held.name, subject, snap);
                    out.active.push(held);
                }
            }
            return;
        };
        let mut left_out = 0;
        for r in &readings {
            let Some(value) = r.value else {
                if let Some(mut held) = states.get(&r.subject).and_then(|s| s.last_active.clone()) {
                    held.silenced = self.silence_note_for(&held.name, &r.subject, snap);
                    out.active.push(held);
                }
                continue;
            };
            if !states.contains_key(&r.subject) {
                // Nothing is kept for a subject that is fine, which is what
                // keeps a rule about processes small.
                let over =
                    if rule.below { value < rule.threshold } else { value >= rule.threshold };
                if !over {
                    continue;
                }
                if states.len() >= crate::subjects::MAX_SUBJECTS {
                    left_out += 1;
                    continue;
                }
            }
            let st = states.entry(r.subject.clone()).or_default();
            self.step(i, &r.subject, (value, unit), st, snap, now_secs, out);
        }
        for (subject, st) in states.iter_mut() {
            if readings.iter().any(|r| r.subject == *subject) {
                continue;
            }
            match crate::subjects::absence_is_recovery(rule.kind) {
                true => self.step(i, subject, (0.0, unit), st, snap, now_secs, out),
                false => self.gone(i, subject, st, snap, out),
            }
        }
        states.retain(|_, st| !st.is_idle());
        if left_out > 0 && !self.capped[i] {
            self.pending_notes.push(format!(
                "{}: {left_out} more over the threshold than the {} watched separately",
                rule.name,
                crate::subjects::MAX_SUBJECTS
            ));
        }
        self.capped[i] = left_out > 0;
    }

    /// A subject that was in trouble and no longer exists: an unmounted disk,
    /// a stopped container. It is resolved, and said to be gone rather than
    /// better.
    fn gone(&self, i: usize, subject: &str, st: &mut Tracked, snap: &Snapshot, out: &mut Outcome) {
        let rule = &self.rules[i];
        let silenced = self.silence_note_for(&rule.name, subject, snap);
        st.over_since = None;
        st.last_active = None;
        if std::mem::take(&mut st.fired) {
            out.events.push(AlertEvent {
                name: rule.name.clone(),
                fired: false,
                at_unix: snap.taken_at_unix,
                value: st.last_value,
                silenced: silenced.is_some(),
                seq: 0,
                subject: format!(" ({subject} is gone)"),
            });
        }
        if st.announced && silenced.is_none() {
            st.announced = false;
            out.calls.push(HookCall {
                command: rule.command_clear.clone(),
                value: st.last_value,
                message: format!("{}: {subject} is gone", rule.name),
                ..self.call(rule, subject, snap)
            });
        }
    }

    /// What every call about `rule` has in common.
    fn call(&self, rule: &AlertRule, subject: &str, snap: &Snapshot) -> HookCall {
        HookCall {
            rule: rule.name.clone(),
            kind: rule.kind,
            threshold: rule.threshold,
            at_unix: snap.taken_at_unix,
            severity: rule.severity,
            subject: subject.to_string(),
            ..Default::default()
        }
    }

    /// Advance one subject of one rule by one measurement.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        i: usize,
        key: &str,
        (value, unit): (f64, &'static str),
        st: &mut Tracked,
        snap: &Snapshot,
        now_secs: u64,
        out: &mut Outcome,
    ) {
        let rule = &self.rules[i];
        let query = self.queries.get(i).and_then(|q| q.as_ref());
        let at_unix = snap.taken_at_unix;
        let silenced = self.silence_note_for(&rule.name, key, snap);
        let who = match key {
            "" => rule.name.clone(),
            subject => format!("{}: {subject}", rule.name),
        };
        st.last_value = value;
        // `below` inverts the comparison, so one code path covers "too
        // much CPU" and "fewer than one nginx". Strict, so that the
        // obvious `threshold = 1` on a `proc` rule means "none left"
        // rather than firing while the one process is still running.
        let threshold = if st.fired { rule.recovery_threshold() } else { rule.threshold };
        let over = if rule.below { value < threshold } else { value >= threshold };
        let held = over && {
            let since = *st.over_since.get_or_insert(now_secs);
            st.fired || now_secs.saturating_sub(since) >= rule.for_secs
        };
        if !over {
            st.over_since = None;
        }
        if !held {
            st.last_active = None;
            // Recovering is a transition worth reporting: an alert that
            // only ever says "started" leaves you guessing when it ended.
            if std::mem::take(&mut st.fired) {
                out.events.push(AlertEvent {
                    name: rule.name.clone(),
                    fired: false,
                    at_unix,
                    value,
                    silenced: silenced.is_some(),
                    seq: 0,
                    subject: match key {
                        "" => st.subject.clone(),
                        subject => format!(" ({subject})"),
                    },
                });
            }
            // Hooks follow what was last *announced*, not the edge just
            // crossed: a rule that fired and recovered inside a silence
            // was never announced and says nothing, and one announced
            // before the silence says it recovered once the silence ends.
            if st.announced && silenced.is_none() {
                st.announced = false;
                out.calls.push(HookCall {
                    command: rule.command_clear.clone(),
                    value,
                    message: format!(
                        "{who} recovered: {} {} {}{}",
                        quantity(value, unit),
                        if rule.below { "≥" } else { "<" },
                        quantity(threshold, unit),
                        std::mem::take(&mut st.subject),
                    ),
                    ..self.call(rule, key, snap)
                });
            }
            return;
        }
        let just_fired = !st.fired;
        // The process that is actually growing, when the rule is about
        // processes: "leak ≥ 200 MiB" is a fact about the machine, and
        // "leak: postgres +412 MiB in 10m" is something to act on.
        // ...and only when it is. An empty query parses into the filter
        // that matches *everything*, so a rule about the machine's own
        // memory would otherwise name whichever process happened to be
        // growing fastest — as though that were the cause.
        let about = match rule.kind {
            kind if crate::subjects::is_listed(kind) => crate::subjects::about(rule, snap, key),
            // It is already named.
            _ if !key.is_empty() => String::new(),
            AlertKind::Trend if !rule.query.trim().is_empty() => proc_trend_series(rule)
                .zip(query)
                .and_then(|(axis, f)| {
                    self.trends.worst_proc_growth(f, snap, rule.window(), rule.below, axis)
                })
                .map(|(_, span, name)| {
                    format!(" ({name} over {})", crate::format::human_duration(span))
                })
                .unwrap_or_default(),
            AlertKind::Unit => {
                crate::metrics::units::subject(&snap.units, &rule.target, &rule.query)
            }
            // Which array or disk: "disk-health 1 ≥ 1" sent to a pager
            // left the one thing worth knowing to a second login.
            AlertKind::Storage => {
                crate::metrics::storage::subject(&snap.storage, rule.target.trim())
            }
            _ => String::new(),
        };
        if just_fired {
            st.fired = true;
            st.fired_unix = at_unix;
            if matches!(rule.kind, AlertKind::Unit | AlertKind::Storage)
                || (key.is_empty() && crate::subjects::is_listed(rule.kind))
            {
                st.subject = about.clone();
            }
            // The evidence is kept whether or not anybody is paged.
            out.fired.push(alert_key(&rule.name, key));
            out.events.push(AlertEvent {
                name: rule.name.clone(),
                fired: true,
                at_unix,
                value,
                silenced: silenced.is_some(),
                seq: 0,
                subject: match key {
                    "" => about.clone(),
                    subject => format!(" ({subject})"),
                },
            });
        }
        // Built before the hook so the hook is told the same line the
        // status bar and the `!` popup show, subject and all.
        let mut message = format!(
            "{who} {} {} {}{about}",
            quantity(value, unit),
            if rule.below { "<" } else { "≥" },
            quantity(rule.threshold, unit),
        );
        let beyond_trigger =
            if rule.below { value < rule.threshold } else { value >= rule.threshold };
        if !beyond_trigger {
            message = format!(
                "{who} {} (recovery {} {}){about}",
                quantity(value, unit),
                if rule.below { "≥" } else { "<" },
                quantity(rule.recovery_threshold(), unit)
            );
        }
        // Announced when it fires, or when a silence it fired inside
        // ends with it still firing — the page the silence held back.
        let first = !st.announced;
        let again = rule.repeat_secs > 0
            && at_unix.saturating_sub(st.told_unix) >= rule.repeat_secs
            && at_unix > st.fired_unix;
        if silenced.is_none() && (first || again) {
            st.announced = true;
            st.told_unix = at_unix;
            let firing_for = at_unix.saturating_sub(st.fired_unix);
            let detail = match rule.kind {
                AlertKind::Unit => {
                    // `label()` marks a user unit; the name is what a query
                    // matches.
                    let unit = key.strip_suffix(" (user)").unwrap_or(key);
                    let query = if key.is_empty() { rule.query.as_str() } else { unit };
                    crate::metrics::units::detail(&snap.units, &rule.target, query)
                }
                _ => String::new(),
            };
            out.calls.push(HookCall {
                command: rule.command.clone(),
                value,
                firing: true,
                message: match first {
                    true => message.clone(),
                    false => format!(
                        "{message}, still firing after {}",
                        crate::format::human_duration(firing_for)
                    ),
                },
                detail,
                reminder: (!first).then_some(firing_for),
                ..self.call(rule, key, snap)
            });
        }
        out.active.push(ActiveAlert {
            name: rule.name.clone(),
            message,
            value,
            threshold: rule.threshold,
            silenced,
            severity: rule.severity,
            subject: key.to_string(),
        });
        if rule.each || rule.kind == AlertKind::Fd || query.is_some() {
            st.last_active = out.active.last().cloned();
        }
    }

    /// What is worth remembering across a restart: every alert that is firing
    /// or that somebody was told about.
    pub fn saved(&self) -> Vec<SavedAlert> {
        let mut out = Vec::new();
        for (i, states) in self.state.iter().enumerate() {
            for (subject, st) in states.iter().filter(|(_, s)| s.fired || s.announced) {
                out.push(SavedAlert {
                    rule: self.prints[i].clone(),
                    name: self.rules[i].name.clone(),
                    subject: subject.clone(),
                    fired: st.fired,
                    announced: st.announced,
                    about: st.subject.clone(),
                    fired_unix: st.fired_unix,
                    told_unix: st.told_unix,
                });
            }
        }
        out
    }

    /// Which rules are firing, by their place in the config, and about what.
    pub fn firing(&self) -> Vec<(usize, String)> {
        let of = |(i, states): (usize, &BTreeMap<String, Tracked>)| {
            states
                .iter()
                .filter(|(_, st)| st.fired)
                .map(|(subject, _)| (i, subject.clone()))
                .collect::<Vec<_>>()
        };
        self.state.iter().enumerate().flat_map(of).collect()
    }

    /// What rule `i` measures in `snap`, which must already be evaluated.
    pub(crate) fn readings(
        &self,
        i: usize,
        snap: &Snapshot,
    ) -> Option<(Vec<crate::subjects::Reading>, &'static str)> {
        let rule = self.rules.get(i)?;
        let query = self.queries.get(i).and_then(|q| q.as_ref());
        if rule.each {
            return crate::subjects::measure(rule, snap, query, &self.trends);
        }
        let (value, unit) = measure(rule, snap, query, Some(&self.trends))?;
        Some((vec![crate::subjects::Reading { subject: String::new(), value: Some(value) }], unit))
    }

    /// Take up where `saved` left off, for the rules that are still the same.
    pub fn restore(&mut self, saved: &[SavedAlert]) {
        for s in saved {
            let Some(i) = self.prints.iter().position(|p| *p == s.rule) else { continue };
            self.state[i].insert(
                s.subject.clone(),
                Tracked {
                    fired: s.fired,
                    announced: s.announced,
                    subject: s.about.clone(),
                    fired_unix: s.fired_unix,
                    told_unix: s.told_unix,
                    ..Default::default()
                },
            );
        }
    }

    /// Adopt an edited config. A rule that did not change keeps its state, so
    /// a reload neither pages again nor forgets a recovery it owes; the
    /// series behind `trend` rules and the history are kept throughout.
    pub fn reconfigure(&mut self, cfg: &crate::config::Config) {
        let old = std::mem::take(self);
        let mut new = AlertEngine::configured(cfg);
        for (print, states) in old.prints.into_iter().zip(old.state) {
            if let Some(i) = new.prints.iter().position(|p| *p == print) {
                new.state[i] = states;
            }
        }
        new.pending_commands = old.pending_commands;
        new.pending_notices = old.pending_notices;
        new.pending_fired = old.pending_fired;
        new.pending_notes = old.pending_notes;
        new.history = old.history;
        new.trends = old.trends;
        new.muted = old.muted;
        new.host = old.host;
        *self = new;
    }

    /// Lines about the rules themselves, since this was last called.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_notes)
    }

    fn record(&mut self, mut events: Vec<AlertEvent>) {
        if events.is_empty() {
            return;
        }
        for e in &mut events {
            e.seq = TRANSITIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        }
        self.history.extend(events);
        let overflow = self.history.len().saturating_sub(MAX_HISTORY);
        if overflow > 0 {
            self.history.drain(..overflow);
        }
    }

    /// Feed the sample to the trend series, if any rule needs them.
    ///
    /// Per-process series are only kept when a `trend` rule actually has a
    /// query: tracking every process costs a map entry per process per
    /// sample, and most configurations never ask for it.
    fn observe_trends(&mut self, snap: &Snapshot) {
        let windowed =
            |kind: AlertKind| self.rules.iter().filter(move |r| r.kind == kind).map(|r| r.window());
        // Machine and per-mount series are kept always — a handful of
        // entries — so the disks panel can show a fill ETA without anybody
        // having written a rule. Per-process series are the expensive half
        // and are only kept when a rule asks for them.
        let window = windowed(AlertKind::Trend)
            .chain(windowed(AlertKind::FillIn))
            .chain(windowed(AlertKind::OomKill))
            .max()
            .unwrap_or(DEFAULT_TREND_WINDOW);
        // Only the axes some rule actually names: keeping all three for every
        // process is three times the points for a question almost nobody
        // asks three ways at once.
        let axes = self
            .rules
            .iter()
            .filter(|r| r.kind == AlertKind::Trend && !r.query.is_empty())
            .filter_map(proc_trend_series)
            .fold(ProcAxes::default(), ProcAxes::with);
        self.trends.observe(snap, window, axes);
        // Baselines are only kept for series some rule asks about: a
        // few hundred points each, but there is no reason to hold any
        // for a configuration that never mentions `anomaly`.
        for rule in self.rules.iter().filter(|r| r.kind == AlertKind::Anomaly) {
            self.trends.observe_anomaly(snap, rule.target.trim(), rule.window());
        }
    }

    /// Which per-process series this engine is keeping, for tests and so the
    /// cost of a rule is assertable.
    pub fn tracked_axes(&self) -> ProcAxes {
        self.trends.axes
    }

    /// The trend series, so the interface can draw what the rules measure.
    pub fn trends(&self) -> &TrendTracker {
        &self.trends
    }

    /// Series currently tracked, so the cost of a trend rule is assertable.
    pub fn tracked_trends(&self) -> usize {
        self.trends.tracked_procs()
    }

    pub fn take_commands(&mut self) -> Vec<HookCall> {
        std::mem::take(&mut self.pending_commands)
    }

    /// Every transition since the last call, whether or not its rule has a
    /// hook, for `[[notify]]`.
    /// The engine a config describes: its rules and its `[[silence]]`
    /// windows. Every engine that pages anybody is built this way.
    pub fn configured(cfg: &crate::config::Config) -> Self {
        AlertEngine::new(cfg.alerts.clone()).with_windows(cfg.silences.clone())
    }

    /// Load `[[silence]]` windows.
    pub fn with_windows(mut self, windows: Vec<crate::silence::SilenceWindow>) -> Self {
        self.windows = windows;
        self
    }

    /// Why `rule` is silenced for `snap`, or `None`.
    pub fn silence_note(&self, rule: &str, snap: &Snapshot) -> Option<String> {
        self.silence_note_for(rule, "", snap)
    }

    /// As `silence_note`, for one subject of an `each` rule: a silence can
    /// name the rule or just `rule:subject`.
    pub fn silence_note_for(&self, rule: &str, subject: &str, snap: &Snapshot) -> Option<String> {
        let hosts = [self.host.as_str(), snap.host.hostname.as_str()];
        let at = snap.taken_at_unix;
        crate::silence::covering(&self.windows, &self.muted, rule, subject, &hosts, at)
    }

    pub fn take_notices(&mut self) -> Vec<HookCall> {
        std::mem::take(&mut self.pending_notices)
    }

    /// Names of the rules that became active since this was last called.
    pub fn take_fired(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_fired)
    }

    /// Transitions newest first, which is the order the popup reads them in.
    pub fn history(&self) -> impl Iterator<Item = &AlertEvent> {
        self.history.iter().rev()
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }
}

/// One rule as the exporter sees it: what it is, what it last measured, and
/// whether it is firing.
///
/// A rule that is *not* firing still needs a series. A gauge that only appears
/// once something is wrong cannot be alerted on — `absent()` is not the same
/// question — and a dashboard built on it has nothing to draw until the
/// incident it was built for.
#[derive(Debug, Clone, PartialEq)]
pub struct RuleState {
    pub name: String,
    pub kind: AlertKind,
    pub threshold: f64,
    /// The last measurement, or `None` where the rule measures something this
    /// machine does not report — a `gpu` rule with no GPU, a `psi` rule on a
    /// kernel without pressure-stall accounting.
    pub value: Option<f64>,
    pub active: bool,
    /// Covered by a silence now, whether or not it is firing.
    pub silenced: bool,
    /// Which subject of an `each` rule this is; `None` for any other rule, so
    /// that its series keep the labels they have always had.
    pub target: Option<String>,
}

impl AlertEngine {
    /// Every rule and its current state, for the Prometheus exporter.
    ///
    /// Measured here rather than remembered from `evaluate`, so a rule that is
    /// inert on this machine reports no value instead of a stale one.
    pub fn states(&self, snap: &Snapshot) -> Vec<RuleState> {
        let mut out = Vec::new();
        for (i, rule) in self.rules.iter().enumerate() {
            let query = self.queries.get(i).and_then(|q| q.as_ref());
            let state = |subject: &str, value, target| RuleState {
                name: rule.name.clone(),
                kind: rule.kind,
                threshold: rule.threshold,
                value,
                active: self.state[i].get(subject).is_some_and(|s| s.fired),
                silenced: self.silence_note_for(&rule.name, subject, snap).is_some(),
                target,
            };
            if !rule.each {
                let value = measure(rule, snap, query, Some(&self.trends)).map(|(v, _)| v);
                out.push(state("", value, None));
                continue;
            }
            let mut readings = match cached_input(rule, snap, query) {
                true => Vec::new(),
                false => crate::subjects::measure(rule, snap, query, &self.trends)
                    .map(|(r, _)| r)
                    .unwrap_or_default(),
            };
            // One that is firing has a series whether or not it was measured
            // just now; the rest are the worst of the others, up to the cap.
            for subject in self.state[i].iter().filter(|(_, s)| s.fired).map(|(k, _)| k) {
                if !readings.iter().any(|r| r.subject == *subject) {
                    let subject = subject.clone();
                    readings.push(crate::subjects::Reading { subject, value: None });
                }
            }
            let badness = |r: &crate::subjects::Reading| {
                let v = r.value.unwrap_or(f64::NEG_INFINITY);
                let fired = self.state[i].get(&r.subject).is_some_and(|s| s.fired);
                (fired, if rule.below { -v } else { v })
            };
            readings.sort_by(|a, b| {
                let ((fa, va), (fb, vb)) = (badness(a), badness(b));
                fb.cmp(&fa).then(vb.total_cmp(&va))
            });
            readings.truncate(crate::subjects::MAX_SUBJECTS);
            for r in readings {
                out.push(state(&r.subject, r.value, Some(r.subject.clone())));
            }
        }
        out
    }
}

/// A measurement with its unit, in whatever spelling that unit deserves.
///
/// Bytes get `human_bytes`, because `+432013312.0B` is a number nobody reads
/// as 412 MiB, and a trend alert is read in a hurry.
pub(crate) fn quantity(value: f64, unit: &str) -> String {
    // The time until a disk that is not filling is full.
    if value.is_infinite() {
        return "never".into();
    }
    // A leading `+` asks for an explicit sign. A trend can be negative — that
    // is what `below` is for — and `20.0%` of growth reads as a level.
    let (signed, unit) = match unit.strip_prefix('+') {
        Some(rest) => (true, rest),
        None => (false, unit),
    };
    // `B`, and anything built on it such as `B/s`: the suffix rides along so
    // a rate reads as `+412 MiB/s` rather than losing its denominator.
    if let Some(suffix) = unit.strip_prefix('B') {
        let sign = if value < 0.0 { "-" } else { "+" };
        return format!("{sign}{}{suffix}", crate::format::human_bytes(value.abs() as u64));
    }
    match signed {
        true => format!("{value:+.1}{unit}"),
        false => format!("{value:.1}{unit}"),
    }
}

/// The per-process series a `trend` rule follows, or `None` when its `target`
/// names one that does not exist.
///
/// Inert rather than defaulted: a rule that said `target = "ioo"` and got RSS
/// would report a number about something nobody asked for, which is worse
/// than reporting nothing.
fn proc_trend_series(rule: &AlertRule) -> Option<TrendSeries> {
    TrendSeries::parse(&rule.target)
}

/// How far back a `trend` rule looks when it does not say.
///
/// Five minutes: long enough that a build or a garbage collection is not a
/// leak, short enough to catch one before the machine does.
pub const DEFAULT_TREND_WINDOW: u64 = 300;

impl AlertRule {
    pub fn recovery_threshold(&self) -> f64 {
        let width = if self.hysteresis.is_finite() { self.hysteresis.max(0.0) } else { 0.0 };
        if self.below { self.threshold + width } else { self.threshold - width }
    }

    /// What makes this rule the same rule after a restart or a reload.
    ///
    /// Built from what differs from a default rule, so a crabmon that has
    /// learnt a new setting still recognises a rule that does not use it, and
    /// without the settings that change who is told rather than what is
    /// watched. A stable hash: `DefaultHasher` is not one across releases.
    pub fn fingerprint(&self) -> String {
        let fields = |r: &AlertRule| match serde_json::to_value(r) {
            Ok(serde_json::Value::Object(map)) => map,
            _ => Default::default(),
        };
        let plain = fields(&AlertRule::default());
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for (key, value) in fields(self) {
            if ["command", "command_clear", "repeat_secs"].contains(&key.as_str())
                || plain.get(&key) == Some(&value)
            {
                continue;
            }
            for byte in format!("{key}={value};").bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        format!("{hash:016x}")
    }

    /// The window this rule measures over.
    pub fn window(&self) -> u64 {
        match self.over_secs {
            0 => DEFAULT_TREND_WINDOW,
            n => n,
        }
    }
}

/// Growth over time, which is the one shape a threshold cannot express.
///
/// Every other alert kind compares a level against a line: "memory is over
/// 90%". That catches the machine that is already in trouble. It does not
/// catch the process whose RSS has gone up by 200 MB every ten minutes since
/// Tuesday and will take the box out on Friday — by the time that crosses a
/// line, the useful window for doing something about it has closed.
///
/// What is kept is deliberately small: a handful of points per series,
/// thinned so that a series spans its window in `POINTS` samples however
/// often crabmon is sampling. A full history of every process's RSS would be
/// megabytes of live memory in a program whose job is to make memory
/// pressure visible.
#[derive(Debug, Default)]
pub struct TrendTracker {
    /// Machine-wide series, by name: `mem`, `swap`.
    machine: HashMap<&'static str, Series>,
    /// Per-process RSS, keyed by pid *and* start time: a recycled PID is a
    /// different program, and charting the two as one series is how you get
    /// a leak alert for a process that has only just started.
    procs: HashMap<(u32, u64), ProcSeries>,
    /// Bytes used per mount point, which is what turns "95% full" into "full
    /// in three hours".
    disks: HashMap<String, Series>,
    /// Each cgroup's lifetime OOM-kill counter, by id or unit, so a rule can
    /// count the kills inside its window.
    ooms: HashMap<String, Series>,
    /// The per-process axes being kept, so a change of rules can drop the
    /// series nothing asks for any more.
    axes: ProcAxes,
    /// What each series an `anomaly` rule names has been doing, for the
    /// mean and spread that define "normal".
    baselines: HashMap<String, Baseline>,
}

/// Points kept per series. Eight is enough to measure a slope across a
/// window and to survive a sample or two being missed.
const POINTS: usize = 8;

/// Processes tracked at once. A machine that forks thousands of short-lived
/// processes must not turn a leak detector into a memory leak.
const MAX_TRACKED: usize = 4096;

#[derive(Debug, Default, Clone)]
struct Series {
    /// Thinned history, oldest first: `(taken_at_unix, value)`, roughly one
    /// point per `window / POINTS`.
    points: VecDeque<(u64, u64)>,
    /// The current sample, always. Kept apart from `points` so that the
    /// thinning cannot slide the newest point forward and leave the series
    /// measuring the gap between two samples instead of the window.
    latest: Option<(u64, u64)>,
}

/// Which series of a matched process a `trend` rule measures.
///
/// RSS is the one a leak is usually spelled in, and was for a long time the
/// only one. It is not the only thing that climbs: a process whose IO rate
/// has been rising all week, or whose CPU has crept up since a deploy, is the
/// same shape of problem and no threshold catches either until it is too late
/// to act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrendSeries {
    /// Resident memory, in bytes.
    #[default]
    Rss,
    /// CPU percentage, which can exceed 100 on a multi-threaded process.
    Cpu,
    /// Disk read plus write, in bytes per second.
    Io,
}

/// Every per-process series a `trend` rule can name, so the docs can be
/// checked against the code rather than a hand-kept list.
pub const ALL_TREND_SERIES: [TrendSeries; 3] =
    [TrendSeries::Rss, TrendSeries::Cpu, TrendSeries::Io];

impl TrendSeries {
    pub fn key_name(self) -> &'static str {
        match self {
            TrendSeries::Rss => "rss",
            TrendSeries::Cpu => "cpu",
            TrendSeries::Io => "io",
        }
    }

    /// An empty name is RSS, which is what every `trend` rule meant before
    /// there was anything else to name.
    pub fn parse(s: &str) -> Option<TrendSeries> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "rss" | "mem" | "memory" => Some(TrendSeries::Rss),
            "cpu" => Some(TrendSeries::Cpu),
            "io" | "disk" => Some(TrendSeries::Io),
            _ => None,
        }
    }

    /// The unit its measurement is quoted in. A leading `+` asks `quantity`
    /// for an explicit sign: a trend can be negative, and `20.0%` reads as a
    /// level rather than as growth.
    pub fn unit(self) -> &'static str {
        match self {
            TrendSeries::Rss => "B",
            TrendSeries::Cpu => "+%",
            TrendSeries::Io => "B/s",
        }
    }

    /// What one sample of this series is, as the integer `Series` keeps.
    ///
    /// CPU is stored in hundredths of a percent rather than whole ones: a
    /// process creeping up by a third of a percent a minute is exactly the
    /// kind of drift this is for, and rounding it to zero would make the
    /// series flat.
    fn sample(self, p: &crate::metrics::ProcRow) -> u64 {
        match self {
            TrendSeries::Rss => p.mem,
            TrendSeries::Cpu => (p.cpu as f64 * 100.0).round().max(0.0) as u64,
            TrendSeries::Io => p.io_bps().max(0.0) as u64,
        }
    }

    /// Back from what `Series` keeps to what the threshold is written in.
    fn scale(self, delta: i64) -> f64 {
        match self {
            TrendSeries::Cpu => delta as f64 / 100.0,
            _ => delta as f64,
        }
    }
}

/// Split a `trend` rule's target into the series it names and the rest.
///
/// `trend:postgres` measures RSS, because that is what it has always meant;
/// `trend:io:postgres` measures the same processes' IO rate. Only a target
/// that begins with a series name *and a colon* is split, so a query is never
/// mistaken for one — and no filter term is spelled `rss:`, `cpu:` or `io:`,
/// so there is nothing for this to collide with.
pub fn split_trend_target(target: &str) -> (TrendSeries, &str) {
    if let Some((head, rest)) = target.split_once(':')
        && let Some(series) = TrendSeries::parse(head)
        && !head.is_empty()
    {
        return (series, rest);
    }
    (TrendSeries::Rss, target)
}

/// Which per-process series the rules in force actually need.
///
/// Keeping all three for every process is three times the points for a
/// question almost nobody asks three ways at once, so each is kept only when
/// some rule names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcAxes {
    pub rss: bool,
    pub cpu: bool,
    pub io: bool,
}

impl ProcAxes {
    pub fn with(mut self, series: TrendSeries) -> ProcAxes {
        match series {
            TrendSeries::Rss => self.rss = true,
            TrendSeries::Cpu => self.cpu = true,
            TrendSeries::Io => self.io = true,
        }
        self
    }

    pub fn any(self) -> bool {
        self.rss || self.cpu || self.io
    }

    fn wants(self, series: TrendSeries) -> bool {
        match series {
            TrendSeries::Rss => self.rss,
            TrendSeries::Cpu => self.cpu,
            TrendSeries::Io => self.io,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ProcSeries {
    /// One per axis. An axis no rule asked for is never pushed to and stays
    /// empty, which costs a `VecDeque` header and no allocation.
    rss: Series,
    cpu: Series,
    io: Series,
    name: String,
    /// The sample this was last seen in, so processes that have exited can
    /// be dropped rather than tracked for ever.
    last_seen: u64,
}

impl ProcSeries {
    fn series(&self, axis: TrendSeries) -> &Series {
        match axis {
            TrendSeries::Rss => &self.rss,
            TrendSeries::Cpu => &self.cpu,
            TrendSeries::Io => &self.io,
        }
    }

    fn push(&mut self, axes: ProcAxes, at: u64, p: &crate::metrics::ProcRow, window: u64) {
        for axis in ALL_TREND_SERIES {
            if !axes.wants(axis) {
                continue;
            }
            let value = axis.sample(p);
            match axis {
                TrendSeries::Rss => self.rss.push(at, value, window),
                TrendSeries::Cpu => self.cpu.push(at, value, window),
                TrendSeries::Io => self.io.push(at, value, window),
            }
        }
    }
}

impl Series {
    /// Record a point, keeping about `POINTS` of them across `window`.
    fn push(&mut self, at: u64, value: u64, window: u64) {
        self.latest = Some((at, value));
        let spacing = (window / POINTS as u64).max(1);
        let due = match self.points.back() {
            None => true,
            Some((last_at, _)) => at.saturating_sub(*last_at) >= spacing,
        };
        if due {
            self.points.push_back((at, value));
        }
        // Points that have fallen out of the window, but never the last one:
        // a series with no baseline has no slope.
        while self.points.len() > 1
            && self.points.front().is_some_and(|(t, _)| at.saturating_sub(*t) > window)
        {
            self.points.pop_front();
        }
        while self.points.len() > POINTS {
            self.points.pop_front();
        }
    }

    /// Change from the oldest point still in the window to the current
    /// sample, and how long that took.
    ///
    /// `None` until the series actually spans half the window: a rule that
    /// fired on two samples taken a second apart would be reporting noise as
    /// a trend.
    /// How much a counter rose across what the series holds — at most the
    /// window. Unlike `growth`, this needs no minimum span: an OOM kill in
    /// the first minute is a kill, not a slope too short to trust. A counter
    /// that went backwards (a recreated cgroup) has risen by nothing.
    fn increase(&self, window: u64) -> Option<u64> {
        let (last_at, last) = self.latest?;
        // The oldest point still inside this rule's window: the series is
        // kept for the longest window any rule asks for, and a shorter one
        // must not count kills from before it.
        let base = self
            .points
            .iter()
            .find(|(at, _)| last_at.saturating_sub(*at) <= window)
            .map_or(last, |(_, v)| *v);
        Some(last.saturating_sub(base))
    }

    fn growth(&self, window: u64) -> Option<(i64, u64)> {
        let (last_at, last) = self.latest?;
        let (first_at, first) = *self.points.front()?;
        let span = last_at.saturating_sub(first_at);
        if span == 0 || span * 2 < window {
            return None;
        }
        Some((last as i64 - first as i64, span))
    }
}

/// The series an `anomaly` rule can name.
pub const ANOMALY_SERIES: [&str; 7] = ["cpu", "mem", "swap", "load", "io", "net", "temp"];

/// Samples before a baseline means anything.
const MIN_BASELINE: usize = 20;

/// Points kept per baseline: enough for a stable mean and spread across the
/// window, few enough that a day-long window is not a day of memory.
const BASELINE_POINTS: u64 = 240;

pub fn anomaly_series_is_known(target: &str) -> bool {
    ANOMALY_SERIES.contains(&target)
}

/// The smallest spread worth dividing by, in the series' own unit.
///
/// A series that has been perfectly flat has a spread of zero, and the first
/// wobble would be infinitely many standard deviations. Each floor is a
/// change nobody would call unusual: a point of CPU, a tenth of load, a few
/// kilobytes a second of traffic.
fn anomaly_floor(series: &str) -> f64 {
    match series {
        "load" => 0.1,
        "net" => 64.0 * 1024.0,
        "temp" => 1.0,
        _ => 1.0,
    }
}

/// The current reading of an anomaly series.
fn anomaly_source(series: &str, snap: &Snapshot) -> Option<f64> {
    let v = match series {
        "cpu" => snap.cpu.avg(),
        "mem" => snap.mem.ratio() * 100.0,
        "swap" => snap.mem.swap_ratio() * 100.0,
        "load" => snap.host.load[0],
        "io" => snap.disk_util_max()?,
        "net" => {
            let (rx, tx) = snap.net_totals(false);
            rx + tx
        }
        "temp" => snap.sensors.iter().map(|s| s.temp as f64).fold(f64::NAN, f64::max),
        _ => return None,
    };
    v.is_finite().then_some(v)
}

#[derive(Debug, Default, Clone)]
struct Baseline {
    /// Thinned history, oldest first: `(taken_at_unix, value)`.
    points: VecDeque<(u64, f64)>,
    /// The current sample, kept apart so it is never part of the baseline it
    /// is being compared with.
    latest: Option<(u64, f64)>,
}

impl Baseline {
    fn push(&mut self, at: u64, value: f64, window: u64) {
        // The previous sample joins the baseline now that it is history.
        if let Some(prev) = self.latest.take() {
            let gap = (window / BASELINE_POINTS).max(1);
            if self.points.back().is_none_or(|(t, _)| prev.0 >= t + gap) {
                self.points.push_back(prev);
            }
        }
        self.latest = Some((at, value));
        while self.points.front().is_some_and(|(t, _)| at.saturating_sub(*t) > window) {
            self.points.pop_front();
        }
    }

    /// `(latest - mean) / spread` over the window, once there is a baseline.
    fn z(&self, window: u64, floor: f64) -> Option<f64> {
        let (at, current) = self.latest?;
        let hist: Vec<f64> = self
            .points
            .iter()
            .filter(|(t, _)| at.saturating_sub(*t) <= window)
            .map(|(_, v)| *v)
            .collect();
        if hist.len() < MIN_BASELINE {
            return None;
        }
        // Half the window at least: twenty samples a second apart say what
        // the last twenty seconds were like, not what is normal.
        let first = self.points.front()?.0;
        if at.saturating_sub(first) < window / 2 {
            return None;
        }
        let n = hist.len() as f64;
        let mean = hist.iter().sum::<f64>() / n;
        let var = hist.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let spread = var.sqrt().max(floor).max(mean.abs() * 0.05);
        Some((current - mean) / spread)
    }
}

impl TrendTracker {
    /// Record one sample. `window` is the longest any rule is looking back,
    /// and `track_procs` says whether any rule needs per-process series at
    /// all — tracking every process costs a map entry per process per
    /// sample, and most configurations never ask for it.
    pub fn observe(&mut self, snap: &Snapshot, window: u64, axes: ProcAxes) {
        let at = snap.taken_at_unix;
        if at == 0 {
            return;
        }
        self.machine.entry("mem").or_default().push(at, snap.mem.used, window);
        self.machine.entry("swap").or_default().push(at, snap.mem.swap_used, window);
        for name in crate::metrics::meminfo::MEM_SERIES {
            if let Some(bytes) = snap.mem.detail.series(name, snap.mem.total) {
                self.machine.entry(name).or_default().push(at, bytes, window);
            }
        }

        // A handful of mounts, eight points each: cheap enough to keep
        // always, which is what lets the disks panel show an ETA without
        // anybody having written a rule.
        for d in &snap.disks {
            // Figures that are no longer true would draw a level line.
            let series = self.disks.entry(d.mount.clone()).or_default();
            if d.stale_secs.is_none() {
                series.push(at, d.used, window);
            }
        }
        self.disks.retain(|mount, _| snap.disks.iter().any(|d| &d.mount == mount));

        if let Some(n) = snap.vm.and_then(|v| v.oom_kills) {
            self.machine.entry("oom").or_default().push(at, n, window);
        }
        for c in &snap.cgroups {
            if let Some(n) = c.oom_kills {
                self.ooms.entry(c.name.clone()).or_default().push(at, n, window);
            }
        }
        self.ooms.retain(|name, _| snap.cgroups.iter().any(|c| &c.name == name));

        // A series whose axis has stopped being asked for would otherwise go
        // on being read with points that stopped arriving — a slope frozen at
        // whatever it last was.
        if self.axes != axes {
            self.procs.clear();
            self.axes = axes;
        }
        if !axes.any() {
            self.procs.clear();
            return;
        }
        for p in &snap.procs {
            let key = (p.pid, p.start_time_unix);
            if let Some(entry) = self.procs.get_mut(&key) {
                entry.push(axes, at, p, window);
                entry.last_seen = at;
                continue;
            }
            if self.procs.len() >= MAX_TRACKED {
                continue;
            }
            let mut entry =
                ProcSeries { name: p.name.clone(), last_seen: at, ..ProcSeries::default() };
            entry.push(axes, at, p, window);
            self.procs.insert(key, entry);
        }
        // A process that has exited keeps nothing: its leak is over.
        self.procs.retain(|_, entry| entry.last_seen == at);
    }

    /// Record one reading for an `anomaly` rule's series.
    pub fn observe_anomaly(&mut self, snap: &Snapshot, series: &str, window: u64) {
        let at = snap.taken_at_unix;
        if at == 0 {
            return;
        }
        let Some(v) = anomaly_source(series, snap) else { return };
        self.baselines.entry(series.to_string()).or_default().push(at, v, window);
    }

    /// How many standard deviations the series is from its recent normal.
    pub fn anomaly_z(&self, series: &str, window: u64) -> Option<f64> {
        self.baselines.get(series)?.z(window, anomaly_floor(series))
    }

    /// Growth of a machine-wide series over its window.
    /// OOM kills on the whole machine within the window.
    pub fn machine_oom_kills(&self, window: u64) -> Option<u64> {
        self.machine.get("oom")?.increase(window)
    }

    /// OOM kills inside one cgroup (by id or unit) within the window.
    pub fn cgroup_oom_kills(&self, name: &str, window: u64) -> Option<u64> {
        self.ooms.get(name)?.increase(window)
    }

    pub fn machine_growth(&self, name: &str, window: u64) -> Option<(i64, u64)> {
        self.machine.get(name)?.growth(window)
    }

    /// The matching process that has grown the most, with its name.
    ///
    /// The worst one, because a rule that averaged across matches would be
    /// quietest exactly when one process is running away from the rest.
    pub fn worst_proc_growth(
        &self,
        filter: &crate::filter::Filter,
        snap: &Snapshot,
        window: u64,
        shrinking: bool,
        axis: TrendSeries,
    ) -> Option<(i64, u64, String)> {
        let matched: std::collections::HashSet<(u32, u64)> = snap
            .procs
            .iter()
            .filter(|p| filter.matches(p))
            .map(|p| (p.pid, p.start_time_unix))
            .collect();
        self.procs
            .iter()
            .filter(|(key, _)| matched.contains(key))
            .filter_map(|(_, entry)| {
                entry.series(axis).growth(window).map(|(d, span)| (d, span, entry.name.clone()))
            })
            // `below` rules are looking for the biggest *fall*, so the
            // extreme to report is the other end.
            .reduce(|a, b| match shrinking {
                true if b.0 < a.0 => b,
                false if b.0 > a.0 => b,
                _ => a,
            })
    }

    /// Every matching process's change over the window, for an `each` rule.
    pub fn proc_growths(
        &self,
        filter: &crate::filter::Filter,
        snap: &Snapshot,
        window: u64,
        axis: TrendSeries,
    ) -> Vec<(String, u32, Option<f64>)> {
        snap.procs
            .iter()
            .filter(|p| filter.matches(p))
            .filter_map(|p| {
                let entry = self.procs.get(&(p.pid, p.start_time_unix))?;
                let growth = entry.series(axis).growth(window).map(|(d, _)| axis.scale(d));
                Some((p.name.clone(), p.pid, growth))
            })
            .collect()
    }

    /// Whether a filesystem has been watched for long enough to say how fast
    /// it is filling.
    pub fn disk_is_measured(&self, mount: &str, window: u64) -> bool {
        self.disks.get(mount).is_some_and(|s| s.growth(window).is_some())
    }

    /// Series currently tracked, for tests and for the cost of it to be
    /// assertable.
    pub fn tracked_procs(&self) -> usize {
        self.procs.len()
    }

    /// Seconds until a filesystem is full at the rate it has been filling,
    /// or `None` when it is not filling or has not been watched long enough.
    ///
    /// This is the disk question worth paging on. A percentage cannot ask
    /// it: 95% of a 4 TB array is 200 GB of headroom and days of warning,
    /// while 95% of a 20 GB root is twenty minutes — the same alert fires
    /// far too late on one and far too early on the other. Time to full is
    /// the same number on both.
    pub fn fill_eta(&self, mount: &str, total: u64, used: u64, window: u64) -> Option<u64> {
        let (delta, span) = self.disks.get(mount)?.growth(window)?;
        // Not filling, or shrinking: there is no "when".
        if delta <= 0 || span == 0 {
            return None;
        }
        let free = total.checked_sub(used)?;
        let bytes_per_sec = delta as f64 / span as f64;
        (bytes_per_sec > 0.0).then(|| (free as f64 / bytes_per_sec) as u64)
    }

    /// The mount that will fill first, and when.
    pub fn soonest_full(&self, snap: &Snapshot, window: u64) -> Option<(String, u64)> {
        snap.disks
            .iter()
            .filter(|d| d.stale_secs.is_none())
            .filter_map(|d| {
                self.fill_eta(&d.mount, d.total, d.used, window).map(|eta| (d.mount.clone(), eta))
            })
            .min_by_key(|(_, eta)| *eta)
    }
}

fn cached_input(rule: &AlertRule, snap: &Snapshot, query: Option<&filter::Filter>) -> bool {
    (rule.kind == AlertKind::Fd && snap.fds_age_ms.unwrap_or(0) > 0)
        || query.is_some_and(|q| q.uses_cached_scan(snap))
}

/// The measured value for a rule plus the unit used in its message.
///
/// `query` is the pre-parsed filter for `proc` rules, and `None` for every
/// other kind.
fn measure(
    rule: &AlertRule,
    snap: &Snapshot,
    query: Option<&filter::Filter>,
    trends: Option<&TrendTracker>,
) -> Option<(f64, &'static str)> {
    if cached_input(rule, snap, query) {
        return None;
    }
    let v = match rule.kind {
        AlertKind::Cpu => snap.cpu.avg(),
        AlertKind::Mem => match rule.target.trim() {
            "" => snap.mem.ratio() * 100.0,
            part => {
                let bytes = snap.mem.detail.series(part, snap.mem.total)?;
                bytes as f64 / snap.mem.total.max(1) as f64 * 100.0
            }
        },
        AlertKind::Swap => snap.mem.swap_ratio() * 100.0,
        AlertKind::Load => return Some((snap.host.load[0], "")),
        AlertKind::Disk => snap
            .disks
            .iter()
            .filter(|d| rule.target.is_empty() || d.mount == rule.target)
            .filter(|d| d.stale_secs.is_none())
            .map(|d| d.ratio() * 100.0)
            .fold(f64::NAN, f64::max),
        AlertKind::Temp => {
            return snap
                .sensors
                .iter()
                .filter(|s| rule.target.is_empty() || s.label.starts_with(&rule.target))
                .map(|s| s.temp as f64)
                .fold(None, |acc: Option<f64>, t| Some(acc.map_or(t, |a| a.max(t))))
                .map(|t| (t, "°C"));
        }
        AlertKind::Gpu => {
            return snap
                .gpus
                .iter()
                .filter(|g| rule.target.is_empty() || g.name.contains(&rule.target))
                .filter_map(|g| g.busy_percent)
                .fold(None, |acc: Option<f64>, b| Some(acc.map_or(b as f64, |a| a.max(b as f64))))
                .map(|b| (b, "%"));
        }
        AlertKind::Psi => return psi_value(&rule.target, snap).map(|v| (v, "%")),
        // `None` where `/proc/stat` and `/proc/vmstat` were not read, which
        // leaves the rule quiet rather than reporting "no steal" about a host
        // nobody measured.
        AlertKind::Cputime => return snap.cpu_time?.get(&rule.target).map(|v| (v, "%")),
        AlertKind::Vm => return snap.vm?.get(&rule.target),
        AlertKind::Tcp => return snap.tcp?.get(&rule.target),
        // `None` where exits are not counted: "nothing is crash-looping"
        // about a machine nobody could hear would be a reading of nothing.
        AlertKind::Exits => return snap.exits.as_ref()?.get(rule.target.trim()),
        AlertKind::Deleted => {
            let sample = snap.deleted.as_ref()?;
            return Some((sample.measure(rule.target.trim()) as f64, "B"));
        }
        AlertKind::Clock => return snap.clock.as_ref()?.get(rule.target.trim()),
        AlertKind::Numa => {
            return crate::metrics::numa::measure(&snap.numa, rule.target.trim());
        }
        kind if crate::subjects::is_listed(kind) => {
            let (readings, unit) = crate::subjects::listed(rule, snap)?;
            return crate::subjects::fold(rule, &readings).map(|v| (v, unit));
        }
        AlertKind::Storage => {
            let n = crate::metrics::storage::unhealthy_count(&snap.storage, rule.target.trim());
            return Some((n as f64, ""));
        }
        // Nothing when systemd could not be read: "no failed units" about a
        // machine nobody asked would be a healthy reading of nothing.
        AlertKind::Unit if snap.units_unreadable.is_some() => return None,
        AlertKind::Unit => {
            return crate::metrics::units::measure(&snap.units, &rule.target, &rule.query)
                .map(|v| (v, ""));
        }
        AlertKind::Battery => return battery_value(snap, rule.target.trim()),
        AlertKind::Soc => return soc_value(snap, rule.target.trim()),
        // Standard deviations from the series' own recent past. `None` until
        // there is enough history to define normal: a z-score from five
        // samples would page on noise and call it unusual.
        AlertKind::Anomaly => {
            let z = trends?.anomaly_z(rule.target.trim(), rule.window())?;
            return Some((z, "σ"));
        }
        AlertKind::Throttle => {
            return match rule.target.trim() {
                "" => snap
                    .cgroups
                    .iter()
                    .filter_map(|c| c.throttled_ratio)
                    .fold(None, |acc, r| Some(acc.map_or(r, |a: f64| a.max(r)))),
                name => snap.cgroup_named(name).and_then(|c| c.throttled_ratio),
            }
            .map(|r| (r * 100.0, "%"));
        }
        // A count over the window, like `kernel`, so a kill keeps the rule
        // firing for the window rather than for the one sample it landed in.
        AlertKind::OomKill => {
            let trends = trends?;
            let window = rule.window();
            let n = match rule.target.trim() {
                "" => trends.machine_oom_kills(window),
                name => match snap.cgroup_named(name) {
                    Some(cg) => trends.cgroup_oom_kills(&cg.name, window),
                    None => oom_kills_after_the_cgroup_is_gone(snap, name, window),
                },
            }?;
            return Some((n as f64, ""));
        }
        // A slope over the rule's own window, in whichever unit the series it
        // names is quoted in. `None` until the series actually spans that
        // window: a rule that fired on two samples a second apart would be
        // reporting noise as a trend.
        AlertKind::Trend => {
            let trends = trends?;
            let window = rule.window();
            // An empty query parses into the filter that matches
            // *everything*, so the machine series has to be chosen by the
            // query being absent rather than by the filter being empty.
            return match query.filter(|_| !rule.query.trim().is_empty()) {
                Some(filter) => {
                    // With a query, `target` names which of the process's
                    // series to follow. An unknown one measures nothing
                    // rather than quietly falling back to RSS and reporting
                    // a number about something the rule did not ask for.
                    let axis = proc_trend_series(rule)?;
                    let (delta, _, _) =
                        trends.worst_proc_growth(filter, snap, window, rule.below, axis)?;
                    Some((axis.scale(delta), axis.unit()))
                }
                None => {
                    let series = match rule.target.trim() {
                        "" | "mem" | "memory" | "rss" => "mem",
                        "swap" => "swap",
                        part => crate::metrics::meminfo::MEM_SERIES
                            .into_iter()
                            .find(|name| *name == part)?,
                    };
                    let (delta, _) = trends.machine_growth(series, window)?;
                    Some((delta as f64, "B"))
                }
            };
        }
        // The group's own limit, which the host's gauges cannot see: a
        // container at 98% of a 512 MB limit is about to be killed on a
        // machine reporting 30% memory used.
        AlertKind::Cgroup => {
            return match rule.target.trim() {
                "" => snap
                    .cgroups
                    .iter()
                    .filter_map(|c| c.mem_ratio())
                    .fold(None, |acc, r| Some(acc.map_or(r, |a: f64| a.max(r)))),
                name => snap.cgroup_named(name).and_then(|c| c.mem_ratio()),
            }
            .map(|r| (r * 100.0, "%"));
        }
        // Seconds, counted down rather than up: the alarming direction is
        // less time, so these rules are written with `below`.
        AlertKind::FillIn => {
            let trends = trends?;
            let window = rule.window();
            let eta = match rule.target.trim() {
                "" => trends.soonest_full(snap, window).map(|(_, eta)| eta),
                mount => snap
                    .disks
                    .iter()
                    .find(|d| d.mount == mount && d.stale_secs.is_none())
                    .and_then(|d| trends.fill_eta(&d.mount, d.total, d.used, window)),
            }?;
            return Some((eta as f64, "s"));
        }
        // A count, not a level. The snapshot carries the events the kernel
        // has reported, so a rule with `threshold = 1` fires on the first
        // OOM kill and clears once it has aged out of the window.
        AlertKind::Kernel => return kernel_count(&rule.target, snap).map(|n| (n as f64, "")),
        // Utilisation, not capacity: a device can be pinned at 4 MB/s of small
        // random reads while both its throughput and its free space look fine.
        AlertKind::Io => {
            return match rule.target.is_empty() {
                true => snap.disk_util_max(),
                false => snap
                    .disks
                    .iter()
                    .filter(|d| d.mount == rule.target || d.kernel_name == rule.target)
                    .filter_map(|d| d.util)
                    .fold(None, |acc: Option<f64>, u| Some(acc.map_or(u, |a| a.max(u)))),
            }
            .map(|u| (u * 100.0, "%"));
        }
        AlertKind::Net => {
            // An untargeted rule uses the same aggregate the chart draws, so a
            // VPN tunnel is not counted alongside the NIC carrying it.
            let (rx, tx) = match rule.target.is_empty() {
                true => snap.net_totals(false),
                false => snap
                    .nets
                    .iter()
                    .filter(|n| n.name == rule.target)
                    .fold((0.0, 0.0), |(r, t), n| (r + n.rx_bps, t + n.tx_bps)),
            };
            return Some((rx + tx, " B/s"));
        }
        AlertKind::Fd => {
            return snap
                .procs
                .iter()
                .filter(|p| rule.target.is_empty() || p.name.contains(&rule.target))
                .filter_map(|p| p.fd_ratio())
                .fold(None, |acc: Option<f64>, r| Some(acc.map_or(r, |a| a.max(r))))
                .map(|r| (r * 100.0, "%"));
        }
        AlertKind::Proc => {
            // A query that did not parse leaves the rule inert. Counting zero
            // instead would make every `below` rule fire for ever on a typo.
            let q = query?;
            // Processes, not tasks: Linux lists every thread as a task, so
            // `proc:dockerd>=2` fired on one dockerd with a dozen threads, and
            // `proc:worker<4` stayed quiet with a single multi-threaded worker.
            let distinguishable = crate::metrics::threads_are_distinguishable(&snap.procs);
            let count = snap
                .procs
                .iter()
                .filter(|p| !distinguishable || p.threads.is_some())
                .filter(|p| q.matches(p))
                .count();
            return Some((count as f64, ""));
        }
        // Dealt with above, by `is_listed`.
        AlertKind::Mount
        | AlertKind::Limits
        | AlertKind::Listen
        | AlertKind::Loss
        | AlertKind::PidLimit
        | AlertKind::Hardware
        | AlertKind::Timer
        | AlertKind::Custom
        | AlertKind::Probe
        | AlertKind::Latency
        | AlertKind::Cert => return None,
    };
    if v.is_nan() { None } else { Some((v, "%")) }
}

/// What a `battery` rule's target names.
pub const BATTERY_TARGETS: [&str; 6] = ["percent", "health", "remaining", "draw", "cycles", "temp"];

pub fn battery_target_is_known(target: &str) -> bool {
    target.is_empty() || BATTERY_TARGETS.contains(&target)
}

fn battery_value(snap: &Snapshot, target: &str) -> Option<(f64, &'static str)> {
    battery_figure(&snap.power.batteries, target)
}

/// The worst of `b` for the figure `target` names.
pub(crate) fn battery_figure(
    b: &[crate::metrics::power::Battery],
    target: &str,
) -> Option<(f64, &'static str)> {
    let min = |it: &mut dyn Iterator<Item = f64>| {
        it.fold(None, |a: Option<f64>, v| Some(a.map_or(v, |x| x.min(v))))
    };
    let max = |it: &mut dyn Iterator<Item = f64>| {
        it.fold(None, |a: Option<f64>, v| Some(a.map_or(v, |x| x.max(v))))
    };
    match target {
        "" | "percent" => min(&mut b.iter().map(|x| x.percent)).map(|v| (v, "%")),
        "health" => min(&mut b.iter().filter_map(|x| x.health_percent)).map(|v| (v, "%")),
        // Only batteries that are running down have a time to empty; a
        // charging one's "time remaining" is time to full, a different thing.
        "remaining" => min(&mut b
            .iter()
            .filter(|x| x.is_discharging())
            .filter_map(|x| x.time_remaining_secs.map(|s| s as f64)))
        .map(|v| (v, "s")),
        "draw" => max(&mut b
            .iter()
            .filter(|x| x.is_discharging())
            .filter_map(|x| x.power_w.map(f64::abs)))
        .map(|v| (v, " W")),
        "cycles" => {
            max(&mut b.iter().filter_map(|x| x.cycle_count.map(f64::from))).map(|v| (v, ""))
        }
        "temp" => max(&mut b.iter().filter_map(|x| x.temp_c)).map(|v| (v, "°C")),
        _ => None,
    }
}

/// What a `soc` rule's target names.
pub const SOC_TARGETS: [&str; 4] = ["throttled", "undervoltage", "sinceboot", "clock"];

pub fn soc_target_is_known(target: &str) -> bool {
    target.is_empty() || SOC_TARGETS.contains(&target)
}

fn soc_value(snap: &Snapshot, target: &str) -> Option<(f64, &'static str)> {
    let soc = &snap.power.soc;
    match target {
        "" | "throttled" => soc.throttle.map(|t| (t.count_now() as f64, "")),
        "undervoltage" => soc.throttle.map(|t| (t.undervoltage_now() as u8 as f64, "")),
        "sinceboot" => soc.throttle.map(|t| (t.count_since_boot() as f64, "")),
        "clock" => soc.clock_ratio().map(|r| (r * 100.0, "%")),
        _ => None,
    }
}

/// The PSI figure a rule's `target` names: `cpu`, `mem`/`memory` or `io`,
/// optionally suffixed `.full`. An empty target is the worst `some` reading
/// across all three, which is the same number the status line shows.
/// The resource names a `psi` rule's target may use, with or without a
/// `.full` suffix. Exposed so a rule can be *rejected* for naming something
/// that does not exist rather than silently measuring nothing for ever.
pub const PSI_RESOURCES: [&str; 4] = ["cpu", "mem", "memory", "io"];

/// Whether `target` names a pressure line this machine's kernel could report.
pub fn psi_target_is_known(target: &str) -> bool {
    if target.is_empty() {
        return true;
    }
    let resource = target.split_once('.').map(|(r, _)| r).unwrap_or(target);
    let suffix = target.split_once('.').map(|(_, s)| s).unwrap_or("");
    let line_ok = suffix.is_empty()
        || suffix.eq_ignore_ascii_case("full")
        || suffix.eq_ignore_ascii_case("some");
    line_ok && PSI_RESOURCES.iter().any(|r| r.eq_ignore_ascii_case(resource))
}

/// How many kernel events of the named kind a snapshot carries.
///
/// `None` — not zero — when the kernel log could not be read at all, so a
/// rule on a host where `/dev/kmsg` needs root reports nothing rather than
/// "no process has ever been OOM-killed here".
pub fn kernel_count(target: &str, snap: &Snapshot) -> Option<usize> {
    if snap.kernel_unreadable.is_some() {
        return None;
    }
    if target.is_empty() {
        return Some(snap.kernel.len());
    }
    let kind = crate::metrics::kmsg::ALL_EVENT_KINDS
        .into_iter()
        .find(|k| k.key_name().eq_ignore_ascii_case(target))?;
    Some(snap.kernel_count(kind))
}

/// Whether `target` names a kernel event kind, so a rule can be refused for
/// naming one that does not exist rather than measuring nothing for ever.
pub fn kernel_target_is_known(target: &str) -> bool {
    target.is_empty()
        || crate::metrics::kmsg::ALL_EVENT_KINDS
            .iter()
            .any(|k| k.key_name().eq_ignore_ascii_case(target))
}

fn psi_value(target: &str, snap: &Snapshot) -> Option<f64> {
    if target.is_empty() {
        return snap.psi.is_available().then(|| snap.psi.worst_avg10());
    }
    let (resource, full) = match target.split_once('.') {
        Some((r, line)) => (r, line.eq_ignore_ascii_case("full")),
        None => (target, false),
    };
    let pressure = match resource.to_ascii_lowercase().as_str() {
        "cpu" => snap.psi.cpu,
        "mem" | "memory" => snap.psi.memory,
        "io" => snap.psi.io,
        _ => None,
    }?;
    // `full` is absent for CPU on most kernels — a single runnable task is
    // never "full" — so the rule reports nothing rather than falling back to
    // `some`, which measures something else entirely.
    if full { pressure.full.map(|l| l.avg10) } else { Some(pressure.some.avg10) }
}

/// Default rules written into a fresh config file.
pub fn default_rules() -> Vec<AlertRule> {
    vec![
        AlertRule {
            name: "cpu-saturated".into(),
            kind: AlertKind::Cpu,
            threshold: 90.0,
            hysteresis: 0.0,
            for_secs: 30,
            over_secs: 0,
            below: false,
            target: String::new(),
            query: String::new(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        },
        AlertRule {
            name: "disk-nearly-full".into(),
            kind: AlertKind::Disk,
            threshold: 95.0,
            hysteresis: 0.0,
            for_secs: 0,
            over_secs: 0,
            below: false,
            target: String::new(),
            query: String::new(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        },
    ]
}

#[cfg(test)]
mod trend_tests {
    use super::*;
    use crate::metrics::{MemSample, ProcRow};

    fn trend_rule(query: &str, threshold: f64, over_secs: u64) -> AlertRule {
        AlertRule {
            name: "leak".into(),
            kind: AlertKind::Trend,
            threshold,
            hysteresis: 0.0,
            for_secs: 0,
            over_secs,
            below: false,
            target: if query.is_empty() { "mem".into() } else { String::new() },
            query: query.into(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        }
    }

    /// A machine whose memory climbs steadily over `secs`.
    fn climbing(at: u64, used: u64, rss: u64) -> Snapshot {
        Snapshot {
            mem: MemSample { total: 16 << 30, used, ..Default::default() },
            procs: vec![ProcRow {
                pid: 42,
                name: "postgres".into(),
                mem: rss,
                start_time_unix: 1,
                ..Default::default()
            }],
            taken_at_unix: at,
            ..Default::default()
        }
    }

    /// The shape no threshold can express: nothing is over any line, and the
    /// machine is going to fall over on Friday.
    #[test]
    fn a_steady_climb_fires_even_though_no_level_is_near_a_threshold() {
        let mut e = AlertEngine::new(vec![trend_rule("", (1 << 30) as f64, 600)]);
        let base = 1_700_000_000;
        let mut fired = None;
        for step in 0..=10u64 {
            // 4 GiB over ten minutes, in a 16 GiB machine: memory never goes
            // above a quarter, so every `mem` rule stays quiet.
            let used = (2 << 30) + step * (4 << 30) / 10;
            let active = e.evaluate(&climbing(base + step * 60, used, 1 << 20), step * 60);
            if !active.is_empty() && fired.is_none() {
                fired = Some(active[0].clone());
            }
        }
        let fired = fired.expect("a 4 GiB climb never fired a 1 GiB trend rule");
        assert!(fired.value >= (1u64 << 30) as f64, "{fired:?}");
        assert!(fired.message.contains("GiB"), "bytes must read as bytes: {}", fired.message);
    }

    /// A rule about the machine must not name a process as though it were
    /// the cause. The empty query parses into the filter that matches
    /// everything, so the subject has to be gated on the rule actually being
    /// about processes rather than on the filter being non-empty.
    #[test]
    fn a_machine_trend_names_no_process_even_while_one_is_tracked() {
        // Two rules, so per-process series *are* being kept: the machine rule
        // still has to keep its own message to itself.
        let mut e = AlertEngine::new(vec![
            trend_rule("", (1 << 30) as f64, 600),
            series_rule("rss", "postgres", (1u64 << 40) as f64),
        ]);
        let base = 1_700_000_000;
        let mut fired = None;
        for step in 0..=10u64 {
            let used = (2 << 30) + step * (4 << 30) / 10;
            let snap = climbing(base + step * 60, used, step * (64 << 20));
            let active = e.evaluate(&snap, step * 60);
            if let Some(a) = active.iter().find(|a| a.name == "leak") {
                fired = Some(a.clone());
            }
        }
        let fired = fired.expect("the machine rule never fired");
        assert!(!fired.message.contains("postgres"), "it named a process: {}", fired.message);
        assert!(!fired.message.contains(" over "), "it named a window: {}", fired.message);
    }

    /// ...and a flat machine does not.
    #[test]
    fn a_flat_series_never_fires() {
        let mut e = AlertEngine::new(vec![trend_rule("", (1 << 30) as f64, 600)]);
        let base = 1_700_000_000;
        for step in 0..=10u64 {
            let active = e.evaluate(&climbing(base + step * 60, 2 << 30, 1 << 20), step * 60);
            assert!(active.is_empty(), "a flat series fired: {active:?}");
        }
    }

    /// Two samples a second apart are noise, not a trend.
    #[test]
    fn a_series_that_has_not_spanned_its_window_reports_nothing_yet() {
        let mut e = AlertEngine::new(vec![trend_rule("", 1024.0, 600)]);
        let base = 1_700_000_000;
        assert!(e.evaluate(&climbing(base, 1 << 30, 1 << 20), 0).is_empty());
        assert!(e.evaluate(&climbing(base + 1, 8 << 30, 1 << 20), 1).is_empty());
    }

    /// The point of a per-process rule is to name the process.
    #[test]
    fn a_process_rule_names_the_one_that_is_growing() {
        let mut e = AlertEngine::new(vec![trend_rule("postgres", (100 << 20) as f64, 600)]);
        let base = 1_700_000_000;
        let mut fired = None;
        for step in 0..=10u64 {
            let rss = (100 << 20) + step * (400 << 20) / 10;
            let active = e.evaluate(&climbing(base + step * 60, 2 << 30, rss), step * 60);
            if !active.is_empty() && fired.is_none() {
                fired = Some(active[0].clone());
            }
        }
        let fired = fired.expect("a 400 MiB RSS climb never fired");
        assert!(fired.message.contains("postgres"), "{}", fired.message);
    }

    /// A recycled PID is a different program; charting the two as one series
    /// is how a freshly started process looks like a leak.
    #[test]
    fn a_recycled_pid_starts_a_new_series() {
        let mut e = AlertEngine::new(vec![trend_rule("postgres", (1 << 20) as f64, 600)]);
        let base = 1_700_000_000;
        for step in 0..6u64 {
            e.evaluate(&climbing(base + step * 60, 2 << 30, 1 << 20), step * 60);
        }
        // Same PID, different start time, and holding a great deal more.
        let mut reborn = climbing(base + 600, 2 << 30, 4 << 30);
        reborn.procs[0].start_time_unix = 2;
        let active = e.evaluate(&reborn, 600);
        assert!(active.is_empty(), "a new process was reported as a leak: {active:?}");
    }

    /// Per-process series cost a map entry per process per sample, so they
    /// are only kept when a rule actually asks for them.
    #[test]
    fn processes_are_only_tracked_when_a_rule_needs_them() {
        let mut machine_only = AlertEngine::new(vec![trend_rule("", (1 << 30) as f64, 600)]);
        machine_only.evaluate(&climbing(1_700_000_000, 1 << 30, 1 << 20), 0);
        assert_eq!(machine_only.tracked_trends(), 0, "processes were tracked unasked");

        let mut per_proc = AlertEngine::new(vec![trend_rule("postgres", (1 << 30) as f64, 600)]);
        per_proc.evaluate(&climbing(1_700_000_000, 1 << 30, 1 << 20), 0);
        assert_eq!(per_proc.tracked_trends(), 1);
    }

    /// A machine that forks constantly must not turn a leak detector into a
    /// memory leak.
    #[test]
    fn the_number_of_tracked_processes_is_bounded() {
        let mut e = AlertEngine::new(vec![trend_rule("re:.", (1 << 30) as f64, 600)]);
        let mut snap = climbing(1_700_000_000, 1 << 30, 1 << 20);
        snap.procs = (0..MAX_TRACKED as u32 * 2)
            .map(|pid| ProcRow {
                pid,
                name: format!("p{pid}"),
                mem: 1 << 20,
                start_time_unix: 1,
                ..Default::default()
            })
            .collect();
        e.evaluate(&snap, 0);
        assert!(e.tracked_trends() <= MAX_TRACKED, "tracked {}", e.tracked_trends());
    }

    /// A process that exits takes its series with it: its leak is over.
    #[test]
    fn an_exited_process_is_forgotten() {
        let mut e = AlertEngine::new(vec![trend_rule("postgres", (1 << 30) as f64, 600)]);
        e.evaluate(&climbing(1_700_000_000, 1 << 30, 1 << 20), 0);
        assert_eq!(e.tracked_trends(), 1);

        let mut gone = climbing(1_700_000_060, 1 << 30, 0);
        gone.procs.clear();
        e.evaluate(&gone, 60);
        assert_eq!(e.tracked_trends(), 0);
    }

    /// `below` turns the same rule into "this is being freed", which is the
    /// shape of a cache being dropped or a service restarting.
    #[test]
    fn below_measures_the_biggest_fall() {
        let mut rule = trend_rule("", -(1i64 << 30) as f64, 600);
        rule.below = true;
        let mut e = AlertEngine::new(vec![rule]);
        let base = 1_700_000_000;
        let mut fired = false;
        for step in 0..=10u64 {
            let used = (8 << 30) - step * (4u64 << 30) / 10;
            fired |= !e.evaluate(&climbing(base + step * 60, used, 1 << 20), step * 60).is_empty();
        }
        assert!(fired, "a 4 GiB fall never fired a -1 GiB rule");
    }

    /// The disk question worth paging on, which a percentage cannot ask.
    #[test]
    fn a_filling_disk_is_measured_in_time_not_percent() {
        use crate::metrics::DiskRow;

        let mut rule = trend_rule("", 3600.0, 600);
        rule.kind = AlertKind::FillIn;
        rule.target = "/var".into();
        rule.below = true;
        let mut e = AlertEngine::new(vec![rule]);

        let base = 1_700_000_000;
        let mut fired = None;
        for step in 0..=10u64 {
            // 10 GB filesystem gaining 100 MB a minute: ~40 minutes left at
            // the end of the window, which is under the hour the rule wants.
            let used = (5u64 << 30) + step * (100 << 20);
            let snap = Snapshot {
                disks: vec![DiskRow {
                    mount: "/var".into(),
                    total: 10 << 30,
                    used,
                    ..Default::default()
                }],
                taken_at_unix: base + step * 60,
                ..Default::default()
            };
            let active = e.evaluate(&snap, step * 60);
            if !active.is_empty() && fired.is_none() {
                fired = Some(active[0].clone());
            }
        }
        let fired = fired.expect("a filesystem filling in under an hour never fired");
        assert!(fired.value > 0.0 && fired.value < 3600.0, "{fired:?}");
    }

    /// A disk that is not filling has no "when", and a rule that invented
    /// one would fire on every idle machine for ever.
    #[test]
    fn a_disk_that_is_not_filling_measures_nothing() {
        use crate::metrics::DiskRow;

        let mut rule = trend_rule("", 3600.0, 600);
        rule.kind = AlertKind::FillIn;
        rule.below = true;
        let mut e = AlertEngine::new(vec![rule]);
        let base = 1_700_000_000;
        for step in 0..=10u64 {
            let snap = Snapshot {
                disks: vec![DiskRow {
                    mount: "/".into(),
                    total: 10 << 30,
                    // Shrinking, then flat: neither has a time to full.
                    used: (5u64 << 30) - step * (1 << 20),
                    ..Default::default()
                }],
                taken_at_unix: base + step * 60,
                ..Default::default()
            };
            assert!(e.evaluate(&snap, step * 60).is_empty(), "a draining disk fired");
        }
    }

    /// A container at 98% of a 512 MB limit is invisible in a host memory
    /// gauge showing 30% used.
    #[test]
    fn a_cgroup_rule_measures_a_group_against_its_own_limit() {
        use crate::metrics::cgroup::CgroupStat;

        let mut rule = trend_rule("", 90.0, 600);
        rule.kind = AlertKind::Cgroup;
        rule.target = "api".into();
        let mut e = AlertEngine::new(vec![rule]);

        let snap = Snapshot {
            cgroups: vec![
                CgroupStat {
                    name: "api".into(),
                    mem_current: Some(500 << 20),
                    mem_max: Some(512 << 20),
                    ..Default::default()
                },
                CgroupStat {
                    name: "idle".into(),
                    mem_current: Some(1 << 20),
                    mem_max: Some(512 << 20),
                    ..Default::default()
                },
            ],
            // The host has plenty: that is the whole point.
            mem: crate::metrics::MemSample { total: 64 << 30, used: 8 << 30, ..Default::default() },
            taken_at_unix: 1_700_000_000,
            ..Default::default()
        };
        let active = e.evaluate(&snap, 0);
        assert_eq!(active.len(), 1, "{active:?}");
        assert!(active[0].value > 97.0, "{:?}", active[0]);
    }

    /// An untargeted rule watches whichever group is closest to its limit.
    #[test]
    fn an_untargeted_cgroup_rule_takes_the_worst_group() {
        use crate::metrics::cgroup::CgroupStat;

        let mut rule = trend_rule("", 90.0, 600);
        rule.kind = AlertKind::Cgroup;
        // The helper fills in a machine series; an untargeted cgroup rule
        // means "whichever group is worst".
        rule.target = String::new();
        let mut e = AlertEngine::new(vec![rule]);
        let snap = Snapshot {
            cgroups: vec![
                CgroupStat {
                    name: "quiet".into(),
                    mem_current: Some(1),
                    mem_max: Some(100),
                    ..Default::default()
                },
                CgroupStat {
                    name: "loud".into(),
                    mem_current: Some(99),
                    mem_max: Some(100),
                    ..Default::default()
                },
            ],
            taken_at_unix: 1_700_000_000,
            ..Default::default()
        };
        assert_eq!(e.evaluate(&snap, 0).len(), 1);
    }

    /// A group with no limit has no ratio, and a rule that invented one
    /// would fire on every unlimited unit on the machine.
    #[test]
    fn a_group_with_no_limit_measures_nothing() {
        use crate::metrics::cgroup::CgroupStat;

        let mut rule = trend_rule("", 1.0, 600);
        rule.kind = AlertKind::Cgroup;
        rule.target = String::new();
        let mut e = AlertEngine::new(vec![rule]);
        let snap = Snapshot {
            cgroups: vec![CgroupStat {
                name: "unlimited".into(),
                mem_current: Some(8 << 30),
                mem_max: None,
                ..Default::default()
            }],
            taken_at_unix: 1_700_000_000,
            ..Default::default()
        };
        assert!(e.evaluate(&snap, 0).is_empty());
    }

    /// Per-mount series are kept whether or not a rule asks, because the
    /// panel draws the ETA and nobody should have to write a rule for that.
    #[test]
    fn mounts_are_tracked_even_with_no_rules_at_all() {
        use crate::metrics::DiskRow;

        let mut e = AlertEngine::new(Vec::new());
        for step in 0..=8u64 {
            let snap = Snapshot {
                disks: vec![DiskRow {
                    mount: "/".into(),
                    total: 1000,
                    used: 100 + step * 50,
                    ..Default::default()
                }],
                taken_at_unix: 1_700_000_000 + step * 60,
                ..Default::default()
            };
            e.evaluate(&snap, step * 60);
        }
        let eta = e.trends().fill_eta("/", 1000, 500, DEFAULT_TREND_WINDOW);
        assert!(eta.is_some(), "no ETA without a rule");
    }

    #[test]
    fn a_byte_quantity_reads_as_bytes_and_keeps_its_sign() {
        assert_eq!(quantity(1024.0, "B"), "+1.0 KiB");
        assert_eq!(quantity(-1024.0, "B"), "-1.0 KiB");
        assert_eq!(quantity(90.0, "%"), "90.0%");
        // A rate keeps its denominator, and a growth figure its sign.
        assert_eq!(quantity(1024.0, "B/s"), "+1.0 KiB/s");
        assert_eq!(quantity(-2048.0, "B/s"), "-2.0 KiB/s");
        assert_eq!(quantity(20.0, "+%"), "+20.0%");
        assert_eq!(quantity(-20.0, "+%"), "-20.0%");
    }

    /// A rule that names a series to follow.
    fn series_rule(target: &str, query: &str, threshold: f64) -> AlertRule {
        AlertRule { target: target.into(), ..trend_rule(query, threshold, 600) }
    }

    /// One process whose CPU and IO rate climb while its RSS does not move.
    fn busy(at: u64, cpu: f32, io: f64) -> Snapshot {
        Snapshot {
            procs: vec![ProcRow {
                pid: 42,
                name: "postgres".into(),
                mem: 1 << 20,
                cpu,
                read_bps: io,
                start_time_unix: 1,
                ..Default::default()
            }],
            taken_at_unix: at,
            ..Default::default()
        }
    }

    /// The whole point of the addition: RSS is flat, so an `rss` trend rule
    /// is silent, and the thing that is actually running away is caught only
    /// by a rule that names the series it is running away in.
    #[test]
    fn a_climbing_io_rate_fires_a_rule_that_asks_for_io_and_not_one_that_asks_for_rss() {
        let threshold = (10 << 20) as f64; // 10 MiB/s of growth
        let mut io_rule = AlertEngine::new(vec![series_rule("io", "postgres", threshold)]);
        let mut rss_rule = AlertEngine::new(vec![series_rule("rss", "postgres", threshold)]);

        let base = 1_700_000_000;
        let mut io_fired = None;
        for step in 0..=10u64 {
            // From nothing to 40 MiB/s over ten minutes.
            let snap = busy(base + step * 60, 1.0, (step * (40 << 20) / 10) as f64);
            let active = io_rule.evaluate(&snap, step * 60);
            if !active.is_empty() && io_fired.is_none() {
                io_fired = Some(active[0].clone());
            }
            assert!(rss_rule.evaluate(&snap, step * 60).is_empty(), "flat RSS fired an rss rule");
        }
        let fired = io_fired.expect("a 40 MiB/s climb never fired a 10 MiB/s io trend rule");
        assert!(fired.value >= threshold, "{fired:?}");
        assert!(fired.message.contains("iB/s"), "a rate must read as one: {}", fired.message);
        assert!(fired.message.contains("postgres"), "{}", fired.message);
    }

    /// CPU is kept in hundredths of a percent, so the threshold is read in
    /// whole percentage points on the way back out.
    #[test]
    fn a_cpu_trend_is_measured_in_percentage_points() {
        let mut e = AlertEngine::new(vec![series_rule("cpu", "postgres", 20.0)]);
        let base = 1_700_000_000;
        let mut fired = None;
        for step in 0..=10u64 {
            // 5% to 55%: fifty points of drift that no `cpu` threshold at 90
            // would ever catch.
            let snap = busy(base + step * 60, 5.0 + step as f32 * 5.0, 0.0);
            let active = e.evaluate(&snap, step * 60);
            if !active.is_empty() && fired.is_none() {
                fired = Some(active[0].clone());
            }
        }
        let fired = fired.expect("a fifty-point climb never fired a twenty-point rule");
        assert!((20.0..=60.0).contains(&fired.value), "read in the wrong unit: {fired:?}");
        assert!(fired.message.contains('%'), "{}", fired.message);
        assert!(fired.message.contains('+'), "growth needs its sign: {}", fired.message);
    }

    /// Only the axes some rule names are kept: three series per process for a
    /// question nobody asked is the cost this gate exists to avoid.
    #[test]
    fn only_the_series_a_rule_names_are_tracked() {
        let axes = |rules: Vec<AlertRule>| {
            let mut e = AlertEngine::new(rules);
            e.evaluate(&busy(1_700_000_000, 1.0, 1.0), 0);
            e.tracked_axes()
        };
        assert_eq!(axes(vec![]), ProcAxes::default());
        assert_eq!(
            axes(vec![series_rule("io", "pg", 1.0)]),
            ProcAxes::default().with(TrendSeries::Io)
        );
        assert_eq!(
            axes(vec![series_rule("", "pg", 1.0)]),
            ProcAxes::default().with(TrendSeries::Rss),
            "an unnamed series is still resident memory"
        );
        assert_eq!(
            axes(vec![series_rule("io", "pg", 1.0), series_rule("cpu", "pg", 1.0)]),
            ProcAxes::default().with(TrendSeries::Io).with(TrendSeries::Cpu)
        );
        // A machine trend needs no per-process series at all.
        assert_eq!(axes(vec![trend_rule("", 1.0, 600)]), ProcAxes::default());
    }

    /// A target that names no series measures nothing rather than quietly
    /// measuring RSS and reporting a number about something else.
    #[test]
    fn a_rule_naming_a_series_that_does_not_exist_is_inert() {
        let mut e = AlertEngine::new(vec![series_rule("ioo", "postgres", 1.0)]);
        let base = 1_700_000_000;
        for step in 0..=10u64 {
            let snap = busy(base + step * 60, 5.0 + step as f32 * 5.0, (step << 20) as f64);
            assert!(e.evaluate(&snap, step * 60).is_empty(), "a misspelled series fired");
        }
        assert_eq!(e.tracked_axes(), ProcAxes::default(), "it should not even be sampled");
    }

    #[test]
    fn a_trend_target_splits_into_a_series_and_a_query() {
        assert_eq!(split_trend_target("postgres"), (TrendSeries::Rss, "postgres"));
        assert_eq!(split_trend_target("io:postgres"), (TrendSeries::Io, "postgres"));
        assert_eq!(split_trend_target("cpu:user:pg"), (TrendSeries::Cpu, "user:pg"));
        // A query whose first segment is not a series is left whole.
        assert_eq!(split_trend_target("user:pg"), (TrendSeries::Rss, "user:pg"));
        assert_eq!(
            split_trend_target("re:^chrom(e|ium)$"),
            (TrendSeries::Rss, "re:^chrom(e|ium)$")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_that_renames_everything_each_frame_cannot_start_hooks_without_end() {
        use crate::metrics::probe::{Outcome, Probe};
        let mut e = AlertEngine::new(vec![AlertRule {
            name: "down".into(),
            kind: AlertKind::Probe,
            threshold: 1.0,
            below: true,
            each: true,
            command: "true".into(),
            command_clear: "true".into(),
            ..Default::default()
        }]);
        let (mut calls, mut notes) = (0, 0);
        for second in 0..60 {
            let probes = (0..64)
                .map(|n| Probe {
                    name: format!("p{second}-{n}"),
                    outcome: Outcome::Refused,
                    at_unix: Some(1),
                    ..Default::default()
                })
                .collect();
            e.evaluate(&Snapshot { probes, ..Default::default() }, 1000 + second);
            calls += e.take_commands().len();
            notes += e.take_notes().iter().filter(|n| n.contains("more to say")).count();
        }
        assert!((200..=220).contains(&calls), "{calls}");
        assert_eq!(notes, 1, "it is said once");
    }

    /// The command lines a pass wants run, which is what these assertions
    /// have always been about; the context around them has its own tests.
    fn commands_of(e: &mut AlertEngine) -> Vec<String> {
        e.take_commands().into_iter().map(|c| c.command).collect()
    }
    use crate::metrics::cgroup::CgroupStat;
    use crate::metrics::{CpuSample, DiskRow, MemSample, ProcRow, Sensor};

    fn rule(name: &str, kind: AlertKind, threshold: f64, for_secs: u64) -> AlertRule {
        AlertRule {
            name: name.into(),
            kind,
            threshold,
            hysteresis: 0.0,
            for_secs,
            over_secs: 0,
            below: false,
            target: String::new(),
            query: String::new(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        }
    }

    fn snap_cpu(pct: f32) -> Snapshot {
        Snapshot { cpu: CpuSample { per_core: vec![pct], freq_mhz: vec![] }, ..Default::default() }
    }

    #[test]
    fn hysteresis_holds_firing_state_until_recovery_and_hooks_run_once() {
        for below in [false, true] {
            let mut r = rule("margin", AlertKind::Cpu, 50.0, 2);
            r.below = below;
            r.hysteresis = 10.0;
            r.command = "fire".into();
            r.command_clear = "clear".into();
            let mut engine = AlertEngine::new(vec![r]);
            let firing = if below { 40.0 } else { 60.0 };
            let margin = if below { 55.0 } else { 45.0 };
            let recovered = if below { 60.0 } else { 39.0 };
            assert!(engine.evaluate(&snap_cpu(firing), 0).is_empty());
            // The margin applies only after firing, not during the hold.
            assert!(engine.evaluate(&snap_cpu(margin), 1).is_empty());
            assert!(engine.evaluate(&snap_cpu(firing), 2).is_empty());
            assert_eq!(engine.evaluate(&snap_cpu(firing), 4).len(), 1);
            assert_eq!(commands_of(&mut engine), vec!["fire"]);
            for t in 5..10 {
                let active = engine.evaluate(&snap_cpu(margin), t);
                assert_eq!(active.len(), 1);
                assert!(active[0].message.contains("recovery"));
            }
            assert!(commands_of(&mut engine).is_empty());
            assert!(engine.evaluate(&snap_cpu(recovered), 10).is_empty());
            assert_eq!(commands_of(&mut engine), vec!["clear"]);
            assert!(engine.evaluate(&snap_cpu(margin), 11).is_empty());
        }
    }

    #[test]
    fn hysteresis_recovery_boundaries_keep_the_original_comparison_semantics() {
        let mut r = rule("margin", AlertKind::Cpu, 50.0, 0);
        r.hysteresis = 10.0;
        let mut e = AlertEngine::new(vec![r.clone()]);
        e.evaluate(&snap_cpu(50.0), 0);
        assert_eq!(e.evaluate(&snap_cpu(40.0), 1).len(), 1);
        assert!(e.evaluate(&snap_cpu(39.9), 2).is_empty());
        r.below = true;
        let mut e = crate::alerts::AlertEngine::new(vec![r]);
        e.evaluate(&snap_cpu(49.0), 0);
        assert_eq!(e.evaluate(&snap_cpu(59.9), 1).len(), 1);
        assert!(e.evaluate(&snap_cpu(60.0), 2).is_empty());
    }

    #[test]
    fn every_kind_is_in_the_list_and_spells_itself_the_way_serde_does() {
        // `ALL_ALERT_KINDS` is what the doc tests check the README and man page
        // against, so a kind missing from it would take the docs with it.
        for kind in ALL_ALERT_KINDS {
            let rule = AlertRule { kind, ..rule("x", kind, 0.0, 0) };
            let toml = toml::to_string(&rule).unwrap();
            assert!(
                toml.contains(&format!("kind = \"{}\"", kind.key_name())),
                "{kind:?} serialises as something other than {}",
                kind.key_name()
            );
        }
        let mut names: Vec<&str> = ALL_ALERT_KINDS.iter().map(|k| k.key_name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "two kinds share a spelling");
    }

    /// Every rule needs a series whether or not it is firing, and the value
    /// has to be measured now rather than remembered from the last crossing —
    /// otherwise a rule that recovered would export the number that tripped it
    /// for ever.
    #[test]
    fn rule_states_report_what_is_true_now_not_what_was_true_when_it_fired() {
        let mut e = AlertEngine::new(vec![rule("cpu", AlertKind::Cpu, 90.0, 0)]);
        let hot = snap_cpu(95.0);
        e.evaluate(&hot, 100);

        let states = e.states(&hot);
        assert_eq!(states.len(), 1);
        assert!(states[0].active);
        assert_eq!(states[0].value, Some(95.0));
        assert_eq!(states[0].threshold, 90.0);
        assert_eq!(states[0].kind, AlertKind::Cpu);

        // It recovers; the exported value follows the machine, not the rule.
        let cool = snap_cpu(3.0);
        e.evaluate(&cool, 200);
        let states = e.states(&cool);
        assert!(!states[0].active);
        assert_eq!(states[0].value, Some(3.0));
    }

    #[test]
    fn a_rule_measuring_something_this_machine_lacks_reports_no_value() {
        // A `gpu` rule on a machine with no GPU. Reporting 0 would read as an
        // idle GPU, which is a different claim from "there isn't one".
        let e = AlertEngine::new(vec![rule("gpu", AlertKind::Gpu, 90.0, 0)]);
        let states = e.states(&Snapshot::default());
        assert_eq!(states[0].value, None);
        assert!(!states[0].active);
    }

    #[test]
    fn every_rule_gets_a_state_even_the_ones_that_never_fire() {
        let e = AlertEngine::new(vec![
            rule("a", AlertKind::Cpu, 90.0, 0),
            rule("b", AlertKind::Mem, 90.0, 0),
            rule("c", AlertKind::Swap, 90.0, 0),
        ]);
        assert_eq!(e.states(&Snapshot::default()).len(), 3);
        assert!(AlertEngine::new(Vec::new()).states(&Snapshot::default()).is_empty());
    }

    #[test]
    fn a_rule_waits_out_its_hold_time_before_firing() {
        let mut e = AlertEngine::new(vec![rule("cpu", AlertKind::Cpu, 90.0, 30)]);
        let hot = snap_cpu(95.0);
        assert!(e.evaluate(&hot, 100).is_empty(), "must not fire on the first frame");
        assert!(e.evaluate(&hot, 120).is_empty(), "still inside the hold window");
        assert_eq!(e.evaluate(&hot, 130).len(), 1, "fires once the hold elapses");
    }

    #[test]
    fn dropping_below_threshold_resets_the_hold_timer() {
        let mut e = AlertEngine::new(vec![rule("cpu", AlertKind::Cpu, 90.0, 30)]);
        e.evaluate(&snap_cpu(95.0), 100);
        e.evaluate(&snap_cpu(10.0), 110);
        assert!(e.evaluate(&snap_cpu(95.0), 130).is_empty(), "the clock restarted at 110");
        assert_eq!(e.evaluate(&snap_cpu(95.0), 165).len(), 1);
    }

    #[test]
    fn a_zero_hold_rule_fires_immediately() {
        let mut e = AlertEngine::new(vec![rule("cpu", AlertKind::Cpu, 90.0, 0)]);
        assert_eq!(e.evaluate(&snap_cpu(91.0), 0).len(), 1);
    }

    #[test]
    fn the_command_hook_runs_once_per_activation() {
        let mut r = rule("cpu", AlertKind::Cpu, 90.0, 0);
        r.command = "notify-send hot".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);

        e.evaluate(&snap_cpu(95.0), 0);
        assert_eq!(commands_of(&mut e), vec!["notify-send hot"]);
        e.evaluate(&snap_cpu(95.0), 1);
        assert!(e.take_commands().is_empty(), "must not re-fire while still active");

        e.evaluate(&snap_cpu(5.0), 2);
        e.evaluate(&snap_cpu(95.0), 3);
        assert_eq!(e.take_commands().len(), 1, "re-arms after recovering");
    }

    #[test]
    fn disk_rules_can_target_a_single_mount() {
        let snap = Snapshot {
            disks: vec![
                DiskRow { mount: "/".into(), total: 100, used: 50, ..Default::default() },
                DiskRow { mount: "/boot".into(), total: 100, used: 99, ..Default::default() },
            ],
            ..Default::default()
        };
        let mut all = AlertEngine::new(vec![rule("disk", AlertKind::Disk, 95.0, 0)]);
        assert_eq!(all.evaluate(&snap, 0).len(), 1, "worst mount trips an untargeted rule");

        let mut targeted = AlertEngine::new(vec![AlertRule {
            target: "/".into(),
            ..rule("root", AlertKind::Disk, 95.0, 0)
        }]);
        assert!(targeted.evaluate(&snap, 0).is_empty());
    }

    #[test]
    fn temperature_rules_read_degrees_not_percent() {
        let snap = Snapshot {
            sensors: vec![
                Sensor { label: "coretemp Core 0".into(), temp: 95.0, critical: Some(110.0) },
                Sensor { label: "nvme x".into(), temp: 40.0, critical: None },
            ],
            ..Default::default()
        };
        let mut e = AlertEngine::new(vec![AlertRule {
            target: "coretemp".into(),
            ..rule("hot-cpu", AlertKind::Temp, 90.0, 0)
        }]);
        let active = e.evaluate(&snap, 0);
        assert_eq!(active.len(), 1);
        assert!(active[0].message.contains("°C"), "{}", active[0].message);
    }

    #[test]
    fn rules_with_nothing_to_measure_are_skipped_silently() {
        let mut e = AlertEngine::new(vec![rule("disk", AlertKind::Disk, 1.0, 0)]);
        assert!(e.evaluate(&Snapshot::default(), 0).is_empty());
    }

    #[test]
    fn a_below_rule_fires_when_the_thing_it_watches_stops() {
        // The condition anyone actually wants paging on: nginx is *gone*.
        let mut r = rule("nginx-down", AlertKind::Proc, 1.0, 0);
        r.below = true;
        r.query = "nginx".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);

        let running = Snapshot {
            procs: vec![ProcRow { pid: 1, name: "nginx".into(), ..Default::default() }],
            ..Default::default()
        };
        assert!(e.evaluate(&running, 0).is_empty(), "one nginx is not fewer than one");

        let gone = Snapshot {
            procs: vec![ProcRow { pid: 2, name: "sshd".into(), ..Default::default() }],
            ..Default::default()
        };
        let active = e.evaluate(&gone, 1);
        assert_eq!(active.len(), 1);
        assert!(active[0].message.contains('<'), "reads as <: {}", active[0].message);

        // ...and it recovers when the process comes back.
        assert!(e.evaluate(&running, 2).is_empty());
    }

    #[test]
    fn a_proc_rule_counts_what_its_query_matches() {
        let mut r = rule("too-many-workers", AlertKind::Proc, 3.0, 0);
        r.query = "user:app cpu>1".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);
        let worker = |pid: u32, cpu: f32, user: &str| ProcRow {
            pid,
            name: "worker".into(),
            cpu,
            user: Some(user.into()),
            ..Default::default()
        };
        let snap = Snapshot {
            procs: vec![
                worker(1, 5.0, "app"),
                worker(2, 5.0, "app"),
                worker(3, 0.1, "app"),
                worker(4, 9.0, "root"),
            ],
            ..Default::default()
        };
        assert!(e.evaluate(&snap, 0).is_empty(), "two match, the threshold is three");

        let mut busier = snap.clone();
        busier.procs.push(worker(5, 5.0, "app"));
        busier.procs.push(worker(6, 5.0, "app"));
        assert_eq!(e.evaluate(&busier, 1).len(), 1);
    }

    #[test]
    fn a_proc_rule_counts_processes_not_their_threads() {
        // Found on a real host: one dockerd with a dozen threads satisfied
        // `proc:dockerd>=2`, because Linux lists every thread as a task.
        let mut r = rule("two-dockerds", AlertKind::Proc, 2.0, 0);
        r.query = "dockerd".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);
        let task = |pid: u32, threads: Option<usize>| ProcRow {
            pid,
            name: "dockerd".into(),
            threads,
            ..Default::default()
        };
        let snap = Snapshot {
            procs: vec![task(10, Some(3)), task(11, None), task(12, None)],
            ..Default::default()
        };
        assert!(e.evaluate(&snap, 0).is_empty(), "one process and two of its threads");

        let mut two = snap.clone();
        two.procs.push(task(20, Some(1)));
        assert_eq!(e.evaluate(&two, 1).len(), 1);
    }

    #[test]
    fn a_proc_rule_whose_query_is_broken_stays_inert() {
        // Counting zero instead would make every `below` rule fire for ever
        // on a typo, with the hook command going off each time.
        let mut r = rule("typo", AlertKind::Proc, 1.0, 0);
        r.below = true;
        r.query = "re:[unclosed".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);
        assert!(e.evaluate(&Snapshot::default(), 0).is_empty());
        assert!(e.take_commands().is_empty());
    }

    #[test]
    fn two_rules_sharing_a_name_no_longer_clear_each_others_state() {
        // Keyed by name, the pair below shared one `fired` flag: each refresh
        // the second rule cleared what the first had just set, so the hook
        // re-spawned on every single sample for as long as the condition held.
        let mut over = rule("cpu", AlertKind::Cpu, 90.0, 0);
        over.command = "page".into();
        let mut under = rule("cpu", AlertKind::Cpu, 10.0, 0);
        under.below = true;
        let mut e = AlertEngine::new(vec![over, under]);

        assert_eq!(e.evaluate(&snap_cpu(95.0), 0).len(), 1);
        assert_eq!(commands_of(&mut e), vec!["page"]);
        for t in 1..5 {
            e.evaluate(&snap_cpu(95.0), t);
            assert!(e.take_commands().is_empty(), "re-fired at t={t}");
        }
    }

    #[test]
    fn pressure_rules_name_a_resource_and_a_line() {
        use crate::metrics::psi::{Pressure, PressureLine, PsiSample};
        let line = |avg10: f64| PressureLine { avg10, ..Default::default() };
        let snap = Snapshot {
            psi: PsiSample {
                cpu: Some(Pressure { some: line(4.0), full: None }),
                memory: Some(Pressure { some: line(30.0), full: Some(line(12.0)) }),
                io: Some(Pressure { some: line(8.0), full: Some(line(1.0)) }),
            },
            ..Default::default()
        };

        let fires = |target: &str, threshold: f64| {
            let mut r = rule("psi", AlertKind::Psi, threshold, 0);
            r.target = target.into();
            !AlertEngine::new(vec![r]).evaluate(&snap, 0).is_empty()
        };
        assert!(fires("", 25.0), "an untargeted rule takes the worst of the three");
        assert!(fires("mem", 25.0));
        assert!(!fires("io", 25.0));
        assert!(fires("memory.full", 10.0), "the full line is a different number");
        assert!(!fires("mem.full", 25.0), "...and 12 is not 30");
        // CPU publishes no `full` line on most kernels: report nothing rather
        // than falling back to `some`, which measures something else.
        assert!(!fires("cpu.full", 0.0));
        assert!(!fires("nonsense", 0.0));
    }

    #[test]
    fn a_cputime_rule_sees_steal_that_the_busy_percentage_hides() {
        use crate::metrics::CpuModes;
        // 8% busy by the gauge, and a third of the machine handed elsewhere.
        let snap = Snapshot {
            cpu: CpuSample { per_core: vec![8.0], freq_mhz: vec![] },
            cpu_time: Some(CpuModes {
                user: 6.0,
                system: 2.0,
                steal: 33.0,
                iowait: 4.0,
                idle: 55.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let fires = |target: &str, threshold: f64| {
            let mut r = rule("st", AlertKind::Cputime, threshold, 0);
            r.target = target.into();
            !AlertEngine::new(vec![r]).evaluate(&snap, 0).is_empty()
        };
        assert!(fires("steal", 20.0));
        assert!(!fires("iowait", 20.0));
        assert!(fires("", 40.0), "untargeted is everything but idle: 45%");
        assert!(
            AlertEngine::new(vec![rule("c", AlertKind::Cpu, 20.0, 0)])
                .evaluate(&snap, 0)
                .is_empty(),
            "the busy gauge reads 8% and sees none of it"
        );
        // Not measured is not zero: a `below` rule must not fire on it.
        let mut below = rule("st", AlertKind::Cputime, 50.0, 0);
        below.target = "idle".into();
        below.below = true;
        assert!(AlertEngine::new(vec![below]).evaluate(&Snapshot::default(), 0).is_empty());
    }

    #[test]
    fn a_throttle_rule_finds_a_container_by_name_or_takes_the_worst() {
        let snap = Snapshot {
            cgroups: vec![
                CgroupStat {
                    name: "3f9a1c2b4d5e".into(),
                    container: true,
                    container_name: Some("api".into()),
                    throttled_ratio: Some(0.35),
                    ..Default::default()
                },
                CgroupStat {
                    name: "db.service".into(),
                    throttled_ratio: Some(0.02),
                    ..Default::default()
                },
                // No quota: no ratio, which must not read as "never throttled"
                // and pull a `below` rule into firing.
                CgroupStat { name: "cron.service".into(), ..Default::default() },
            ],
            ..Default::default()
        };
        let fires = |target: &str, threshold: f64, below: bool| {
            let mut r = rule("t", AlertKind::Throttle, threshold, 0);
            r.target = target.into();
            r.below = below;
            !AlertEngine::new(vec![r]).evaluate(&snap, 0).is_empty()
        };
        assert!(fires("", 25.0, false), "the worst group is 35%");
        assert!(fires("api", 25.0, false), "by container name");
        assert!(fires("3f9a1c2b4d5e", 25.0, false), "by id");
        assert!(!fires("db.service", 25.0, false));
        assert!(!fires("cron.service", 1.0, true));
    }

    #[test]
    fn an_oomkill_rule_counts_kills_in_its_window_and_then_clears() {
        let at = |t: u64, host: u64, api: u64| Snapshot {
            taken_at_unix: 1_000 + t,
            vm: Some(crate::metrics::VmActivity { oom_kills: Some(host), ..Default::default() }),
            cgroups: vec![CgroupStat {
                name: "3f9a1c2b4d5e".into(),
                container: true,
                container_name: Some("api".into()),
                oom_kills: Some(api),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut host = rule("host-oom", AlertKind::OomKill, 1.0, 0);
        host.over_secs = 60;
        let mut api = rule("api-oom", AlertKind::OomKill, 1.0, 0);
        api.target = "api".into();
        api.over_secs = 60;
        let mut e = AlertEngine::new(vec![host, api]);
        // Kills from before crabmon started are history, not an alert.
        assert!(e.evaluate(&at(0, 14, 2), 0).is_empty());
        assert!(e.evaluate(&at(10, 14, 2), 10).is_empty());
        // One kill inside the container, which the host counter also sees.
        let firing = e.evaluate(&at(20, 15, 3), 20);
        assert_eq!(firing.len(), 2, "{firing:?}");
        // Still inside the window.
        assert_eq!(e.evaluate(&at(50, 15, 3), 50).len(), 2);
        // Past it: cleared.
        assert!(e.evaluate(&at(100, 15, 3), 100).is_empty());
    }

    #[test]
    fn a_tcp_rule_reads_the_figure_its_target_names() {
        let snap = Snapshot {
            tcp: Some(crate::metrics::TcpHealth {
                retrans_percent: Some(4.0),
                listen_drops_ps: Some(12.0),
                close_wait: Some(900),
                ..Default::default()
            }),
            ..Default::default()
        };
        let fires = |target: &str, threshold: f64| {
            let mut r = rule("tcp", AlertKind::Tcp, threshold, 0);
            r.target = target.into();
            !AlertEngine::new(vec![r]).evaluate(&snap, 0).is_empty()
        };
        assert!(fires("", 2.0), "untargeted is retransmits");
        assert!(fires("listendrops", 1.0));
        assert!(fires("closewait", 500.0));
        assert!(!fires("resets", 1.0));
        assert!(
            AlertEngine::new(vec![rule("t", AlertKind::Tcp, 0.0, 0)])
                .evaluate(&Snapshot::default(), 0)
                .is_empty(),
            "not measured is not zero"
        );
    }

    #[test]
    fn a_storage_rule_fires_on_a_lost_mirror_and_not_on_a_routine_check() {
        use crate::metrics::storage::parse_mdstat;
        let degraded = Snapshot {
            storage: parse_mdstat("md0 : active raid1 sda1[0]\n      1000 blocks [2/1] [U_]\n"),
            ..Default::default()
        };
        let checking = Snapshot {
            storage: parse_mdstat(
                "md0 : active raid1 sdb1[1] sda1[0]\n      1000 blocks [2/2] [UU]\n      [==>...]  check = 5.0% (1/2) finish=1min\n",
            ),
            ..Default::default()
        };
        let fires = |snap: &Snapshot, target: &str| {
            let mut r = rule("raid", AlertKind::Storage, 1.0, 0);
            r.target = target.into();
            !AlertEngine::new(vec![r]).evaluate(snap, 0).is_empty()
        };
        assert!(fires(&degraded, ""));
        assert!(fires(&degraded, "md0"));
        assert!(!fires(&degraded, "md1"));
        assert!(!fires(&checking, ""), "a scrub of a whole array is upkeep");
    }

    /// Found on a real host: the page said `disk-health 1 ≥ 1` and nothing
    /// about which disk.
    #[test]
    fn a_storage_alert_names_the_disk_or_array_and_its_reasons() {
        use crate::metrics::storage::{ArrayState, StorageArray, parse_mdstat};
        let mut storage =
            parse_mdstat("md0 : active raid1 sda1[0]\n      1000 blocks [2/1] [U_]\n");
        storage.push(StorageArray {
            kind: "smart".into(),
            name: "sdz".into(),
            state: ArrayState::Degraded,
            detail: "8 reallocated 38°C wear 3%".into(),
            ..Default::default()
        });
        let snap = Snapshot { storage, ..Default::default() };
        let active =
            AlertEngine::new(vec![rule("disks", AlertKind::Storage, 1.0, 0)]).evaluate(&snap, 0);
        assert_eq!(active.len(), 1);
        assert!(
            active[0].message.ends_with("(md0 degraded, sdz degraded 8 reallocated)"),
            "{}",
            active[0].message
        );
    }

    #[test]
    fn a_vm_rule_fires_on_swap_traffic_not_swap_held() {
        use crate::metrics::VmActivity;
        let mut snap = Snapshot {
            mem: MemSample { swap_total: 1 << 30, swap_used: 900 << 20, ..Default::default() },
            vm: Some(VmActivity::default()),
            ..Default::default()
        };
        let mut r = rule("thrash", AlertKind::Vm, (1 << 20) as f64, 0);
        r.target = "swapin".into();
        assert!(AlertEngine::new(vec![r.clone()]).evaluate(&snap, 0).is_empty());
        snap.vm = Some(VmActivity { swap_in_bps: (8 << 20) as f64, ..Default::default() });
        assert!(!AlertEngine::new(vec![r]).evaluate(&snap, 0).is_empty());
        let mut f = rule("faults", AlertKind::Vm, 100.0, 0);
        f.target = "majfault".into();
        assert!(AlertEngine::new(vec![f]).evaluate(&snap, 0).is_empty());
    }

    #[test]
    fn an_io_rule_fires_on_a_saturated_device_not_a_full_one() {
        // The disk is 10% full and pinned. A capacity rule sees nothing.
        let snap = Snapshot {
            disks: vec![
                DiskRow {
                    mount: "/".into(),
                    kernel_name: "dm-0".into(),
                    total: 100,
                    used: 10,
                    util: Some(0.97),
                    ..Default::default()
                },
                DiskRow {
                    mount: "/boot".into(),
                    kernel_name: "sda1".into(),
                    total: 100,
                    used: 10,
                    util: Some(0.01),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut capacity = AlertEngine::new(vec![rule("full", AlertKind::Disk, 90.0, 0)]);
        assert!(capacity.evaluate(&snap, 0).is_empty());

        let mut busy = AlertEngine::new(vec![rule("busy", AlertKind::Io, 90.0, 0)]);
        assert_eq!(busy.evaluate(&snap, 0).len(), 1, "the busiest device trips it");

        let mut targeted = AlertEngine::new(vec![AlertRule {
            target: "/boot".into(),
            ..rule("boot", AlertKind::Io, 90.0, 0)
        }]);
        assert!(targeted.evaluate(&snap, 0).is_empty());
    }

    #[test]
    fn a_net_rule_measures_bytes_per_second_and_skips_virtual_interfaces() {
        use crate::metrics::NetIface;
        let snap = Snapshot {
            nets: vec![
                NetIface { name: "eth0".into(), rx_bps: 60e6, tx_bps: 10e6, ..Default::default() },
                NetIface {
                    name: "wg0".into(),
                    rx_bps: 55e6,
                    tx_bps: 9e6,
                    virtual_iface: true,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        // 70 MB/s on the wire. Counting the tunnel too would report 134 and
        // trip a rule set just above the link's real capacity.
        let mut e = AlertEngine::new(vec![rule("saturated", AlertKind::Net, 100e6, 0)]);
        assert!(e.evaluate(&snap, 0).is_empty());

        let mut lower = AlertEngine::new(vec![rule("busy", AlertKind::Net, 50e6, 0)]);
        let active = lower.evaluate(&snap, 0);
        assert_eq!(active.len(), 1);
        assert!(active[0].message.contains("B/s"), "{}", active[0].message);
    }

    #[test]
    fn cached_sweeps_neither_trigger_nor_clear_alerts() {
        let mut r = rule("fds", AlertKind::Fd, 80.0, 1);
        r.command = "fire".into();
        let mut engine = AlertEngine::new(vec![r]);
        let mut snap = Snapshot {
            procs: vec![ProcRow { fds: Some(90), fd_limit: Some(100), ..Default::default() }],
            ..Default::default()
        };
        assert!(engine.evaluate(&snap, 0).is_empty());
        snap.fds_age_ms = Some(2000);
        assert!(engine.evaluate(&snap, 2).is_empty());
        assert_eq!(engine.states(&snap)[0].value, None);
        snap.fds_age_ms = Some(0);
        assert_eq!(engine.evaluate(&snap, 3).len(), 1);
        assert_eq!(commands_of(&mut engine), ["fire"]);
        snap.procs[0].fds = Some(0);
        snap.fds_age_ms = Some(100);
        assert_eq!(engine.evaluate(&snap, 4).len(), 1);
        assert!(commands_of(&mut engine).is_empty());
        snap.fds_age_ms = Some(0);
        assert!(engine.evaluate(&snap, 5).is_empty());
    }

    #[test]
    fn cached_memory_filters_do_not_count_as_observations() {
        for query in ["pss>1", "uss>1", "swap>1"] {
            let mut r = rule("memory", AlertKind::Proc, 1., 0);
            r.query = query.into();
            let mut engine = AlertEngine::new(vec![r]);
            let mut snap = Snapshot {
                pss_age_ms: Some(10),
                procs: vec![ProcRow {
                    pss: Some(10),
                    uss: Some(10),
                    swap: Some(10),
                    ..Default::default()
                }],
                ..Default::default()
            };
            assert!(engine.evaluate(&snap, 0).is_empty());
            snap.pss_age_ms = Some(0);
            assert_eq!(engine.evaluate(&snap, 1).len(), 1);
        }
    }

    #[test]
    fn an_fd_rule_measures_each_process_against_its_own_limit() {
        // 4000 descriptors against a million is nothing; 1000 against 1024 is
        // a daemon about to start failing every accept().
        let snap = Snapshot {
            procs: vec![
                ProcRow {
                    pid: 1,
                    name: "envoy".into(),
                    fds: Some(4_000),
                    fd_limit: Some(1_048_576),
                    ..Default::default()
                },
                ProcRow {
                    pid: 2,
                    name: "api".into(),
                    fds: Some(1_000),
                    fd_limit: Some(1_024),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut e = AlertEngine::new(vec![rule("fds", AlertKind::Fd, 90.0, 0)]);
        assert_eq!(e.evaluate(&snap, 0).len(), 1);

        let mut targeted = AlertEngine::new(vec![AlertRule {
            target: "envoy".into(),
            ..rule("envoy-fds", AlertKind::Fd, 90.0, 0)
        }]);
        assert!(targeted.evaluate(&snap, 0).is_empty());

        // With `[procs] fds` off nothing reports a count, and a rule with
        // nothing to measure is skipped rather than reading as 0%.
        let blind = Snapshot {
            procs: vec![ProcRow { pid: 1, name: "api".into(), ..Default::default() }],
            ..Default::default()
        };
        let mut none = AlertEngine::new(vec![rule("fds", AlertKind::Fd, 0.0, 0)]);
        assert!(none.evaluate(&blind, 0).is_empty());
    }

    #[test]
    fn memory_and_swap_rules_read_percentages() {
        let snap = Snapshot {
            mem: MemSample {
                total: 100,
                used: 96,
                swap_total: 100,
                swap_used: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut e = AlertEngine::new(vec![
            rule("mem", AlertKind::Mem, 95.0, 0),
            rule("swap", AlertKind::Swap, 50.0, 0),
        ]);
        let active = e.evaluate(&snap, 0);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].name, "mem");
    }
}

#[cfg(test)]
mod hook_number_tests {
    use super::hook_number;

    /// A hook that echoes the value into a message must not print seventeen
    /// digits of an `f32` percentage, and must still be parseable.
    #[test]
    fn a_measurement_is_quoted_without_inventing_precision() {
        assert_eq!(hook_number(23.076923370361328), "23.077");
        assert_eq!(hook_number(0.0), "0");
        assert_eq!(hook_number(90.0), "90");
        // Bytes are whole, and stay whole rather than gaining a decimal tail.
        assert_eq!(hook_number(412_013_312.0), "412013312");
        assert_eq!(hook_number(-2048.0), "-2048");
        // ...and everything it prints parses back as a number.
        for v in [23.076923370361328f64, 0.0, 90.0, 412_013_312.0, -2048.0, 0.5] {
            assert!(hook_number(v).parse::<f64>().is_ok(), "{v}");
        }
    }

    /// Found on a real host: the recovery of a unit alert said only
    /// "recovered", because the reset unit had already left the snapshot.
    #[test]
    fn a_unit_alert_recovery_names_what_recovered() {
        use crate::metrics::units::{UnitHealth, UnitState};
        let mut r = crate::watch::parse_rule("unit:failed>=1", 0).unwrap();
        r.command_clear = "x".into();
        let mut e = crate::alerts::AlertEngine::new(vec![r]);
        let mut snap = crate::metrics::Snapshot { taken_at_unix: 1, ..Default::default() };
        snap.units_unreadable = None;
        snap.units = vec![UnitHealth {
            name: "backup.service".into(),
            state: UnitState::Failed,
            ..Default::default()
        }];
        let firing = e.evaluate(&snap, 0);
        assert!(firing[0].message.contains("(backup.service)"), "{}", firing[0].message);
        snap.units.clear();
        e.evaluate(&snap, 1);
        let cleared = e.take_commands();
        assert!(cleared[0].message.contains("recovered"), "{}", cleared[0].message);
        assert!(cleared[0].message.contains("(backup.service)"), "{}", cleared[0].message);
    }

    /// Found OOM-killing a real transient unit: it died between samples and
    /// systemd removed its cgroup, so `oomkill:<unit>` never saw the kill.
    #[test]
    fn a_unit_oom_killed_after_its_cgroup_is_gone_is_still_counted() {
        use crate::metrics::kmsg::{EventKind, KernelEvent};
        use crate::metrics::units::{UnitHealth, UnitState};
        let mut r = crate::watch::parse_rule("oomkill:cm3-oom>=1", 0).unwrap();
        r.name = "cg".into();
        let fires = |snap: &crate::metrics::Snapshot| {
            let mut e = crate::alerts::AlertEngine::new(vec![r.clone()]);
            !e.evaluate(snap, 0).is_empty()
        };
        let mut snap = crate::metrics::Snapshot { taken_at_unix: 1, ..Default::default() };
        snap.units_unreadable = None;
        assert!(!fires(&snap), "nothing has been killed");

        // systemd's witness, which needs no root.
        snap.units = vec![UnitHealth {
            name: "cm3-oom.service".into(),
            state: UnitState::Failed,
            result: "oom-kill".into(),
            ..Default::default()
        }];
        assert!(fires(&snap));

        // The kernel's, by the cgroup its kill line names.
        snap.units.clear();
        snap.host.uptime_secs = 1000;
        snap.kernel = vec![KernelEvent {
            kind: EventKind::OomKill,
            seq: 1,
            monotonic_us: 990_000_000,
            text: "oom-kill:constraint=CONSTRAINT_MEMCG,oom_memcg=/system.slice/cm3-oom.service,task_memcg=/system.slice/cm3-oom.service,task=python3,pid=7".into(),
            pid: Some(7),
            process: Some("python3".into()),
        }];
        assert!(fires(&snap));
        // ...only within the window, and only in that group.
        snap.host.uptime_secs = 100_000;
        assert!(!fires(&snap), "a kill from a day ago is outside five minutes");
        snap.host.uptime_secs = 1000;
        snap.kernel[0].text = snap.kernel[0].text.replace("cm3-oom", "other");
        assert!(!fires(&snap));
    }

    fn silenced_engine() -> crate::alerts::AlertEngine {
        let mut r = crate::watch::parse_rule("cpu>=90", 0).unwrap();
        r.name = "hot".into();
        r.command = "page".into();
        r.command_clear = "unpage".into();
        crate::alerts::AlertEngine::new(vec![r])
    }

    fn cpu_at(pct: f32, at: u64) -> crate::metrics::Snapshot {
        crate::metrics::Snapshot {
            cpu: crate::metrics::CpuSample { per_core: vec![pct], freq_mhz: vec![] },
            taken_at_unix: at,
            ..Default::default()
        }
    }

    fn pages(e: &mut crate::alerts::AlertEngine) -> Vec<String> {
        let notices: Vec<String> = e
            .take_notices()
            .into_iter()
            .map(|c| format!("{} {}", if c.firing { "firing" } else { "cleared" }, c.rule))
            .collect();
        let commands: Vec<String> = e.take_commands().into_iter().map(|c| c.command).collect();
        assert_eq!(notices.len(), commands.len(), "hooks and notices agree");
        notices
    }

    /// A rule that fires inside a silence pages nobody, keeps its evidence,
    /// and pages once the silence ends if it is still firing.
    #[test]
    fn a_silence_holds_the_page_until_it_ends() {
        use crate::silence::Muted;
        let mut e = silenced_engine();
        e.muted = vec![Muted { rule: None, until_unix: 1_000 }];
        let active = e.evaluate(&cpu_at(95.0, 900), 0);
        assert_eq!(active[0].silenced.as_deref(), Some("silenced until 00:16 UTC"));
        assert!(pages(&mut e).is_empty(), "paged inside the silence");
        assert_eq!(e.take_fired(), ["hot"], "the flight recorder still gets it");
        e.evaluate(&cpu_at(95.0, 950), 1);
        assert!(pages(&mut e).is_empty());
        // The silence is over and it is still firing: the held page goes now.
        let active = e.evaluate(&cpu_at(95.0, 1_000), 2);
        assert_eq!(active[0].silenced, None);
        assert_eq!(pages(&mut e), ["firing hot"]);
        e.evaluate(&cpu_at(95.0, 1_010), 3);
        assert!(pages(&mut e).is_empty(), "once");
        e.evaluate(&cpu_at(10.0, 1_020), 4);
        assert_eq!(pages(&mut e), ["cleared hot"]);
    }

    /// Fired and recovered inside a silence: nothing to say afterwards.
    #[test]
    fn what_comes_and_goes_inside_a_silence_says_nothing() {
        use crate::silence::Muted;
        let mut e = silenced_engine();
        e.muted = vec![Muted { rule: Some("hot".into()), until_unix: 1_000 }];
        e.evaluate(&cpu_at(95.0, 900), 0);
        e.evaluate(&cpu_at(10.0, 950), 1);
        e.evaluate(&cpu_at(10.0, 1_100), 2);
        assert!(pages(&mut e).is_empty());
        assert_eq!(e.history().filter(|ev| ev.silenced).count(), 2, "the popup still shows both");
    }

    /// Announced before a silence, recovered inside it: the recovery is said
    /// when the silence ends, so nobody is left believing it is still broken.
    #[test]
    fn a_recovery_inside_a_silence_is_said_when_it_ends() {
        use crate::silence::Muted;
        let mut e = silenced_engine();
        e.evaluate(&cpu_at(95.0, 900), 0);
        assert_eq!(pages(&mut e), ["firing hot"]);
        e.muted = vec![Muted { rule: None, until_unix: 1_000 }];
        e.evaluate(&cpu_at(10.0, 950), 1);
        assert!(pages(&mut e).is_empty());
        e.evaluate(&cpu_at(10.0, 1_000), 2);
        assert_eq!(pages(&mut e), ["cleared hot"]);
    }

    /// A window naming hosts silences those hosts only, by fleet target or
    /// by the snapshot's hostname.
    #[test]
    fn a_window_naming_hosts_silences_only_those() {
        let window = crate::silence::SilenceWindow {
            hosts: vec!["db-1".into()],
            daily: "00:00-23:59".into(),
            ..Default::default()
        };
        let mut e = silenced_engine().with_windows(vec![window]);
        e.host = "web-1".into();
        e.evaluate(&cpu_at(95.0, 900), 0);
        assert_eq!(pages(&mut e), ["firing hot"]);
        let mut e = silenced_engine().with_windows(e.windows.clone());
        let mut snap = cpu_at(95.0, 900);
        snap.host.hostname = "db-1".into();
        e.evaluate(&snap, 0);
        assert!(pages(&mut e).is_empty());
    }
}

#[cfg(test)]
mod anomaly_tests {
    use super::*;

    fn rule(name: &str, kind: AlertKind, threshold: f64, for_secs: u64) -> AlertRule {
        AlertRule {
            name: name.into(),
            kind,
            threshold,
            hysteresis: 0.0,
            for_secs,
            over_secs: 0,
            below: false,
            target: String::new(),
            query: String::new(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        }
    }

    fn load_snap(at: u64, load: f64) -> Snapshot {
        let mut snap = Snapshot { taken_at_unix: at, ..Default::default() };
        snap.host.load = [load, 0.0, 0.0];
        snap
    }

    fn anomaly_rule(series: &str, threshold: f64, over_secs: u64) -> AlertRule {
        AlertRule {
            name: "odd".into(),
            kind: AlertKind::Anomaly,
            threshold,
            over_secs,
            target: series.into(),
            ..rule("odd", AlertKind::Anomaly, threshold, 0)
        }
    }

    /// A wobbling-but-steady load, so the baseline has a real spread.
    fn steady(step: u64) -> f64 {
        1.0 + if step.is_multiple_of(2) { 0.2 } else { -0.2 }
    }

    #[test]
    fn a_spike_against_a_steady_baseline_is_an_anomaly() {
        let mut e = AlertEngine::new(vec![anomaly_rule("load", 3.0, 120)]);
        let base = 1_700_000_000;
        for step in 0..100u64 {
            let active = e.evaluate(&load_snap(base + step, steady(step)), step);
            assert!(active.is_empty(), "steady load fired at step {step}: {active:?}");
        }
        let active = e.evaluate(&load_snap(base + 100, 6.0), 100);
        assert_eq!(active.len(), 1, "a load of 6 on a machine that idles at 1 was not unusual");
        assert!(active[0].value > 3.0, "{:?}", active[0]);
    }

    /// 80% CPU is an incident on a machine that idles and routine on one
    /// that has been at 80% all day: the same reading, a different verdict.
    #[test]
    fn the_same_reading_is_ordinary_when_it_is_normal_for_the_machine() {
        let mut e = AlertEngine::new(vec![anomaly_rule("load", 3.0, 120)]);
        let base = 1_700_000_000;
        for step in 0..100u64 {
            e.evaluate(&load_snap(base + step, 6.0 + steady(step)), step);
        }
        assert!(e.evaluate(&load_snap(base + 100, 6.2), 100).is_empty());
    }

    /// Five samples define nothing; a rule that fired on them would page on
    /// noise, and on every restart.
    #[test]
    fn there_is_no_verdict_until_there_is_a_baseline() {
        let mut e = AlertEngine::new(vec![anomaly_rule("load", 3.0, 120)]);
        let base = 1_700_000_000;
        for step in 0..5u64 {
            e.evaluate(&load_snap(base + step, 1.0), step);
        }
        assert!(e.evaluate(&load_snap(base + 5, 50.0), 5).is_empty());
        // Twenty samples a second apart cover twenty seconds of a two-minute
        // window, which is not what "normal" means either.
        for step in 6..30u64 {
            e.evaluate(&load_snap(base + step, 1.0), step);
        }
        assert!(e.evaluate(&load_snap(base + 30, 50.0), 30).is_empty());
    }

    /// `below` with a negative threshold is how a drop is spelled.
    #[test]
    fn a_collapse_below_normal_is_an_anomaly_too() {
        let mut rule = anomaly_rule("load", -3.0, 120);
        rule.below = true;
        let mut e = AlertEngine::new(vec![rule]);
        let base = 1_700_000_000;
        for step in 0..100u64 {
            e.evaluate(&load_snap(base + step, 5.0 + steady(step)), step);
        }
        assert_eq!(e.evaluate(&load_snap(base + 100, 0.0), 100).len(), 1);
    }

    /// A perfectly flat series has no spread, so any change is infinite
    /// standard deviations unless something floors it.
    #[test]
    fn a_flat_series_does_not_divide_by_zero() {
        let mut e = AlertEngine::new(vec![anomaly_rule("load", 3.0, 120)]);
        let base = 1_700_000_000;
        for step in 0..100u64 {
            e.evaluate(&load_snap(base + step, 1.0), step);
        }
        // A hundredth of a load average is not unusual, whatever the history.
        assert!(e.evaluate(&load_snap(base + 100, 1.01), 100).is_empty());
        assert!(e.evaluate(&load_snap(base + 101, 4.0), 101).len() == 1);
    }

    #[test]
    fn an_anomaly_rule_keeps_history_only_for_the_series_it_names() {
        let mut e = AlertEngine::new(vec![anomaly_rule("load", 3.0, 120)]);
        e.evaluate(&load_snap(1_700_000_000, 1.0), 0);
        assert_eq!(e.trends().baselines.len(), 1);
        let mut none = AlertEngine::new(vec![rule("c", AlertKind::Cpu, 90.0, 0)]);
        none.evaluate(&load_snap(1_700_000_000, 1.0), 0);
        assert!(none.trends().baselines.is_empty());
    }

    #[test]
    fn anomaly_series_names_are_the_ones_that_can_be_measured() {
        for name in ANOMALY_SERIES {
            assert!(anomaly_series_is_known(name));
            // Every named series must actually produce a reading from a
            // snapshot that has it, or the rule is inert for ever.
            let mut snap = Snapshot { taken_at_unix: 1, ..Default::default() };
            snap.disks = vec![crate::metrics::DiskRow { util: Some(10.0), ..Default::default() }];
            snap.sensors = vec![crate::metrics::Sensor {
                label: "cpu".into(),
                temp: 50.0,
                ..Default::default()
            }];
            assert!(anomaly_source(name, &snap).is_some(), "{name} reads nothing");
        }
        assert!(!anomaly_series_is_known("bogus"));
        assert!(!anomaly_series_is_known(""));
    }

    fn battery(
        name: &str,
        percent: f64,
        status: &str,
        secs: Option<u64>,
    ) -> crate::metrics::power::Battery {
        crate::metrics::power::Battery {
            name: name.into(),
            percent,
            status: status.into(),
            time_remaining_secs: secs,
            power_w: Some(if status == "Discharging" { -8.0 } else { 5.0 }),
            health_percent: Some(88.0),
            cycle_count: Some(300),
            ..Default::default()
        }
    }

    fn with_batteries(b: Vec<crate::metrics::power::Battery>) -> Snapshot {
        let mut snap = Snapshot::default();
        snap.power.batteries = b;
        snap
    }

    #[test]
    fn a_battery_rule_reads_the_lowest_charge_by_default() {
        let snap = with_batteries(vec![
            battery("BAT0", 80.0, "Discharging", Some(7200)),
            battery("BAT1", 12.0, "Discharging", Some(900)),
        ]);
        assert_eq!(battery_value(&snap, ""), Some((12.0, "%")));
        assert_eq!(battery_value(&snap, "percent"), Some((12.0, "%")));
        assert_eq!(battery_value(&snap, "remaining"), Some((900.0, "s")));
        assert_eq!(battery_value(&snap, "health"), Some((88.0, "%")));
        assert_eq!(battery_value(&snap, "cycles"), Some((300.0, "")));
        // The draw is quoted positive: the sign is for the panel.
        assert_eq!(battery_value(&snap, "draw"), Some((8.0, " W")));
        assert_eq!(battery_value(&snap, "nonsense"), None);
    }

    /// A charging battery's time is time to *full*; alerting "under ten
    /// minutes remaining" on it would fire the moment a charger is plugged in.
    #[test]
    fn remaining_time_only_counts_batteries_that_are_running_down() {
        let snap = with_batteries(vec![battery("BAT0", 99.0, "Charging", Some(60))]);
        assert_eq!(battery_value(&snap, "remaining"), None);
        assert_eq!(battery_value(&snap, "draw"), None);
    }

    #[test]
    fn a_machine_without_a_battery_measures_nothing_and_so_never_fires() {
        let mut low = rule("low", AlertKind::Battery, 15.0, 0);
        low.below = true;
        let mut e = AlertEngine::new(vec![low]);
        assert!(e.evaluate(&Snapshot::default(), 0).is_empty());
        assert_eq!(battery_value(&Snapshot::default(), ""), None);
    }

    #[test]
    fn a_low_battery_pages() {
        let mut low = rule("low", AlertKind::Battery, 15.0, 0);
        low.below = true;
        let mut e = AlertEngine::new(vec![low]);
        let ok = with_batteries(vec![battery("BAT0", 50.0, "Discharging", Some(3600))]);
        assert!(e.evaluate(&ok, 0).is_empty());
        let flat = with_batteries(vec![battery("BAT0", 9.0, "Discharging", Some(300))]);
        assert_eq!(e.evaluate(&flat, 1).len(), 1);
    }

    #[test]
    fn a_soc_rule_counts_what_the_firmware_reports() {
        use crate::metrics::soc::ThrottleFlags;
        let mut snap = Snapshot::default();
        // Nothing to ask: no verdict, rather than "no throttling".
        assert_eq!(soc_value(&snap, ""), None);

        snap.power.soc.throttle = Some(ThrottleFlags(0x50005));
        assert_eq!(soc_value(&snap, ""), Some((2.0, "")));
        assert_eq!(soc_value(&snap, "undervoltage"), Some((1.0, "")));
        assert_eq!(soc_value(&snap, "sinceboot"), Some((2.0, "")));

        snap.power.soc.throttle = Some(ThrottleFlags(0x10000));
        assert_eq!(soc_value(&snap, ""), Some((0.0, "")), "a past brownout is not a current one");
        assert_eq!(soc_value(&snap, "sinceboot"), Some((1.0, "")));

        snap.power.soc.cur_khz = Some(600_000);
        snap.power.soc.max_khz = Some(1_500_000);
        assert_eq!(soc_value(&snap, "clock"), Some((40.0, "%")));
        assert_eq!(soc_value(&snap, "bogus"), None);
    }

    #[test]
    fn the_target_lists_match_what_the_measurements_accept() {
        for t in BATTERY_TARGETS {
            assert!(battery_target_is_known(t));
        }
        for t in SOC_TARGETS {
            assert!(soc_target_is_known(t));
        }
        assert!(!battery_target_is_known("nope"));
        assert!(!soc_target_is_known("nope"));
    }
}

#[cfg(test)]
mod kernel_memory_tests {
    use super::*;

    fn snap(at: u64, slab_mb: u64) -> Snapshot {
        let mut s = Snapshot { taken_at_unix: at, ..Default::default() };
        s.mem.total = 1000 << 20;
        s.mem.detail.anon = 100 << 20;
        s.mem.detail.free = 100 << 20;
        s.mem.detail.cached = (800 - slab_mb) << 20;
        s.mem.detail.sunreclaim = slab_mb << 20;
        s
    }

    fn fires(expr: &str, frames: &[Snapshot]) -> bool {
        let rule = crate::watch::parse_rule(expr, 0).unwrap();
        let mut engine = AlertEngine::new(vec![rule]);
        frames.iter().map(|s| engine.evaluate(s, s.taken_at_unix)).last().unwrap().len() == 1
    }

    #[test]
    fn a_slab_leak_can_be_caught_by_level_and_by_growth() {
        assert!(fires("mem:slab>=30", &[snap(1000, 300)]));
        assert!(!fires("mem:slab>=30", &[snap(1000, 200)]));
        assert!(fires("mem:kernel>=30", &[snap(1000, 300)]));
        let leak: Vec<_> = (0..=10).map(|i| snap(1000 + i * 60, 50 + i * 30)).collect();
        assert!(fires("trend:slab>200M/10m", &leak));
        let flat: Vec<_> = (0..=10).map(|i| snap(1000 + i * 60, 350)).collect();
        assert!(!fires("trend:slab>200M/10m", &flat));
        assert!(crate::watch::parse_rule("mem:slabs>=30", 0).is_err());
    }

    #[test]
    fn a_part_the_host_does_not_report_measures_nothing() {
        let bare = Snapshot { taken_at_unix: 1000, ..Default::default() };
        assert!(!fires("mem:slab<30", &[bare]), "absent is not zero");
    }
}

#[cfg(test)]
mod host_health_tests {
    use super::*;
    use crate::metrics::{clock::ClockSample, deleted, numa::NumaNode};

    fn value(expr: &str, snap: &Snapshot) -> Option<f64> {
        let rule = crate::watch::parse_rule(expr, 0).unwrap_or_else(|e| panic!("{expr}: {e}"));
        measure(&rule, snap, None, None).map(|(v, _)| v)
    }

    #[test]
    fn deleted_clock_and_numa_rules_measure_and_stay_quiet_without_a_reading() {
        let mut s = Snapshot::default();
        for expr in ["deleted>1G", "clock>=1", "clock:error>1", "numa>90", "numa:spill>1M"] {
            assert_eq!(value(expr, &s), None, "{expr}: absent is not zero");
        }
        s.deleted = Some(deleted::DeletedSample {
            mounts: vec![
                deleted::MountTotal { mount: "/".into(), bytes: 5, files: 1 },
                deleted::MountTotal { mount: "/var".into(), bytes: 7, files: 1 },
            ],
            ..Default::default()
        });
        s.clock = Some(ClockSample { max_error_secs: 2.0, ..Default::default() });
        s.numa = vec![
            NumaNode { id: 0, mem_total: 100, mem_used: 90, ..Default::default() },
            NumaNode { id: 1, mem_total: 100, mem_used: 10, ..Default::default() },
        ];
        assert_eq!(value("deleted>1G", &s), Some(12.0));
        assert_eq!(value("deleted:/var>1G", &s), Some(7.0));
        assert_eq!(value("clock>=1", &s), Some(1.0));
        assert_eq!(value("clock:error>1", &s), Some(2.0));
        assert_eq!(value("numa>80", &s), Some(90.0));
        assert_eq!(value("numa:mem.1>80", &s), Some(10.0));
        assert_eq!(value("numa:cpu>80", &s), None);
        for bad in ["clock:drift>1", "numa:disk>1", "numa:mem.x>1", "deleted>lots"] {
            assert!(crate::watch::parse_rule(bad, 0).is_err(), "{bad}");
        }
    }
}
