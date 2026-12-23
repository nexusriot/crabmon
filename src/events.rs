//! The live events timeline: what happened, in order, on every host watched.
//!
//! Everything on the dashboard is *now*. The kernel panel keeps its last few
//! complaints, the `!` popup its rule transitions, the action log what was
//! done — but "the disk started failing, then the database unit restarted
//! twice, then the OOM killer took the worker, then someone restarted it" is
//! one story told across four places, and in a fleet across several hosts.
//! This is that story in one list, newest first, behind `E`.
//!
//! It is derived entirely from what crabmon already samples: each snapshot is
//! compared with the last one from the same host. Nothing new is read or
//! recorded, so a replay rebuilds the same timeline from the recording, and
//! `--remote` and fleet hosts get one with no change at the far end.
//!
//! Bounded at `CAPACITY` events; the oldest go first. With a log opened
//! (`eventlog`), each is also written to disk as it happens, and the next
//! session starts from there.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::alerts::AlertEngine;
use crate::metrics::Snapshot;
use crate::metrics::kmsg::EventKind;
use crate::metrics::probe::Outcome;
use crate::metrics::storage::ArrayState;
use crate::metrics::units::UnitState;

/// Where an event came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Alert,
    Kernel,
    Unit,
    Storage,
    Host,
    Action,
    /// A note somebody wrote: `N`, or `--annotate`.
    Note,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Alert => "alert",
            Source::Kernel => "kernel",
            Source::Unit => "unit",
            Source::Storage => "storage",
            Source::Host => "host",
            Source::Action => "action",
            Source::Note => "note",
        }
    }
}

/// How it should be coloured: a recovery, a note, a warning, trouble.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ok,
    Info,
    Warn,
    Crit,
}

impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Level::Ok => "ok",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Crit => "crit",
        }
    }
}

impl Source {
    /// Every source, in the order the events popup cycles through them.
    pub const ALL: [Source; 7] = [
        Source::Alert,
        Source::Kernel,
        Source::Unit,
        Source::Storage,
        Source::Host,
        Source::Action,
        Source::Note,
    ];
}

/// What an event is about, so the events popup can go to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Subject {
    /// A process: the one a kernel line names, or one acted on.
    Process(u32),
    /// A systemd unit, and whether it is the user manager's.
    Unit { name: String, user: bool },
    /// An alert rule, by name.
    Rule(String),
    /// The machine's clock.
    Clock,
    /// An array, pool or SMART disk.
    Storage { kind: String, name: String },
    /// A filesystem, by where it is mounted.
    Mount(String),
    /// A systemd timer, by its label.
    Timer(String),
    /// A memory module, or the CPU.
    Hardware(String),
    /// A network interface.
    Link(String),
    /// A service of `[[probe]]`.
    Probe(String),
    /// A command of `[[metric]]`.
    Metric(String),
}

/// Which kernel message an event is: the kernel's own number for it, which
/// starts again at each boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelId {
    pub boot: u64,
    pub seq: u64,
}

impl KernelId {
    /// Boot time is worked out from the uptime, and can come out a second or
    /// two apart from one reading to the next.
    pub fn same_boot(self, boot: u64) -> bool {
        self.boot.abs_diff(boot) <= 30
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub at_unix: u64,
    pub source: Source,
    pub level: Level,
    /// The fleet target it happened on; empty for a single host.
    pub host: String,
    pub text: String,
    /// What it is about, where that is one thing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<Subject>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<KernelId>,
}

impl Event {
    /// Whether a search term appears in it: the text, the host or the
    /// source, without regard to case. `needle` is already lowercase.
    pub fn mentions(&self, needle: &str) -> bool {
        needle.is_empty()
            || self.text.to_lowercase().contains(needle)
            || self.host.to_lowercase().contains(needle)
            || self.source.label().contains(needle)
    }
}

/// Events kept. A busy night of flapping rules fits; a runaway cannot grow
/// the process.
pub const CAPACITY: usize = 500;

/// What was last seen from one host, to compare the next snapshot with.
#[derive(Debug, Default)]
struct HostState {
    /// A first snapshot has been taken in. Until then, the state a host is
    /// already in is reported as such — "at start" — rather than as a change.
    seen: bool,
    /// Units have been read at least once, which can be some samples after
    /// everything else.
    units_seen: bool,
    kernel_seq: Option<u64>,
    units: HashMap<String, (UnitState, u64)>,
    storage: HashMap<(String, String), ArrayState>,
    /// What is wrong now, by subject and in a word. `None` until each has
    /// been read once.
    mounts: Troubles,
    timers: Troubles,
    throttling: Troubles,
    /// Memory errors as last reported.
    memory: HashMap<String, (u64, u64)>,
    link_speeds: HashMap<String, u32>,
    probes: Troubles,
    custom: Troubles,
    clock_ok: Option<bool>,
    clock_step: Option<crate::metrics::clock::Step>,
    alert_seq: u64,
    live: Option<bool>,
}

/// Trouble that comes and goes, by the name of what has it.
type Troubles = Option<HashMap<String, &'static str>>;

/// Something wrong in a snapshot.
struct Trouble {
    name: String,
    /// The kind of trouble. A change of it is news; a change of text is not.
    what: &'static str,
    level: Level,
    text: String,
}

#[derive(Debug, Default)]
pub struct Timeline {
    /// Oldest first, ordered by time.
    events: VecDeque<Event>,
    hosts: HashMap<String, HostState>,
    /// Notes already on the timeline, so one written here and then seen
    /// again in the sample that carries it to the recording is listed once.
    noted: VecDeque<(String, u64, String)>,
    /// What another host may still add to that log, and how many of its events
    /// were left out.
    budgets: HashMap<String, (crate::alerts::Budget, usize)>,
    /// Where events are kept across restarts, when they are.
    log: Option<crate::eventlog::EventLog>,
}

/// Notes remembered for that check; far more than can arrive between two
/// samples.
const NOTED: usize = 64;

impl Timeline {
    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Newest first, as the popup lists them.
    pub fn newest_first(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().rev()
    }

    /// Forget everything: a replay that jumps has not watched what lies
    /// between, and must not report the jump as a burst of changes.
    pub fn reset(&mut self) {
        self.events.clear();
        self.hosts.clear();
        self.noted.clear();
    }

    /// Start from what an earlier session logged, and log from here on.
    /// `fleet` names the hosts of a fleet; empty for a single host.
    pub fn open_log(&mut self, log: crate::eventlog::EventLog, fleet: &[String]) {
        for e in log.load(fleet, CAPACITY) {
            self.insert(e);
        }
        self.log = Some(log);
    }

    /// The newest event about `subject` an earlier session, or this one, saw.
    fn last_about(&self, host: &str, subject: &Subject) -> Option<&Event> {
        self.newest_first().find(|e| e.host == host && e.subject.as_ref() == Some(subject))
    }

    /// Whether the last thing said about `subject` is `text`, so that trouble
    /// which outlasts a restart is not reported as new at each one.
    fn already_said(&self, host: &str, subject: &Subject, text: &str) -> bool {
        self.last_about(host, subject)
            .is_some_and(|e| e.text.strip_suffix(AT_START).unwrap_or(&e.text) == text)
    }

    /// A note, on `host`'s line of the timeline. Once only: the same note
    /// arriving again in a sample is not listed twice.
    pub fn note(&mut self, host: &str, note: &crate::notes::Note) {
        let key = (host.to_string(), note.at_unix, note.text.clone());
        if self.noted.contains(&key) {
            return;
        }
        self.noted.push_back(key);
        while self.noted.len() > NOTED {
            self.noted.pop_front();
        }
        self.add(note.at_unix, Source::Note, Level::Info, host, format!("note: {}", note.text));
    }

    /// Insert in time order. A kernel backlog read at start carries times
    /// from before it, and belongs before what has been seen since.
    pub fn push(&mut self, event: Event) {
        if self.log.is_some() {
            self.keep(&event, crate::metrics::sysinfo_source::now_unix());
        }
        self.insert(event);
    }

    /// Write one to the log. The file is of a limited size and all hosts share
    /// it, so another host that has something to say every second would push
    /// out what is known of the rest. This host's own are always kept.
    fn keep(&mut self, event: &Event, now: u64) {
        const AT_ONCE: usize = 300;
        const A_MINUTE: usize = 10;
        let Some(log) = &self.log else { return };
        if event.host.is_empty() {
            return log.append(event);
        }
        let (budget, left_out) = self.budgets.entry(event.host.clone()).or_default();
        if budget.take(1, now, AT_ONCE, A_MINUTE) == 0 {
            *left_out += 1;
            return;
        }
        if *left_out > 0 {
            let text = format!("{left_out} more events were not kept");
            *left_out = 0;
            log.append(&Event {
                source: Source::Host,
                level: Level::Warn,
                text,
                subject: None,
                kernel: None,
                ..event.clone()
            });
        }
        log.append(event);
    }

    fn insert(&mut self, event: Event) {
        let at = self.events.partition_point(|e| e.at_unix <= event.at_unix);
        self.events.insert(at, event);
        while self.events.len() > CAPACITY {
            self.events.pop_front();
        }
    }

    fn add(&mut self, at_unix: u64, source: Source, level: Level, host: &str, text: String) {
        self.add_about(at_unix, source, level, host, text, None);
    }

    fn add_about(
        &mut self,
        at_unix: u64,
        source: Source,
        level: Level,
        host: &str,
        text: String,
        subject: Option<Subject>,
    ) {
        let host = host.to_string();
        self.push(Event { at_unix, source, level, host, text, subject, kernel: None });
    }

    /// Something done from the interface: a signal, a restart, a silence.
    pub fn action(&mut self, at_unix: u64, ok: bool, text: String) {
        self.action_on(at_unix, ok, text, None);
    }

    /// As `action`, about one process or unit.
    pub fn action_on(&mut self, at_unix: u64, ok: bool, text: String, subject: Option<Subject>) {
        let level = if ok { Level::Info } else { Level::Warn };
        self.add_about(at_unix, Source::Action, level, "", text, subject);
    }

    /// Compare a host's new snapshot with its last one.
    pub fn observe(&mut self, host: &str, snap: &Snapshot) {
        let at = snap.taken_at_unix;
        let mut state = self.hosts.remove(host).unwrap_or_default();
        let first = !state.seen;
        let note = |text: String| if first { format!("{text}{AT_START}") } else { text };

        // Kernel events carry their own sequence number. The ring read at
        // start is history, timed by boot time plus the kernel's own stamp;
        // anything after that is timed by the sample that first saw it. The
        // kernel's printk clock drifts from wall time — 17 s behind on a
        // two-week-old VM — which put a segfault before the unit failure
        // that came first. One refresh late is the better error.
        let boot = snap.host.boot_time_unix;
        // An earlier session may have logged part of the ring already.
        if state.kernel_seq.is_none() {
            state.kernel_seq = self
                .events
                .iter()
                .filter(|e| e.host == host)
                .filter_map(|e| e.kernel.filter(|k| k.same_boot(boot)))
                .map(|k| k.seq)
                .max();
        }
        for e in &snap.kernel {
            if state.kernel_seq.is_some_and(|seen| e.seq <= seen) {
                continue;
            }
            let when = match (first, boot) {
                (true, b) if b > 0 => (b + e.monotonic_us / 1_000_000).min(at),
                _ => at,
            };
            let level = match e.kind {
                EventKind::Segfault | EventKind::HungTask | EventKind::LinkDown => Level::Warn,
                _ => Level::Crit,
            };
            let about = e.pid.map(Subject::Process);
            self.push(Event {
                at_unix: when,
                source: Source::Kernel,
                level,
                host: host.to_string(),
                text: kernel_text(e),
                subject: about,
                kernel: (boot > 0).then_some(KernelId { boot, seq: e.seq }),
            });
        }
        if let Some(max) = snap.kernel.iter().map(|e| e.seq).max() {
            state.kernel_seq = Some(state.kernel_seq.map_or(max, |s| s.max(max)));
        }

        // Units. A snapshot without a reading — still starting, or systemd
        // not readable — says nothing about them, so it changes nothing.
        if snap.units_unreadable.is_none() {
            let mut now: HashMap<String, (UnitState, u64)> = HashMap::new();
            let first_units = !std::mem::replace(&mut state.units_seen, true);
            if first_units {
                self.recovered_while_away(host, snap);
            }
            for u in &snap.units {
                now.insert(u.label(), (u.state, u.restarts));
                let about = Some(Subject::Unit { name: u.name.clone(), user: u.user });
                let level = match u.state {
                    UnitState::Ok => Level::Ok,
                    UnitState::Restarting => Level::Warn,
                    _ => Level::Crit,
                };
                match state.units.get(&u.label()) {
                    None if u.state != UnitState::Ok => {
                        let text = format!("{} {}", u.label(), u.summary());
                        let said = first_units
                            && about.as_ref().is_some_and(|a| self.already_said(host, a, &text));
                        if !said {
                            self.add_about(at, Source::Unit, level, host, note(text), about);
                        }
                    }
                    Some((was, _)) if *was != u.state => {
                        let text = format!("{} {}", u.label(), u.summary());
                        self.add_about(at, Source::Unit, level, host, text, about);
                    }
                    Some((_, restarts)) if u.restarts > *restarts => {
                        let text = format!("{} restarted ({}×)", u.label(), u.restarts);
                        self.add_about(at, Source::Unit, Level::Info, host, text, about);
                    }
                    _ => {}
                }
            }
            // A unit drops out of the snapshot once it is healthy and has
            // not restarted, so one that was in trouble and is gone is back.
            for (name, (was, _)) in &state.units {
                if *was != UnitState::Ok && !now.contains_key(name) {
                    let about = Some(unit_subject(name));
                    let text = format!("{name} ok");
                    self.add_about(at, Source::Unit, Level::Ok, host, text, about);
                }
            }
            state.units = now;
        }

        // Arrays and SMART disks. One that stops being reported — a disk
        // gone from the scan — is left alone rather than declared healthy.
        for a in &snap.storage {
            let key = (a.kind.clone(), a.name.clone());
            let level = match a.state {
                ArrayState::Healthy => Level::Ok,
                ArrayState::Rebuilding => Level::Warn,
                _ => Level::Crit,
            };
            let text = match a.detail.is_empty() {
                true => format!("{} {} {}", a.kind, a.name, a.state.label()),
                false => format!("{} {} {} {}", a.kind, a.name, a.state.label(), a.detail),
            };
            let about = Subject::Storage { kind: a.kind.clone(), name: a.name.clone() };
            // What an earlier session left it as, in the words it used.
            let before = || self.last_about(host, &about).map(|e| e.level);
            let news = match state.storage.get(&key) {
                None if a.state.is_unhealthy() => {
                    (!self.already_said(host, &about, &text)).then(|| note(text))
                }
                // Mended while nobody was watching.
                None => before().is_some_and(|l| l > Level::Ok).then(|| note(text)),
                Some(was) => (*was != a.state).then_some(text),
            };
            if let Some(text) = news {
                self.add_about(at, Source::Storage, level, host, text, Some(about));
            }
            state.storage.insert(key, a.state);
        }

        if !snap.disks.is_empty() {
            let now = snap.disks.iter().filter_map(|d| {
                let what = if d.stale_secs.is_some() { "silent" } else { "read-only" };
                let text = format!("{} {}", d.mount, d.trouble()?);
                Some(Trouble { name: d.mount.clone(), what, level: Level::Crit, text })
            });
            let over = |name: &str| match snap.disks.iter().any(|d| d.mount == name) {
                true => "ok",
                false => "unmounted",
            };
            self.compare(host, at, Source::Storage, Subject::Mount, &mut state.mounts, now, over);
        }
        if let Some(late) = &snap.late_timers {
            let now = late.iter().map(|t| Trouble {
                name: t.label(),
                what: "late",
                level: Level::Warn,
                text: format!("{} {}", t.label(), t.story()),
            });
            self.compare(host, at, Source::Unit, Subject::Timer, &mut state.timers, now, |_| "ok");
        }
        if let Some(hw) = &snap.hardware {
            let now = hw.throttled.filter(|n| *n > 0).map(|_| Trouble {
                name: "CPU".into(),
                what: "throttling",
                level: Level::Warn,
                text: "CPU slowing down: too hot".into(),
            });
            let hot = &mut state.throttling;
            self.compare(host, at, Source::Host, Subject::Hardware, hot, now.into_iter(), |_| "ok");
            for m in &hw.memory {
                let known = state.memory.get(&m.dimm).copied();
                let (ce, ue) = known.unwrap_or_default();
                // A module that corrects one an hour is said again each time
                // the count has doubled, not every hour.
                if m.uncorrected <= ue && (m.corrected == 0 || m.corrected < ce * 2) {
                    continue;
                }
                state.memory.insert(m.dimm.clone(), (m.corrected, m.uncorrected));
                let (level, text) = match m.uncorrected {
                    0 => (Level::Warn, format!("{}: {} corrected", m.dimm, m.corrected)),
                    n => (Level::Crit, format!("{}: {n} uncorrected", m.dimm)),
                };
                let text = format!("{text} memory errors since boot");
                let about = Subject::Hardware(m.dimm.clone());
                if known.is_none() && first && self.already_said(host, &about, &text) {
                    continue;
                }
                let text = if known.is_none() { note(text) } else { text };
                self.add_about(at, Source::Host, level, host, text, Some(about));
            }
        }
        // Taken in only once each has an answer: before that, one an earlier
        // session left down would be called up for not being down.
        if !snap.probes.is_empty() && snap.probes.iter().all(|p| p.at_unix.is_some()) {
            let now = snap.probes.iter().filter_map(|p| {
                let (what, level) = match p.outcome {
                    // A probe that could not be made says nothing of the
                    // service, and is still something to put right.
                    Outcome::Unknown => ("not checked", Level::Warn),
                    other => (other.label(), Level::Crit),
                };
                let why = p.trouble().or_else(|| p.error.clone())?;
                Some(Trouble {
                    name: p.name.clone(),
                    what,
                    level,
                    text: format!("{} {why}", p.name),
                })
            });
            self.compare(host, at, Source::Host, Subject::Probe, &mut state.probes, now, |_| "up");
        }
        if !snap.custom.is_empty() && snap.custom.iter().all(|m| m.at_unix.is_some()) {
            let now = snap.custom.iter().filter_map(|m| {
                let text = format!("{} unavailable: {}", m.name, m.error.as_ref()?);
                Some(Trouble { name: m.name.clone(), what: "failing", level: Level::Warn, text })
            });
            let known = &mut state.custom;
            self.compare(host, at, Source::Host, Subject::Metric, known, now, |_| "available");
        }
        for n in &snap.nets {
            // Unknown while the link is down; what matters is what it comes
            // back as.
            let Some(speed) = n.speed_mbps else { continue };
            let Some(was) = state.link_speeds.insert(n.name.clone(), speed) else { continue };
            let (level, verb) = match speed.cmp(&was) {
                std::cmp::Ordering::Less => (Level::Warn, "slowed"),
                std::cmp::Ordering::Greater => (Level::Ok, "sped up"),
                std::cmp::Ordering::Equal => continue,
            };
            let text = format!("{} link {verb} from {was} to {speed} Mbit/s", n.name);
            let about = Some(Subject::Link(n.name.clone()));
            self.add_about(at, Source::Host, level, host, text, about);
        }

        if let Some(clock) = &snap.clock {
            let about = Subject::Clock;
            let was = state.clock_ok.replace(clock.synchronized);
            let text = clock.trouble().unwrap_or_else(|| "clock synchronized".into());
            let level = if clock.synchronized { Level::Ok } else { Level::Warn };
            let news = match was {
                Some(was) => (was != clock.synchronized).then_some(text),
                // By level, not wording: which daemon is failing to set it
                // is only known once processes have been read.
                None => {
                    let before = self.last_about(host, &about).map_or(Level::Ok, |e| e.level);
                    (before != level).then(|| note(text))
                }
            };
            if let Some(text) = news {
                self.add_about(at, Source::Host, level, host, text, Some(about));
            }
            if let Some(step) = clock.step.filter(|s| state.clock_step != Some(*s)) {
                state.clock_step = Some(step);
                let text = format!("clock set by {}", crate::metrics::clock::step_text(step.secs));
                self.add(step.at_unix, Source::Host, Level::Warn, host, text);
            }
        }

        for n in &snap.notes {
            self.note(host, n);
        }

        state.seen = true;
        self.hosts.insert(host.to_string(), state);
    }

    /// Report what is newly wrong among `now`, and what no longer is. The
    /// first time, what an earlier session logged stands in for `known`.
    #[allow(clippy::too_many_arguments)]
    fn compare(
        &mut self,
        host: &str,
        at: u64,
        source: Source,
        subject: fn(String) -> Subject,
        known: &mut Troubles,
        now: impl Iterator<Item = Trouble>,
        over_as: impl Fn(&str) -> &'static str,
    ) {
        let first = known.is_none();
        let was = known.take().unwrap_or_else(|| self.left_in_trouble(host, source, subject));
        let mut next = HashMap::new();
        let start = if first { AT_START } else { "" };
        for t in now {
            // What an earlier session called it is not remembered in a word.
            let news = was.get(&t.name).is_none_or(|w| !w.is_empty() && *w != t.what);
            if news {
                let about = Some(subject(t.name.clone()));
                self.add_about(at, source, t.level, host, format!("{}{start}", t.text), about);
            }
            next.insert(t.name, t.what);
        }
        let mut over: Vec<&String> = was.keys().filter(|name| !next.contains_key(*name)).collect();
        over.sort();
        for name in over {
            let about = Some(subject(name.clone()));
            let text = format!("{name} {}{start}", over_as(name));
            self.add_about(at, source, Level::Ok, host, text, about);
        }
        *known = Some(next);
    }

    /// The subjects of one kind whose last logged event was trouble.
    fn left_in_trouble(
        &self,
        host: &str,
        source: Source,
        subject: fn(String) -> Subject,
    ) -> HashMap<String, &'static str> {
        let mut last: HashMap<String, Level> = HashMap::new();
        for e in self.newest_first().filter(|e| e.host == host && e.source == source) {
            let Some(
                Subject::Mount(name)
                | Subject::Timer(name)
                | Subject::Probe(name)
                | Subject::Metric(name),
            ) = &e.subject
            else {
                continue;
            };
            if e.subject.as_ref() == Some(&subject(name.clone())) {
                last.entry(name.clone()).or_insert(e.level);
            }
        }
        last.into_iter().filter(|(_, l)| *l > Level::Info).map(|(name, _)| (name, "")).collect()
    }

    /// Units an earlier session left in trouble and that are in none now. The
    /// log would otherwise end with the failure and never say it was over.
    fn recovered_while_away(&mut self, host: &str, snap: &Snapshot) {
        let mut judged: Vec<Subject> = Vec::new();
        let mut back = Vec::new();
        for e in self.newest_first().filter(|e| e.host == host && e.source == Source::Unit) {
            let Some(subject @ Subject::Unit { name, user }) = &e.subject else { continue };
            if judged.contains(subject) {
                continue;
            }
            judged.push(subject.clone());
            let troubled = snap
                .units
                .iter()
                .any(|u| u.name == *name && u.user == *user && u.state != UnitState::Ok);
            // A restart is Info: something that happened, not a state.
            if e.level > Level::Info && !troubled {
                back.push(subject.clone());
            }
        }
        for subject in back {
            let Subject::Unit { name, user } = &subject else { continue };
            let label = if *user { format!("{name} (user)") } else { name.clone() };
            let text = format!("{label} ok{AT_START}");
            self.add_about(snap.taken_at_unix, Source::Unit, Level::Ok, host, text, Some(subject));
        }
    }

    /// Rule transitions the host's engine has recorded since the last call.
    pub fn alerts(&mut self, host: &str, engine: &AlertEngine) {
        let seen = self.hosts.get(host).map_or(0, |s| s.alert_seq);
        let mut new: Vec<_> = engine.history().filter(|e| e.seq > seen).cloned().collect();
        new.reverse();
        let Some(last) = new.last().map(|e| e.seq) else { return };
        for e in new {
            let (level, verb) = match (e.fired, e.silenced) {
                (true, false) => (Level::Crit, "fired"),
                (true, true) => (Level::Warn, "fired (silenced)"),
                (false, _) => (Level::Ok, "cleared"),
            };
            let text = format!("{} {verb} at {}{}", e.name, trim_value(e.value), e.subject);
            let about = Some(Subject::Rule(e.name.clone()));
            self.add_about(e.at_unix, Source::Alert, level, host, text, about);
        }
        self.hosts.entry(host.to_string()).or_default().alert_seq = last;
    }

    /// A fleet host started or stopped answering.
    pub fn host_live(&mut self, host: &str, live: bool, why: Option<&str>, at_unix: u64) {
        let state = self.hosts.entry(host.to_string()).or_default();
        let was = state.live.replace(live);
        // The first answer is not news, a first failure is.
        let event = match (was, live) {
            (Some(true), false) | (None, false) => Some((
                Level::Crit,
                match why {
                    Some(why) => format!("not answering: {why}"),
                    None => "not answering".to_string(),
                },
            )),
            (Some(false), true) => Some((Level::Ok, "answering again".to_string())),
            _ => None,
        };
        if let Some((level, text)) = event {
            self.add(at_unix, Source::Host, level, host, text);
        }
    }
}

/// Said of what was already so when crabmon first looked.
const AT_START: &str = " (at start)";

/// The unit a `UnitHealth::label` names.
fn unit_subject(label: &str) -> Subject {
    match label.strip_suffix(" (user)") {
        Some(name) => Subject::Unit { name: name.to_string(), user: true },
        None => Subject::Unit { name: label.to_string(), user: false },
    }
}

/// `OOM: python3 (482060) in cm-e2e.service`, the way the Kernel panel
/// names it; the raw line where it names no process. The raw OOM line is
/// `oom-kill:constraint=CONSTRAINT_MEMCG,nodemask=(null),...`, which is
/// unreadable in a list.
fn kernel_text(e: &crate::metrics::kmsg::KernelEvent) -> String {
    let what = match (&e.process, e.pid) {
        (Some(name), Some(pid)) => format!("{name} ({pid})"),
        (Some(name), None) => name.clone(),
        (None, _) => return format!("{}: {}", e.kind.label(), e.text),
    };
    match e.memcg() {
        Some(group) if e.kind == EventKind::OomKill => {
            format!("{}: {what} in {group}", e.kind.label())
        }
        _ => format!("{}: {what}", e.kind.label()),
    }
}

/// `91.3`, `2`, `12500000`: enough to recognise, without noise.
fn trim_value(v: f64) -> String {
    if v.fract().abs() < 1e-9 || v.abs() >= 1000.0 { format!("{v:.0}") } else { format!("{v:.1}") }
}

/// `14:02:11` UTC, for the popup's first column. UTC like every other time
/// crabmon prints, so a fleet's hosts and a silence window agree.
pub fn clock(unix: u64) -> String {
    let s = unix % 86_400;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

/// `3m`, `2h`: how long before `now` it happened. `now` is the snapshot's
/// own time, so a replay says how long before the frame on screen.
pub fn ago(at: u64, now: u64) -> String {
    let d = now.saturating_sub(at);
    match d {
        0..=59 => format!("{d}s"),
        60..=3599 => format!("{}m", d / 60),
        3600..=86_399 => format!("{}h", d / 3600),
        _ => format!("{}d", d / 86_400),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::kmsg::KernelEvent;
    use crate::metrics::storage::StorageArray;
    use crate::metrics::units::UnitHealth;

    fn snap(at: u64) -> Snapshot {
        Snapshot { taken_at_unix: at, units_unreadable: None, ..Default::default() }
    }

    fn unit(name: &str, state: UnitState, restarts: u64) -> UnitHealth {
        UnitHealth {
            name: name.into(),
            active: if state == UnitState::Failed { "failed".into() } else { "active".into() },
            state,
            restarts,
            ..Default::default()
        }
    }

    fn texts(t: &Timeline) -> Vec<String> {
        t.newest_first().map(|e| e.text.clone()).collect()
    }

    #[test]
    fn another_host_cannot_push_everything_out_of_the_log() {
        let path = std::env::temp_dir().join(format!("crabmon-flood-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut t = session(&path);
        let from = |host: &str| Event {
            at_unix: 1,
            source: Source::Host,
            level: Level::Warn,
            host: host.into(),
            text: "x".into(),
            subject: None,
            kernel: None,
        };
        (0..1000).for_each(|_| t.keep(&from("far"), 50_000));
        (0..400).for_each(|_| t.keep(&from(""), 50_000));
        t.keep(&from("far"), 50_060);
        let log = std::fs::read_to_string(&path).unwrap();
        assert_eq!(log.matches("\"host\":\"here\"").count(), 400, "this host's are all kept");
        assert_eq!(log.matches("\"host\":\"far\"").count(), 302);
        assert!(log.contains("700 more events were not kept"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn unit_trouble_present_at_start_is_marked_as_such_and_changes_are_not() {
        let mut t = Timeline::default();
        let mut s = snap(100);
        s.units = vec![unit("db.service", UnitState::Failed, 0)];
        t.observe("", &s);
        assert_eq!(texts(&t), ["db.service failed (at start)"], "the unit is named");

        // Same state again: nothing new.
        t.observe("", &s);
        assert_eq!(t.len(), 1);

        // It recovers and drops out of the snapshot.
        t.observe("", &snap(110));
        assert_eq!(texts(&t)[0], "db.service ok");
        assert_eq!(t.newest_first().next().unwrap().level, Level::Ok);
    }

    /// A timeline over a log file, as a new session opens it.
    fn session(path: &std::path::Path) -> Timeline {
        let cfg =
            crate::config::EventsConfig { path: path.display().to_string(), ..Default::default() };
        let mut t = Timeline::default();
        t.open_log(crate::eventlog::EventLog::configured(&cfg, "here").unwrap(), &[]);
        t
    }

    #[test]
    fn a_restart_keeps_the_timeline_and_repeats_none_of_it() {
        let path = std::env::temp_dir().join(format!("crabmon-restart-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let array = |state| StorageArray {
            kind: "md".into(),
            name: "md0".into(),
            state,
            ..Default::default()
        };
        let kernel = |seq, at: u64| KernelEvent {
            seq,
            monotonic_us: at * 1_000_000,
            kind: EventKind::Segfault,
            process: None,
            pid: None,
            text: format!("message {seq}"),
        };
        let mut s = snap(5000);
        s.host.boot_time_unix = 1000;
        s.units = vec![unit("db.service", UnitState::Failed, 0)];
        s.storage = vec![array(ArrayState::Degraded)];
        s.kernel = vec![kernel(7, 100)];
        session(&path).observe("", &s);
        assert_eq!(session(&path).len(), 3);

        // Nothing changed but the clock, by which the boot is a second later.
        s.taken_at_unix = 6000;
        s.host.boot_time_unix = 1001;
        session(&path).observe("", &s);
        assert_eq!(session(&path).len(), 3, "{:?}", texts(&session(&path)));

        // One more kernel message, and the rest mended while nobody looked.
        s.taken_at_unix = 7000;
        s.units.clear();
        s.storage = vec![array(ArrayState::Healthy)];
        s.kernel.push(kernel(8, 5500));
        session(&path).observe("", &s);
        let after = texts(&session(&path));
        assert_eq!(after.len(), 6, "{after:?}");
        assert!(after.contains(&"db.service ok (at start)".to_string()), "{after:?}");

        // Said once.
        s.taken_at_unix = 8000;
        session(&path).observe("", &s);
        assert_eq!(session(&path).len(), 6);

        // After a reboot the numbers start again and mean other messages.
        s.host.boot_time_unix = 7500;
        s.kernel = vec![kernel(7, 100)];
        session(&path).observe("", &s);
        assert_eq!(session(&path).len(), 7);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_clock_being_lost_found_and_set_are_events() {
        use crate::metrics::clock::{ClockSample, Step};
        let mut t = Timeline::default();
        let mut s = snap(100);
        let clock =
            |synchronized, step| Some(ClockSample { synchronized, step, ..Default::default() });
        s.clock = clock(true, None);
        t.observe("", &s);
        assert!(t.is_empty(), "a good clock is not news");
        s.clock = clock(false, None);
        t.observe("", &s);
        t.observe("", &s);
        assert_eq!(t.len(), 1);
        let step = Some(Step { secs: -3600.0, at_unix: 90 });
        s.clock = clock(true, step);
        t.observe("", &s);
        t.observe("", &s);
        let got = texts(&t);
        assert_eq!(got.len(), 3, "{got:?}");
        assert!(got.contains(&"clock synchronized".to_string()));
        assert!(got.contains(&"clock set by -01:00:00".to_string()), "{got:?}");

        let mut t = Timeline::default();
        s.clock = clock(false, None);
        t.observe("", &s);
        assert!(texts(&t)[0].ends_with("(at start)"), "{:?}", texts(&t));
    }

    #[test]
    fn a_restart_and_a_state_change_are_each_one_event() {
        let mut t = Timeline::default();
        let mut s = snap(100);
        s.units = vec![unit("api.service", UnitState::Ok, 1)];
        t.observe("", &s);
        assert!(t.is_empty(), "a healthy unit at start is not news");
        s.units = vec![unit("api.service", UnitState::Ok, 2)];
        t.observe("", &s);
        assert_eq!(texts(&t), ["api.service restarted (2×)"]);
        s.units = vec![unit("api.service", UnitState::CrashLoop, 5)];
        t.observe("", &s);
        assert_eq!(t.len(), 2);
        assert_eq!(t.newest_first().next().unwrap().level, Level::Crit);
    }

    #[test]
    fn an_unread_unit_list_is_not_every_unit_recovering() {
        let mut t = Timeline::default();
        let mut s = snap(100);
        s.units = vec![unit("db.service", UnitState::Failed, 0)];
        t.observe("", &s);
        let mut unread = snap(105);
        unread.units_unreadable = Some("still reading".into());
        t.observe("", &unread);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn kernel_events_are_taken_once_each_at_their_own_time() {
        let mut t = Timeline::default();
        let mut s = snap(10_000);
        s.host.boot_time_unix = 1_000;
        let ev = |seq: u64, secs: u64, kind| KernelEvent {
            kind,
            seq,
            monotonic_us: secs * 1_000_000,
            text: format!("event {seq}"),
            pid: None,
            process: None,
        };
        s.kernel = vec![ev(1, 100, EventKind::OomKill), ev(2, 200, EventKind::Segfault)];
        t.observe("", &s);
        assert_eq!(t.len(), 2);
        assert_eq!(t.newest_first().last().unwrap().at_unix, 1_100, "boot time plus uptime");
        t.observe("", &s);
        assert_eq!(t.len(), 2, "seen once");
        // Seen live: timed by the sample, not by the drifting printk clock,
        // whose stamp here would put it 8000 s before the frame.
        s.taken_at_unix = 10_005;
        s.kernel.push(ev(3, 1_000, EventKind::IoError));
        t.observe("", &s);
        assert_eq!(texts(&t)[0], "I/O: event 3");
        assert_eq!(t.newest_first().next().unwrap().at_unix, 10_005);
    }

    #[test]
    fn an_oom_kill_is_named_by_victim_and_cgroup_not_by_its_raw_line() {
        let mut t = Timeline::default();
        let mut s = snap(10_000);
        s.kernel = vec![KernelEvent {
            kind: EventKind::OomKill,
            seq: 1,
            monotonic_us: 0,
            text: "oom-kill:constraint=CONSTRAINT_MEMCG,nodemask=(null),cpuset=cm.service,\
                   mems_allowed=0,oom_memcg=/system.slice/cm.service,\
                   task_memcg=/system.slice/cm.service,task=python3,pid=482060,uid=0"
                .into(),
            pid: Some(482_060),
            process: Some("python3".into()),
        }];
        t.observe("", &s);
        assert_eq!(texts(&t), ["OOM: python3 (482060) in cm.service"]);
    }

    #[test]
    fn storage_changes_are_reported_and_a_degraded_array_at_start_too() {
        let mut t = Timeline::default();
        let row = |name: &str, state| StorageArray {
            kind: "smart".into(),
            name: name.into(),
            state,
            ..Default::default()
        };
        let mut s = snap(100);
        s.storage = vec![row("sda", ArrayState::Healthy), row("sdb", ArrayState::Degraded)];
        t.observe("", &s);
        assert_eq!(texts(&t), ["smart sdb degraded (at start)"]);
        s.storage = vec![row("sda", ArrayState::Failed), row("sdb", ArrayState::Degraded)];
        t.observe("", &s);
        assert_eq!(texts(&t)[0], "smart sda failed");
    }

    #[test]
    fn hosts_are_tracked_apart_and_going_away_is_news() {
        let mut t = Timeline::default();
        let mut s = snap(100);
        s.units = vec![unit("db.service", UnitState::Failed, 0)];
        t.observe("db-1", &s);
        t.observe("web-1", &snap(100));
        assert_eq!(t.newest_first().next().unwrap().host, "db-1");

        t.host_live("web-1", true, None, 100);
        assert_eq!(t.len(), 1, "the first answer is not news");
        t.host_live("web-1", false, Some("timed out"), 120);
        t.host_live("web-1", false, Some("timed out"), 125);
        t.host_live("web-1", true, None, 130);
        assert_eq!(texts(&t)[..2], ["answering again", "not answering: timed out"]);
    }

    #[test]
    fn events_are_kept_in_time_order_and_bounded() {
        let mut t = Timeline::default();
        t.action(50, true, "late".into());
        t.action(10, true, "early".into());
        assert_eq!(texts(&t), ["late", "early"]);
        for i in 0..CAPACITY + 10 {
            t.action(100 + i as u64, true, format!("{i}"));
        }
        assert_eq!(t.len(), CAPACITY);
        assert!(!texts(&t).contains(&"early".to_string()), "the oldest go first");
    }

    #[test]
    fn rule_transitions_arrive_once_each() {
        let rule = crate::watch::parse_rule("cpu>=90", 0).unwrap();
        let mut engine = AlertEngine::new(vec![rule]);
        let mut t = Timeline::default();
        let mut hot = snap(100);
        hot.cpu.per_core = vec![99.0];
        engine.evaluate(&hot, 0);
        t.alerts("", &engine);
        t.alerts("", &engine);
        assert_eq!(t.len(), 1);
        assert!(texts(&t)[0].contains("fired at 99"), "{:?}", texts(&t));
        let mut cool = snap(110);
        cool.cpu.per_core = vec![1.0];
        engine.evaluate(&cool, 10);
        t.alerts("", &engine);
        assert_eq!(texts(&t)[0], format!("{} cleared at 1", engine.rules[0].name));
    }

    #[test]
    fn a_storage_alert_says_which_disk_when_it_fires_and_when_it_clears() {
        let rule = crate::watch::parse_rule("storage>=1", 0).unwrap();
        let mut engine = AlertEngine::new(vec![rule]);
        let mut t = Timeline::default();
        let mut bad = snap(100);
        bad.storage = vec![StorageArray {
            kind: "smart".into(),
            name: "sdz".into(),
            state: ArrayState::Degraded,
            detail: "8 reallocated 38°C".into(),
            ..Default::default()
        }];
        engine.evaluate(&bad, 0);
        t.alerts("", &engine);
        engine.evaluate(&snap(110), 10);
        t.alerts("", &engine);
        let texts = texts(&t);
        assert!(texts[1].ends_with("fired at 1 (sdz degraded 8 reallocated)"), "{texts:?}");
        assert!(texts[0].ends_with("cleared at 0 (sdz degraded 8 reallocated)"), "{texts:?}");
    }

    #[test]
    fn times_are_utc_clock_and_short_ages() {
        assert_eq!(clock(86_400 + 3_661), "01:01:01");
        assert_eq!(ago(100, 100), "0s");
        assert_eq!(ago(100, 400), "5m");
        assert_eq!(ago(0, 7_200), "2h");
    }

    #[test]
    fn a_note_is_listed_once_however_it_arrives() {
        let mut t = Timeline::default();
        let note = crate::notes::Note { at_unix: 105, text: "deployed v2.3".into() };
        t.note("", &note);
        let mut s = snap(106);
        s.notes.push(note.clone());
        t.observe("", &s);
        assert_eq!(texts(&t), ["note: deployed v2.3"]);
        let e = t.newest_first().next().unwrap();
        assert_eq!((e.source, e.at_unix), (Source::Note, 105), "at the moment it was written");

        // From a recording, with nothing written here: listed from the frame.
        let mut t = Timeline::default();
        t.observe("web1", &s);
        assert_eq!(texts(&t), ["note: deployed v2.3"]);
        assert_eq!(t.newest_first().next().unwrap().host, "web1");
    }

    #[test]
    fn mounts_timers_memory_and_links_are_said_once_when_they_change() {
        use crate::metrics::{DiskRow, NetIface, hardware, timers};
        let mut t = Timeline::default();
        let at = |time: u64, stale: Option<u64>, ro: bool, late: bool, ecc: u64, speed| Snapshot {
            disks: vec![DiskRow {
                mount: "/srv".into(),
                total: 10,
                stale_secs: stale,
                turned_read_only: ro,
                ..Default::default()
            }],
            late_timers: Some(match late {
                true => vec![timers::LateTimer { name: "b.timer".into(), ..Default::default() }],
                false => Vec::new(),
            }),
            hardware: Some(hardware::Hardware {
                ecc: true,
                memory: vec![hardware::MemoryErrors {
                    dimm: "A1".into(),
                    corrected: ecc,
                    uncorrected: u64::from(ecc > 100),
                }],
                ..Default::default()
            }),
            nets: vec![NetIface { name: "eth0".into(), speed_mbps: speed, ..Default::default() }],
            ..snap(time)
        };
        t.observe("", &at(1, None, false, false, 0, Some(1000)));
        assert!(t.is_empty(), "{:?}", texts(&t));
        t.observe("", &at(2, Some(5), false, true, 1, None));
        t.observe("", &at(3, Some(6), false, true, 1, Some(100)));
        t.observe("", &at(4, None, true, false, 1, Some(100)));
        t.observe("", &at(5, None, false, false, 101, Some(1000)));
        let said = texts(&t);
        for (what, times) in [
            ("/srv not responding", 1),
            ("/srv turned read-only", 1),
            ("/srv ok", 1),
            ("b.timer ok", 1),
            ("A1: 1 corrected", 1),
            ("A1: 1 uncorrected", 1),
            ("slowed from 1000 to 100", 1),
            ("sped up from 100 to 1000", 1),
        ] {
            let n = said.iter().filter(|s| s.contains(what)).count();
            assert_eq!(n, times, "{what}: {said:?}");
        }
        assert_eq!(said.len(), 9, "{said:?}");
    }

    #[test]
    fn a_service_going_down_and_a_metric_failing_are_said_once_each() {
        use crate::metrics::{custom::CustomMetric, probe::Probe};
        let host = |at, outcome, error: Option<&str>, answered| Snapshot {
            probes: vec![Probe {
                name: "api".into(),
                outcome,
                at_unix: answered,
                ..Default::default()
            }],
            custom: vec![CustomMetric {
                name: "queue".into(),
                error: error.map(str::to_string),
                at_unix: answered,
                ..Default::default()
            }],
            ..snap(at)
        };
        let mut t = Timeline::default();
        t.observe("", &host(1, Outcome::Unknown, None, None));
        t.observe("", &host(2, Outcome::Up, None, Some(2)));
        assert!(texts(&t).is_empty(), "{:?}", texts(&t));
        t.observe("", &host(3, Outcome::Refused, Some("exit 1"), Some(3)));
        t.observe("", &host(4, Outcome::Refused, Some("exit 2"), Some(4)));
        t.observe("", &host(5, Outcome::NoAnswer, None, Some(5)));
        t.observe("", &host(6, Outcome::Up, None, Some(6)));
        let mut said = texts(&t);
        said.sort();
        assert_eq!(
            said,
            [
                "api connection refused",
                "api no answer",
                "api up",
                "queue available",
                "queue unavailable: exit 1"
            ]
        );
    }

    #[test]
    fn a_mount_left_broken_by_an_earlier_session_is_not_news_and_its_repair_is() {
        use crate::metrics::DiskRow;
        let dir = std::env::temp_dir().join(format!("crabmon-ev-mount-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.jsonl");
        let at = |time, ro| Snapshot {
            disks: vec![DiskRow {
                mount: "/srv".into(),
                turned_read_only: ro,
                ..Default::default()
            }],
            ..snap(time)
        };
        session(&path).observe("", &at(1, true));
        let mut t = session(&path);
        t.observe("", &at(2, true));
        assert_eq!(t.len(), 1, "{:?}", texts(&t));
        let mut t = session(&path);
        t.observe("", &at(3, false));
        assert_eq!(texts(&t)[0], "/srv ok (at start)");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
