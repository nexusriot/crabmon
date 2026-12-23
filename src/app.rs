//! Application state and input handling.
//!
//! `App` owns no terminal and performs no IO of its own beyond the metric
//! source it is handed, so the whole interaction model can be driven from tests.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

use crate::alerts::{ActiveAlert, AlertEngine};
use crate::audit;
use crate::config::Config;
use crate::export::{self, ExportFormat};
use crate::filter::{self, Filter};
use crate::history::History;
use crate::metrics::procgroup::GroupBy;
use crate::metrics::{MetricSource, ProcRow, Snapshot, fds, sockets};
use crate::sort::{self, SortBy};
use crate::theme::Theme;
use crate::tree::{self, TreeRow};
use crate::ui::Layout;

/// Samples kept per process. The TREND column reads the tail of this and the
/// detail pane charts all of it, which is why it is no longer the eight
/// samples one column needed.
///
/// One vector per process on a 2000-task machine does add up: at three series
/// of this length that is a few megabytes, which buys "is this leaking or is
/// it just big" without having to leave the program and come back later.
pub const PROC_HIST_LEN: usize = 120;

/// Hook and notification notes kept for the `!` popup.
pub const ALERT_NOTES: usize = 50;

/// Kept for callers that only want the sparkline column's window.
pub const PROC_SPARK_LEN: usize = PROC_HIST_LEN;

/// Samples a process needs before its growth is worth quoting. Two points a
/// refresh apart is noise, and a column full of noise is a column people
/// learn to ignore.
pub const MIN_GROWTH_SAMPLES: usize = 8;

/// Signals offered in the signal menu, in the order they are listed.
pub const SIGNAL_NAMES: [&str; 9] = [
    "SIGTERM", "SIGKILL", "SIGINT", "SIGHUP", "SIGQUIT", "SIGSTOP", "SIGCONT", "SIGUSR1", "SIGUSR2",
];

#[cfg(unix)]
pub fn signal_by_name(name: &str) -> Option<nix::sys::signal::Signal> {
    use nix::sys::signal::Signal::*;
    Some(match name {
        "SIGTERM" => SIGTERM,
        "SIGKILL" => SIGKILL,
        "SIGINT" => SIGINT,
        "SIGHUP" => SIGHUP,
        "SIGQUIT" => SIGQUIT,
        "SIGSTOP" => SIGSTOP,
        "SIGCONT" => SIGCONT,
        "SIGUSR1" => SIGUSR1,
        "SIGUSR2" => SIGUSR2,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Filter,
    SignalMenu,
    ConfirmKill,
    Renice,
    Affinity,
    /// IO scheduling class and level, the fourth process control.
    IoPriority,
    Detail,
    Help,
    Alerts,
    AuditLog,
    /// `:` in a replay: where to go, as a frame or a time.
    Seek,
    /// `u`: a systemd unit's state and journal, and what can be done to it.
    Unit,
    /// `S`: silence a rule, or every rule, for a while.
    Silence,
    /// `E`: what happened, newest first, on every host watched.
    Events,
    /// `N`: a note pinned to this moment.
    Note,
    /// `X`: the processes that exited over the last minute, by command.
    Exits,
    /// Connections by process and peer.
    Connections,
    /// What sampling costs, part by part.
    Cost,
    /// Processes on every host of a fleet.
    FleetSearch,
    /// `p` in the detail pane: what a process spends its CPU time on.
    Profile,
}

/// A profile being taken, or taken.
pub struct ProfileRun {
    pub pid: u32,
    pub name: String,
    pub state: ProfileState,
}

pub enum ProfileState {
    Running {
        started: Instant,
        result: std::sync::mpsc::Receiver<Result<crate::profile::Profile, String>>,
    },
    Done(crate::profile::Profile),
    Failed(String),
}

/// What `run_app` must do after handling an event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    None,
    Quit,
    Export,
}

/// A process targeted by a pending signal, captured with enough identity to
/// notice PID reuse between opening the menu and confirming.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub pid: u32,
    pub name: String,
    pub start_time_unix: u64,
    pub start_time_ticks: Option<u64>,
}

impl From<&ProcRow> for Target {
    fn from(r: &ProcRow) -> Target {
        Target {
            pid: r.pid,
            name: r.name.clone(),
            start_time_unix: r.start_time_unix,
            start_time_ticks: r.start_time_ticks,
        }
    }
}

impl Target {
    fn live(&self) -> std::io::Result<crate::metrics::control::LiveProcess> {
        crate::metrics::control::LiveProcess::open(
            self.pid,
            self.start_time_unix,
            self.start_time_ticks,
        )
    }
}

pub struct App {
    pub cfg: Config,
    pub theme: Theme,
    pub source: Box<dyn MetricSource>,
    pub snap: crate::metrics::SharedSnapshot,

    /// Tree metadata, positionally aligned with `rows()` when tree view is on.
    pub tree_rows: Vec<TreeRow>,
    pub selected: usize,
    pub selected_pid: Option<u32>,
    pub scroll: usize,
    /// Rows the process table could show at the last draw.
    pub page: usize,

    pub mode: Mode,
    pub filter_text: String,
    pub filter: Filter,
    pub filter_error: Option<String>,
    pub input: String,
    pub input_error: Option<String>,
    pub signal_index: usize,
    pub target: Option<Target>,
    /// The processes an open prompt will act on, captured when it opened. The
    /// identities must be frozen here: rebuilding them at confirm time would
    /// defeat the PID-reuse guard, because the recycled process would look like
    /// a perfectly valid target.
    pub pending_targets: Vec<Target>,
    /// Notes written with `N`, waiting for the next sample to carry them
    /// into the recording; see `notes`.
    pub pending_notes: Vec<crate::notes::Note>,

    pub refresh: Duration,
    pub last_refresh: Instant,
    pub status: Option<(String, Instant)>,
    /// Where `b` and `B` write. A field rather than a constant so that a test
    /// can point it at a temporary directory: the keys change the real screen.
    pub backlight_root: std::path::PathBuf,

    pub cpu_hist: History,
    pub per_core_hist: Vec<History>,
    pub mem_hist: History,
    pub swap_hist: History,
    pub net_rx_hist: History,
    pub net_tx_hist: History,
    pub disk_r_hist: History,
    pub disk_w_hist: History,

    pub alerts: AlertEngine,
    pub active_alerts: Vec<ActiveAlert>,
    /// Alert state belongs to a host, even while another host is selected.
    host_alerts: HashMap<String, (AlertEngine, Vec<ActiveAlert>)>,
    /// The sample time each parked host's rules last saw, so a host whose
    /// worker has nothing new is not evaluated twice on one frame.
    host_alert_seen: HashMap<String, u64>,
    /// What the fleet table is sorted by, and which way.
    pub fleet_sort: crate::fleet::FleetSort,
    pub fleet_sort_desc: bool,
    /// The unit the `u` popup is about, its journal, and an action waiting
    /// for `y`.
    /// Silences set with `S`, for every engine this session runs — the
    /// selected host's and every parked one — so muting a deploy's alerts
    /// mutes them on whichever host they fire.
    pub muted: Vec<crate::silence::Muted>,
    pub unit_name: String,
    /// Whether the unit in the popup is the user manager's (`--user`).
    pub unit_user: bool,
    pub unit_log: Vec<String>,
    pub unit_confirm: Option<crate::metrics::units::UnitVerb>,
    /// What runs `systemctl` and reads the journal, each told whether the
    /// unit is a user unit. Swapped in tests, which must never restart a
    /// real unit.
    pub unit_control: fn(crate::metrics::units::UnitVerb, &str, bool) -> Result<(), String>,
    pub unit_journal: fn(&str, usize, bool) -> Vec<String>,
    /// Whether a unit the snapshot does not carry is a user unit. Swapped in
    /// tests, which must run no `systemctl`.
    pub unit_scope: fn(&str) -> bool,
    /// What running the hooks and notifications said — a post that failed, a
    /// hook killed, a flight dump written — newest last, for the `!` popup.
    /// The status line cannot be trusted with these: while the alert that
    /// caused them is firing, the alert has the line.
    pub alert_notes: std::collections::VecDeque<(u64, String)>,
    /// Alerts, kernel events, unit and storage changes, hosts coming and
    /// going and actions taken, in one list for the `E` popup.
    pub events: crate::events::Timeline,
    /// Frame times and markers for a replay, once the background scan of the
    /// recording has finished.
    pub replay_timeline: Option<crate::record::Timeline>,
    timeline_scan: Option<std::sync::mpsc::Receiver<Result<crate::record::Timeline, String>>>,
    /// The host the fleet cursor is on, by `FleetHost::index`, once it has
    /// been moved: a row number alone would slide onto another host every
    /// time the sort reordered the table.
    fleet_cursor: Option<usize>,
    started: Instant,

    /// Set during draw so mouse clicks can be mapped back to rows and columns.
    pub proc_area: Rect,
    pub header_cols: Vec<(u16, u16, SortBy)>,

    /// Where to persist `cfg`. `None` disables saving entirely, which is what
    /// tests and embedders want — an `App` must never write to the user's real
    /// config file just because it was constructed.
    pub config_path: Option<PathBuf>,
    /// The config file has settings crabmon does not know, which saving over
    /// it would delete.
    unsaved_settings: bool,
    /// Runs hooks, posts notifications and remembers what was announced.
    pub pager: crate::pager::Pager,
    /// What this session's own machine is called in the remembered alerts;
    /// fleet hosts go by their target.
    alert_host: String,

    /// The layout `persist` writes while a fleet is being watched. A fleet
    /// opens on the fleet table and `Enter` on a host switches to that host's
    /// dashboard; neither is a choice about how crabmon should open next time,
    /// and saving either meant the next plain `crabmon` opened on an empty
    /// "no fleet" table, or on a dashboard the config never asked for. Taken
    /// from the config the session started with, and from the file on a
    /// reload.
    pub persisted_layout: Layout,

    /// Sampling is suspended; the last snapshot stays on screen.
    pub paused: bool,
    /// PIDs whose subtree is folded away in the tree view.
    ///
    /// Kept by PID rather than by position: the table is rebuilt every
    /// sample, and a fold that moved when a process above it exited would be
    /// worse than no fold at all.
    pub collapsed: HashSet<u32>,
    /// PIDs tagged for a bulk action.
    pub tagged: HashSet<u32>,
    /// PIDs held at the top of the table, and shown even when the filter would
    /// hide them, so one process can be watched while the rest churns.
    pub pinned: HashSet<u32>,
    /// Listening ports for the rows last drawn, when the PORTS column is on.
    pub ports: HashMap<u32, Vec<u16>>,
    /// Which tick `ports` was filled for, and for which rows.
    ports_at: (u64, Vec<u32>),
    /// Every process's listening ports, for a `port:` filter, and the
    /// sample generation they were read at.
    filter_ports: (u64, HashMap<u32, Vec<u16>>),
    /// Bumped once per sample, so the port lookup runs per tick rather than
    /// per draw — the UI redraws several times a second even when idle.
    generation: u64,
    /// Selection and viewport of the fleet table, kept apart from the process
    /// table's and the grouped view's for the same reason they are kept apart
    /// from each other.
    pub fleet_selected: usize,
    pub fleet_scroll: usize,
    fleet_page: usize,
    fleet_len: usize,
    /// Selection and viewport of the grouped view, kept apart from the process
    /// table's so switching back and forth does not lose either.
    pub group_selected: usize,
    pub group_scroll: usize,
    group_page: usize,
    group_len: usize,
    /// First visible line of whichever popup is open, and how many lines it
    /// last had room for.
    pub popup_scroll: usize,
    /// `[keys]`: what the main view's keys have been rebound to.
    pub keymap: crate::keys::KeyMap,
    /// The one panel drawn over the whole layout, if `M` has picked one.
    /// For the session only: it is a way of looking, not a setting.
    pub maximized: Option<&'static str>,
    /// The highlighted row of the events and alerts popups, which Enter
    /// goes to. Counted in the rows the popup's search leaves.
    pub popup_cursor: usize,
    /// What `/` has typed into the events or alerts popup, lowercased as it
    /// is matched; and whether keys are still going into it.
    pub popup_query: String,
    pub popup_typing: bool,
    /// The events popup's own narrowing: one source, and the least level.
    pub event_source: Option<crate::events::Source>,
    pub event_level: crate::events::Level,
    /// The alerts popup shows only the rules firing, and their history.
    pub alerts_firing_only: bool,
    pub popup_height: usize,
    /// The frame the last tick saw, for sources that sample asynchronously.
    last_frame_id: Option<u64>,
    stale: bool,
    /// Under `--replay`, the recorded time of the first frame the current
    /// alert engine saw. Rules are timed on the recording's own clock from
    /// there, as `record::scan_timeline` times them, so a hold time means the
    /// same thing in a replay as it did live and lands where its marker is.
    /// Cleared whenever the engine is rebuilt.
    replay_origin: Option<u64>,
    /// Frames of a recording with a stretch before them that was not recorded.
    pub replay_gaps: Vec<usize>,
    /// Per-PID time series: the TREND column and the detail pane's charts.
    proc_hist: HashMap<u32, ProcSeries>,
    /// Sockets of the process whose detail pane is open, fetched on demand.
    pub detail_sockets: Vec<sockets::Socket>,
    /// Open descriptors of the same process. `None` when its fd table could
    /// not be read, which the pane says rather than showing an empty list.
    pub detail_files: Option<Vec<fds::OpenFile>>,
    /// The rest of what the detail pane shows for one process: how it stands
    /// with the OOM killer, what IO priority it is running at, which cgroup
    /// it is actually in, and the environment it was started with. Read when
    /// the pane opens, like the sockets and the open files, because reading
    /// four more `/proc` files for every process on every sample to fill a
    /// pane that shows one of them is the wrong trade.
    pub detail_oom: crate::metrics::procdetail::OomScore,
    pub detail_ioprio: Option<crate::metrics::ioprio::IoPriority>,
    pub detail_cgroup: Option<String>,
    pub detail_env: Option<Vec<crate::metrics::procdetail::EnvVar>>,
    /// Where it is waiting in the kernel: wait channel, system call and
    /// kernel stack. `None` off Linux and for processes on another host.
    pub detail_kwait: Option<crate::metrics::kstack::KernelWait>,
    /// The profile popup's subject and result.
    pub profile: Option<ProfileRun>,
    /// Whether the profile popup shows who called what.
    pub profile_tree: bool,
    /// Lists connections for as long as their popup is open.
    pub connections: Option<crate::metrics::peers::Watcher>,
    /// The sampler's timings, for as long as their popup is open.
    pub timings: Option<std::sync::Arc<crate::health::Timings>>,
    /// What takes a profile. Swapped in tests.
    pub profiler: fn(u32, Duration) -> Result<crate::profile::Profile, String>,
    /// Where actions are logged. `None` disables the audit log.
    pub audit_path: Option<PathBuf>,
    /// Newest-first audit entries, loaded when the viewer opens.
    pub audit_entries: Vec<String>,

    /// Backing store for `rows()`: positions in `snap.procs`, in display
    /// order. Private so the view can only be replaced through
    /// `rebuild_view`, which every change to `snap` is followed by — the
    /// positions mean nothing against any other frame.
    rows: Vec<usize>,
}

impl App {
    pub fn new(cfg: Config, mut source: Box<dyn MetricSource>) -> Self {
        let theme = Theme::preset(&cfg.theme).unwrap_or_default().with_overrides(&cfg.colors);
        let snap = source.shared_snapshot(Duration::ZERO);
        let hist = || History::new(cfg.history_len);
        let mut app = App {
            events: crate::events::Timeline::default(),
            persisted_layout: cfg.layout,
            unsaved_settings: false,
            pager: crate::pager::Pager::default(),
            alert_host: String::new(),
            refresh: Duration::from_millis(cfg.refresh_ms),
            filter_text: cfg.filter.clone(),
            filter: filter::parse(&cfg.filter).unwrap_or_default(),
            alerts: AlertEngine::configured(&cfg),
            theme,
            source,
            tree_rows: Vec::new(),
            selected: 0,
            selected_pid: None,
            scroll: 0,
            page: 1,
            mode: Mode::Normal,
            filter_error: None,
            input: String::new(),
            input_error: None,
            signal_index: 0,
            target: None,
            pending_targets: Vec::new(),
            pending_notes: Vec::new(),
            last_refresh: Instant::now(),
            status: None,
            backlight_root: std::path::PathBuf::from("/sys/class/backlight"),
            cpu_hist: hist(),
            per_core_hist: (0..snap.cpu.per_core.len()).map(|_| hist()).collect(),
            mem_hist: hist(),
            swap_hist: hist(),
            net_rx_hist: hist(),
            net_tx_hist: hist(),
            disk_r_hist: hist(),
            disk_w_hist: hist(),
            active_alerts: Vec::new(),
            host_alerts: HashMap::new(),
            host_alert_seen: HashMap::new(),
            fleet_sort: crate::fleet::FleetSort::Named,
            fleet_sort_desc: false,
            muted: Vec::new(),
            unit_name: String::new(),
            unit_user: false,
            unit_log: Vec::new(),
            unit_confirm: None,
            unit_control: crate::metrics::units::control,
            unit_journal: crate::metrics::units::read_log,
            unit_scope: crate::metrics::units::is_user_unit,
            alert_notes: std::collections::VecDeque::new(),
            replay_timeline: None,
            timeline_scan: None,
            fleet_cursor: None,
            started: Instant::now(),
            proc_area: Rect::default(),
            header_cols: Vec::new(),
            config_path: None,
            paused: false,
            collapsed: HashSet::new(),
            tagged: HashSet::new(),
            pinned: HashSet::new(),
            ports: HashMap::new(),
            ports_at: (0, Vec::new()),
            filter_ports: (u64::MAX, HashMap::new()),
            generation: 0,
            fleet_selected: 0,
            fleet_scroll: 0,
            fleet_page: 1,
            fleet_len: 0,
            group_selected: 0,
            group_scroll: 0,
            group_page: 1,
            group_len: 0,
            popup_scroll: 0,
            popup_cursor: 0,
            keymap: crate::keys::KeyMap::default(),
            maximized: None,
            popup_query: String::new(),
            popup_typing: false,
            event_source: None,
            event_level: crate::events::Level::Ok,
            alerts_firing_only: false,
            popup_height: 1,
            last_frame_id: None,
            stale: false,
            replay_origin: None,
            replay_gaps: Vec::new(),
            proc_hist: HashMap::new(),
            detail_sockets: Vec::new(),
            detail_files: None,
            detail_oom: Default::default(),
            detail_ioprio: None,
            detail_cgroup: None,
            detail_env: None,
            detail_kwait: None,
            profile: None,
            profiler: crate::profile::run_with_stacks,
            profile_tree: false,
            connections: None,
            timings: None,
            audit_path: None,
            audit_entries: Vec::new(),
            rows: Vec::new(),
            snap,
            cfg,
        };
        app.last_frame_id = app.source.frame_id();
        app.load_keymap();
        let mut gaps = crate::segments::Gaps::default();
        let times = app.source.frame_times().unwrap_or_default();
        app.replay_gaps = (0..times.len()).filter(|i| gaps.next(times[*i]).is_some()).collect();
        // The first frame is taken here, not in `tick`, so the timeline never
        // compares it with anything. Unit and kernel trouble shows anyway in
        // the next frame, which repeats it; a note is in one frame only, and
        // a replay whose first frame carried one dropped it. Found replaying
        // a recording made on a VPS. Notes alone: a live source's first
        // frame can be a placeholder, and observing all of it would mark the
        // host as seen and lose the "(at start)" on what is already wrong.
        let host = app.fleet_target().unwrap_or_default();
        for n in app.snap.notes.clone() {
            app.events.note(&host, &n);
        }
        app.rebuild_view();
        app
    }

    /// Keep the events timeline in `log`, starting from what is there. Told
    /// to, never by default: an `App` must not write to the user's real log
    /// just because it was constructed.
    pub fn open_event_log(&mut self, remote: Option<&str>) {
        // A replay's events are the recording's, and happened already.
        if self.source.timeline().is_some() {
            return;
        }
        let fleet: Vec<String> = self.fleet().iter().map(|h| h.target.clone()).collect();
        let host = match (fleet.is_empty(), remote) {
            (false, _) => crate::eventlog::FLEET.to_string(),
            (true, Some(target)) => target.to_string(),
            (true, None) => crate::eventlog::local_host(),
        };
        if let Some(log) = crate::eventlog::EventLog::configured(&self.cfg.events, &host) {
            self.events.open_log(log, &fleet);
        }
    }

    /// Take up the alerts an earlier session had announced, and remember this
    /// one's. Never for a replay, whose alerts are not news.
    pub fn open_alert_state(&mut self, pager: crate::pager::Pager, host: &str) {
        if self.source.timeline().is_some() {
            return;
        }
        self.pager = pager;
        self.alert_host = host.to_string();
        let host = self.alert_state_host();
        self.pager.restore(&host, &mut self.alerts);
    }

    /// The name the selected host's alerts are remembered under.
    fn alert_state_host(&self) -> String {
        self.fleet_target().unwrap_or_else(|| self.alert_host.clone())
    }

    // -------------------------------------------------------------- refresh

    pub fn due(&self) -> bool {
        !self.paused && self.last_refresh.elapsed() >= self.refresh
    }

    /// `(position, length)` when the source has a timeline (a replay).
    pub fn timeline(&self) -> Option<(usize, usize)> {
        self.source.timeline()
    }

    pub fn source_label(&self) -> Option<String> {
        self.source.label()
    }

    /// Whether the rows on screen are processes of *this* machine.
    ///
    /// Everything crabmon does besides drawing acts on a local PID. Under
    /// `--remote` or `--replay` the PIDs belong to another host, or to one as
    /// it was an hour ago, so a local process that happens to hold the same
    /// number is an unrelated program — and signalling it is the worst thing
    /// this program could do.
    pub fn samples_this_host(&self) -> bool {
        self.source.is_local()
    }

    pub fn tick(&mut self) {
        // It looks only while somebody is looking at it.
        if self.mode != Mode::Connections {
            self.connections = None;
        }
        if self.mode != Mode::Cost
            && let Some(timings) = self.timings.take()
        {
            timings.watch(false);
        }
        self.poll_timeline_scan();
        self.ask_fleet();
        let dt = self.last_refresh.elapsed();
        let next = self.source.shared_snapshot(dt);
        // Compare against the preceding sample, not mere PID membership:
        // the kernel may recycle a number without an empty intervening frame.
        let identities: HashMap<_, _> = self
            .snap
            .procs
            .iter()
            .map(|p| (p.pid, (p.start_time_unix, p.start_time_ticks)))
            .collect();
        let same: HashSet<_> = next
            .procs
            .iter()
            .filter(|p| identities.get(&p.pid) == Some(&(p.start_time_unix, p.start_time_ticks)))
            .map(|p| p.pid)
            .collect();
        self.tagged.retain(|pid| same.contains(pid));
        self.pinned.retain(|pid| same.contains(pid));
        self.collapsed.retain(|pid| same.contains(pid));
        let before = std::mem::replace(&mut self.snap, next).taken_at_unix;
        self.last_refresh = Instant::now();
        self.generation = self.generation.wrapping_add(1);
        self.evaluate_parked_hosts();

        // A source that samples on another thread hands back the same frame
        // until a new one is ready. Pushing that into the charts would draw a
        // flat line that looks like real measurement; skipping it leaves the
        // last real sample on screen, which is what actually happened.
        let id = self.source.frame_id();
        let fresh = id.is_none() || id != self.last_frame_id;
        self.last_frame_id = id;
        self.stale = !fresh;
        if !fresh {
            // The view is positions in `snap.procs`, and `snap` was just
            // replaced. The same frame handed out again has the same rows in
            // the same places, but the positions are only ever trusted
            // against the frame they were taken from.
            self.rebuild_view();
            return;
        }

        // Into the frame that will be recorded, and so into every replay
        // of it. The timeline already has them, and lists each once.
        if !self.pending_notes.is_empty() {
            self.snap.notes.append(&mut self.pending_notes);
        }
        if self.crossed_gap(before) {
            self.gap_in_history();
            self.alerts.interrupt();
        }
        self.record_history();
        self.alerts.muted = self.muted.clone();
        let host = self.fleet_target().unwrap_or_default();
        self.alerts.host = host.clone();
        let now = self.rule_clock();
        self.active_alerts = self.alerts.evaluate(&self.snap, now);
        self.events.observe(&host, &self.snap);
        self.events.alerts(&host, &self.alerts);
        self.rebuild_view();
    }

    /// The time, in seconds, that rules are evaluated at. Live, it is time
    /// since start. In a replay it is the recording's own clock: frames are
    /// played one per refresh whatever interval they were recorded at, so
    /// wall time would make a 30-second hold fire after 30 seconds of
    /// *watching* — a different frame from the one the timeline marks.
    fn rule_clock(&mut self) -> u64 {
        let at = self.snap.taken_at_unix;
        if self.source.timeline().is_none() || at == 0 {
            return self.started.elapsed().as_secs();
        }
        let origin = *self.replay_origin.get_or_insert(at);
        at.saturating_sub(origin)
    }

    /// Whether the last tick produced nothing new, i.e. the source is still
    /// working on a sample. Shown in the status line so a frozen-looking
    /// dashboard says why.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// Whether playing on from a frame taken at `before` to this one passed
    /// over a stretch that was not recorded.
    fn crossed_gap(&self, before: u64) -> bool {
        let Some(times) = self.source.frame_times() else { return false };
        let now = self.snap.taken_at_unix;
        self.replay_gaps.iter().any(|i| times[*i] == now && before < now)
    }

    fn gap_in_history(&mut self) {
        let one = [
            &mut self.cpu_hist,
            &mut self.mem_hist,
            &mut self.swap_hist,
            &mut self.net_rx_hist,
            &mut self.net_tx_hist,
            &mut self.disk_r_hist,
            &mut self.disk_w_hist,
        ];
        one.into_iter().chain(&mut self.per_core_hist).for_each(History::gap);
    }

    fn record_history(&mut self) {
        self.cpu_hist.push(self.snap.cpu.avg());
        // Cores can appear or disappear (CPU hotplug, containers).
        self.per_core_hist
            .resize_with(self.snap.cpu.per_core.len(), || History::new(self.cfg.history_len));
        for (h, v) in self.per_core_hist.iter_mut().zip(&self.snap.cpu.per_core) {
            h.push(*v as f64);
        }
        self.mem_hist.push(self.snap.mem.ratio() * 100.0);
        self.swap_hist.push(self.snap.mem.swap_ratio() * 100.0);
        let (rx, tx) = self.snap.net_totals(self.cfg.show_virtual_ifaces);
        self.net_rx_hist.push(rx);
        self.net_tx_hist.push(tx);
        let (r, w) = self.snap.disk_io_totals();
        self.disk_r_hist.push(r);
        self.disk_w_hist.push(w);
        self.record_process_history();
    }

    /// CPU, resident memory and disk IO per process, for the TREND column and
    /// the detail pane. Bounded by evicting processes that are no longer in
    /// the snapshot.
    fn record_process_history(&mut self) {
        let live: HashSet<u32> = self.snap.procs.iter().map(|p| p.pid).collect();
        self.proc_hist.retain(|pid, _| live.contains(pid));
        // Tags and pins outlive their processes otherwise: the "[N tagged]"
        // counter kept counting the dead, and a pinned PID could be recycled
        // onto an unrelated process and quietly hoisted to the top.
        self.tagged.retain(|pid| live.contains(pid));
        self.pinned.retain(|pid| live.contains(pid));
        // A fold outliving its process would silently hide whatever took its
        // PID next.
        self.collapsed.retain(|pid| live.contains(pid));
        for p in &self.snap.procs {
            self.proc_hist.entry(p.pid).or_default().push(p);
        }
    }

    pub fn cpu_spark(&self, pid: u32) -> &[f32] {
        self.proc_hist.get(&pid).map(|s| s.cpu.as_slice()).unwrap_or(&[])
    }

    /// Everything recorded about one process over time, for the detail pane.
    pub fn proc_series(&self, pid: u32) -> Option<&ProcSeries> {
        self.proc_hist.get(&pid)
    }

    /// How much resident memory a process has gained or lost over the window
    /// the history covers.
    ///
    /// `None` until there is enough history to say anything: a process
    /// watched for two samples has not been flat, it has not been measured.
    /// This reads the series the TREND column and the detail pane already
    /// keep, so the GROWTH column costs a subtraction rather than any new
    /// sampling.
    pub fn mem_growth(&self, pid: u32) -> Option<i64> {
        let series = self.proc_hist.get(&pid)?;
        if series.mem.len() < MIN_GROWTH_SAMPLES {
            return None;
        }
        let first = *series.mem.first()? as i64;
        let last = *series.mem.last()? as i64;
        Some(last - first)
    }

    /// When a filesystem will be full at the rate it has been filling.
    ///
    /// Read from the alert engine's own series, so the panel and a
    /// `kind = "fillin"` rule cannot disagree about what is happening to a
    /// disk.
    pub fn fill_eta(&self, mount: &str, total: u64, used: u64) -> Option<u64> {
        self.alerts.trends().fill_eta(mount, total, used, crate::alerts::DEFAULT_TREND_WINDOW)
    }

    /// The span `mem_growth` covers, for the header and the detail pane.
    pub fn growth_window(&self, pid: u32) -> Option<Duration> {
        let series = self.proc_hist.get(&pid)?;
        (series.mem.len() >= MIN_GROWTH_SAMPLES)
            .then(|| self.refresh * (series.mem.len() as u32 - 1))
    }

    /// Tell this host's sampler whether thread rows are wanted. The rows
    /// arrive with the next sample; until then the view shows what it has.
    pub fn sync_thread_sampling(&self) {
        if let Some(switch) = self.source.threads_switch() {
            switch.store(self.cfg.show_threads, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Recompute the filtered, sorted (or tree-ordered) process view and keep
    /// the highlight on the same process rather than the same row number.
    pub fn rebuild_view(&mut self) {
        let hide_threads =
            !self.cfg.show_threads && crate::metrics::threads_are_distinguishable(&self.snap.procs);
        self.refresh_filter_ports();
        let cx = filter::Context {
            ports: self.filter.needs_ports().then_some(&self.filter_ports.1),
            cpu_scale: self.cpu_scale(),
        };
        // Positions rather than copies: a row carries its command line,
        // executable and working directory, and copying every one that
        // matched on every refresh was most of what rebuilding the view cost.
        let procs = &self.snap.procs;
        let mut rows: Vec<usize> = procs
            .iter()
            .enumerate()
            // A pinned process stays visible through the filter and the thread
            // hiding: pinning it is a more specific instruction than either.
            .filter(|(_, p)| {
                self.pinned.contains(&p.pid)
                    || ((!hide_threads || p.threads.is_some()) && self.filter.matches_in(p, cx))
            })
            .map(|(i, _)| i)
            .collect();

        if self.cfg.tree {
            let matched: Vec<&ProcRow> = rows.iter().map(|&i| &procs[i]).collect();
            self.tree_rows = tree::flatten_collapsed(
                &matched,
                self.cfg.sort_by,
                self.cfg.sort_desc,
                &self.collapsed,
            );
            rows = self.tree_rows.iter().map(|t| rows[t.index]).collect();
        } else {
            self.tree_rows.clear();
            let desc = self.cfg.sort_desc;
            match self.cfg.sort_by {
                // Growth is a property of the series, not of the row, so the
                // generic comparator cannot see it. Looked up once per row
                // rather than once per comparison.
                SortBy::Growth => {
                    let mut keyed: Vec<(i64, u32, usize)> = rows
                        .iter()
                        .map(|&i| {
                            let p = &procs[i];
                            (self.mem_growth(p.pid).unwrap_or(i64::MIN), p.pid, i)
                        })
                        .collect();
                    keyed.sort_unstable_by(|a, b| {
                        let primary = if desc { b.0.cmp(&a.0) } else { a.0.cmp(&b.0) };
                        primary.then(a.1.cmp(&b.1))
                    });
                    rows = keyed.into_iter().map(|(_, _, i)| i).collect();
                }
                // Unstable is safe: the comparator breaks every tie on PID,
                // so no two rows compare equal.
                key => {
                    rows.sort_unstable_by(|&a, &b| sort::compare(&procs[a], &procs[b], key, desc))
                }
            }
            // Pins float to the top of a flat list. In tree view they do not:
            // the ordering there is structural, and hoisting a child out of its
            // parent would draw a tree that is not one.
            if !self.pinned.is_empty() {
                let pinned = &self.pinned;
                let (mut top, rest): (Vec<usize>, Vec<usize>) =
                    rows.into_iter().partition(|&i| pinned.contains(&procs[i].pid));
                top.extend(rest);
                rows = top;
            }
        }

        self.rows = rows;

        self.selected = match self.selected_pid.and_then(|pid| self.index_of_pid(pid)) {
            Some(i) => i,
            None => self.selected.min(self.rows.len().saturating_sub(1)),
        };
        self.selected_pid = self.selected_row().map(|r| r.pid);
        self.clamp_scroll();
    }

    // ---------------------------------------------------------------- fleet

    /// Every host crabmon is watching. Empty for a single-machine run, which
    /// is what keeps the fleet layout out of everyone else's way.
    ///
    /// In the order the table draws them: sorted by `fleet_sort`.
    pub fn fleet(&self) -> Vec<crate::fleet::FleetHost> {
        let mut hosts = self.source.fleet();
        crate::fleet::sort_hosts(
            &mut hosts,
            self.fleet_sort,
            self.fleet_sort_desc,
            self.cfg.show_virtual_ifaces,
            |h| self.fleet_alert_count(h),
        );
        hosts
    }

    /// How many rules are firing on a fleet host: the selected host's live
    /// engine, or the one parked for it.
    /// Silenced rules are not counted: the column answers "which machine
    /// needs me", and a muted rule is one somebody has already said does not.
    /// Decided now rather than at the host's last evaluation, so a silence
    /// set with `S` empties the column at once, not at each host's next frame.
    pub fn fleet_alert_count(&self, host: &crate::fleet::FleetHost) -> usize {
        let hosts = [host.target.as_str(), host.snapshot.host.hostname.as_str()];
        let at = host.snapshot.taken_at_unix;
        let paging = |active: &[ActiveAlert]| {
            active
                .iter()
                .filter(|a| {
                    let (windows, muted) = (&self.cfg.silences, &self.muted);
                    crate::silence::covering(windows, muted, &a.name, &a.subject, &hosts, at)
                        .is_none()
                })
                .count()
        };
        if host.index == self.source.selected_host() {
            return paging(&self.active_alerts);
        }
        self.host_alerts.get(&host.target).map_or(0, |(_, active)| paging(active))
    }

    /// Run the rules for every fleet host but the selected one, against its
    /// latest frame. Only the selected host's rules used to run at all, so a
    /// machine nobody had opened could cross every threshold in the file
    /// unseen — the opposite of what a fleet table is for.
    fn evaluate_parked_hosts(&mut self) {
        if self.source.timeline().is_some() {
            return;
        }
        let selected = self.source.selected_host();
        let now = self.started.elapsed().as_secs();
        let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        for host in self.source.fleet() {
            // Still connecting is not news; a host that has never answered
            // and says why is, or one down from the start never appears.
            if !host.waiting || host.error.is_some() {
                self.events.host_live(
                    &host.target,
                    host.is_live(),
                    host.error.as_deref(),
                    now_unix,
                );
            }
            if host.index == selected {
                continue;
            }
            let (engine, active) =
                self.host_alerts.entry(host.target.clone()).or_insert_with(|| {
                    let mut engine = AlertEngine::configured(&self.cfg);
                    self.pager.restore(&host.target, &mut engine);
                    (engine, Vec::new())
                });
            if !host.is_live() {
                // An unobserved interval cannot count toward a hold time, and
                // a host that is not answering is not over any threshold.
                engine.interrupt();
                continue;
            }
            let at = host.snapshot.taken_at_unix;
            if self.host_alert_seen.get(&host.target) == Some(&at) {
                continue;
            }
            self.host_alert_seen.insert(host.target.clone(), at);
            engine.muted = self.muted.clone();
            engine.host = host.target.clone();
            *active = engine.evaluate(&host.snapshot, now);
            self.events.observe(&host.target, &host.snapshot);
            self.events.alerts(&host.target, engine);
        }
    }

    /// Cycle the fleet table's sort key, each starting in its natural
    /// direction.
    fn set_fleet_sort(&mut self, key: crate::fleet::FleetSort) {
        self.pin_fleet_cursor();
        self.fleet_sort = key;
        self.fleet_sort_desc = key.default_desc();
        self.set_fleet_sort_status();
    }

    /// Remember which host the cursor is on before the order changes. Only a
    /// cursor that had been moved used to be remembered, so the first re-sort
    /// left it on row 0 — by then a different host. Found on a real fleet.
    fn pin_fleet_cursor(&mut self) {
        if self.fleet_cursor.is_none() {
            self.fleet_cursor = self.fleet().get(self.fleet_selected).map(|h| h.index);
        }
    }

    fn set_fleet_sort_status(&mut self) {
        self.set_status(format!(
            "fleet sorted by {} {}",
            self.fleet_sort.name(),
            if self.fleet_sort_desc { "↓" } else { "↑" }
        ));
    }

    /// Keep the fleet cursor on the host it was on, wherever a re-sort has
    /// moved that host's row. Called by the table with the order it drew.
    pub fn follow_fleet_cursor(&mut self, hosts: &[crate::fleet::FleetHost]) {
        if let Some(index) = self.fleet_cursor
            && let Some(row) = hosts.iter().position(|h| h.index == index)
        {
            self.fleet_selected = row;
        }
    }

    pub fn in_fleet(&self) -> bool {
        self.cfg.layout == Layout::Fleet
    }

    /// The host the rest of the program is drawing — which is not necessarily
    /// the row the fleet cursor is on, because moving the cursor must not
    /// re-point every other panel at a different machine on the way past.
    pub fn fleet_target(&self) -> Option<String> {
        // Not `fleet()`: that copies every host's whole frame, and this is
        // asked on every tick and for every row the fleet table draws.
        self.source.host_target(self.source.selected_host())
    }

    /// Told by the fleet table how many rows it can show, and how many there
    /// are, so the selection and viewport stay inside it.
    pub fn set_fleet_page(&mut self, page: usize, len: usize) {
        self.fleet_page = page.max(1);
        self.fleet_len = len;
        self.clamp_fleet_scroll();
    }

    fn clamp_fleet_scroll(&mut self) {
        if self.fleet_len == 0 {
            self.fleet_selected = 0;
            self.fleet_scroll = 0;
            return;
        }
        self.fleet_selected = self.fleet_selected.min(self.fleet_len - 1);
        if self.fleet_selected < self.fleet_scroll {
            self.fleet_scroll = self.fleet_selected;
        } else if self.fleet_selected >= self.fleet_scroll + self.fleet_page {
            self.fleet_scroll = self.fleet_selected + 1 - self.fleet_page;
        }
        self.fleet_scroll = self.fleet_scroll.min(self.fleet_len.saturating_sub(self.fleet_page));
    }

    fn move_fleet_selection(&mut self, delta: isize) {
        if self.fleet_len == 0 {
            return;
        }
        let next = (self.fleet_selected as isize + delta).clamp(0, self.fleet_len as isize - 1);
        self.fleet_selected = next as usize;
        self.fleet_cursor = self.fleet().get(self.fleet_selected).map(|h| h.index);
        self.clamp_fleet_scroll();
    }

    /// Point the rest of the program at the host under the cursor, and go
    /// back to the dashboard to look at it.
    ///
    /// The histories are per-source and the selected process is per-host, so
    /// both are cleared: carrying one machine's CPU chart onto another's
    /// dashboard would draw a line that never happened.
    fn open_host(&mut self) {
        let hosts = self.fleet();
        let Some(host) = hosts.get(self.fleet_selected) else { return };
        let target = host.target.clone();
        if self.source.selected_host() != host.index {
            if let Some(previous) = self.fleet_target() {
                // Parked, and still evaluated every tick from here on — from
                // its next frame: this one it has already seen.
                self.host_alert_seen.insert(previous.clone(), self.snap.taken_at_unix);
                let old = std::mem::replace(&mut self.alerts, AlertEngine::configured(&self.cfg));
                self.host_alerts.insert(previous, (old, std::mem::take(&mut self.active_alerts)));
            }
            if let Some((engine, active)) = self.host_alerts.remove(&target) {
                self.alerts = engine;
                self.active_alerts = active;
            } else {
                self.pager.restore(&target, &mut self.alerts);
            }
        }
        self.source.select_host(host.index);
        self.snap = self.source.peek().map(Into::into).unwrap_or_else(|| host.snapshot.clone());
        self.reset_histories();
        self.selected = 0;
        self.selected_pid = None;
        self.tagged.clear();
        self.pinned.clear();
        self.collapsed.clear();
        self.cfg.layout = Layout::Dashboard;
        self.rebuild_view();
        self.set_status(format!("watching {target}"));
    }

    /// Drop every time series. Used when the numbers start describing a
    /// different machine.
    fn reset_histories(&mut self) {
        let hist = || History::new(self.cfg.history_len);
        self.cpu_hist = hist();
        self.per_core_hist.clear();
        self.mem_hist = hist();
        self.swap_hist = hist();
        self.net_rx_hist = hist();
        self.net_tx_hist = hist();
        self.disk_r_hist = hist();
        self.disk_w_hist = hist();
        self.proc_hist.clear();
    }

    /// The next layout, skipping the fleet table when there is no fleet.
    ///
    /// Cycling with Tab should not stop at a panel that has nothing to show;
    /// `--layout fleet` still reaches it, and says why it is empty.
    fn step_layout(&self, forward: bool) -> Layout {
        let next = |l: Layout| if forward { l.next() } else { l.prev() };
        let mut candidate = next(self.cfg.layout);
        if candidate == Layout::Fleet && self.fleet().is_empty() {
            candidate = next(candidate);
        }
        candidate
    }

    /// The aggregate table shown when grouping is active.
    pub fn groups(&self) -> Vec<GroupRow> {
        group_rows(self.rows().iter(), self.cfg.group_by, &self.snap)
    }

    pub fn grouped(&self) -> bool {
        self.cfg.group_by != GroupBy::None
    }

    /// Listening ports for every process, for a filter with a `port:` term.
    /// Read at most once per sample, and only while such a filter is set:
    /// it walks every process's fd table, which the PORTS column avoids by
    /// asking only about the rows on screen. Another host's processes cannot
    /// be looked up here, so under `--remote` and `--replay` the table is
    /// empty and the term matches nothing.
    fn refresh_filter_ports(&mut self) {
        if !self.filter.needs_ports() {
            self.filter_ports = (u64::MAX, HashMap::new());
            return;
        }
        if self.filter_ports.0 == self.generation {
            return;
        }
        let ports = match self.samples_this_host() {
            true => {
                let pids: Vec<u32> = self.snap.procs.iter().map(|p| p.pid).collect();
                sockets::listening_ports(&pids)
            }
            false => HashMap::new(),
        };
        self.filter_ports = (self.generation, ports);
    }

    /// Listening ports for the rows on screen, refreshed at most once per
    /// sample. The draw loop runs several times a second even when nothing
    /// changes, and this is the one column that costs syscalls.
    pub fn refresh_ports(&mut self, visible: &[u32]) {
        if self.ports_at.0 == self.generation && self.ports_at.1 == visible {
            return;
        }
        // The local /proc/net tables say nothing about another host's
        // processes; joining them by PID attributed local listeners to remote
        // rows. An empty map draws `-`, which is the honest answer.
        self.ports = match self.samples_this_host() {
            true => sockets::listening_ports(visible),
            false => HashMap::new(),
        };
        self.ports_at = (self.generation, visible.to_vec());
    }

    /// Told by the grouped view how many rows it can show, and how many there
    /// are, so the selection and viewport stay inside the table.
    pub fn set_group_page(&mut self, page: usize, len: usize) {
        self.group_page = page.max(1);
        self.group_len = len;
        self.clamp_group_scroll();
    }

    fn clamp_group_scroll(&mut self) {
        if self.group_len == 0 {
            self.group_selected = 0;
            self.group_scroll = 0;
            return;
        }
        self.group_selected = self.group_selected.min(self.group_len - 1);
        if self.group_selected < self.group_scroll {
            self.group_scroll = self.group_selected;
        } else if self.group_selected >= self.group_scroll + self.group_page {
            self.group_scroll = self.group_selected + 1 - self.group_page;
        }
        self.group_scroll = self.group_scroll.min(self.group_len.saturating_sub(self.group_page));
    }

    fn move_group_selection(&mut self, delta: isize) {
        if self.group_len == 0 {
            return;
        }
        let next = (self.group_selected as isize + delta).clamp(0, self.group_len as isize - 1);
        self.group_selected = next as usize;
        self.clamp_group_scroll();
    }

    /// Open the selected group: filter the process table down to it and leave
    /// the aggregate view. Without this the grouped view is a dead end — it can
    /// tell you docker.service is eating the machine but not which process.
    fn open_group(&mut self) {
        let groups = self.groups();
        let Some(group) = groups.get(self.group_selected) else { return };
        let name = group.name.clone();
        // Filter terms are whitespace-separated, so a name with a space in it
        // cannot be expressed as one. Say so rather than filtering to nonsense.
        if name.split_whitespace().count() > 1 {
            self.set_status(format!("cannot filter on a name with spaces: {name}"));
            return;
        }
        let field = match self.cfg.group_by {
            GroupBy::Service => "service",
            GroupBy::Container => "container",
            GroupBy::User => "user",
            GroupBy::None => return,
        };
        self.filter_text = format!("{field}:{}", name.to_lowercase());
        self.apply_filter();
        self.cfg.group_by = GroupBy::None;
        self.set_status(format!("{field}: {name}"));
    }

    /// Pin or unpin the selected process.
    /// Fold or unfold the subtree under the cursor.
    fn toggle_collapse(&mut self) {
        if !self.cfg.tree {
            self.set_status("folding needs the tree view (T)");
            return;
        }
        let Some(pid) = self.selected_row().map(|r| r.pid) else { return };
        // A leaf has nothing to fold, and a marker on one would be noise.
        let has_children = self
            .tree_rows
            // Positional: `tree_rows[k]` describes `rows()[k]`. Its `index`
            // is the row's place before tree ordering, and looking that up in
            // the ordered rows checked some other process for children.
            .get(self.selected)
            .filter(|_| self.rows().get(self.selected).is_some_and(|r| r.pid == pid))
            .is_some_and(|t| t.children > 0);
        if !has_children && !self.collapsed.contains(&pid) {
            self.set_status("nothing to fold under this process");
            return;
        }
        if !self.collapsed.insert(pid) {
            self.collapsed.remove(&pid);
        }
        self.rebuild_view();
    }

    fn toggle_pin(&mut self) {
        let Some(row) = self.selected_row() else { return };
        let (pid, name) = (row.pid, row.name.clone());
        if self.pinned.remove(&pid) {
            self.set_status(format!("unpinned {name}"));
        } else {
            self.pinned.insert(pid);
            self.set_status(format!("pinned {name} ({pid})"));
        }
        self.rebuild_view();
    }

    pub fn index_of_pid(&self, pid: u32) -> Option<usize> {
        self.rows.iter().position(|&i| self.snap.procs[i].pid == pid)
    }

    pub fn rows(&self) -> Rows<'_> {
        Rows { procs: &self.snap.procs, order: &self.rows }
    }

    pub fn selected_row(&self) -> Option<&ProcRow> {
        self.rows().get(self.selected)
    }

    /// Brighten or dim the local screen by one step.
    ///
    /// Only for the machine crabmon is running on: under `--remote` or
    /// `--replay` the backlight on the screen is somebody else's, and writing
    /// this machine's sysfs would change a display that was never being shown.
    fn adjust_backlight(&mut self, up: bool) {
        if !self.samples_this_host() {
            self.set_status("the backlight is only adjustable on this machine");
            return;
        }
        let msg = match crate::metrics::backlight::adjust(&self.backlight_root, up) {
            Ok(m) | Err(m) => m,
        };
        self.set_status(msg);
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status = Some((msg.into(), Instant::now()));
    }

    /// Status messages fade after a few seconds so they do not look like state.
    pub fn status_text(&self) -> Option<&str> {
        match &self.status {
            Some((m, at)) if at.elapsed() < Duration::from_secs(5) => Some(m.as_str()),
            _ => None,
        }
    }

    // ------------------------------------------------------------ selection

    fn clamp_scroll(&mut self) {
        let page = self.page.max(1);
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + page {
            self.scroll = self.selected + 1 - page;
        }
        let max_scroll = self.rows.len().saturating_sub(page);
        self.scroll = self.scroll.min(max_scroll);
    }

    pub fn set_page(&mut self, page: usize) {
        self.page = page.max(1);
        self.clamp_scroll();
    }

    pub fn select(&mut self, index: usize) {
        if self.rows.is_empty() {
            self.selected = 0;
            self.selected_pid = None;
            return;
        }
        self.selected = index.min(self.rows.len() - 1);
        self.selected_pid = self.selected_row().map(|r| r.pid);
        self.clamp_scroll();
    }

    pub fn move_selection(&mut self, delta: isize) {
        if self.in_fleet() {
            self.move_fleet_selection(delta);
            return;
        }
        if self.grouped() {
            self.move_group_selection(delta);
            return;
        }
        let next = (self.selected as isize + delta).max(0) as usize;
        self.select(next);
    }

    // ---------------------------------------------------------------- input

    pub fn on_key(&mut self, key: KeyEvent) -> Action {
        let action = self.handle_key(key);
        self.ask_fleet();
        action
    }

    fn handle_key(&mut self, key: KeyEvent) -> Action {
        // Ctrl-C must always quit: in raw mode the terminal will not do it for us.
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return Action::Quit;
        }
        // Ctrl-R, in every mode: a config edited mid-incident is exactly
        // when restarting costs the most, and `r` is renice.
        if key.code == KeyCode::Char('r') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.reload_config();
            return Action::None;
        }
        // A chord is not its letter. Terminals deliver Ctrl-U as `u` with the
        // control modifier, and every handler below matched on the letter
        // alone — so Ctrl-U typed into the filter prompt inserted a `u`
        // (found on a real host, where it turned `sleep` into `usleep`), and in
        // the process table it opened the unit pane. Ctrl and Alt chords are
        // line editing where there is a line and nothing where there is not.
        // AltGr reports as both, and is how some layouts type `@` and `\`, so
        // a key with both is still a character.
        // A chord `[keys]` rebinds in the main view is the one exception: it
        // has been given a meaning there.
        if let KeyCode::Char(c) = key.code {
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
            let alt = key.modifiers.contains(KeyModifiers::ALT);
            let rebound =
                self.mode == Mode::Normal && self.keymap.translate(key).is_none_or(|k| k != key);
            if ctrl != alt && !rebound {
                self.edit_line(c, ctrl);
                return Action::None;
            }
        }
        match self.mode {
            Mode::Normal => match self.keymap.translate(key) {
                Some(key) => self.on_normal_key(key),
                None => Action::None,
            },
            Mode::Filter => {
                self.on_filter_key(key);
                Action::None
            }
            Mode::SignalMenu => {
                self.on_signal_menu_key(key);
                Action::None
            }
            Mode::ConfirmKill => {
                self.on_confirm_key(key);
                Action::None
            }
            Mode::Renice => {
                self.on_renice_key(key);
                Action::None
            }
            Mode::IoPriority => {
                self.on_ioprio_key(key);
                Action::None
            }
            Mode::Affinity => {
                self.on_affinity_key(key);
                Action::None
            }
            Mode::Seek => {
                self.on_seek_key(key);
                Action::None
            }
            Mode::Unit => {
                self.on_unit_key(key);
                Action::None
            }
            Mode::Silence => {
                self.on_silence_key(key);
                Action::None
            }
            Mode::Note => {
                self.on_note_key(key);
                Action::None
            }
            Mode::Detail
            | Mode::Help
            | Mode::Alerts
            | Mode::AuditLog
            | Mode::Events
            | Mode::Exits
            | Mode::Connections
            | Mode::Cost
            | Mode::FleetSearch
            | Mode::Profile => {
                self.on_popup_key(key);
                Action::None
            }
        }
    }

    /// Enter a popup, always from the top: leaving a scrolled help open and
    /// coming back to the middle of it reads as a rendering bug.
    fn open_popup(&mut self, mode: Mode) {
        self.popup_scroll = 0;
        self.popup_cursor = 0;
        self.popup_query.clear();
        self.popup_typing = false;
        self.mode = mode;
    }

    /// Whether the open popup has a cursor and a search: the two that list
    /// things worth going to.
    fn popup_navigable(&self) -> bool {
        matches!(self.mode, Mode::Events | Mode::Alerts | Mode::Connections | Mode::FleetSearch)
    }

    /// The events the popup shows, newest first: those of the chosen source,
    /// at or above the chosen level, that mention the search.
    pub fn visible_events(&self) -> Vec<&crate::events::Event> {
        let needle = self.popup_query.to_lowercase();
        self.events
            .newest_first()
            .filter(|e| self.event_source.is_none_or(|s| e.source == s))
            .filter(|e| e.level >= self.event_level)
            .filter(|e| e.mentions(&needle))
            .collect()
    }

    /// The alerts popup's rows: the rules, what they did, and what
    /// delivering it said, narrowed by the search and by `f`.
    pub fn visible_alert_rows(&self) -> Vec<AlertRow<'_>> {
        let needle = self.popup_query.to_lowercase();
        let firing = |name: &str| self.active_alerts.iter().any(|a| a.name == name);
        // Worst first, and in the config's order within one severity.
        let mut rules: Vec<_> = self.alerts.rules.iter().collect();
        rules.sort_by_key(|r| std::cmp::Reverse(r.severity));
        let mut rows: Vec<AlertRow> = rules
            .into_iter()
            .filter(|r| !self.alerts_firing_only || firing(&r.name))
            .filter(|r| {
                needle.is_empty()
                    || r.name.to_lowercase().contains(&needle)
                    || format!("{:?}", r.kind).to_lowercase().contains(&needle)
                    || r.target.to_lowercase().contains(&needle)
                    || r.query.to_lowercase().contains(&needle)
            })
            .map(AlertRow::Rule)
            .collect();
        rows.extend(
            self.alerts
                .history()
                .filter(|e| !self.alerts_firing_only || firing(&e.name))
                .filter(|e| {
                    needle.is_empty()
                        || e.name.to_lowercase().contains(&needle)
                        || e.subject.to_lowercase().contains(&needle)
                })
                .map(AlertRow::History),
        );
        if !self.alerts_firing_only {
            rows.extend(
                self.alert_notes
                    .iter()
                    .rev()
                    .filter(|(_, note)| needle.is_empty() || note.to_lowercase().contains(&needle))
                    .map(|(at, note)| AlertRow::Note(*at, note.as_str())),
            );
        }
        rows
    }

    /// Keys of the events and alerts popups beyond scrolling: a search, the
    /// popup's own narrowing, a cursor, and Enter to go to the row.
    /// Returns whether the key was theirs.
    fn on_navigable_popup_key(&mut self, key: KeyEvent) -> bool {
        if self.popup_typing {
            match key.code {
                KeyCode::Esc => {
                    self.popup_query.clear();
                    self.popup_typing = false;
                }
                KeyCode::Enter => self.popup_typing = false,
                KeyCode::Backspace => {
                    self.popup_query.pop();
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.popup_query.push(c)
                }
                KeyCode::Char('u') => self.popup_query.clear(),
                _ => {}
            }
            self.popup_cursor = 0;
            self.popup_scroll = 0;
            return true;
        }
        let page = self.popup_page().max(1) as usize;
        match key.code {
            KeyCode::Char('/') => {
                self.popup_typing = true;
                return true;
            }
            // A search that is set is cleared first; Esc again closes.
            KeyCode::Esc if !self.popup_query.is_empty() => {
                self.popup_query.clear();
            }
            KeyCode::Char('s') if self.mode == Mode::Events => {
                use crate::events::Source;
                self.event_source = match self.event_source {
                    None => Some(Source::ALL[0]),
                    Some(s) => {
                        let i = Source::ALL.iter().position(|x| *x == s).unwrap_or(0);
                        Source::ALL.get(i + 1).copied()
                    }
                };
            }
            KeyCode::Char('w') if self.mode == Mode::Events => {
                use crate::events::Level;
                self.event_level = match self.event_level {
                    Level::Ok | Level::Info => Level::Warn,
                    Level::Warn => Level::Crit,
                    Level::Crit => Level::Ok,
                };
            }
            KeyCode::Char('f') if self.mode == Mode::Alerts => {
                self.alerts_firing_only = !self.alerts_firing_only;
            }
            KeyCode::Down | KeyCode::Char('j') => return self.move_popup_cursor(1),
            KeyCode::Up | KeyCode::Char('k') => return self.move_popup_cursor(-1),
            KeyCode::PageDown | KeyCode::Char(' ') => return self.move_popup_cursor(page as isize),
            KeyCode::PageUp => return self.move_popup_cursor(-(page as isize)),
            KeyCode::Home => return self.move_popup_cursor(isize::MIN / 2),
            KeyCode::End => return self.move_popup_cursor(isize::MAX / 2),
            KeyCode::Enter => {
                match self.mode {
                    Mode::Events => self.go_to_event(),
                    Mode::Connections => self.go_to_peer(),
                    Mode::FleetSearch => self.go_to_hit(),
                    _ => self.go_to_alert_row(),
                }
                return true;
            }
            _ => return false,
        }
        self.popup_cursor = 0;
        self.popup_scroll = 0;
        true
    }

    fn move_popup_cursor(&mut self, delta: isize) -> bool {
        let len = self.popup_lines();
        if len == 0 {
            return true;
        }
        let next = (self.popup_cursor as isize).saturating_add(delta).clamp(0, len as isize - 1);
        self.popup_cursor = next as usize;
        let page = self.popup_page().max(1) as usize;
        if self.popup_cursor < self.popup_scroll {
            self.popup_scroll = self.popup_cursor;
        } else if self.popup_cursor >= self.popup_scroll + page {
            self.popup_scroll = self.popup_cursor + 1 - page;
        }
        true
    }

    /// What a search of the fleet has found; the error is a query that does
    /// not parse. Nothing until the query is entered: each letter of it would
    /// be a question put to every host.
    pub fn fleet_found(&self) -> Result<crate::fleet::Found, String> {
        if self.popup_typing || self.popup_query.trim().is_empty() {
            return Ok(Default::default());
        }
        let filter = crate::filter::parse(&self.popup_query)?;
        if filter.needs_ports() {
            return Err("port: can only be asked about this machine".into());
        }
        Ok(crate::fleet::search(&self.source.fleet(), &self.popup_query, &filter))
    }

    fn go_to_hit(&mut self) {
        let found = self.fleet_found().unwrap_or_default();
        let Some(hit) = found.hits.get(self.popup_cursor) else { return };
        let Some(row) = self.fleet().iter().position(|h| h.index == hit.host) else { return };
        self.mode = Mode::Normal;
        self.fleet_selected = row;
        self.fleet_cursor = Some(hit.host);
        self.open_host();
        self.go_to_process(hit.process.pid);
    }

    /// Tell a fleet what is needed of the hosts nobody has opened. Their
    /// processes are most of what they would send, so those are asked for
    /// only by a rule that reads them, or for as long as a search is open.
    fn ask_fleet(&mut self) {
        let everything = self.alerts.rules.iter().any(|r| r.reads_processes());
        let searching = self.mode == Mode::FleetSearch
            && !self.popup_typing
            && crate::filter::parse(&self.popup_query).is_ok_and(|f| !f.needs_ports());
        let query = self.popup_query.clone();
        self.source.ask_fleet(
            everything,
            Some(query.as_str()).filter(|q| searching && !q.trim().is_empty()),
        );
    }

    /// The connections popup's rows, narrowed by the search.
    pub fn visible_peers(&self) -> Vec<crate::metrics::peers::Peer> {
        let Some(Ok(found)) = self.connections.as_ref().and_then(|w| w.latest()) else {
            return Vec::new();
        };
        let needle = self.popup_query.to_lowercase();
        found.peers.iter().filter(|p| p.mentions(&needle)).cloned().collect()
    }

    fn go_to_peer(&mut self) {
        let peer = self.visible_peers().into_iter().nth(self.popup_cursor);
        match peer.map(|p| p.pid) {
            Some(Some(pid)) => {
                self.mode = Mode::Normal;
                self.go_to_process(pid);
            }
            Some(None) => self.set_status("whose connection that is needs root to see"),
            None => {}
        }
    }

    /// Enter in the events popup: to the host it happened on, and then to
    /// what it was about — the process, the unit's own popup, or the rule.
    fn go_to_event(&mut self) {
        use crate::events::Subject;
        let Some(event) = self.visible_events().get(self.popup_cursor).map(|e| (*e).clone()) else {
            return;
        };
        self.mode = Mode::Normal;
        if !event.host.is_empty() && self.fleet_target().as_deref() != Some(event.host.as_str()) {
            let hosts = self.fleet();
            match hosts.iter().position(|h| h.target == event.host) {
                Some(i) => {
                    self.fleet_selected = i;
                    self.open_host();
                }
                None => {
                    self.set_status(format!("{} is not in this fleet", event.host));
                    return;
                }
            }
        }
        match event.subject {
            // The timeline outlives processes, and their numbers are used
            // again: one started since is not the one this is about.
            Some(Subject::Process(pid))
                if self.snap.procs.iter().any(|p| {
                    p.pid == pid && p.start_time_unix > event.at_unix.saturating_add(2)
                }) =>
            {
                self.set_status(format!("pid {pid} is a different process now"));
            }
            Some(Subject::Process(pid)) => self.go_to_process(pid),
            Some(Subject::Unit { name, user }) => self.open_unit_named(name, Some(user)),
            Some(Subject::Rule(rule)) => {
                self.open_popup(Mode::Alerts);
                self.popup_query = rule.to_lowercase();
            }
            Some(
                Subject::Storage { .. }
                | Subject::Clock
                | Subject::Mount(_)
                | Subject::Timer(_)
                | Subject::Hardware(_)
                | Subject::Link(_)
                | Subject::Probe(_)
                | Subject::Metric(_),
            )
            | None => {}
        }
    }

    /// Enter in the alerts popup: a rule that counts or watches processes
    /// filters the table to them; any other has nowhere to go.
    fn go_to_alert_row(&mut self) {
        let name = match self.visible_alert_rows().get(self.popup_cursor) {
            Some(AlertRow::Rule(r)) => r.name.clone(),
            Some(AlertRow::History(e)) => e.name.clone(),
            _ => return,
        };
        let Some(rule) = self.alerts.rules.iter().find(|r| r.name == name) else { return };
        // A `proc` rule counts the processes its query matches, and a
        // `trend` over processes follows them; every other kind is about the
        // machine, or about units, whose `query` names those.
        let query = match rule.kind {
            crate::alerts::AlertKind::Proc | crate::alerts::AlertKind::Trend => rule.query.clone(),
            _ => String::new(),
        };
        if query.trim().is_empty() {
            self.set_status(format!("{name} is not about processes: nothing to show"));
            return;
        }
        self.mode = Mode::Normal;
        self.filter_text = query;
        self.apply_filter();
        self.set_status(format!("processes {name} watches"));
    }

    /// Put the cursor on a process, filtering down to it when the current
    /// filter hides it.
    fn go_to_process(&mut self, pid: u32) {
        if !self.snap.procs.iter().any(|p| p.pid == pid) {
            self.set_status(format!("process {pid} is no longer running"));
            return;
        }
        if self.index_of_pid(pid).is_none() {
            self.filter_text = format!("pid:{pid}");
            self.apply_filter();
        }
        if let Some(i) = self.index_of_pid(pid) {
            self.select(i);
        }
        self.cfg.layout = Layout::Processes;
    }

    /// Popups scroll rather than truncating. The key list alone is longer than
    /// an 80x24 terminal can show, so the rows past the bottom used to be
    /// simply unreachable.
    fn on_popup_key(&mut self, key: KeyEvent) {
        if self.popup_navigable() && self.on_navigable_popup_key(key) {
            return;
        }
        let page = self.popup_page();
        match key.code {
            // The alerts popup is where a silence is wanted: the rule is in
            // front of you, firing.
            KeyCode::Char('S') if self.mode == Mode::Alerts => self.open_silence(),
            KeyCode::Char('p') if matches!(self.mode, Mode::Detail | Mode::Profile) => {
                self.start_profile()
            }
            KeyCode::Char('t') if self.mode == Mode::Profile => {
                self.profile_tree = !self.profile_tree;
                self.popup_scroll = 0;
            }
            KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') | KeyCode::Char('?') => {
                self.popup_scroll = 0;
                self.mode = Mode::Normal;
            }
            KeyCode::Down | KeyCode::Char('j') => self.scroll_popup(1),
            KeyCode::Up | KeyCode::Char('k') => self.scroll_popup(-1),
            KeyCode::PageDown | KeyCode::Char(' ') => self.scroll_popup(page),
            KeyCode::PageUp => self.scroll_popup(-page),
            KeyCode::Home => self.popup_scroll = 0,
            KeyCode::End => self.scroll_popup(isize::MAX / 2),
            _ => {}
        }
    }

    /// Sample the process in the detail pane, or the last one again, on a
    /// thread of its own: it takes seconds, and the screen must not stop.
    fn start_profile(&mut self) {
        if !self.samples_this_host() {
            self.set_status("only a process on this host can be profiled");
            return;
        }
        let subject = match (&self.mode, &self.profile) {
            // One at a time.
            (_, Some(ProfileRun { state: ProfileState::Running { started, .. }, .. }))
                if started.elapsed() < crate::profile::DURATION =>
            {
                None
            }
            (Mode::Profile, Some(last)) => Some((last.pid, last.name.clone())),
            _ => self.selected_row().map(|r| (r.pid, r.name.clone())),
        };
        if let Some((pid, name)) = subject {
            let (tx, result) = std::sync::mpsc::channel();
            let profiler = self.profiler;
            std::thread::spawn(move || {
                let _ = tx.send(profiler(pid, crate::profile::DURATION));
            });
            let state = ProfileState::Running { started: Instant::now(), result };
            self.profile = Some(ProfileRun { pid, name, state });
        }
        self.open_popup(Mode::Profile);
    }

    /// Take in a finished profile. Called as the popup is drawn.
    pub fn poll_profile(&mut self) {
        use std::sync::mpsc::TryRecvError;
        let Some(run) = &mut self.profile else { return };
        let ProfileState::Running { result, .. } = &run.state else { return };
        run.state = match result.try_recv() {
            Ok(Ok(profile)) => ProfileState::Done(profile),
            Ok(Err(why)) => ProfileState::Failed(why),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => ProfileState::Failed("sampling failed".into()),
        };
    }

    fn scroll_popup(&mut self, delta: isize) {
        let max = self.popup_lines().saturating_sub(self.popup_page().max(1) as usize);
        let next = (self.popup_scroll as isize).saturating_add(delta).clamp(0, max as isize);
        self.popup_scroll = next as usize;
    }

    /// Rows the open popup holds, so scrolling can stop at the end of them.
    pub fn popup_lines(&self) -> usize {
        match self.mode {
            Mode::Help => crate::ui::popups::help_lines(self).len(),
            Mode::Alerts => self.visible_alert_rows().len(),
            Mode::AuditLog => self.audit_entries.len(),
            Mode::Profile => match self.profile.as_ref().map(|r| &r.state) {
                Some(ProfileState::Done(p)) => match (&p.stacks, self.profile_tree) {
                    (Some(stacks), true) => stacks.lines(p.samples).len(),
                    _ => p.functions.len(),
                },
                _ => 0,
            },
            Mode::Connections => self.visible_peers().len(),
            Mode::FleetSearch => self.fleet_found().map_or(0, |f| f.hits.len()),
            Mode::Cost => self
                .timings
                .as_ref()
                .map_or(0, |t| crate::ui::cost::rows(&t.spent(), &self.cfg, self.refresh).len()),
            Mode::Exits => self.snap.exits.as_ref().map_or(0, |e| e.groups.len()),
            Mode::Events => self.visible_events().len(),
            Mode::Unit => crate::ui::popups::UNIT_FIELDS + self.unit_log.len(),
            Mode::Detail => {
                crate::ui::popups::DETAIL_FIELDS
                    + self.detail_sockets.len()
                    + self.detail_files.as_ref().map_or(0, Vec::len)
                    + self.detail_env.as_ref().map_or(0, Vec::len)
                    + self.detail_kwait.as_ref().map_or(0, |k| k.stack.frames().len())
            }
            _ => 0,
        }
    }

    /// Set by the popup as it draws, so paging matches what is on screen.
    pub fn popup_page(&self) -> isize {
        self.popup_height.max(1) as isize
    }

    fn on_normal_key(&mut self, key: KeyEvent) -> Action {
        match key.code {
            // Esc no longer quits: it clears the filter, which is what a filtered
            // list makes you reach for.
            KeyCode::Esc => {
                if self.filter_text.is_empty() {
                    return Action::None;
                }
                self.filter_text.clear();
                self.apply_filter();
            }
            KeyCode::Char('q') if key.modifiers == KeyModifiers::NONE => return Action::Quit,

            KeyCode::Down | KeyCode::Char('j') => self.move_selection(1),
            KeyCode::Up | KeyCode::Char('k') => self.move_selection(-1),
            KeyCode::PageDown => self.move_selection(self.page as isize),
            KeyCode::PageUp => self.move_selection(-(self.page as isize)),
            KeyCode::Home => {
                if self.in_fleet() {
                    self.move_fleet_selection(isize::MIN / 2);
                } else if self.grouped() {
                    self.move_group_selection(isize::MIN / 2);
                } else {
                    self.select(0);
                }
            }
            KeyCode::End => {
                if self.in_fleet() {
                    self.move_fleet_selection(isize::MAX / 2);
                } else if self.grouped() {
                    self.move_group_selection(isize::MAX / 2);
                } else {
                    self.select(self.rows.len().saturating_sub(1));
                }
            }

            KeyCode::Char('c') => self.set_sort(SortBy::Cpu),
            KeyCode::Char('m') => self.set_sort(SortBy::Mem),
            KeyCode::Char('p') => self.set_sort(SortBy::Pid),
            KeyCode::Char('n') => self.set_sort(SortBy::Name),
            KeyCode::Char('d') => self.set_sort(SortBy::Disk),
            // In the fleet table the sort keys sort hosts.
            KeyCode::Char('>') | KeyCode::Char('.') if self.in_fleet() => {
                self.set_fleet_sort(self.fleet_sort.next())
            }
            KeyCode::Char('<') | KeyCode::Char(',') if self.in_fleet() => {
                self.set_fleet_sort(self.fleet_sort.prev())
            }
            KeyCode::Char('s') if self.in_fleet() => {
                self.pin_fleet_cursor();
                self.fleet_sort_desc = !self.fleet_sort_desc;
                self.set_fleet_sort_status();
            }
            KeyCode::Char('>') | KeyCode::Char('.') => self.set_sort(self.cfg.sort_by.next()),
            KeyCode::Char('<') | KeyCode::Char(',') => self.set_sort(self.cfg.sort_by.prev()),
            KeyCode::Char('s') => {
                self.cfg.sort_desc = !self.cfg.sort_desc;
                self.rebuild_view();
            }

            KeyCode::Char('/') if self.in_fleet() && !self.fleet().is_empty() => {
                self.open_popup(Mode::FleetSearch);
                self.popup_typing = true;
            }
            KeyCode::Char('/') => {
                self.mode = Mode::Filter;
            }
            KeyCode::Char('T') => {
                self.cfg.tree = !self.cfg.tree;
                self.set_status(if self.cfg.tree { "tree view" } else { "flat view" });
                self.rebuild_view();
            }
            KeyCode::Tab => {
                self.maximized = None;
                self.cfg.layout = self.step_layout(true);
                self.set_status(format!("layout: {}", self.cfg.layout.name()));
            }
            KeyCode::BackTab => {
                self.maximized = None;
                self.cfg.layout = self.step_layout(false);
                self.set_status(format!("layout: {}", self.cfg.layout.name()));
            }
            KeyCode::Char('M') => self.cycle_maximized(),
            KeyCode::Char('%') => {
                use crate::config::CpuScale;
                self.cfg.procs.cpu_scale = match self.cfg.procs.cpu_scale {
                    CpuScale::Core => CpuScale::Machine,
                    CpuScale::Machine => CpuScale::Core,
                };
                self.set_status(match self.cfg.procs.cpu_scale {
                    CpuScale::Core => "process CPU% of one core",
                    CpuScale::Machine => "process CPU% of the whole machine",
                });
                // `cpu>` filters compare against what the column shows.
                self.rebuild_view();
            }
            KeyCode::Char('v') => {
                self.cfg.show_virtual_ifaces = !self.cfg.show_virtual_ifaces;
                self.set_status(if self.cfg.show_virtual_ifaces {
                    "counting virtual interfaces"
                } else {
                    "physical interfaces only"
                });
            }
            KeyCode::Char('H') => {
                self.cfg.show_threads = !self.cfg.show_threads;
                self.sync_thread_sampling();
                self.set_status(if self.cfg.show_threads {
                    "showing threads"
                } else {
                    "hiding threads"
                });
                self.rebuild_view();
            }
            KeyCode::Char('b') => self.adjust_backlight(true),
            KeyCode::Char('B') => self.adjust_backlight(false),
            KeyCode::Char('C') => {
                self.cfg.compact = self.cfg.compact.next();
                self.set_status(format!("compact layout: {}", self.cfg.compact.name()));
            }
            KeyCode::Char('g') => {
                self.cfg.group_sensors = !self.cfg.group_sensors;
                self.set_status(if self.cfg.group_sensors {
                    "sensors grouped"
                } else {
                    "sensors expanded"
                });
            }

            // Pause sampling so a spike can actually be read.
            KeyCode::Char('z') => {
                self.paused = !self.paused;
                // A pause stops `tick`, so a "sampling…" left over from the
                // last one would sit in the status line for good.
                self.stale = false;
                self.set_status(if self.paused { "paused" } else { "resumed" });
            }
            // Scrub a recording.
            KeyCode::Char('[') => self.scrub(-1),
            KeyCode::Char(']') => self.scrub(1),
            KeyCode::Char('{') => self.scrub(-10),
            KeyCode::Char('}') => self.scrub(10),
            KeyCode::Char('(') => self.jump_marker(false),
            KeyCode::Char(')') => self.jump_marker(true),
            KeyCode::Char('N') => {
                self.input.clear();
                self.input_error = None;
                self.mode = Mode::Note;
            }
            KeyCode::Char(':') => {
                if self.source.timeline().is_some() {
                    self.input.clear();
                    self.input_error = None;
                    self.mode = Mode::Seek;
                } else {
                    self.set_status("not a recording");
                }
            }

            // Tag the selected process for a bulk action.
            KeyCode::Char(' ') => {
                if self.grouped() {
                    self.set_status("grouped view: press Enter to open a group first");
                    return Action::None;
                }
                if let Some(pid) = self.selected_row().map(|r| r.pid) {
                    if !self.tagged.remove(&pid) {
                        self.tagged.insert(pid);
                    }
                    self.move_selection(1);
                }
            }
            KeyCode::Char('U') => {
                let n = self.tagged.len();
                self.tagged.clear();
                self.set_status(format!("untagged {n}"));
            }

            KeyCode::Char('G') => {
                self.cfg.group_by = self.cfg.group_by.next();
                self.group_selected = 0;
                self.group_scroll = 0;
                self.set_status(format!("group by {}", self.cfg.group_by.label()));
            }
            KeyCode::Char('W') => {
                if self.fleet().is_empty() {
                    self.set_status("not a fleet: start with --remote host-a,host-b,…");
                } else {
                    self.cfg.layout = match self.in_fleet() {
                        true => Layout::Dashboard,
                        false => Layout::Fleet,
                    };
                    self.set_status(format!("layout: {}", self.cfg.layout.name()));
                }
            }
            KeyCode::Char('y') => self.yank(),
            KeyCode::Char('L') => self.open_audit_log(),
            KeyCode::Char('X') => self.open_popup(Mode::Exits),
            KeyCode::Char('D') => match self.source.timings() {
                Some(timings) => {
                    timings.watch(true);
                    self.timings = Some(timings);
                    self.open_popup(Mode::Cost);
                }
                None => self.set_status("this crabmon is not the one sampling: nothing to time"),
            },
            KeyCode::Char('w') => match self.samples_this_host() {
                true => {
                    self.connections = Some(crate::metrics::peers::Watcher::start());
                    self.open_popup(Mode::Connections);
                }
                false => self.set_status("only this host's connections can be listed"),
            },

            // Saved filters on the number keys.
            KeyCode::Char(c @ '1'..='9') => {
                let index = c as usize - '1' as usize;
                match self.cfg.saved_filter_query(index) {
                    Some(query) => {
                        let name = self.cfg.saved_filters[index].name.clone();
                        self.filter_text = query;
                        self.apply_filter();
                        self.set_status(format!("filter: {name}"));
                    }
                    None => self.set_status(format!("no saved filter {}", index + 1)),
                }
            }
            KeyCode::Char('0') => {
                self.filter_text.clear();
                self.apply_filter();
                self.set_status("filter cleared");
            }

            KeyCode::Char('+') | KeyCode::Char('=') => self.nudge_refresh(-200),
            KeyCode::Char('-') | KeyCode::Char('_') => self.nudge_refresh(200),

            KeyCode::Enter => {
                if self.in_fleet() {
                    self.open_host();
                } else if self.grouped() {
                    self.open_group();
                } else if let Some(pid) = self.selected_row().map(|r| r.pid) {
                    // Fetched here rather than every tick: joining /proc/net
                    // against a process's fd table, and resolving every
                    // descriptor it holds, are only cheap for one PID.
                    //
                    // Only for a local process: reading /proc by PID while
                    // looking at another host showed whatever local program
                    // held that number, presented as the remote one's sockets
                    // and open files.
                    let local = self.samples_this_host();
                    self.detail_sockets = if local { sockets::for_pid(pid) } else { Vec::new() };
                    self.detail_files = if local { fds::open_files(pid) } else { None };
                    self.detail_oom = match local {
                        true => crate::metrics::procdetail::oom_score(pid),
                        false => Default::default(),
                    };
                    self.detail_ioprio = local.then(|| crate::metrics::ioprio::get(pid)).flatten();
                    self.detail_cgroup =
                        local.then(|| crate::metrics::procdetail::cgroup_path(pid)).flatten();
                    self.detail_env =
                        local.then(|| crate::metrics::procdetail::environment(pid)).flatten();
                    self.detail_kwait = local.then(|| crate::metrics::kstack::read(pid)).flatten();
                    self.open_popup(Mode::Detail);
                }
            }
            // The fourth knob: CPU priority does nothing for a process that
            // is saturating a disk, which is the one everybody actually wants
            // to turn down.
            KeyCode::Char('I') => self.open_ioprio(),
            // Fold the subtree under the cursor. Only in tree view, where
            // it is the one thing that makes a 200-child browser readable.
            KeyCode::Char('o') => self.toggle_collapse(),
            KeyCode::Char('O') => {
                let n = self.collapsed.len();
                self.collapsed.clear();
                self.set_status(format!("unfolded {n}"));
                self.rebuild_view();
            }
            KeyCode::Char('f') => self.toggle_pin(),
            KeyCode::Char('F') => {
                let n = self.pinned.len();
                self.pinned.clear();
                self.set_status(format!("unpinned {n}"));
                self.rebuild_view();
            }
            KeyCode::Char('?') | KeyCode::F(1) => self.open_popup(Mode::Help),
            KeyCode::Char('A') => self.open_affinity(),
            KeyCode::Char('r') => self.open_renice(),
            KeyCode::Char('t') => self.open_signal_menu(),
            KeyCode::Char('!') => self.open_popup(Mode::Alerts),
            KeyCode::Char('E') => self.open_popup(Mode::Events),
            KeyCode::Char('S') => self.open_silence(),
            KeyCode::Char('u') => self.open_unit(),
            KeyCode::Char('P') => return Action::Export,
            _ => {}
        }
        Action::None
    }

    /// Step through a recording. Inert on a live source.
    fn scrub(&mut self, delta: isize) {
        let Some((pos, len)) = self.source.timeline() else {
            self.set_status("not a recording");
            return;
        };
        let next = (pos as isize + delta).clamp(0, len.saturating_sub(1) as isize) as usize;
        self.go_to_frame_from(next, delta == 1);
        self.set_status(format!("frame {}/{}", next + 1, len));
    }

    /// Scan the recording at `path` on a thread of its own, for the frame
    /// times `:` seeks by and the markers `(` and `)` jump between. A long
    /// recording takes a while to read through, and the replay is usable
    /// from its first frame meanwhile.
    pub fn scan_replay(&mut self, recording: impl Into<crate::segments::Recording>) {
        let recording = recording.into();
        let rules = self.cfg.alerts.clone();
        let limit = self.cfg.max_frame_bytes;
        let (tx, rx) = std::sync::mpsc::channel();
        let spawned =
            std::thread::Builder::new().name("crabmon-timeline".into()).spawn(move || {
                let _ = tx.send(crate::record::scan_timeline_with_limit(recording, rules, limit));
            });
        if spawned.is_ok() {
            self.timeline_scan = Some(rx);
        }
    }

    /// Install a finished timeline scan.
    pub fn set_replay_timeline(&mut self, timeline: crate::record::Timeline) {
        self.timeline_scan = None;
        self.replay_timeline = Some(timeline);
    }

    fn poll_timeline_scan(&mut self) {
        let Some(rx) = &self.timeline_scan else { return };
        match rx.try_recv() {
            Ok(Ok(timeline)) => {
                let n = timeline.markers.len();
                self.set_replay_timeline(timeline);
                if n > 0 {
                    self.set_status(format!("{n} markers in this recording · ( ) to jump"));
                }
            }
            Ok(Err(e)) => {
                self.timeline_scan = None;
                self.set_status(format!("could not scan the recording: {e}"));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.timeline_scan = None,
        }
    }

    /// Jump to the previous or next marker: an alert firing or a kernel
    /// event, which is where a recording of an incident is worth reading.
    fn jump_marker(&mut self, forward: bool) {
        let Some((pos, len)) = self.source.timeline() else {
            self.set_status("not a recording");
            return;
        };
        let Some(timeline) = &self.replay_timeline else {
            self.set_status(match self.timeline_scan.is_some() {
                true => "still scanning the recording for markers",
                false => "no markers: the recording could not be scanned",
            });
            return;
        };
        let Some(marker) = timeline.neighbour(pos, forward).cloned() else {
            self.set_status(match forward {
                true => "no later markers",
                false => "no earlier markers",
            });
            return;
        };
        let target = marker.position.min(len.saturating_sub(1));
        self.go_to_frame(target);
        let kind = match marker.kind {
            crate::record::MarkerKind::Alert => "alert",
            crate::record::MarkerKind::Kernel => "kernel",
        };
        self.set_status(format!("{kind} {} · frame {}/{len}", marker.label, target + 1));
    }

    fn on_seek_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) if c.is_ascii_alphanumeric() || matches!(c, '#' | '+' | '-') => {
                self.input.push(c)
            }
            KeyCode::Enter => {
                let Some((pos, len)) = self.source.timeline() else {
                    self.close_prompt();
                    return;
                };
                // Times are known at once from an index; markers take a scan.
                let times = crate::record::Timeline {
                    at_unix: self.source.frame_times().unwrap_or_default().to_vec(),
                    ..Default::default()
                };
                let timeline = self.replay_timeline.as_ref().unwrap_or(&times);
                match crate::record::parse_seek(&self.input, pos, len, Some(timeline)) {
                    Ok(target) => {
                        self.input.clear();
                        self.close_prompt();
                        self.go_to_frame(target);
                        self.set_status(format!("frame {}/{len}", target + 1));
                    }
                    Err(e) => self.input_error = Some(e),
                }
            }
            _ => {}
        }
    }

    /// Show frame `next` of a recording, paused there.
    ///
    /// The rules start again from here: a jump is time nobody watched, the
    /// way switching fleet hosts is, and the alerts of the frame left behind
    /// stayed on the status line describing a moment no longer on screen.
    fn go_to_frame(&mut self, next: usize) {
        self.go_to_frame_from(next, false);
    }

    /// `continues`: a single step forward, which is the next frame anyone
    /// would have watched, so the events timeline carries on rather than
    /// starting again. Every other jump resets it. Either way the frame
    /// landed on is observed at once — stepping through an incident with `]`
    /// used to empty the timeline at every step. Found on a real recording.
    fn go_to_frame_from(&mut self, next: usize, continues: bool) {
        self.alerts = AlertEngine::configured(&self.cfg);
        self.replay_origin = None;
        self.active_alerts.clear();
        if !continues {
            self.events.reset();
        }
        self.source.seek(next);
        // Scrubbing implies stepping frame by frame rather than playing on.
        self.paused = true;
        // `peek`, not `snapshot`: snapshot would advance past the frame just
        // sought, so every step forward would move two frames.
        if let Some(snap) = self.source.peek() {
            self.snap = snap.into();
            let host = self.fleet_target().unwrap_or_default();
            self.events.observe(&host, &self.snap);
            self.rebuild_view();
        }
    }

    /// Copy the selected process's command line to the system clipboard.
    fn yank(&mut self) {
        let Some(row) = self.selected_row() else { return };
        let text = if row.cmd.is_empty() { row.name.clone() } else { row.cmd.clone() };
        let summary = crate::format::truncate_fit(&text, 40);
        match crate::clipboard::copy(&text) {
            Ok(()) => self.set_status(format!("copied: {summary}")),
            Err(e) => self.set_status(format!("copy failed: {e}")),
        }
    }

    fn open_audit_log(&mut self) {
        self.audit_entries = match &self.audit_path {
            Some(path) => audit::tail(path, 200),
            None => Vec::new(),
        };
        self.open_popup(Mode::AuditLog);
    }

    /// Record an action in the audit log, if one is configured.
    fn log_action(
        &mut self,
        action: audit::Action,
        pid: u32,
        name: &str,
        result: Result<(), &str>,
    ) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let outcome = match result {
            Ok(()) => String::new(),
            Err(e) => format!(": failed, {e}"),
        };
        let subject = if pid == 0 { name.to_string() } else { format!("{name} ({pid})") };
        let about = match (&action, pid) {
            (_, pid) if pid != 0 => Some(crate::events::Subject::Process(pid)),
            (audit::Action::Unit { .. }, _) => {
                Some(crate::events::Subject::Unit { name: name.to_string(), user: self.unit_user })
            }
            _ => None,
        };
        let text = format!("{action} {subject}{outcome}");
        self.events.action_on(now, result.is_ok(), text, about);
        let Some(path) = self.audit_path.clone() else { return };
        let line = audit::format_entry(now, &action, pid, name, result);
        audit::append(&path, &line, self.cfg.audit.max_bytes);
    }

    /// Processes a prompt will act on: whatever it captured when it opened.
    pub fn action_targets(&self) -> Vec<Target> {
        self.pending_targets.clone()
    }

    /// Processes a *new* prompt would target: everything tagged, or the
    /// selection when nothing is tagged.
    fn current_targets(&self) -> Vec<Target> {
        if self.tagged.is_empty() {
            return self.selected_row().map(Target::from).into_iter().collect();
        }
        self.rows().iter().filter(|r| self.tagged.contains(&r.pid)).map(Target::from).collect()
    }

    /// Targets for a prompt about to open, or `None` when the grouped view is
    /// on. The aggregate table shows no process rows, so acting from it would
    /// signal whichever process the invisible cursor happened to be on.
    fn targets_for_prompt(&mut self) -> Option<Vec<Target>> {
        if !self.samples_this_host() {
            // The PID under the cursor belongs to the far end, or to a
            // recording. A local process holding that number is a different
            // program, and signalling, renicing or pinning it to a core is
            // the most destructive mistake crabmon could make.
            self.set_status("read-only: these processes are not on this machine");
            return None;
        }
        if self.grouped() {
            self.set_status("grouped view: press Enter to open a group first");
            return None;
        }
        let targets = self.current_targets();
        if targets.is_empty() {
            return None;
        }
        Some(targets)
    }

    /// What the renice and affinity prompts call the thing they will change.
    /// Unlike signals these apply on one keystroke with no confirmation step,
    /// so the count has to be in the title or a bulk renice looks single.
    pub fn prompt_subject(&self) -> String {
        let targets = &self.pending_targets;
        match targets.len() {
            0 => "<none>".to_string(),
            1 => format!(
                "{} ({})",
                crate::format::truncate_fit(&targets[0].name, 20),
                targets[0].pid
            ),
            n => format!("{n} tagged processes"),
        }
    }

    /// Leave any prompt, forgetting what it had captured.
    fn close_prompt(&mut self) {
        self.target = None;
        self.pending_targets.clear();
        self.input_error = None;
        self.mode = Mode::Normal;
    }

    fn set_sort(&mut self, key: SortBy) {
        if self.cfg.sort_by == key {
            self.cfg.sort_desc = !self.cfg.sort_desc;
        } else {
            self.cfg.sort_by = key;
        }
        self.rebuild_view();
    }

    /// Open the `S` prompt, pre-filled with an hour for every rule.
    fn open_silence(&mut self) {
        if self.alerts.rules.is_empty() {
            self.set_status("no alert rules to silence");
            return;
        }
        self.input = "1h".into();
        self.input_error = None;
        self.mode = Mode::Silence;
    }

    fn on_silence_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) => self.input.push(c),
            KeyCode::Enter => {
                let mut names: Vec<String> =
                    self.alerts.rules.iter().map(|r| r.name.clone()).collect();
                // One subject of an `each` rule can be silenced on its own.
                names.extend(self.active_alerts.iter().map(|a| a.key()));
                match crate::silence::parse_request(&self.input, &names) {
                    Ok(request) => {
                        self.apply_silence(request);
                        self.input.clear();
                        self.close_prompt();
                    }
                    Err(e) => self.input_error = Some(e),
                }
            }
            _ => {}
        }
    }

    fn on_note_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) => self.input.push(c),
            KeyCode::Enter => match crate::notes::clean(&self.input) {
                Some(text) => {
                    self.add_note(text);
                    self.input.clear();
                    self.close_prompt();
                }
                None => self.input_error = Some("the note is empty".into()),
            },
            _ => {}
        }
    }

    /// Pin a note to now: onto the timeline at once, and into the next
    /// sample, which takes it into the recording. In a replay, onto the
    /// timeline at the frame on screen; a replay is not recorded.
    pub fn add_note(&mut self, text: String) {
        let replay = self.source.timeline().is_some();
        let at_unix = match replay {
            true if self.snap.taken_at_unix > 0 => self.snap.taken_at_unix,
            _ => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        };
        let note = crate::notes::Note { at_unix, text };
        let host = self.fleet_target().unwrap_or_default();
        self.events.note(&host, &note);
        self.set_status(match (replay, self.paused) {
            (true, _) => "noted on the timeline (a replay is not recorded)",
            (false, true) => "noted; it reaches the recording when sampling resumes",
            (false, false) => "noted",
        });
        if !replay {
            self.pending_notes.push(note);
        }
    }

    /// Set or lift a silence. It reaches every engine on the next tick.
    pub fn apply_silence(&mut self, request: crate::silence::SilenceRequest) {
        use crate::silence::{Muted, SilenceRequest};
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        self.muted.retain(|m| m.until_unix > now);
        let what = |rule: &Option<String>| rule.clone().unwrap_or_else(|| "every rule".into());
        match request {
            SilenceRequest::For { secs, rule } => {
                let until_unix = now.saturating_add(secs);
                self.set_status(format!(
                    "silenced {} until {}",
                    what(&rule),
                    crate::silence::clock(until_unix)
                ));
                self.events.action(
                    now,
                    true,
                    format!("silenced {} until {}", what(&rule), crate::silence::clock(until_unix)),
                );
                self.muted.push(Muted { rule, until_unix });
            }
            SilenceRequest::Lift { rule } => {
                let before = self.muted.len();
                self.muted.retain(|m| rule.is_some() && m.rule != rule);
                if before > self.muted.len() {
                    self.events.action(now, true, format!("lifted the silence on {}", what(&rule)));
                }
                self.set_status(match before - self.muted.len() {
                    0 => format!("no silence on {} to lift", what(&rule)),
                    _ => format!("lifted the silence on {}", what(&rule)),
                });
            }
        }
    }

    /// The unit `u` is about: the selected group when grouping by service,
    /// else the selected process's.
    fn selected_unit(&self) -> Option<String> {
        if self.cfg.group_by == GroupBy::Service {
            return self
                .groups()
                .get(self.group_selected)
                .map(|g| g.name.clone())
                .filter(|n| n != "-");
        }
        self.selected_row().and_then(|r| r.service.clone())
    }

    /// Open the unit popup: its state, its recent journal, and restart or
    /// reset. A unit in trouble brings its journal in the snapshot, read on
    /// its own machine; for any other unit on this machine it is read now.
    fn open_unit(&mut self) {
        let Some(name) = self.selected_unit() else {
            self.set_status("no systemd unit here: select a process or group that has one");
            return;
        };
        self.open_unit_named(name, None);
    }

    /// The unit popup for `name`; `user` when the caller already knows
    /// which manager the unit belongs to.
    fn open_unit_named(&mut self, name: String, user: Option<bool>) {
        let known =
            self.snap.units.iter().find(|u| u.name == name && user.is_none_or(|w| u.user == w));
        let carried = known.map(|u| u.log_tail.clone()).unwrap_or_default();
        // A unit in trouble says which manager it belongs to. A healthy one
        // is not in the snapshot, so on this machine systemd is asked; for
        // another machine's there is nothing to act on either way.
        let user = match (user, known) {
            (Some(user), _) => user,
            (None, Some(u)) => u.user,
            (None, None) => {
                self.cfg.units.user && self.samples_this_host() && (self.unit_scope)(&name)
            }
        };
        self.unit_log = match carried.is_empty() && self.samples_this_host() {
            true => crate::metrics::units::redact_lines(
                (self.unit_journal)(&name, 40, user),
                self.cfg.units.redact_logs,
            ),
            false => carried,
        };
        self.unit_name = name;
        self.unit_user = user;
        self.unit_confirm = None;
        self.open_popup(Mode::Unit);
    }

    fn on_unit_key(&mut self, key: KeyEvent) {
        use crate::metrics::units::UnitVerb;
        if let Some(verb) = self.unit_confirm {
            match key.code {
                KeyCode::Char('y') => {
                    self.unit_confirm = None;
                    self.run_unit_verb(verb);
                }
                _ => {
                    self.unit_confirm = None;
                    self.set_status("cancelled");
                }
            }
            return;
        }
        let verb = match key.code {
            KeyCode::Char('r') => UnitVerb::Restart,
            KeyCode::Char('x') => UnitVerb::ResetFailed,
            KeyCode::Char('l') => {
                if self.samples_this_host() {
                    self.unit_log = crate::metrics::units::redact_lines(
                        (self.unit_journal)(&self.unit_name, 40, self.unit_user),
                        self.cfg.units.redact_logs,
                    );
                    self.set_status(format!(
                        "{} lines of {}'s journal",
                        self.unit_log.len(),
                        self.unit_name
                    ));
                }
                return;
            }
            _ => return self.on_popup_key(key),
        };
        // The unit under the cursor belongs to the far end, or to a
        // recording; the local unit of the same name is another machine's
        // service, and restarting it is exactly the mistake to refuse.
        if !self.samples_this_host() {
            self.set_status("read-only: this unit is not on this machine");
            return;
        }
        self.unit_confirm = Some(verb);
    }

    fn run_unit_verb(&mut self, verb: crate::metrics::units::UnitVerb) {
        let name = self.unit_name.clone();
        let result = (self.unit_control)(verb, &name, self.unit_user);
        if result.is_ok() {
            // What it did should show now, not at the next scheduled read.
            crate::metrics::units::refresh_now();
        }
        let action = audit::Action::Unit { verb: verb.name().to_string() };
        let scope = if self.unit_user { "--user " } else { "" };
        match &result {
            Ok(()) => self.set_status(format!("systemctl {scope}{} {name}: ok", verb.name())),
            Err(e) => self.set_status(format!("systemctl {scope}{} {name}: {e}", verb.name())),
        }
        self.log_action(action, 0, &name, result.as_ref().map(|_| ()).map_err(|e| e.as_str()));
    }

    fn nudge_refresh(&mut self, delta_ms: i64) {
        let ms = (self.refresh.as_millis() as i64 + delta_ms)
            .clamp(crate::MIN_REFRESH_MS as i64, crate::MAX_REFRESH_MS as i64)
            as u64;
        self.refresh = Duration::from_millis(ms);
        self.cfg.refresh_ms = ms;
        // Persist immediately: the README always claimed this happened, and a
        // session that ended in anything but `q` used to lose the setting.
        self.persist();
        self.set_status(format!("refresh {ms} ms"));
    }

    fn apply_filter(&mut self) {
        match filter::parse(&self.filter_text) {
            Ok(f) => {
                self.filter = f;
                self.filter_error = None;
                self.cfg.filter = self.filter_text.clone();
            }
            Err(e) => self.filter_error = Some(e),
        }
        self.rebuild_view();
    }

    /// `Ctrl-U` clears the line and `Ctrl-W` deletes its last word, in the
    /// prompts that have one; every other chord does nothing.
    fn edit_line(&mut self, c: char, ctrl: bool) {
        if !ctrl || !matches!(c, 'u' | 'w') {
            return;
        }
        let line = match self.mode {
            Mode::Filter => &mut self.filter_text,
            Mode::Seek
            | Mode::Silence
            | Mode::Note
            | Mode::Renice
            | Mode::Affinity
            | Mode::IoPriority => &mut self.input,
            _ => return,
        };
        match c {
            'u' => line.clear(),
            _ => {
                let kept = line.trim_end().rfind(char::is_whitespace).map_or(0, |i| i + 1);
                line.truncate(kept);
            }
        }
        if self.mode == Mode::Filter {
            self.apply_filter();
        }
    }

    fn on_filter_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.filter_text.clear();
                self.apply_filter();
                self.mode = Mode::Normal;
            }
            KeyCode::Enter => self.mode = Mode::Normal,
            KeyCode::Backspace => {
                self.filter_text.pop();
                self.apply_filter();
            }
            KeyCode::Char(c) => {
                self.filter_text.push(c);
                self.apply_filter();
            }
            _ => {}
        }
    }

    fn open_signal_menu(&mut self) {
        let Some(targets) = self.targets_for_prompt() else { return };
        let Some(first) = targets.first().cloned() else { return };
        self.pending_targets = targets;
        self.target = Some(first);
        self.signal_index = 0;
        self.mode = Mode::SignalMenu;
    }

    fn on_signal_menu_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => self.close_prompt(),
            KeyCode::Down | KeyCode::Char('j') => {
                self.signal_index = (self.signal_index + 1).min(SIGNAL_NAMES.len() - 1)
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.signal_index = self.signal_index.saturating_sub(1)
            }
            KeyCode::Enter => self.mode = Mode::ConfirmKill,
            _ => {}
        }
    }

    /// Guard against PID reuse: the process must still be the one that was
    /// selected when the prompt opened. A PID recycled between opening a signal
    /// menu, renice or affinity prompt and confirming it would otherwise hit an
    /// unrelated process.
    fn target_matches(&self, t: &Target) -> bool {
        self.snap.procs.iter().any(|p| {
            p.pid == t.pid
                && p.start_time_unix == t.start_time_unix
                && p.start_time_ticks == t.start_time_ticks
        }) && t.live().is_ok()
    }

    /// A bulk action reports how many of its targets it actually reached; a
    /// single-process action already has a more specific message.
    fn summarise_bulk(&mut self, what: &str, done: usize, skipped: usize, total: usize) {
        if done == 0 && skipped > 0 {
            // Every target vanished between opening the prompt and confirming.
            self.set_status(format!("{what}: process is gone — nothing done"));
            return;
        }
        if total <= 1 {
            return;
        }
        let mut msg = format!("{what}: {done}/{total}");
        if skipped > 0 {
            msg.push_str(&format!(" ({skipped} gone)"));
        }
        self.set_status(msg);
    }

    fn on_confirm_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') => {
                let name = SIGNAL_NAMES[self.signal_index];
                let targets = self.action_targets();
                let mut sent = 0usize;
                let mut skipped = 0usize;
                for t in &targets {
                    if !self.target_matches(t) {
                        self.log_action(
                            audit::Action::Signal { name: name.to_string() },
                            t.pid,
                            &t.name,
                            Err("process is gone or its identity changed"),
                        );
                        skipped += 1;
                        continue;
                    }
                    if self.send_signal(t, name) {
                        sent += 1;
                    }
                }
                self.summarise_bulk(name, sent, skipped, targets.len());
                self.tagged.clear();
                self.close_prompt();
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => self.close_prompt(),
            _ => {}
        }
    }

    #[cfg(unix)]
    fn send_signal(&mut self, t: &Target, name: &str) -> bool {
        let Some(sig) = signal_by_name(name) else { return false };
        let action = audit::Action::Signal { name: name.to_string() };
        match t.live().and_then(|process| process.signal(sig)) {
            Ok(()) => {
                self.set_status(format!("sent {name} to {} ({})", t.name, t.pid));
                self.log_action(action, t.pid, &t.name, Ok(()));
                true
            }
            Err(e) => {
                self.set_status(format!("{name} to {}: {e}", t.pid));
                self.log_action(action, t.pid, &t.name, Err(&e.to_string()));
                false
            }
        }
    }

    #[cfg(not(unix))]
    fn send_signal(&mut self, _t: &Target, _name: &str) -> bool {
        self.set_status("signals are Unix-only");
        false
    }

    fn open_renice(&mut self) {
        let Some(targets) = self.targets_for_prompt() else { return };
        let Some(first) = targets.first().cloned() else { return };
        let pid = first.pid;
        let first_nice = self.rows().iter().find(|r| r.pid == pid).and_then(|r| r.nice);
        self.pending_targets = targets;
        self.target = Some(first);
        // From the row, not from the local host: `targets_for_prompt` has
        // already established this is a local process, and the sampler read
        // the value a moment ago.
        self.input = first_nice
            .or_else(|| crate::metrics::sysinfo_source::get_priority(pid))
            .map(|n| n.to_string())
            .unwrap_or_else(|| "0".into());
        self.input_error = None;
        self.mode = Mode::Renice;
    }

    fn on_renice_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) if c.is_ascii_digit() || c == '-' => self.input.push(c),
            KeyCode::Enter => {
                if self.pending_targets.is_empty() {
                    self.close_prompt();
                    return;
                }
                match parse_nice(&self.input) {
                    Ok(nice) => {
                        let targets = self.action_targets();
                        let (mut done, mut skipped) = (0usize, 0usize);
                        for target in &targets {
                            if !self.target_matches(target) {
                                self.log_action(
                                    audit::Action::Renice { nice },
                                    target.pid,
                                    &target.name,
                                    Err("process is gone or its identity changed"),
                                );
                                skipped += 1;
                                continue;
                            }
                            let action = audit::Action::Renice { nice };
                            match target.live().and_then(|process| {
                                process.apply(|| {
                                    crate::metrics::sysinfo_source::set_priority(target.pid, nice)
                                })
                            }) {
                                Ok(()) => {
                                    self.set_status(format!("{} niced to {nice}", target.name));
                                    self.log_action(action, target.pid, &target.name, Ok(()));
                                    done += 1;
                                }
                                Err(e) => {
                                    self.set_status(format!("renice {}: {e}", target.pid));
                                    self.log_action(
                                        action,
                                        target.pid,
                                        &target.name,
                                        Err(&e.to_string()),
                                    );
                                }
                            }
                        }
                        self.summarise_bulk("renice", done, skipped, targets.len());
                        self.tagged.clear();
                        self.input.clear();
                        self.close_prompt();
                    }
                    Err(e) => self.input_error = Some(e),
                }
            }
            _ => {}
        }
    }

    fn open_affinity(&mut self) {
        let Some(targets) = self.targets_for_prompt() else { return };
        let Some(first) = targets.first().cloned() else { return };
        self.pending_targets = targets;
        self.target = Some(first);
        self.input = format!("0-{}", self.snap.cpu.per_core.len().saturating_sub(1));
        self.input_error = None;
        self.mode = Mode::Affinity;
    }

    fn on_affinity_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) if c.is_ascii_digit() || c == '-' || c == ',' => self.input.push(c),
            KeyCode::Enter => {
                let Some(t) = self.target.clone() else {
                    self.mode = Mode::Normal;
                    return;
                };
                let ncpu = self.snap.cpu.per_core.len();
                let _ = &t;
                match crate::metrics::sysinfo_source::parse_cpu_list(&self.input, ncpu) {
                    Ok(cpus) => {
                        let list = self.input.clone();
                        let targets = self.action_targets();
                        let (mut done, mut skipped) = (0usize, 0usize);
                        for target in &targets {
                            if !self.target_matches(target) {
                                self.log_action(
                                    audit::Action::Affinity { cpus: list.clone() },
                                    target.pid,
                                    &target.name,
                                    Err("process is gone or its identity changed"),
                                );
                                skipped += 1;
                                continue;
                            }
                            let action = audit::Action::Affinity { cpus: list.clone() };
                            match target.live().and_then(|process| {
                                process.apply(|| {
                                    crate::metrics::sysinfo_source::set_affinity(target.pid, &cpus)
                                })
                            }) {
                                Ok(()) => {
                                    self.set_status(format!("{} pinned to {list}", target.name));
                                    self.log_action(action, target.pid, &target.name, Ok(()));
                                    done += 1;
                                }
                                Err(e) => {
                                    self.set_status(format!("affinity {}: {e}", target.pid));
                                    self.log_action(
                                        action,
                                        target.pid,
                                        &target.name,
                                        Err(&e.to_string()),
                                    );
                                }
                            }
                        }
                        self.summarise_bulk("affinity", done, skipped, targets.len());
                        self.tagged.clear();
                        self.input.clear();
                        self.close_prompt();
                    }
                    Err(e) => self.input_error = Some(e),
                }
            }
            _ => {}
        }
    }

    fn open_ioprio(&mut self) {
        let Some(targets) = self.targets_for_prompt() else { return };
        let Some(first) = targets.first().cloned() else { return };
        let pid = first.pid;
        self.pending_targets = targets;
        self.target = Some(first);
        // Prefilled with what the process has now, so the prompt says what it
        // is about to change rather than proposing a value out of nowhere.
        self.input = crate::metrics::ioprio::get(pid)
            .map(|p| p.to_string())
            .unwrap_or_else(|| "be 4".into());
        self.input_error = None;
        self.mode = Mode::IoPriority;
    }

    fn on_ioprio_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.input.clear();
                self.close_prompt();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) if c.is_ascii_alphanumeric() || c == ' ' || c == '-' => {
                self.input.push(c)
            }
            KeyCode::Enter => {
                if self.pending_targets.is_empty() {
                    self.close_prompt();
                    return;
                }
                match crate::metrics::ioprio::parse(&self.input) {
                    Ok(prio) => {
                        let targets = self.action_targets();
                        let (mut done, mut skipped) = (0usize, 0usize);
                        for target in &targets {
                            if !self.target_matches(target) {
                                self.log_action(
                                    audit::Action::IoPriority { value: prio.to_string() },
                                    target.pid,
                                    &target.name,
                                    Err("process is gone or its identity changed"),
                                );
                                skipped += 1;
                                continue;
                            }
                            let action = audit::Action::IoPriority { value: prio.to_string() };
                            match target.live().and_then(|process| {
                                process.apply(|| crate::metrics::ioprio::set(target.pid, prio))
                            }) {
                                Ok(()) => {
                                    self.set_status(format!("{} set to {prio}", target.name));
                                    self.log_action(action, target.pid, &target.name, Ok(()));
                                    done += 1;
                                }
                                Err(e) => {
                                    self.set_status(format!("ionice {}: {e}", target.pid));
                                    self.log_action(
                                        action,
                                        target.pid,
                                        &target.name,
                                        Err(&e.to_string()),
                                    );
                                }
                            }
                        }
                        self.summarise_bulk("ionice", done, skipped, targets.len());
                        self.tagged.clear();
                        self.input.clear();
                        self.close_prompt();
                    }
                    Err(e) => self.input_error = Some(e),
                }
            }
            _ => {}
        }
    }

    // ---------------------------------------------------------------- mouse

    pub fn on_mouse(&mut self, ev: MouseEvent) -> Action {
        if self.mode != Mode::Normal {
            return Action::None;
        }
        match ev.kind {
            MouseEventKind::ScrollDown => self.move_selection(3),
            MouseEventKind::ScrollUp => self.move_selection(-3),
            MouseEventKind::Down(MouseButton::Left) => {
                if !contains(self.proc_area, ev.column, ev.row) {
                    return Action::None;
                }
                // Row 0 is the border, row 1 the header.
                let header_row = self.proc_area.y + 1;
                if ev.row == header_row {
                    if let Some((_, _, key)) = self
                        .header_cols
                        .iter()
                        .copied()
                        .find(|(x0, x1, _)| ev.column >= *x0 && ev.column < *x1)
                    {
                        self.set_sort(key);
                    }
                } else if ev.row > header_row {
                    let offset = (ev.row - header_row - 1) as usize;
                    if self.grouped() {
                        self.group_selected = self.group_scroll + offset;
                        self.clamp_group_scroll();
                    } else {
                        self.select(self.scroll + offset);
                    }
                }
            }
            _ => {}
        }
        Action::None
    }

    // --------------------------------------------------------------- export

    pub fn export_format(&self) -> ExportFormat {
        ExportFormat::parse(&self.cfg.export.format).unwrap_or(ExportFormat::Json)
    }

    /// Write a snapshot of the *current view* (filter applied) to disk.
    pub fn export_now(&mut self) {
        let dir = if self.cfg.export.dir.is_empty() {
            std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
        } else {
            std::path::PathBuf::from(&self.cfg.export.dir)
        };
        let format = self.export_format();
        let limit = match self.cfg.export.top_n {
            0 => self.rows().len(),
            n => n,
        };
        let mut snap = self.snap.with_procs(self.rows().iter().take(limit).cloned().collect());
        export::redact_in_place(&mut snap, self.cfg.export.redact_commands);
        let path = export::export_path(&dir, snap.taken_at_unix, format);
        match std::fs::write(&path, export::render(&snap, format)) {
            Ok(()) => self.set_status(format!("wrote {}", path.display())),
            Err(e) => self.set_status(format!("export failed: {e}")),
        }
    }

    /// Run the side effects the last `tick` produced: hook commands, and the
    /// flight recorder's view of the frame. Returns lines for the status bar.
    ///
    /// Split from `tick` because this is the half that spawns processes and
    /// writes files, and `App` is otherwise free of both — a test can drive a
    /// whole incident without a hook ever running.
    pub fn drain_alert_side_effects(
        &mut self,
        flight: Option<&mut crate::record::FlightRecorder>,
    ) -> Vec<String> {
        if self.source.timeline().is_some() {
            // Replaying evidence must never execute today's hooks or open
            // another flight recording. Keep alert display available.
            self.alerts.take_commands();
            self.alerts.take_notices();
            self.alerts.take_fired();
            self.alerts.take_notes();
            return Vec::new();
        }
        // The rules were evaluated in `tick`; passing what is firing along
        // lets the summary beside a dump say what tripped it, exactly as the
        // headless path does.
        let active = self.active_alerts.clone();
        let drained =
            crate::supervisor::drain_with_alerts(&mut self.alerts, flight, &self.snap, &active);
        let mut notes = drained.notes;
        notes.extend(self.alerts.take_notes());
        let host = self.alert_state_host();
        self.pager.note(&host, &self.alerts);
        // The host a hook is told about is the one whose rows are on screen.
        // Under a fleet that is the selected target, not this machine.
        let label = self.fleet_target().unwrap_or_default();
        let mut commands = self.alerts.take_commands();
        crate::supervisor::attach_context(&mut commands, &drained.dumps, &label, &self.snap);
        let mut notices = self.alerts.take_notices();
        crate::supervisor::attach_context(&mut notices, &drained.dumps, &label, &self.snap);

        // Every other fleet host's rules. No flight recorder: the ring holds
        // the selected host's frames, and a dump of one machine named after
        // another's alert would be evidence of the wrong thing.
        let hosts = self.source.fleet();
        for (target, (engine, _)) in self.host_alerts.iter_mut() {
            engine.take_fired();
            notes.extend(engine.take_notes().into_iter().map(|n| format!("{target}: {n}")));
            self.pager.note(target, engine);
            let mut theirs = engine.take_commands();
            let mut their_notices = engine.take_notices();
            if theirs.is_empty() && their_notices.is_empty() {
                continue;
            }
            let snap = hosts.iter().find(|h| h.target == *target).map(|h| &h.snapshot);
            let snap = snap.cloned().unwrap_or_default();
            crate::supervisor::attach_context(&mut theirs, &[], target, &snap);
            crate::supervisor::attach_context(&mut their_notices, &[], target, &snap);
            // Said on the status line the way the headless fleet says it.
            for call in theirs.iter_mut().chain(their_notices.iter_mut()) {
                call.message = format!("{target}: {}", call.message);
            }
            for call in their_notices.iter().filter(|c| c.firing) {
                notes.push(call.message.clone());
            }
            commands.extend(theirs);
            notices.extend(their_notices);
        }
        notes.extend(self.pager.send(&self.cfg.notify, &commands, &notices, Instant::now()));
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        for note in &notes {
            if self.alert_notes.len() >= ALERT_NOTES {
                self.alert_notes.pop_front();
            }
            self.alert_notes.push_back((now, note.clone()));
        }
        notes
    }

    /// Re-read the config file and apply what it says.
    ///
    /// Everything that is a *setting* is replaced; everything that is
    /// session state — the filter you typed, what is tagged, pinned,
    /// selected, paused, the layout you tabbed to — is kept, because
    /// reloading is not restarting and losing your place mid-incident is
    /// the thing this exists to avoid.
    ///
    /// A file that does not parse changes nothing at all and says so.
    pub fn reload_config(&mut self) {
        let Some(path) = self.config_path.clone() else {
            self.set_status("no config file to reload");
            return;
        };
        let (loaded, error) = crate::config::load_checked(&path);
        if let Some(e) = error {
            self.set_status(format!("config unchanged: {e}"));
            return;
        }
        // What a start refuses, a reload refuses too: an edit that breaks a
        // maintenance window or a notification target keeps the old ones.
        if let Err(e) = loaded.validate() {
            self.set_status(format!("config unchanged: {e}"));
            return;
        }

        // Session state, carried across.
        let filter_text = self.filter_text.clone();
        let layout = self.cfg.layout;
        let group_by = self.cfg.group_by;
        let sort_by = self.cfg.sort_by;
        let sort_desc = self.cfg.sort_desc;
        let tree = self.cfg.tree;
        let show_threads = self.cfg.show_threads;

        let history_changed = loaded.history_len != self.cfg.history_len;
        self.persisted_layout = loaded.layout;
        self.cfg = loaded;
        self.cfg.filter = filter_text;
        self.cfg.layout = layout;
        self.cfg.group_by = group_by;
        self.cfg.sort_by = sort_by;
        self.cfg.sort_desc = sort_desc;
        self.cfg.tree = tree;
        self.cfg.show_threads = show_threads;

        self.theme = Theme::preset(&self.cfg.theme).unwrap_or_default();
        self.refresh = Duration::from_millis(self.cfg.refresh_ms);
        self.load_keymap();
        // Rules are rebuilt from the file, which is the main reason to do
        // this at all. One that has been edited is a new rule and starts
        // again; the others carry on, or every reload would page afresh.
        self.alerts.reconfigure(&self.cfg);
        self.replay_origin = None;
        for (engine, _) in self.host_alerts.values_mut() {
            engine.reconfigure(&self.cfg);
        }
        self.host_alert_seen.clear();
        self.active_alerts.clear();
        if history_changed {
            self.reset_histories();
        }
        self.rebuild_view();
        self.set_status(format!("reloaded {}", path.display()));
        self.note_unknown_settings(&crate::config::unknown_keys_in(&path));
    }

    /// Build the key map from `[keys]`, saying what could not be used.
    fn load_keymap(&mut self) {
        let (map, errors) = crate::keys::KeyMap::from_config(&self.cfg.keys);
        self.keymap = map;
        if !errors.is_empty() {
            self.set_status(format!("[keys] ignored: {}", errors.join("; ")));
        }
    }

    /// What a process's CPU% is multiplied by for display: 1 for a share of
    /// one core, one over the core count for a share of the machine.
    pub fn cpu_scale(&self) -> f32 {
        match self.cfg.procs.cpu_scale {
            crate::config::CpuScale::Core => 1.0,
            crate::config::CpuScale::Machine => 1.0 / self.snap.host.logical_cores.max(1) as f32,
        }
    }

    /// A process's CPU% as the table shows it.
    pub fn proc_cpu(&self, p: &ProcRow) -> f32 {
        p.cpu * self.cpu_scale()
    }

    /// `M`: the next panel there is something in, drawn over the whole
    /// layout, and after the last, the layout again.
    fn cycle_maximized(&mut self) {
        let panels = crate::ui::maximizable(self);
        let next = match self.maximized.and_then(|m| panels.iter().position(|p| *p == m)) {
            Some(i) => panels.get(i + 1).copied(),
            None => panels.first().copied(),
        };
        self.maximized = next;
        self.set_status(match next {
            Some(name) => format!("{name} maximised · M for the next panel"),
            None => format!("layout: {}", self.cfg.layout.name()),
        });
    }

    /// Say which settings in the config file do not exist, and stop saving
    /// over the file while it has any.
    pub fn note_unknown_settings(&mut self, unknown: &[String]) {
        self.unsaved_settings = !unknown.is_empty();
        if let Some(first) = unknown.first() {
            let more = match unknown.len() {
                1 => String::new(),
                n => format!(" and {} more", n - 1),
            };
            self.set_status(format!("unknown setting {first}{more}; not saving the config"));
        }
    }

    pub fn persist(&self) {
        let Some(path) = &self.config_path else { return };
        if self.unsaved_settings {
            return;
        }
        let mut cfg = self.cfg.clone();
        // Under a fleet the layout is session state; see `persisted_layout`.
        if !self.fleet().is_empty() {
            cfg.layout = self.persisted_layout;
        }
        // The fleet table means nothing without `--remote` hosts, so it is
        // never what a later run should open on.
        if cfg.layout == Layout::Fleet {
            cfg.layout = Layout::Dashboard;
        }
        crate::config::save_to(path, &cfg);
    }
}

/// One row of the grouped process view.
/// What one process did over the last `PROC_HIST_LEN` samples.
///
/// Three parallel vectors rather than a vector of triples: every reader wants
/// one series at a time, and the sparkline helpers take a slice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProcSeries {
    pub cpu: Window<f32>,
    /// Resident memory, in bytes.
    pub mem: Window<u64>,
    /// Read plus write, in bytes per second.
    pub io: Window<f32>,
    /// Which process this is a history *of*. A PID says only which slot the
    /// kernel handed out, and it hands the same one out again: without this,
    /// a process that exited between two samples left its trend and its
    /// sparkline attached to whatever took its number — the detail pane then
    /// charted two different programs as one continuous series.
    pub started: u64,
}

impl ProcSeries {
    fn push(&mut self, p: &ProcRow) {
        if self.started != p.start_time_unix && !self.cpu.is_empty() {
            self.cpu.clear();
            self.mem.clear();
            self.io.clear();
        }
        self.started = p.start_time_unix;
        self.cpu.push(p.cpu);
        self.mem.push(p.mem);
        self.io.push(p.io_bps() as f32);
    }

    pub fn len(&self) -> usize {
        self.cpu.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cpu.is_empty()
    }
}

/// The last `PROC_HIST_LEN` values of a series, readable as one contiguous
/// slice.
///
/// Values are appended to a buffer twice that long and the window is its
/// tail; only when the buffer is full is the older half dropped, in one
/// move. A plain `Vec` with `remove(0)` moved the whole window on every
/// sample — three series for every process on the machine, every refresh —
/// while a `VecDeque` would wrap and stop being one slice, which is what the
/// sparklines and the detail pane draw from.
#[derive(Debug, Clone, PartialEq)]
pub struct Window<T> {
    buf: Vec<T>,
}

impl<T> Default for Window<T> {
    fn default() -> Self {
        Window { buf: Vec::new() }
    }
}

impl<T> Window<T> {
    pub fn push(&mut self, v: T) {
        if self.buf.len() >= 2 * PROC_HIST_LEN {
            self.buf.drain(..PROC_HIST_LEN);
        }
        self.buf.push(v);
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    pub fn as_slice(&self) -> &[T] {
        &self.buf[self.buf.len().saturating_sub(PROC_HIST_LEN)..]
    }
}

impl<T> std::ops::Deref for Window<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for Window<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// The process table as it is drawn: the snapshot's rows, filtered and in
/// display order, without copying them.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    procs: &'a [ProcRow],
    order: &'a [usize],
}

impl<'a> Rows<'a> {
    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn get(&self, i: usize) -> Option<&'a ProcRow> {
        self.order.get(i).and_then(|&p| self.procs.get(p))
    }

    pub fn first(&self) -> Option<&'a ProcRow> {
        self.get(0)
    }

    pub fn last(&self) -> Option<&'a ProcRow> {
        self.len().checked_sub(1).and_then(|i| self.get(i))
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &'a ProcRow> + ExactSizeIterator + 'a {
        let procs = self.procs;
        self.order.iter().map(move |&i| &procs[i])
    }

    /// The rows in `range`, clamped to the table.
    pub fn range(&self, range: std::ops::Range<usize>) -> Rows<'a> {
        let end = range.end.min(self.order.len());
        let start = range.start.min(end);
        Rows { procs: self.procs, order: &self.order[start..end] }
    }

    /// The rows as owned values, for the rare caller that needs them.
    pub fn to_vec(&self) -> Vec<ProcRow> {
        self.iter().cloned().collect()
    }
}

impl std::ops::Index<usize> for Rows<'_> {
    type Output = ProcRow;

    fn index(&self, i: usize) -> &ProcRow {
        &self.procs[self.order[i]]
    }
}

impl std::fmt::Debug for Rows<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter().map(|r| r.pid)).finish()
    }
}

/// One row of the alerts popup.
#[derive(Debug, Clone, Copy)]
pub enum AlertRow<'a> {
    Rule(&'a crate::alerts::AlertRule),
    History(&'a crate::alerts::AlertEvent),
    /// What delivering a notification or running a hook said, and when.
    Note(u64, &'a str),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupRow {
    pub name: String,
    pub procs: usize,
    pub cpu: f32,
    pub mem: u64,
    pub io_bps: f64,
    /// Network throughput of the namespaces this group's processes are in.
    ///
    /// `None` when none of them reports a namespace — the platform does not
    /// expose one, or the group is a set of host processes sharing the host's,
    /// whose traffic the network panel already shows. A group made of one
    /// container has exactly one namespace, which is what makes this the
    /// honest per-container figure that per-process bytes cannot be.
    pub net_bps: Option<(f64, f64)>,
    /// What the group's own cgroup says, where there is one.
    ///
    /// Summed per-process figures cannot see a *limit*, so "this container
    /// is at 94% of what it is allowed" was not expressible at all — and the
    /// sum itself misses kernel memory, page cache and anything charged to
    /// the group rather than to a task.
    pub cgroup_mem: Option<u64>,
    pub cgroup_mem_ratio: Option<f64>,
    /// The same without what the kernel could take back: a group at its
    /// limit that is mostly file cache is in no danger.
    pub cgroup_pinned_ratio: Option<f64>,
    /// Processes and threads against the group's limit on them.
    pub cgroup_pids_ratio: Option<f64>,
    /// It is being slowed down for going over `memory.high`.
    pub cgroup_mem_high: bool,
    pub cgroup_cpu_ratio: Option<f64>,
    /// Share of the last interval's quota periods the group was throttled in.
    pub cgroup_throttled: Option<f64>,
    /// OOM kills inside the group over its lifetime.
    pub cgroup_oom_kills: Option<u64>,
    /// What to draw instead of `name`: a container's name, where known.
    /// `name` stays the key, so opening the group filters by id.
    pub label: Option<String>,
    /// The unit's health, when grouping by service and systemd has something
    /// to say about it.
    pub unit: Option<crate::metrics::units::UnitHealth>,
}

impl GroupRow {
    pub fn display_name(&self) -> &str {
        self.label.as_deref().unwrap_or(&self.name)
    }
}

/// Aggregate processes by systemd unit, container or user.
///
/// Processes with no value for the chosen key are collected under `-`, so the
/// totals still add up to the machine.
pub fn group_rows<'a>(
    rows: impl IntoIterator<Item = &'a ProcRow>,
    by: GroupBy,
    snap: &Snapshot,
) -> Vec<GroupRow> {
    if by == GroupBy::None {
        return Vec::new();
    }
    let mut order: Vec<String> = Vec::new();
    let mut acc: HashMap<String, GroupRow> = HashMap::new();
    // The namespaces each group's processes are in, as a set: every process in
    // a container reports the same counters, so adding them per process would
    // multiply the container's traffic by its process count.
    let mut namespaces: HashMap<String, HashSet<u64>> = HashMap::new();
    // The host's own namespace is everybody's: its traffic is the network
    // panel's, and crediting it to each group in it gave every service on
    // the machine the machine's whole throughput. Found on a real host, where
    // sshd, journald and a crash-looping `sh` all "moved" 116 KB/s.
    let host_ns: HashSet<u64> = snap.netns.iter().filter(|n| n.host).map(|n| n.id).collect();
    for p in rows {
        let key = match by {
            GroupBy::Service => p.service.clone(),
            GroupBy::Container => p.container.clone(),
            GroupBy::User => p.user.clone(),
            GroupBy::None => None,
        }
        .unwrap_or_else(|| "-".to_string());

        if let Some(ns) = p.netns.filter(|ns| !host_ns.contains(ns)) {
            namespaces.entry(key.clone()).or_default().insert(ns);
        }
        let entry = acc.entry(key.clone()).or_insert_with(|| {
            order.push(key.clone());
            GroupRow {
                name: key,
                procs: 0,
                cpu: 0.0,
                mem: 0,
                io_bps: 0.0,
                net_bps: None,
                cgroup_mem: None,
                cgroup_mem_ratio: None,
                cgroup_pinned_ratio: None,
                cgroup_pids_ratio: None,
                cgroup_mem_high: false,
                cgroup_cpu_ratio: None,
                cgroup_throttled: None,
                cgroup_oom_kills: None,
                label: None,
                unit: None,
            }
        });
        if by == GroupBy::Container && entry.label.is_none() {
            entry.label = p.container_name.clone();
        }
        entry.procs += 1;
        entry.cpu += p.cpu;
        entry.mem = entry.mem.saturating_add(p.mem);
        entry.io_bps += p.io_bps();
    }
    for (key, ids) in &namespaces {
        if let Some(entry) = acc.get_mut(key) {
            entry.net_bps = Some(snap.netns_totals(ids));
        }
    }
    // The kernel's own accounting for the group, where the group *is* a
    // cgroup — which `service` and `container` groupings are, and `user` is
    // not.
    if matches!(by, GroupBy::Service | GroupBy::Container) {
        for (name, entry) in acc.iter_mut() {
            let Some(stat) = snap.cgroup_named(name) else { continue };
            entry.cgroup_mem = stat.mem_current;
            entry.cgroup_mem_ratio = stat.mem_ratio();
            entry.cgroup_pinned_ratio = stat.mem_pinned_ratio();
            entry.cgroup_pids_ratio = stat.pids_ratio();
            entry.cgroup_mem_high = stat.mem_high_ps.is_some_and(|n| n > 0.0);
            // The group's own count needs no root and misses no process that
            // came and went between two samples.
            if let (Some(r), Some(w)) = (stat.io_read_bps, stat.io_write_bps) {
                entry.io_bps = r + w;
            }
            entry.cgroup_cpu_ratio = stat.cpu_ratio();
            entry.cgroup_throttled = stat.throttled_ratio;
            entry.cgroup_oom_kills = stat.oom_kills;
            if entry.label.is_none() {
                entry.label = stat.container_name.clone();
            }
        }
    }
    let mut out: Vec<GroupRow> = order.into_iter().filter_map(|k| acc.remove(&k)).collect();
    out.sort_by(|a, b| {
        b.cpu
            .partial_cmp(&a.cpu)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.mem.cmp(&a.mem))
    });
    if by == GroupBy::Service {
        for row in out.iter_mut() {
            row.unit = snap.unit(&row.name).cloned();
        }
        // A unit in trouble usually has nothing running: a crash-looping
        // service is between restarts at almost every sample, and a failed
        // one has nothing at all. Grouping only what is running left exactly
        // those out, so they get a row of their own — first, since a broken
        // service outranks a busy one.
        let mut troubled: Vec<GroupRow> = snap
            .units
            .iter()
            .filter(|u| u.state != crate::metrics::units::UnitState::Ok)
            .filter(|u| !out.iter().any(|r| r.name == u.name))
            .map(|u| GroupRow {
                name: u.name.clone(),
                procs: 0,
                cpu: 0.0,
                mem: 0,
                io_bps: 0.0,
                net_bps: None,
                cgroup_mem: None,
                cgroup_mem_ratio: None,
                cgroup_pinned_ratio: None,
                cgroup_pids_ratio: None,
                cgroup_mem_high: false,
                cgroup_cpu_ratio: None,
                cgroup_throttled: None,
                cgroup_oom_kills: None,
                label: None,
                unit: Some(u.clone()),
            })
            .collect();
        troubled.append(&mut out);
        out = troubled;
    }
    out
}

fn contains(r: Rect, x: u16, y: u16) -> bool {
    x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height
}

pub fn parse_nice(s: &str) -> Result<i32, String> {
    let n: i32 = s.trim().parse().map_err(|_| format!("not a number: {s}"))?;
    if !(-20..=19).contains(&n) {
        return Err("nice must be between -20 and 19".into());
    }
    Ok(n)
}

impl Layout {
    pub fn next(self) -> Layout {
        match self {
            Layout::Dashboard => Layout::Processes,
            Layout::Processes => Layout::Cpu,
            Layout::Cpu => Layout::Io,
            Layout::Io => Layout::Fleet,
            Layout::Fleet => Layout::Dashboard,
        }
    }
    pub fn prev(self) -> Layout {
        match self {
            Layout::Dashboard => Layout::Fleet,
            Layout::Processes => Layout::Dashboard,
            Layout::Cpu => Layout::Processes,
            Layout::Io => Layout::Cpu,
            Layout::Fleet => Layout::Io,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Snapshot;
    use crate::record::ReplaySource;

    /// Leak-hunting by pressing a key rather than by writing a rule and
    /// waiting: the column reads the history the app already keeps.
    #[test]
    fn growth_is_reported_only_once_there_is_enough_history_to_mean_it() {
        let mut series = ProcSeries::default();
        let mut p = proc(1, "leaky", 1.0, 100 << 20);
        p.start_time_unix = 1;
        for step in 0..MIN_GROWTH_SAMPLES {
            p.mem = (100 + step as u64 * 10) << 20;
            series.push(&p);
        }
        assert_eq!(series.mem.len(), MIN_GROWTH_SAMPLES);
        let grew = *series.mem.last().unwrap() as i64 - *series.mem.first().unwrap() as i64;
        assert_eq!(grew, ((MIN_GROWTH_SAMPLES as i64 - 1) * 10) << 20);
    }

    /// A PID is a slot the kernel re-issues. The history hanging off one has
    /// to belong to the process that is in it now, or the detail pane charts
    /// two unrelated programs as one continuous series.
    #[test]
    fn a_recycled_pid_does_not_inherit_the_previous_process_history() {
        let mut series = ProcSeries::default();
        let mut first = proc(4242, "old", 90.0, 1024);
        first.start_time_unix = 1_000;
        for _ in 0..5 {
            series.push(&first);
        }
        assert_eq!(series.len(), 5);

        let mut recycled = proc(4242, "new", 1.0, 2048);
        recycled.start_time_unix = 2_000;
        series.push(&recycled);
        assert_eq!(series.len(), 1, "the new process inherited the old one's history");
        assert_eq!(series.cpu, vec![1.0]);

        // ...and the same process keeps accumulating.
        series.push(&recycled);
        assert_eq!(series.len(), 2);
    }

    fn proc(pid: u32, name: &str, cpu: f32, mem: u64) -> ProcRow {
        ProcRow { pid, name: name.into(), cpu, mem, ..Default::default() }
    }

    fn app_from(snap: Snapshot) -> App {
        App::new(Config::default(), Box::new(ReplaySource::from_frames(vec![snap], "t")))
    }

    /// The menu and the resolver are two hand-written lists. A signal added to
    /// one and not the other gives a menu entry that silently does nothing.
    #[cfg(unix)]
    #[test]
    fn every_signal_the_menu_offers_can_actually_be_sent() {
        for name in SIGNAL_NAMES {
            assert!(signal_by_name(name).is_some(), "{name} is offered but does not resolve");
        }
        assert_eq!(signal_by_name("SIGWINCH"), None, "only the menu's signals are accepted");
        assert_eq!(signal_by_name("sigterm"), None, "the menu spells them in upper case");
        assert_eq!(signal_by_name(""), None);
    }

    #[test]
    fn the_signal_menu_leads_with_the_polite_one() {
        // SIGKILL first would make the most destructive option the default
        // press. It is second on purpose.
        assert_eq!(SIGNAL_NAMES[0], "SIGTERM");
        assert_eq!(SIGNAL_NAMES[1], "SIGKILL");
    }

    #[test]
    fn grouping_sums_each_key_and_ranks_the_busiest_first() {
        let rows = vec![
            ProcRow { service: Some("web.service".into()), ..proc(1, "nginx", 5.0, 100) },
            ProcRow { service: Some("web.service".into()), ..proc(2, "nginx", 7.0, 200) },
            ProcRow { service: Some("db.service".into()), ..proc(3, "postgres", 40.0, 900) },
        ];
        let groups = group_rows(&rows, GroupBy::Service, &Snapshot::default());

        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].name, "db.service", "40% should outrank 12%");
        assert_eq!(groups[1].name, "web.service");
        assert_eq!(groups[1].procs, 2);
        assert_eq!(groups[1].cpu, 12.0);
        assert_eq!(groups[1].mem, 300);
    }

    #[test]
    fn ungrouped_processes_are_collected_rather_than_dropped() {
        // Kernel threads have no unit and no container. Dropping them would
        // make the aggregate table quietly disagree with the machine.
        let rows = vec![
            ProcRow { service: Some("web.service".into()), ..proc(1, "nginx", 5.0, 100) },
            proc(2, "kworker/0:1", 1.5, 0),
            proc(3, "ksoftirqd/0", 0.5, 0),
        ];
        let groups = group_rows(&rows, GroupBy::Service, &Snapshot::default());

        assert_eq!(groups.len(), 2);
        let placeholder = groups.iter().find(|g| g.name == "-").expect("no placeholder group");
        assert_eq!(placeholder.procs, 2);
        assert_eq!(placeholder.cpu, 2.0);

        let total: f32 = groups.iter().map(|g| g.cpu).sum();
        assert_eq!(total, 7.0, "the groups must still add up to the machine");
    }

    #[test]
    fn grouping_is_off_until_a_key_is_chosen() {
        let rows = vec![proc(1, "nginx", 5.0, 100)];
        assert!(group_rows(&rows, GroupBy::None, &Snapshot::default()).is_empty());
        assert!(group_rows(&[], GroupBy::Service, &Snapshot::default()).is_empty());
    }

    #[test]
    fn each_grouping_key_reads_its_own_field() {
        let rows = vec![
            ProcRow {
                service: Some("web.service".into()),
                container: Some("c0ffee".into()),
                user: Some("www-data".into()),
                ..proc(1, "nginx", 5.0, 100)
            },
            ProcRow { user: Some("root".into()), ..proc(2, "sshd", 1.0, 50) },
        ];

        let names = |by| {
            group_rows(&rows, by, &Snapshot::default())
                .into_iter()
                .map(|g| g.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(GroupBy::Service), vec!["web.service", "-"]);
        assert_eq!(names(GroupBy::Container), vec!["c0ffee", "-"]);
        assert_eq!(names(GroupBy::User), vec!["www-data", "root"]);
    }

    /// The kernel accounts network bytes to a namespace, not to a process, so
    /// every process in a container reports the *same* counters. Adding them
    /// up per process would multiply a container's traffic by however many
    /// processes it happens to run — a four-process container would read as
    /// having moved four times what it did.
    #[test]
    fn a_container_network_total_counts_its_namespace_once_not_once_per_process() {
        use crate::metrics::NetNamespace;

        let in_ns = |pid: u32, ns: u64, c: &str| ProcRow {
            container: Some(c.into()),
            netns: Some(ns),
            ..proc(pid, "app", 1.0, 10)
        };
        let snap = Snapshot {
            netns: vec![
                NetNamespace { id: 42, rx_bps: 1000.0, tx_bps: 250.0, ..Default::default() },
                NetNamespace { id: 43, rx_bps: 7.0, tx_bps: 7.0, ..Default::default() },
            ],
            ..Default::default()
        };
        let rows = vec![
            in_ns(1, 42, "abc123"),
            in_ns(2, 42, "abc123"),
            in_ns(3, 42, "abc123"),
            in_ns(9, 43, "def456"),
        ];

        let groups = group_rows(&rows, GroupBy::Container, &snap);
        let abc = groups.iter().find(|g| g.name == "abc123").expect("abc123");
        assert_eq!(abc.procs, 3);
        assert_eq!(abc.net_bps, Some((1000.0, 250.0)), "three processes, one namespace");
        let def = groups.iter().find(|g| g.name == "def456").expect("def456");
        assert_eq!(def.net_bps, Some((7.0, 7.0)));
    }

    /// The host's namespace belongs to every host process, and its traffic
    /// is the network panel's. Counting it per group gave every service on a
    /// real host the whole machine's throughput; a group that is partly in
    /// a namespace of its own keeps that one's.
    #[test]
    fn host_namespace_traffic_is_not_credited_to_every_group() {
        use crate::metrics::NetNamespace;
        let snap = Snapshot {
            netns: vec![
                NetNamespace {
                    id: 1,
                    host: true,
                    rx_bps: 9000.0,
                    tx_bps: 9000.0,
                    ..Default::default()
                },
                NetNamespace { id: 2, rx_bps: 40.0, tx_bps: 2.0, ..Default::default() },
            ],
            ..Default::default()
        };
        let row = |pid, ns, unit: &str| ProcRow {
            netns: Some(ns),
            service: Some(unit.into()),
            ..proc(pid, "x", 1.0, 10)
        };
        let rows =
            vec![row(1, 1, "sshd.service"), row(2, 1, "app.service"), row(3, 2, "app.service")];
        let groups = group_rows(&rows, GroupBy::Service, &snap);
        let net = |name: &str| groups.iter().find(|g| g.name == name).unwrap().net_bps;
        assert_eq!(net("sshd.service"), None, "the host's traffic is not sshd's");
        assert_eq!(net("app.service"), Some((40.0, 2.0)), "its own namespace still counts");
    }

    /// A process that reports no namespace is not a process that moved no
    /// bytes — it is a platform that does not say. Zero would draw an idle
    /// container where there is simply no measurement.
    #[test]
    fn a_group_with_no_namespace_has_no_network_figure_rather_than_zero() {
        let rows = vec![proc(1, "sshd", 1.0, 10), proc(2, "bash", 1.0, 10)];
        let groups = group_rows(&rows, GroupBy::Service, &Snapshot::default());
        assert_eq!(groups[0].net_bps, None);

        // ...and a namespace crabmon knows about but has no counters for yet
        // reports zero, which is a measurement.
        let row = ProcRow { netns: Some(7), ..proc(3, "app", 1.0, 10) };
        let snap = Snapshot {
            netns: vec![crate::metrics::NetNamespace { id: 7, ..Default::default() }],
            ..Default::default()
        };
        assert_eq!(group_rows(&[row], GroupBy::Service, &snap)[0].net_bps, Some((0.0, 0.0)));
    }

    #[test]
    fn a_group_carries_the_io_of_everything_in_it() {
        let rows = vec![
            ProcRow {
                service: Some("db.service".into()),
                read_bps: 1024.0,
                write_bps: 512.0,
                ..proc(1, "postgres", 1.0, 10)
            },
            ProcRow {
                service: Some("db.service".into()),
                read_bps: 0.0,
                write_bps: 2048.0,
                ..proc(2, "postgres", 1.0, 10)
            },
        ];
        assert_eq!(group_rows(&rows, GroupBy::Service, &Snapshot::default())[0].io_bps, 3584.0);
    }

    /// A status message is a receipt for something that just happened. Left on
    /// screen it reads as state — "wrote /tmp/x.json" an hour after the fact.
    #[test]
    fn a_status_message_fades_instead_of_looking_like_state() {
        let mut app = app_from(Snapshot::default());
        app.set_status("wrote /tmp/crabmon-1.json");
        assert_eq!(app.status_text(), Some("wrote /tmp/crabmon-1.json"));

        let Some(stale) = Instant::now().checked_sub(Duration::from_secs(6)) else {
            return; // the machine booted seconds ago; nothing to assert against
        };
        app.status = Some(("wrote /tmp/crabmon-1.json".into(), stale));
        assert_eq!(app.status_text(), None, "a six-second-old receipt is still shown");
    }

    #[test]
    fn an_unreadable_export_format_falls_back_to_json_rather_than_refusing() {
        let mut cfg = Config::default();
        cfg.export.format = "yaml".into();
        let app =
            App::new(cfg, Box::new(ReplaySource::from_frames(vec![Snapshot::default()], "t")));
        assert_eq!(app.export_format(), ExportFormat::Json);

        let mut cfg = Config::default();
        cfg.export.format = "CSV".into();
        let app =
            App::new(cfg, Box::new(ReplaySource::from_frames(vec![Snapshot::default()], "t")));
        assert_eq!(app.export_format(), ExportFormat::Csv);
    }

    #[test]
    fn the_selection_cannot_be_walked_off_either_end_of_the_table() {
        let snap = Snapshot {
            procs: (1..=5).map(|p| proc(p, "p", 0.0, 0)).collect(),
            ..Default::default()
        };
        let mut app = app_from(snap);
        app.set_page(10);
        assert_eq!(app.rows().len(), 5);

        app.move_selection(-100);
        assert_eq!(app.selected, 0, "a negative delta must not underflow");
        app.move_selection(1000);
        assert_eq!(app.selected, 4, "the cursor stops on the last row");
        assert_eq!(app.selected_row().map(|r| r.pid), Some(5));
    }

    #[test]
    fn an_empty_table_has_no_selection_to_move() {
        let mut app = app_from(Snapshot::default());
        assert!(app.rows().is_empty());
        app.move_selection(1);
        app.move_selection(-1);
        assert_eq!(app.selected, 0);
        assert_eq!(app.selected_row(), None);
    }

    /// Paging is by what is on screen, not by a fixed guess, so the popup has
    /// to report a height even before it has first drawn.
    #[test]
    fn a_popup_pages_by_at_least_one_row_before_it_has_been_drawn() {
        let mut app = app_from(Snapshot::default());
        assert!(app.popup_page() >= 1);
        app.popup_height = 0;
        assert_eq!(app.popup_page(), 1);
        app.popup_height = 17;
        assert_eq!(app.popup_page(), 17);
    }

    #[test]
    fn a_closed_popup_holds_no_rows_to_scroll() {
        let mut app = app_from(Snapshot::default());
        assert_eq!(app.mode, Mode::Normal);
        assert_eq!(app.popup_lines(), 0);

        app.mode = Mode::Help;
        assert_eq!(app.popup_lines(), crate::ui::popups::KEYS.len());
    }

    /// The history window keeps the last `PROC_HIST_LEN` values, in order,
    /// as one slice, however many have been pushed.
    #[test]
    fn a_window_keeps_the_most_recent_values_in_order() {
        let mut w = Window::default();
        for n in 0..(PROC_HIST_LEN * 5 + 7) {
            w.push(n);
            let want: Vec<usize> = (n.saturating_sub(PROC_HIST_LEN - 1)..=n).collect();
            assert_eq!(w.as_slice(), want.as_slice(), "after pushing {n}");
        }
        assert!(w.buf.len() <= 2 * PROC_HIST_LEN, "the buffer stays bounded");
        w.clear();
        assert!(w.is_empty());
    }
}
