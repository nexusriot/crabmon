//! Persistent configuration. Every field has a default, and an unparseable or
//! partially-written file degrades to defaults rather than refusing to start.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::alerts::AlertRule;
use crate::metrics::netclass;
use crate::metrics::procgroup::GroupBy;
use crate::sort::SortBy;
use crate::ui::Layout;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Thresholds {
    pub warn: f64,
    pub crit: f64,
    pub temp_warn: f64,
    pub temp_crit: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self { warn: 0.7, crit: 0.9, temp_warn: 0.75, temp_crit: 0.9 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Panels {
    pub header: bool,
    pub cpu: bool,
    pub mem: bool,
    pub procs: bool,
    pub net: bool,
    pub sensors: bool,
    pub disks: bool,
    pub gpu: bool,
    pub cgroup: bool,
    pub psi: bool,
    pub power: bool,
    /// OOM kills, crashes and IO errors from `/dev/kmsg`.
    pub kernel: bool,
    /// The services of `[[probe]]` and the numbers of `[[metric]]`.
    pub checks: bool,
}

impl Default for Panels {
    fn default() -> Self {
        Self {
            header: true,
            cpu: true,
            mem: true,
            procs: true,
            net: true,
            sensors: true,
            disks: true,
            gpu: true,
            cgroup: true,
            psi: true,
            power: true,
            kernel: true,
            checks: true,
        }
    }
}

/// Ceiling on the flight recorder's two frame budgets. At the default trim of
/// 100 processes a frame is tens of kilobytes live, so this is a few hundred
/// megabytes at the very top — deliberate, but bounded.
pub const MAX_FLIGHT_FRAMES: usize = 5_000;

/// A filter query bound to a number key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedFilter {
    pub name: String,
    pub query: String,
}

fn default_saved_filters() -> Vec<SavedFilter> {
    vec![
        SavedFilter { name: "busy".into(), query: "cpu>5".into() },
        SavedFilter { name: "hungry".into(), query: "mem>500M".into() },
        SavedFilter { name: "mine".into(), query: "user:$USER".into() },
        SavedFilter { name: "io".into(), query: "io>100K".into() },
        SavedFilter { name: "stuck".into(), query: "state:D".into() },
    ]
}

/// Where crabmon records the actions it took on other processes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AuditConfig {
    pub enabled: bool,
    /// Empty means the platform state directory.
    pub path: String,
    /// Size at which the log is moved to `<path>.1` and started again;
    /// 0 never rotates.
    pub max_bytes: u64,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self { enabled: true, path: String::new(), max_bytes: 1024 * 1024 }
    }
}

/// Where the events timeline is kept between sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EventsConfig {
    pub persist: bool,
    /// Empty means `events.jsonl` in the platform state directory.
    pub path: String,
    /// Size at which the log is moved to `<path>.1` and started again;
    /// 0 never rotates.
    pub max_bytes: u64,
    /// Remember which alerts have been announced, so that a restart neither
    /// pages about them again nor forgets to say one is over.
    pub remember_alerts: bool,
}

impl Default for EventsConfig {
    fn default() -> Self {
        Self { persist: true, path: String::new(), max_bytes: 1024 * 1024, remember_alerts: true }
    }
}

/// Settings for `--record`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordConfig {
    /// Processes kept per frame, busiest first. A full process list is roughly
    /// 1.5 MB per frame on a busy machine, which is gigabytes an hour; 0 keeps
    /// everything anyway if that is what you want.
    pub top_n: usize,
    /// Drop command lines, executable paths and working directories entirely.
    pub omit_paths: bool,
    /// Truncate command lines to this many characters. Electron and Chromium
    /// processes carry multi-kilobyte argv, which is most of a frame otherwise.
    /// 0 disables truncation.
    pub max_cmd_len: usize,
    /// Hide credential arguments before truncating or writing frames.
    pub redact_commands: bool,
    /// Gzip rotating segments and flight dumps, about an eighth of the size.
    /// On by default; off keeps them as plain `.jsonl`.
    /// `--record` goes by the name it is given instead: `run.jsonl.gz`.
    pub compress: bool,
    /// Frames of context the flight recorder keeps in memory, ready to be
    /// written out when an alert fires. 0 — the default — switches it off; a
    /// monitor that writes files unasked is not what anyone installed. At the
    /// default 800 ms refresh, 750 frames is ten minutes and roughly 40 MB.
    pub flight: usize,
    /// Frames written after the alert, so a dump shows the recovery and not
    /// only the run-up.
    pub flight_after: usize,
    /// Where dumps are written. Empty means the working directory.
    pub flight_dir: String,
    /// Frames per segment of a rotating recording. 0 switches rotation off,
    /// which is the default: a monitor that writes files unasked is not what
    /// anyone installed.
    pub rotate_frames: usize,
    /// Segments kept, including the one being written. At the default 800 ms
    /// refresh, 4 segments of 1800 frames is about ninety minutes.
    pub rotate_keep: usize,
    /// Where segments are written. Empty means `flight_dir`, and failing
    /// that the working directory.
    pub rotate_dir: String,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            top_n: 100,
            omit_paths: false,
            max_cmd_len: 200,
            redact_commands: true,
            compress: true,
            flight: 0,
            flight_after: 30,
            flight_dir: String::new(),
            rotate_frames: 0,
            rotate_keep: 4,
            rotate_dir: String::new(),
        }
    }
}

impl RecordConfig {
    pub fn limits(&self) -> crate::record::Limits {
        crate::record::Limits {
            top_n: self.top_n,
            omit_paths: self.omit_paths,
            max_cmd_len: self.max_cmd_len,
            redact_commands: self.redact_commands,
            compress: self.compress,
        }
    }
}

/// Settings for `--serve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServeConfig {
    /// Publish collector health metrics on the existing endpoint.
    pub collector_metrics: bool,
    /// Per-process series to export. 0 disables them.
    pub top_procs: usize,
    /// A bearer token every scrape must present, or empty for none.
    ///
    /// The exporter exposes host metrics and process names and PIDs.
    /// Command arguments are not included in its Prometheus series.
    /// Binding it anywhere but loopback with nothing in front of it was one
    /// flag away, and there was no way to ask for a password.
    ///
    /// `CRABMON_SERVE_TOKEN` overrides this, which is how to keep the secret
    /// out of a config file that is in version control.
    pub token: String,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self { collector_metrics: false, top_procs: 20, token: String::new() }
    }
}

/// Settings for the process table itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcsConfig {
    /// Explicit column order. Empty means fit as many as the terminal is wide
    /// enough for, which is the behaviour crabmon has always had.
    pub columns: Vec<String>,
    /// Look up listening ports for the rows currently on screen. Off by
    /// default: it walks one fd table per visible row.
    pub ports: bool,
    /// Count each process's open descriptors and read its limit, which adds
    /// the FD column and makes `fd>` and `fd%>` filters and `kind = "fd"`
    /// alerts work. Off by default: unlike PORTS it is sampled for every
    /// process, not only the visible rows, because a filter that only saw the
    /// rows already on screen would be a filter over the wrong set.
    pub fds: bool,
    /// Minimum time between full sweeps. Zero follows the sample cadence.
    pub fds_interval_ms: u64,
    pub pss_interval_ms: u64,
    /// Read each process's proportional and unique memory from
    /// `/proc/<pid>/smaps_rollup`, which adds the PSS column and makes
    /// `pss>` filters work. Off by default for the same reason `fds` is: one
    /// more read per process per sample.
    ///
    /// Worth the cost when the question is "which program is using the
    /// memory" on a machine that forks — a browser, a database with workers
    /// — where RSS counts every shared page once per process holding it.
    pub pss: bool,
    /// Measure each process's TCP traffic, which adds the NET column and
    /// makes `net` a sort key. Off by default: it runs `ss` on every sample,
    /// a dump of every TCP socket on the machine.
    ///
    /// The kernel counts bytes per interface, not per process; the only
    /// per-process figure it exposes without eBPF is the counter on each TCP
    /// socket. So this is TCP only (UDP and QUIC read as quiet), and a
    /// connection that opens and closes between two samples is not counted.
    /// Other users' processes need root.
    pub net: bool,
    /// Rows to keep pinned across restarts is meaningless — PIDs are recycled —
    /// but the marker column can be switched off.
    pub pin_marker: bool,
    /// Read every task's run-queue wait from `/proc/<tid>/schedstat` for
    /// the WAIT% column. One small read per thread per sample, so opt-in like
    /// `fds`. Linux only.
    pub wait: bool,
    /// Measure each process's use of the GPU, which adds the GPU% and GPUMEM
    /// columns and makes `gpu>` and `gpumem>` filters work. Off by default:
    /// it looks at every descriptor of every process, every 2 seconds, on a
    /// thread of its own. AMD and Intel cards come from the kernel; NVIDIA
    /// ones need `[gpu] nvidia_smi` too. Other users' processes need root.
    pub gpu: bool,
    /// Hear about every process that exits, from the kernel's per-exit
    /// accounting, for the `X` popup: the short-lived processes a sampled
    /// table never shows. Linux, as root, outside containers; elsewhere the
    /// popup says why. On by default: the kernel sends a record per exit, so
    /// an idle machine costs nothing, and a spawn storm about 25 µs an exit
    /// (2% of a core at 750 exits a second, measured on a 1-CPU VPS).
    pub exits: bool,
    /// What a process's CPU% is a share of: one core, as `top` and `ps`
    /// count it (a busy eight-thread process reads 800%), or the whole
    /// machine (the same process reads 100% on an eight-core host). `%`
    /// switches between them.
    pub cpu_scale: CpuScale,
}

/// See `ProcsConfig::cpu_scale`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuScale {
    #[default]
    Core,
    Machine,
}

impl Default for ProcsConfig {
    fn default() -> Self {
        Self {
            columns: Vec::new(),
            ports: false,
            fds: false,
            fds_interval_ms: 0,
            pss_interval_ms: 0,
            pss: false,
            net: false,
            pin_marker: true,
            wait: false,
            gpu: false,
            exits: true,
            cpu_scale: CpuScale::Core,
        }
    }
}

/// Settings for `--remote`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteConfig {
    /// Hold one SSH session open and read a stream of frames, instead of
    /// paying a connection and a process start for every sample. Falls back
    /// automatically when the far end is too old to understand `--stream`.
    pub stream: bool,
    /// `ssh_config` options passed as `-o` on every connection, before any
    /// `--ssh-option`: `["Port=2222", "IdentityFile=~/.ssh/ops"]`.
    pub ssh_options: Vec<String>,
}

impl Default for RemoteConfig {
    fn default() -> Self {
        Self { stream: true, ssh_options: Vec::new() }
    }
}

/// systemd unit health: failures and restart loops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnitsConfig {
    /// Run `systemctl show` every few seconds, on a thread of its own.
    pub enabled: bool,
    /// This many automatic restarts within `window_secs` is a crash loop.
    pub crash_loop: u64,
    pub window_secs: u64,
    /// Hide credentials in the journal lines units in trouble carry. On by
    /// default: those lines go over `--remote`, into recordings and into
    /// notifications.
    pub redact_logs: bool,
    /// Also read the user's own service manager (`systemctl --user`): the
    /// services a desktop session, rootless Podman's Quadlet units and the
    /// like run under. Nothing to read for root, which is not an error.
    pub user: bool,
    /// Report a timer that is this many seconds past its next run. 0 does not
    /// watch timers.
    pub timer_grace_secs: u64,
}

impl Default for UnitsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            crash_loop: 3,
            window_secs: 600,
            redact_logs: true,
            user: true,
            timer_grace_secs: 900,
        }
    }
}

impl UnitsConfig {
    /// How often `systemctl show` runs. Restart counts are cumulative, so a
    /// longer interval loses no restarts; it only notices them later.
    pub const INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

    pub fn settings(&self) -> Option<crate::metrics::units::UnitSettings> {
        self.enabled.then(|| crate::metrics::units::UnitSettings {
            interval: Self::INTERVAL,
            window: self.window(),
            crash_loop: self.crash_loop,
            redact: self.redact_logs,
            user: self.user,
        })
    }

    pub fn window(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.window_secs.max(60))
    }

    pub fn timers(&self) -> Option<crate::metrics::timers::TimerSettings> {
        (self.enabled && self.timer_grace_secs > 0).then(|| crate::metrics::timers::TimerSettings {
            grace: std::time::Duration::from_secs(self.timer_grace_secs),
            user: self.user,
        })
    }
}

/// Disk health from SMART. Off by default: it needs root (or a `sudo` rule)
/// and runs a program per disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmartConfig {
    pub enabled: bool,
    /// How to run smartctl: the program and any leading arguments, split on
    /// whitespace — `smartctl`, or `sudo -n smartctl` with a sudoers rule.
    pub command: String,
    /// Device paths; empty means whatever `smartctl --scan` finds.
    pub devices: Vec<String>,
    /// Seconds between readings, at least 60. SMART moves on the scale of
    /// hours, and a disk in standby is not woken for it.
    pub interval_secs: u64,
}

impl Default for SmartConfig {
    fn default() -> Self {
        Self { enabled: false, command: "smartctl".into(), devices: Vec::new(), interval_secs: 600 }
    }
}

/// Looking for deleted files that still hold disk space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeletedConfig {
    pub enabled: bool,
    /// Seconds between scans, at least 5. Each reads every descriptor on the
    /// machine, on a thread of its own.
    pub interval_secs: u64,
}

impl Default for DeletedConfig {
    fn default() -> Self {
        Self { enabled: true, interval_secs: 60 }
    }
}

impl DeletedConfig {
    pub fn settings(&self) -> Option<crate::metrics::deleted::DeletedSettings> {
        self.enabled.then(|| crate::metrics::deleted::DeletedSettings {
            interval: std::time::Duration::from_secs(self.interval_secs.max(5)),
        })
    }
}

/// How full each listening socket's queue is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ListenConfig {
    pub enabled: bool,
    /// Seconds between runs of `ss`, at least 5.
    pub interval_secs: u64,
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self { enabled: true, interval_secs: 5 }
    }
}

impl ListenConfig {
    pub fn settings(&self) -> Option<std::time::Duration> {
        self.enabled.then(|| std::time::Duration::from_secs(self.interval_secs.max(5)))
    }
}

impl SmartConfig {
    pub fn settings(&self) -> Option<crate::metrics::smart::SmartSettings> {
        self.enabled.then(|| crate::metrics::smart::SmartSettings {
            command: self.command.split_whitespace().map(str::to_string).collect(),
            devices: self.devices.clone(),
            interval: std::time::Duration::from_secs(self.interval_secs.max(60)),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuConfig {
    pub enabled: bool,
    /// Run `nvidia-smi` each refresh, on its own thread. Off by default: it
    /// costs ~50 ms of CPU a time.
    pub nvidia_smi: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self { enabled: true, nvidia_smi: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportConfig {
    /// Empty means the current working directory.
    pub dir: String,
    pub format: String,
    /// 0 keeps every process.
    pub top_n: usize,
    pub redact_commands: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self { dir: String::new(), format: "json".into(), top_n: 0, redact_commands: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Maximum incoming SSH or recording frame payload.
    pub max_frame_bytes: usize,
    pub refresh_ms: u64,
    pub sort_by: SortBy,
    pub sort_desc: bool,
    pub filter: String,
    pub tree: bool,
    /// Show individual threads alongside processes. Off by default: on Linux
    /// the sampler reports every task, which is ~4x more rows than processes.
    pub show_threads: bool,
    /// Aggregate the process table by systemd unit, container or user.
    pub group_by: GroupBy,
    pub layout: Layout,
    /// The small-screen dashboard: a few lines of vitals over a full-width
    /// process table, in place of the multi-panel one.
    pub compact: crate::ui::Compact,
    pub theme: String,
    pub group_sensors: bool,
    pub show_virtual_ifaces: bool,
    pub virtual_iface_prefixes: Vec<String>,
    /// Samples kept per chart.
    pub history_len: usize,
    pub thresholds: Thresholds,
    pub panels: Panels,
    /// Draw order of the right-hand column.
    pub panel_order: Vec<String>,
    pub gpu: GpuConfig,
    pub procs: ProcsConfig,
    pub export: ExportConfig,
    pub audit: AuditConfig,
    pub events: EventsConfig,
    pub serve: ServeConfig,
    pub record: RecordConfig,
    pub remote: RemoteConfig,
    pub units: UnitsConfig,
    pub smart: SmartConfig,
    pub deleted: DeletedConfig,
    pub listen: ListenConfig,
    pub colors: BTreeMap<String, String>,
    /// Queries bound to the number keys, in order.
    #[serde(rename = "filter_preset")]
    pub saved_filters: Vec<SavedFilter>,
    #[serde(rename = "alert")]
    pub alerts: Vec<AlertRule>,
    /// Named host lists for `--remote @name`.
    #[serde(rename = "fleet")]
    pub fleet_groups: Vec<crate::fleet::FleetGroup>,
    /// Where alert transitions are posted, besides any hook.
    #[serde(rename = "notify")]
    pub notify: Vec<crate::notify::NotifyTarget>,
    /// Maintenance windows in which rules page nobody.
    #[serde(rename = "silence")]
    pub silences: Vec<crate::silence::SilenceWindow>,
    /// Commands of your own that print numbers.
    #[serde(rename = "metric")]
    pub metrics: Vec<crate::metrics::custom::MetricConfig>,
    /// Services to check: a TCP port or an HTTP address.
    #[serde(rename = "probe")]
    pub probes: Vec<crate::metrics::probe::ProbeConfig>,
    /// Keys rebound in the main view: the key pressed, and the built-in key
    /// it acts as (`"x" = "t"`), or `""` to make it do nothing. See
    /// `crate::keys`.
    pub keys: BTreeMap<String, String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_frame_bytes: crate::frame::DEFAULT_MAX_FRAME_BYTES,
            refresh_ms: 800,
            sort_by: SortBy::Cpu,
            sort_desc: true,
            filter: String::new(),
            tree: false,
            show_threads: false,
            group_by: GroupBy::None,
            layout: Layout::Dashboard,
            theme: "default".into(),
            group_sensors: true,
            compact: crate::ui::Compact::Auto,
            show_virtual_ifaces: false,
            virtual_iface_prefixes: netclass::default_prefixes(),
            history_len: 240,
            thresholds: Thresholds::default(),
            panels: Panels::default(),
            panel_order: crate::ui::SIDE_PANELS.iter().map(|s| s.to_string()).collect(),
            gpu: GpuConfig::default(),
            procs: ProcsConfig::default(),
            export: ExportConfig::default(),
            audit: AuditConfig::default(),
            events: EventsConfig::default(),
            serve: ServeConfig::default(),
            record: RecordConfig::default(),
            remote: RemoteConfig::default(),
            units: UnitsConfig::default(),
            smart: SmartConfig::default(),
            deleted: DeletedConfig::default(),
            listen: ListenConfig::default(),
            colors: BTreeMap::new(),
            saved_filters: default_saved_filters(),
            alerts: crate::alerts::default_rules(),
            fleet_groups: Vec::new(),
            notify: Vec::new(),
            silences: Vec::new(),
            metrics: Vec::new(),
            probes: Vec::new(),
            keys: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn serve_token(&self) -> Option<String> {
        // The environment wins: a token in a config file is a secret at rest
        // in a file people commit.
        std::env::var("CRABMON_SERVE_TOKEN")
            .ok()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .or_else(|| Some(self.serve.token.trim().to_string()).filter(|t| !t.is_empty()))
    }

    pub fn parse(s: &str) -> Config {
        Config::parse_checked(s).unwrap_or_default()
    }

    /// As `parse`, but says why a file was rejected.
    ///
    /// `parse` swallowing the error is how a single typo — a stray bracket, an
    /// alert rule with a misspelled `kind` — silently discarded *every*
    /// setting in the file, alert rules included, with nothing on screen to
    /// say so. A monitor whose alerts have quietly stopped existing is the
    /// worst possible failure mode for one.
    pub fn parse_checked(s: &str) -> Result<Config, String> {
        let cfg: Config = toml::from_str(s).map_err(|e| without_addresses(e.message()))?;
        for rule in &cfg.alerts {
            if !rule.hysteresis.is_finite() || rule.hysteresis < 0.0 {
                return Err(format!(
                    "alert {}: hysteresis must be finite and nonnegative",
                    rule.name
                ));
            }
        }
        Ok(cfg)
    }

    /// Refuse what could never work, by name, at a start and at a reload: a
    /// notification that cannot be delivered, a maintenance window that never
    /// opens, a rule told to split what it has one of.
    pub fn validate(&self) -> Result<(), String> {
        crate::notify::validate(&self.notify)?;
        crate::silence::validate(&self.silences)?;
        crate::metrics::custom::validate(&self.metrics)?;
        crate::metrics::probe::validate(&self.probes)?;
        crate::subjects::validate(&self.alerts)
    }

    /// Keys in `s` that no setting has, each with the nearest one that exists.
    ///
    /// They used to be ignored in silence, and the setting they were meant to
    /// be with them: an alert rule with `targett = "/var"` watched every disk
    /// instead of one, and nothing anywhere said so.
    pub fn unknown_keys(s: &str) -> Vec<String> {
        let Ok(found) = s.parse::<toml::Table>() else { return Vec::new() };
        // One of everything, serialised, is the list of what exists. Nothing
        // here to fall out of step with the structs.
        let every = Config {
            alerts: vec![crate::alerts::AlertRule::default()],
            fleet_groups: vec![Default::default()],
            notify: vec![Default::default()],
            silences: vec![Default::default()],
            metrics: vec![Default::default()],
            probes: vec![Default::default()],
            ..Default::default()
        };
        let Ok(known) = every.to_toml().parse::<toml::Table>() else { return Vec::new() };
        let mut out = Vec::new();
        compare_keys(&found, &known, "", &mut out);
        out
    }

    pub fn to_toml(&self) -> String {
        toml::to_string_pretty(self).unwrap_or_default()
    }

    /// Clamp anything a hand-edited file could set to a value that would break
    /// rendering or make the metrics meaningless.
    pub fn sanitize(mut self) -> Config {
        self.max_frame_bytes = self.max_frame_bytes.clamp(1, crate::frame::MAX_FRAME_BYTES);
        self.refresh_ms = self.refresh_ms.clamp(crate::MIN_REFRESH_MS, crate::MAX_REFRESH_MS);
        self.history_len = self.history_len.clamp(16, 4096);
        // TOML has a real `nan` literal, and `NaN.clamp(0.0, 1.0)` returns NaN
        // rather than repairing it — which then hits `clamp(NaN, 1.0)`, whose
        // `min <= max` assertion aborts the process. A hand-edited file must
        // degrade to defaults, not stop crabmon from starting at all.
        let defaults = Thresholds::default();
        let sane = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
        self.thresholds.warn = sane(self.thresholds.warn, defaults.warn).clamp(0.0, 1.0);
        self.thresholds.crit =
            sane(self.thresholds.crit, defaults.crit).clamp(self.thresholds.warn, 1.0);
        self.thresholds.temp_warn =
            sane(self.thresholds.temp_warn, defaults.temp_warn).clamp(0.0, 1.0);
        self.thresholds.temp_crit = sane(self.thresholds.temp_crit, defaults.temp_crit)
            .clamp(self.thresholds.temp_warn, 1.0);
        if crate::theme::Theme::preset(&self.theme).is_none() {
            self.theme = "default".into();
        }
        // The number keys only reach nine presets; more would be unreachable.
        self.saved_filters.truncate(9);
        // An unknown column name would otherwise render as a blank strip with
        // no hint about the typo.
        self.procs.columns.retain(|c| crate::ui::procs::column_by_name(c).is_some());
        // The same for the right-hand column. `panel_order` was read straight
        // into the draw loop, where an unrecognised name fell through a `match`
        // arm and simply did nothing — so a typo, or a panel renamed between
        // releases, silently dropped that panel with nothing anywhere to say
        // why. Dropping the name here at least makes the file and the screen
        // agree, and a name that survives is one that draws something.
        self.panel_order.retain(|p| crate::ui::is_side_panel(p));
        // ...and a file that lists none of them leaves the column blank
        // forever, which reads as a rendering bug rather than as a setting.
        if self.panel_order.is_empty() {
            self.panel_order = crate::ui::SIDE_PANELS.iter().map(|s| s.to_string()).collect();
        }
        // A panel named twice would be drawn twice, splitting the column
        // between two copies of the same thing.
        let mut seen = std::collections::HashSet::new();
        self.panel_order.retain(|p| seen.insert(p.clone()));
        // A rotating recording is bounded disk, and the bound has to be one
        // somebody can reason about: four segments of a million frames is
        // not a setting, it is a full filesystem.
        self.record.rotate_frames = self.record.rotate_frames.min(1_000_000);
        self.record.rotate_keep = self.record.rotate_keep.clamp(1, 64);
        // The flight recorder's ring is live memory, and it holds whole
        // frames. A hand-edited `flight = 100000000` would be an OOM in the
        // process that exists to make memory pressure visible.
        self.record.flight = self.record.flight.min(MAX_FLIGHT_FRAMES);
        self.record.flight_after = self.record.flight_after.min(MAX_FLIGHT_FRAMES);
        self
    }

    /// A saved filter's query with `$USER` expanded, so the shipped defaults
    /// mean something on every machine.
    pub fn saved_filter_query(&self, index: usize) -> Option<String> {
        let f = self.saved_filters.get(index)?;
        let user = std::env::var("USER").or_else(|_| std::env::var("LOGNAME")).unwrap_or_default();
        Some(f.query.replace("$USER", &user))
    }
}

/// Tables whose keys the user makes up: colour roles and key bindings are
/// checked where they are read.
const FREE_TABLES: [&str; 2] = ["colors", "keys"];

fn compare_keys(found: &toml::Table, known: &toml::Table, at: &str, out: &mut Vec<String>) {
    for (key, value) in found {
        let path = if at.is_empty() { key.clone() } else { format!("{at}.{key}") };
        let Some(expected) = known.get(key) else {
            let near = known
                .keys()
                .map(|k| (edit_distance(key, k), k))
                .filter(|(d, k)| *d <= 1 + k.len() / 4)
                .min();
            out.push(match near {
                Some((_, k)) => format!("{path} (did you mean `{k}`?)"),
                None => path,
            });
            continue;
        };
        if at.is_empty() && FREE_TABLES.contains(&key.as_str()) {
            continue;
        }
        match (value, expected) {
            (toml::Value::Table(f), toml::Value::Table(k)) => compare_keys(f, k, &path, out),
            (toml::Value::Array(items), toml::Value::Array(k)) => {
                let Some(toml::Value::Table(k)) = k.first() else { continue };
                for (i, item) in items.iter().enumerate() {
                    let Some(f) = item.as_table() else { continue };
                    let name = match f.get("name").and_then(|n| n.as_str()) {
                        Some(name) => format!("[[{key}]] {name:?}"),
                        None => format!("[[{key}]] #{}", i + 1),
                    };
                    compare_keys(f, k, &name, out);
                }
            }
            _ => {}
        }
    }
}

/// Insertions, deletions and substitutions between two short words.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (diagonal + usize::from(ca != *cb)).min(row[j] + 1).min(row[j + 1] + 1);
            diagonal = std::mem::replace(&mut row[j + 1], next);
        }
    }
    row[b.len()]
}

/// `Config::unknown_keys` of a file; empty where it cannot be read.
pub fn unknown_keys_in(path: &std::path::Path) -> Vec<String> {
    fs::read_to_string(path).map(|s| Config::unknown_keys(&s)).unwrap_or_default()
}

pub fn config_path() -> PathBuf {
    let mut base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.push("crabmon");
    base.push("config.toml");
    base
}

pub fn load_from(path: &PathBuf) -> Config {
    load_checked(path).0
}

/// Load a config, and say what was wrong with it.
///
/// A missing file is not an error — that is simply a first run. A file that
/// exists and cannot be parsed is: every setting in it has just been ignored,
/// and the caller has to tell someone rather than carry on with defaults as
/// though the file said nothing.
pub fn load_checked(path: &PathBuf) -> (Config, Option<String>) {
    match fs::read_to_string(path) {
        Ok(s) => match Config::parse_checked(&s) {
            Ok(cfg) => (cfg.sanitize(), None),
            Err(e) => (Config::default(), Some(e)),
        },
        Err(_) => (Config::default(), None),
    }
}

/// What the parser says, on one line. It repeats a value that does not fit,
/// and that may be an address with a password in it, in the wrong place.
fn without_addresses(message: &str) -> String {
    let one_line = message.replace('\n', " ");
    let hide = |word: &str| match word.find("://") {
        Some(at) => format!("{}…", &word[..at + 3]),
        None => word.to_string(),
    };
    one_line.split(' ').map(hide).collect::<Vec<_>>().join(" ")
}

/// Write a file only its owner can read, or with the permissions of the one
/// it is to replace: that may hold tokens, and commands to run.
fn write_like(tmp: &std::path::Path, old: &std::path::Path, body: &str) -> std::io::Result<()> {
    use std::io::Write;
    let _ = fs::remove_file(tmp);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(tmp)?;
    if let Ok(meta) = fs::metadata(old) {
        file.set_permissions(meta.permissions())?;
    }
    file.write_all(body.as_bytes())
}

/// Best-effort save; a read-only config dir must never take the app down.
///
/// Written to a sibling temp file and renamed over the target, because
/// `fs::write` truncates first: a crash, a full disk or a kill between the
/// truncate and the write left the user with an empty config and every
/// setting gone. A rename is atomic on the same filesystem, so the old file
/// survives intact until the new one is complete.
pub fn save_to(path: &PathBuf, cfg: &Config) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let body = cfg.to_toml();
    // `to_toml` swallows its own errors into an empty string; writing that
    // over a good config would lose it just as thoroughly as a truncation.
    if body.trim().is_empty() {
        return;
    }
    let tmp = path.with_extension(format!("toml.{}.tmp", std::process::id()));
    if write_like(&tmp, path, &body).is_ok() && fs::rename(&tmp, path).is_ok() {
        return;
    }
    let _ = fs::remove_file(&tmp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn saving_does_not_open_a_private_file_to_others() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("crabmon-mode-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let mode = |p: &PathBuf| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        save_to(&path, &Config::default());
        assert_eq!(mode(&path), 0o600, "a new one is private");
        for kept in [0o600, 0o640, 0o644] {
            fs::set_permissions(&path, fs::Permissions::from_mode(kept)).unwrap();
            save_to(&path, &Config::default());
            assert_eq!(mode(&path), kept);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_address_in_the_wrong_place_is_not_repeated() {
        for bad in ["status = \"https://u:pw@h/?tok=1\"", "name = \"https://u:pw@h/?tok=1\""] {
            let text = format!("[[probe]]\ntcp = \"h:1\"\n{bad}\n");
            let why = match Config::parse_checked(&text) {
                Err(why) => why,
                Ok(cfg) => crate::metrics::probe::validate(&cfg.probes).unwrap_err(),
            };
            assert!(!why.contains("pw") && !why.contains("tok"), "{why}");
        }
    }

    /// The failure this is here to prevent: a file with one typo in it used
    /// to be discarded whole, silently — every threshold, every column and
    /// every alert rule gone, with the TUI then writing the defaults back
    /// over the file on exit.
    #[test]
    fn an_unparseable_file_is_reported_rather_than_silently_discarded() {
        let bad = "refresh_ms = 1500\n[[alert]\nname = \"hot\"\n";
        assert!(Config::parse_checked(bad).is_err());

        let path =
            std::env::temp_dir().join(format!("crabmon-cfg-bad-{}.toml", std::process::id()));
        std::fs::write(&path, bad).unwrap();
        let (cfg, err) = load_checked(&path);
        assert!(err.is_some(), "a broken file parsed clean");
        assert_eq!(cfg, Config::default());
        let _ = std::fs::remove_file(&path);
    }

    /// An alert rule naming a kind that does not exist is the same failure
    /// wearing a different hat: it takes the whole file with it.
    #[test]
    fn a_bad_alert_kind_is_an_error_not_a_config_with_no_alerts() {
        let out = Config::parse_checked(
            "[[alert]]\nname = \"hot\"\nkind = \"cpu-ish\"\nthreshold = 90.0\n",
        );
        assert!(out.is_err(), "{out:?}");
    }

    #[test]
    fn misspelled_keys_are_named_at_every_level_with_the_nearest_real_one() {
        let bad = "refresh_msx = 5\nzzzzzz = 1\n[procs]\nfdz = true\n[colors]\nmine = \"red\"\n\
                   [[alert]]\nname = \"d\"\nkind = \"disk\"\nthreshold = 1\ntargett = \"/\"\n\
                   [[notify]]\nurll = \"x\"\n[[silence]]\ndaly = \"x\"\n[[fleet]]\nname = \"f\"\nhost = []\n";
        let got = Config::unknown_keys(bad).join("\n");
        for want in [
            "refresh_msx (did you mean `refresh_ms`?)",
            "procs.fdz (did you mean `fds`?)",
            "[[alert]] \"d\".targett (did you mean `target`?)",
            "[[notify]] #1.urll (did you mean `url`?)",
            "[[silence]] #1.daly (did you mean `daily`?)",
            "[[fleet]] \"f\".host (did you mean `hosts`?)",
        ] {
            assert!(got.contains(want), "{want} not in\n{got}");
        }
        assert!(got.lines().any(|l| l == "zzzzzz"), "{got}");
        assert_eq!(got.lines().count(), 7, "{got}");
    }

    #[test]
    fn a_file_crabmon_wrote_has_no_unknown_keys() {
        assert_eq!(Config::unknown_keys(&Config::default().to_toml()), Vec::<String>::new());
    }

    #[test]
    fn a_missing_file_is_a_first_run_not_an_error() {
        let path =
            std::env::temp_dir().join(format!("crabmon-cfg-absent-{}.toml", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let (cfg, err) = load_checked(&path);
        assert_eq!(err, None);
        assert_eq!(cfg, Config::default());
    }

    /// `fs::write` truncates before it writes; the save has to leave either
    /// the old file or the new one, never half of either.
    #[test]
    fn saving_replaces_the_file_atomically_and_leaves_no_temporary_behind() {
        let dir = std::env::temp_dir().join(format!("crabmon-cfg-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");

        let mut cfg = Config { refresh_ms: 1500, ..Default::default() };
        save_to(&path, &cfg);
        assert_eq!(load_checked(&path).0.refresh_ms, 1500);

        cfg.refresh_ms = 2500;
        save_to(&path, &cfg);
        assert_eq!(load_checked(&path).0.refresh_ms, 2500);

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files left behind: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_limits_and_health_are_backward_compatible() {
        let cfg = Config::parse("");
        assert_eq!(cfg.max_frame_bytes, 32 * 1024 * 1024);
        assert!(!cfg.serve.collector_metrics);
        assert_eq!(Config::parse("max_frame_bytes = 0").sanitize().max_frame_bytes, 1);
        assert_eq!(
            Config::parse("max_frame_bytes = 1073741825").sanitize().max_frame_bytes,
            crate::frame::MAX_FRAME_BYTES
        );
        let cfg = Config::parse("max_frame_bytes = 65536\n[serve]\ncollector_metrics = true");
        assert_eq!(cfg.max_frame_bytes, 65536);
        assert!(cfg.serve.collector_metrics);
    }

    #[test]
    fn a_default_config_round_trips_through_toml() {
        let cfg = Config::default();
        let parsed = Config::parse(&cfg.to_toml());
        assert_eq!(cfg, parsed);
    }

    #[test]
    fn a_partial_file_keeps_defaults_for_everything_else() {
        let cfg = Config::parse("refresh_ms = 1500\ntheme = \"nord\"\n");
        assert_eq!(cfg.refresh_ms, 1500);
        assert_eq!(cfg.theme, "nord");
        assert_eq!(cfg.sort_by, SortBy::Cpu);
        assert!(!cfg.panel_order.is_empty());
    }

    #[test]
    fn a_corrupt_file_falls_back_to_defaults_instead_of_failing_to_start() {
        assert_eq!(Config::parse("this is not toml {{{"), Config::default());
        assert_eq!(Config::parse(""), Config::default());
    }

    #[test]
    fn an_unknown_panel_name_is_dropped_rather_than_silently_drawing_nothing() {
        // `panel_order` went straight into the draw loop, where a name no arm
        // matched fell through and did nothing at all — so a typo cost you a
        // panel with nothing anywhere to say why.
        let cfg = Config::parse("panel_order = [\"net\", \"nonsense\", \"disks\"]").sanitize();
        assert_eq!(cfg.panel_order, vec!["net", "disks"]);
        for name in &cfg.panel_order {
            assert!(crate::ui::is_side_panel(name), "{name} is not a panel");
        }
    }

    #[test]
    fn a_panel_order_that_names_nothing_usable_falls_back_to_the_defaults() {
        // An empty right-hand column reads as a rendering bug, not a setting.
        let cfg = Config::parse("panel_order = [\"typo\", \"alsotypo\"]").sanitize();
        assert_eq!(cfg.panel_order, Config::default().panel_order);
        let cfg = Config::parse("panel_order = []").sanitize();
        assert_eq!(cfg.panel_order, Config::default().panel_order);
    }

    #[test]
    fn a_panel_named_twice_is_drawn_once() {
        // Two slots for one panel splits the column between two copies of it.
        let cfg = Config::parse("panel_order = [\"net\", \"disks\", \"net\"]").sanitize();
        assert_eq!(cfg.panel_order, vec!["net", "disks"]);
    }

    /// The default must survive its own validator, or every start would
    /// silently rewrite the shipped config.
    #[test]
    fn every_default_panel_is_one_the_side_column_can_draw() {
        let cfg = Config::default();
        assert_eq!(cfg.clone().sanitize().panel_order, cfg.panel_order);
        assert_eq!(cfg.panel_order.len(), crate::ui::SIDE_PANELS.len());
    }

    #[test]
    fn sanitize_enforces_the_refresh_floor_sysinfo_needs() {
        let fast = Config { refresh_ms: 10, ..Default::default() }.sanitize();
        assert_eq!(fast.refresh_ms, crate::MIN_REFRESH_MS);
        let slow = Config { refresh_ms: 999_999, ..Default::default() }.sanitize();
        assert_eq!(slow.refresh_ms, crate::MAX_REFRESH_MS);
    }

    #[test]
    fn the_flight_recorders_frame_budgets_are_clamped() {
        // The ring holds whole frames in memory. A hand-edited
        // `flight = 100000000` would be an out-of-memory kill in the process
        // that exists to make memory pressure visible.
        let cfg =
            Config::parse("[record]\nflight = 100000000\nflight_after = 99999999\n").sanitize();
        assert_eq!(cfg.record.flight, MAX_FLIGHT_FRAMES);
        assert_eq!(cfg.record.flight_after, MAX_FLIGHT_FRAMES);

        // ...and the default is off, so nothing writes files unasked.
        assert_eq!(Config::default().record.flight, 0);
    }

    #[test]
    fn sanitize_repairs_inverted_and_out_of_range_thresholds() {
        let cfg = Config {
            thresholds: Thresholds { warn: 1.5, crit: 0.1, temp_warn: -1.0, temp_crit: 0.5 },
            ..Default::default()
        }
        .sanitize();
        assert_eq!(cfg.thresholds.warn, 1.0);
        assert!(cfg.thresholds.crit >= cfg.thresholds.warn);
        assert_eq!(cfg.thresholds.temp_warn, 0.0);
    }

    #[test]
    fn unknown_column_names_are_dropped_rather_than_drawn_blank() {
        let cfg = Config {
            procs: ProcsConfig {
                columns: vec!["pid".into(), "nonsense".into(), "cpu".into()],
                ..Default::default()
            },
            ..Default::default()
        }
        .sanitize();
        assert_eq!(cfg.procs.columns, vec!["pid".to_string(), "cpu".to_string()]);
    }

    #[test]
    fn an_unknown_theme_name_falls_back_to_default() {
        let cfg = Config { theme: "chartreuse".into(), ..Default::default() }.sanitize();
        assert_eq!(cfg.theme, "default");
    }

    #[test]
    fn alerts_survive_a_write_read_cycle() {
        let cfg = Config::default();
        let parsed = Config::parse(&cfg.to_toml());
        assert_eq!(parsed.alerts.len(), cfg.alerts.len());
        assert_eq!(parsed.alerts[0].name, "cpu-saturated");
    }

    #[test]
    fn saving_and_loading_uses_the_given_path() {
        let path = std::env::temp_dir().join(format!("crabmon-cfg-{}.toml", std::process::id()));
        let cfg = Config { refresh_ms: 1234, tree: true, ..Default::default() };
        save_to(&path, &cfg);
        let back = load_from(&path);
        assert_eq!(back.refresh_ms, 1234);
        assert!(back.tree);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn loading_a_missing_file_yields_defaults() {
        let missing = PathBuf::from("/nonexistent/crabmon/config.toml");
        assert_eq!(load_from(&missing), Config::default());
    }

    /// The shipped `mine` filter is `user:$USER`. Without the expansion it
    /// matches a user literally called `$USER`, i.e. nothing, and the number
    /// key bound to it silently empties the table.
    #[test]
    fn a_saved_filter_expands_the_user_placeholder() {
        let cfg = Config {
            saved_filters: vec![
                SavedFilter { name: "mine".into(), query: "user:$USER".into() },
                SavedFilter { name: "busy".into(), query: "cpu>5".into() },
            ],
            ..Default::default()
        };
        let user = std::env::var("USER").or_else(|_| std::env::var("LOGNAME")).unwrap_or_default();

        let mine = cfg.saved_filter_query(0).unwrap();
        assert_eq!(mine, format!("user:{user}"));
        assert!(!mine.contains("$USER"), "the placeholder reached the filter parser");

        // A query with no placeholder is passed through untouched.
        assert_eq!(cfg.saved_filter_query(1).as_deref(), Some("cpu>5"));
    }

    #[test]
    fn a_number_key_with_no_saved_filter_behind_it_does_nothing() {
        // The keys 1..9 are always bound; only the first few have a filter.
        let cfg = Config { saved_filters: vec![], ..Default::default() };
        assert_eq!(cfg.saved_filter_query(0), None);
        assert_eq!(Config::default().saved_filter_query(99), None);
    }

    /// TOML has a real `nan` literal, and `NaN.clamp(0.0, 1.0)` returns NaN
    /// rather than repairing it — which then tripped `clamp`'s `min <= max`
    /// assertion and aborted every mode before the UI existed.
    #[test]
    fn a_non_finite_threshold_falls_back_instead_of_aborting_the_process() {
        for field in ["warn", "crit", "temp_warn", "temp_crit"] {
            for value in ["nan", "inf", "-inf"] {
                let cfg = Config::parse(&format!("[thresholds]\n{field} = {value}\n")).sanitize();
                let t = &cfg.thresholds;
                for (name, v) in [
                    ("warn", t.warn),
                    ("crit", t.crit),
                    ("temp_warn", t.temp_warn),
                    ("temp_crit", t.temp_crit),
                ] {
                    assert!(v.is_finite(), "{field}={value} left {name} at {v}");
                    assert!((0.0..=1.0).contains(&v), "{field}={value} left {name} at {v}");
                }
                assert!(t.warn <= t.crit, "{field}={value} inverted the pair");
                assert!(t.temp_warn <= t.temp_crit, "{field}={value} inverted the temp pair");
            }
        }
    }
}

#[cfg(test)]
mod safety_settings_tests {
    use super::*;
    #[test]
    fn new_settings_round_trip_and_invalid_hysteresis_is_rejected() {
        let cfg = Config::parse_checked(
            r#"
[export]
redact_commands = false
[record]
redact_commands = false
[[alert]]
name = "cpu"
kind = "cpu"
threshold = 90
hysteresis = 5
"#,
        )
        .unwrap();
        assert!(!cfg.export.redact_commands && !cfg.record.redact_commands);
        assert_eq!(cfg.alerts[0].hysteresis, 5.0);
        assert_eq!(Config::parse_checked(&cfg.to_toml()).unwrap(), cfg);
        for width in ["-1", "nan", "inf"] {
            let text =
                format!("[[alert]]\nname='bad'\nkind='cpu'\nthreshold=90\nhysteresis={width}\n");
            assert!(Config::parse_checked(&text).unwrap_err().contains("hysteresis"));
        }
        let defaults = Config::parse_checked("").unwrap();
        assert!(defaults.export.redact_commands && defaults.record.redact_commands);
        assert!(defaults.alerts.iter().all(|r| r.hysteresis == 0.0));
    }
}
