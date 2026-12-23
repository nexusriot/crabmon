//! What this machine will and will not let crabmon see.
//!
//! crabmon is careful never to report zero for something it could not read —
//! an unreadable fd table is `None`, a root-only `/dev/kmsg` says so rather
//! than showing an empty list, and a rule with nothing to measure is skipped
//! instead of firing. That is the right behaviour and it has one cost: the
//! only way to find out *why* a panel is empty is to go and look at it.
//!
//! `--doctor` asks the questions up front and answers them in one place. It
//! is also the honest answer to "should I turn `[procs] fds` on?", which
//! depends entirely on what this kernel and this user are allowed to read.

use std::fmt::Write as _;
use std::path::Path;

/// How well crabmon can see one thing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Works, with nothing to qualify.
    Ok,
    /// Works, but reports less than it would elsewhere.
    Limited,
    /// Reports nothing at all here.
    Unavailable,
}

impl Status {
    pub fn key_name(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Limited => "limited",
            Status::Unavailable => "unavailable",
        }
    }

    /// The marker the text report puts in front of a line.
    fn mark(self) -> char {
        match self {
            Status::Ok => '+',
            Status::Limited => '~',
            Status::Unavailable => '-',
        }
    }
}

/// One answer: what was asked, how it came out, and what to do about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub health: crate::health::Collector,
    /// A stable identifier, so a script can match on it.
    pub id: &'static str,
    pub status: Status,
    /// What is true, in a sentence.
    pub detail: String,
    /// What to do about it, when there is something to do.
    pub remedy: String,
    /// Whether the active config requires this check to be available.
    pub required: bool,
}

impl Check {
    fn new(id: &'static str, status: Status, detail: impl Into<String>) -> Check {
        Check {
            health: Default::default(),
            id,
            status,
            detail: detail.into(),
            remedy: String::new(),
            required: false,
        }
    }

    fn timed(probe: impl FnOnce() -> Self) -> Self {
        let start = std::time::Instant::now();
        let mut check = probe();
        check.health.observe(start.elapsed(), check.status != Status::Unavailable);
        check
    }

    fn with_remedy(mut self, remedy: impl Into<String>) -> Check {
        self.remedy = remedy.into();
        self
    }

    fn with_required(mut self, required: bool) -> Check {
        self.required = required;
        self
    }
}

/// Everything `--doctor` found.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub checks: Vec<Check>,
}

impl Report {
    /// Inspect input limits without starting playback or firing any hooks.
    pub fn check_recording(&mut self, path: &Path, limit: usize) {
        self.checks.push(Check::timed(|| match crate::record::inspect_recording(path, limit) {
            Ok((frames, skipped)) => {
                let status = if frames == 0 {
                    Status::Unavailable
                } else if skipped == 0 {
                    Status::Ok
                } else {
                    Status::Limited
                };
                let mut check = Check::new(
                    "recording",
                    status,
                    format!("{frames} frames, {skipped} skipped above max_frame_bytes ({limit})"),
                )
                .with_required(true);
                check.health.losses.skipped_frames = skipped;
                check
            }
            Err(e) => Check::new("recording", Status::Unavailable, e).with_required(true),
        }));
    }

    /// Whether anything crabmon was *asked* to do cannot be done here.
    ///
    /// This is the exit code's question. A missing GPU is not a problem; a
    /// config that turns on `[procs] fds` where fd tables cannot be read is,
    /// because the column, the filters and the rules built on it will all
    /// quietly measure nothing.
    pub fn has_problems(&self) -> bool {
        self.checks.iter().any(|c| c.status == Status::Unavailable && c.required)
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let width = self.checks.iter().map(|c| c.id.len()).max().unwrap_or(0);
        for check in &self.checks {
            let _ = writeln!(
                out,
                "{} {:width$}  {}  [{:.2} ms, last success {}]",
                check.status.mark(),
                check.id,
                check.detail,
                check.health.duration.as_secs_f64() * 1000.,
                check.health.last_success.map_or_else(|| "unavailable".into(), |t| t.to_string()),
                width = width
            );
            if !check.remedy.is_empty() {
                let _ = writeln!(out, "  {:width$}  → {}", "", check.remedy, width = width);
            }
        }
        let skipped = self.checks.iter().map(|c| c.health.losses.skipped_frames).sum::<u64>();
        let dropped = self.checks.iter().map(|c| c.health.losses.dropped_notes).sum::<u64>();
        let marker = if skipped == 0 && dropped == 0 { '+' } else { '~' };
        let _ = writeln!(
            out,
            "{marker} diagnostic run skipped {skipped} frames and dropped {dropped} notes"
        );
        out
    }

    pub fn to_json(&self) -> String {
        let items: Vec<serde_json::Value> = self
            .checks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id,
                    "duration_seconds": c.health.duration.as_secs_f64(),
                    "last_success_unix": c.health.last_success,
                    "skipped_frames": c.health.losses.skipped_frames,
                    "dropped_notes": c.health.losses.dropped_notes,
                    "status": c.status.key_name(),
                    "detail": c.detail,
                    "remedy": c.remedy,
                })
            })
            .collect();
        serde_json::to_string_pretty(&serde_json::json!({
            "crabmon_version": crate::cli::VERSION,
            "problems": self.has_problems(),
            "checks": items,
        }))
        .unwrap_or_default()
            + "\n"
    }
}

/// Whether a path exists and this process can read it.
fn readable(path: &str) -> bool {
    std::fs::File::open(path).is_ok()
}

/// Run every check against this machine and this config.
///
/// The config matters: half of what makes a limitation a *problem* is having
/// asked for the thing that cannot work. `path` is the file it was loaded
/// from — the one `--config` names, when it names one — because a report that
/// says a different file parsed is worse than one that says nothing.
pub fn run(cfg: &crate::config::Config, path: &Path) -> Report {
    // Ordered as somebody reads them: the machine, then what it lets us
    // read, then what the config made of that.
    let checks = vec![
        Check::timed(platform),
        Check::timed(privileges),
        Check::timed(pressure),
        Check::timed(kernel_events),
        Check::timed(|| systemd_units(cfg)),
        Check::timed(|| user_units(cfg)),
        Check::timed(|| disk_health(cfg).with_required(cfg.smart.enabled)),
        Check::timed(package_power),
        Check::timed(cgroups),
        Check::timed(|| gpu(cfg)),
        Check::timed(|| descriptors(cfg).with_required(cfg.procs.fds)),
        Check::timed(|| proportional_memory(cfg)),
        Check::timed(|| process_gpu(cfg).with_required(cfg.procs.gpu)),
        Check::timed(|| process_network(cfg).with_required(cfg.procs.net)),
        Check::timed(board),
        Check::timed(backlight),
        Check::timed(process_io),
        Check::timed(interrupts),
        Check::timed(conntrack),
        Check::timed(kernel_stacks),
        Check::timed(cpu_profile),
        Check::timed(|| process_exits(cfg)),
        Check::timed(|| deleted_files(cfg)),
        Check::timed(clock),
        Check::timed(numa),
        Check::timed(mounts),
        Check::timed(kernel_limits),
        Check::timed(|| listeners(cfg)),
        Check::timed(hardware),
        Check::timed(|| timers(cfg)),
        Check::timed(|| custom_metrics(cfg).with_required(!cfg.metrics.is_empty())),
        Check::timed(|| probes(cfg).with_required(!cfg.probes.is_empty())),
        Check::timed(|| config_file(cfg, path).with_required(true)),
        Check::timed(|| alert_rules(cfg).with_required(true)),
        Check::timed(|| notifications(cfg).with_required(!cfg.notify.is_empty())),
        Check::timed(|| silences(cfg).with_required(!cfg.silences.is_empty())),
    ];
    Report { checks }
}

fn platform() -> Check {
    let detail = format!("{} on {}", std::env::consts::OS, std::env::consts::ARCH,);
    match cfg!(target_os = "linux") {
        true => Check::new("platform", Status::Ok, detail),
        // Not a defect: the panels that need Linux are simply absent.
        false => Check::new(
            "platform",
            Status::Limited,
            if cfg!(target_os = "freebsd") {
                format!(
                    "{detail}; GPU, cgroup, pressure, fd and per-process network panels are Linux-only"
                )
            } else {
                format!("{detail}; per-disk IO, GPU, cgroup, pressure and fd counts are Linux-only")
            },
        ),
    }
}

#[cfg(unix)]
fn privileges() -> Check {
    // SAFETY: `geteuid` reads a property of this process and touches nothing.
    let uid = unsafe { libc::geteuid() };
    match uid {
        0 => Check::new("privileges", Status::Ok, "running as root; everything readable is read"),
        _ => Check::new(
            "privileges",
            Status::Limited,
            format!("running as uid {uid}; other users' processes report less"),
        ),
    }
}

#[cfg(not(unix))]
fn privileges() -> Check {
    Check::new("privileges", Status::Limited, "not a Unix host")
}

fn pressure() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("pressure", Status::Unavailable, "pressure stall needs Linux");
    }
    match readable("/proc/pressure/cpu") {
        true => Check::new("pressure", Status::Ok, "/proc/pressure is readable"),
        false => Check::new(
            "pressure",
            Status::Unavailable,
            "/proc/pressure is missing; the PSI panel will be hidden",
        )
        .with_remedy("needs Linux 4.20+ built with CONFIG_PSI=y, and psi=1 on some kernels"),
    }
}

fn kernel_events() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("kernel-events", Status::Unavailable, "/dev/kmsg needs Linux");
    }
    match readable("/dev/kmsg") {
        true => Check::new(
            "kernel-events",
            Status::Ok,
            "/dev/kmsg is readable; OOM kills, segfaults and IO errors are reported",
        ),
        false => Check::new(
            "kernel-events",
            Status::Unavailable,
            "/dev/kmsg cannot be read; the kernel panel will say so rather than show nothing",
        )
        .with_remedy(
            "run as root, or set kernel.dmesg_restrict=0 — \
             without it `kind = \"kernel\"` rules measure nothing",
        ),
    }
}

fn systemd_units(cfg: &crate::config::Config) -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("systemd-units", Status::Unavailable, "systemd needs Linux");
    }
    if !cfg.units.enabled {
        return Check::new("systemd-units", Status::Unavailable, "[units] enabled is off");
    }
    match crate::metrics::units::probe() {
        // Reading a unit's journal and restarting it are separate privileges
        // from listing units, and the ones somebody hitting "Access denied"
        // in the `u` popup wants explained.
        Ok(n) if is_root() => Check::new(
            "systemd-units",
            Status::Ok,
            format!(
                "systemctl show answers for {n} loaded services; failures, restart loops and \
                 their journals are reported, and `u` can restart units"
            ),
        ),
        Ok(n) => Check::new(
            "systemd-units",
            Status::Limited,
            format!(
                "systemctl show answers for {n} loaded services; failures and restart loops are \
                 reported"
            ),
        )
        .with_remedy(
            "other units' journals need root or the systemd-journal group, and `u` restarts \
             need root or a polkit rule allowing them",
        ),
        Err(e) => Check::new("systemd-units", Status::Unavailable, e).with_remedy(
            "without systemd there are no units to watch, and `kind = \"unit\"` rules measure nothing",
        ),
    }
}

fn user_units(cfg: &crate::config::Config) -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("user-units", Status::Unavailable, "systemd needs Linux");
    }
    if !cfg.units.enabled || !cfg.units.user {
        return Check::new("user-units", Status::Unavailable, "[units] enabled or user is off");
    }
    match crate::metrics::units::probe_user() {
        Ok(n) => Check::new(
            "user-units",
            Status::Ok,
            format!(
                "systemctl --user answers for {n} loaded services; they are reported beside \
                 the system's, marked (user)"
            ),
        ),
        Err(_) => Check::new(
            "user-units",
            Status::Unavailable,
            "no user service manager for this user (root has none; neither has an SSH \
             session without lingering)",
        )
        .with_remedy("`loginctl enable-linger` starts one that outlives the session"),
    }
}

fn disk_health(cfg: &crate::config::Config) -> Check {
    let Some(settings) = cfg.smart.settings() else {
        return Check::new("disk-health", Status::Unavailable, "[smart] enabled is off")
            .with_remedy(
                "set [smart] enabled = true to read SMART through smartctl (needs root, or \
                 `command = \"sudo -n smartctl\"` with a sudoers rule)",
            );
    };
    match crate::metrics::smart::probe(&settings) {
        Ok(n) => Check::new(
            "disk-health",
            Status::Ok,
            format!(
                "SMART read for {n} {}; failing ones are storage rows and `storage` rules",
                if n == 1 { "disk" } else { "disks" }
            ),
        ),
        Err(e) => {
            let remedy = smart_remedy(&e);
            Check::new("disk-health", Status::Unavailable, e).with_remedy(remedy)
        }
    }
}

/// What to do about a SMART failure depends on which one it is: telling root
/// on a QEMU guest to install smartmontools and run as root is advice that
/// cannot be followed.
fn smart_remedy(error: &str) -> &'static str {
    let e = error.to_ascii_lowercase();
    if e.contains("no smart support") || e.contains("smart is off") || e.contains("no disks") {
        "these disks have no SMART to read (virtual, or behind a USB bridge or RAID \
         controller); name real ones in [smart] devices, or turn [smart] off"
    } else if e.contains("permission denied")
        || e.contains("password")
        || e.contains("operation not permitted")
    {
        "reading SMART needs root: run as root, or set [smart] command to \
         `sudo -n smartctl` with a sudoers rule for it"
    } else if e.contains("no such file") || e.contains("not found") || e.contains("no json") {
        "install smartmontools 7.0 or later (`--json` is needed), or point [smart] command at it"
    } else {
        "check that `smartctl --json -i -H -A <disk>` works as the user crabmon runs as"
    }
}

fn is_root() -> bool {
    #[cfg(unix)]
    {
        // SAFETY: `geteuid` reads a property of this process and touches nothing.
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// `[[silence]]` windows, checked the way a start checks them: one that can
/// never open stops crabmon, so `--doctor` must not pass it.
fn silences(cfg: &crate::config::Config) -> Check {
    if cfg.silences.is_empty() {
        return Check::new("silences", Status::Ok, "no [[silence]] windows configured");
    }
    match crate::silence::validate(&cfg.silences) {
        Ok(()) => Check::new(
            "silences",
            Status::Ok,
            format!("{} [[silence]] windows, all in UTC", cfg.silences.len()),
        ),
        Err(e) => Check::new("silences", Status::Unavailable, e)
            .with_remedy("fix the window: crabmon refuses to start with it"),
    }
}

/// `[[notify]]` posts with curl, so a configured target on a machine
/// without it is a notification that will never arrive.
fn notifications(cfg: &crate::config::Config) -> Check {
    if cfg.notify.is_empty() {
        return Check::new("notifications", Status::Ok, "no [[notify]] targets configured");
    }
    if let Err(e) = crate::notify::validate(&cfg.notify) {
        return Check::new("notifications", Status::Unavailable, e);
    }
    let curl = std::process::Command::new("curl")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    match curl {
        true => Check::new(
            "notifications",
            Status::Ok,
            format!("{} [[notify]] targets; curl is installed", cfg.notify.len()),
        ),
        false => Check::new("notifications", Status::Unavailable, "curl is not installed")
            .with_remedy("install curl: [[notify]] posts with it"),
    }
}

fn package_power() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("package-power", Status::Unavailable, "RAPL needs Linux");
    }
    let root = "/sys/class/powercap/intel-rapl:0/energy_uj";
    if !Path::new(root).exists() {
        return Check::new(
            "package-power",
            Status::Unavailable,
            "no RAPL counters on this machine; battery figures still work",
        );
    }
    match readable(root) {
        true => Check::new("package-power", Status::Ok, "RAPL energy counters are readable"),
        false => Check::new(
            "package-power",
            Status::Limited,
            "RAPL counters exist but are not readable; package watts are omitted",
        )
        .with_remedy("root-only on most kernels since CVE-2020-8694; run as root to read them"),
    }
}

fn cgroups() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("cgroups", Status::Unavailable, "cgroups need Linux");
    }
    if Path::new("/sys/fs/cgroup/cgroup.controllers").exists() {
        return Check::new("cgroups", Status::Ok, "cgroup v2; per-container limits are readable");
    }
    if Path::new("/sys/fs/cgroup/memory").exists() {
        return Check::new("cgroups", Status::Limited, "cgroup v1; some per-group figures differ");
    }
    Check::new("cgroups", Status::Unavailable, "no cgroup filesystem; the cgroup panel is hidden")
}

fn gpu(cfg: &crate::config::Config) -> Check {
    if !cfg.gpu.enabled {
        return Check::new("gpu", Status::Limited, "switched off in [gpu] enabled");
    }
    // A Pi's GPU has a clock and nothing else, and only through the
    // firmware's tool: say so rather than reporting a healthy empty panel.
    if crate::metrics::socgpu::has_videocore(Path::new("/sys/class/drm")) && !which("vcgencmd") {
        return Check::new("gpu", Status::Limited, "a VideoCore GPU, but vcgencmd is not on PATH")
            .with_remedy("install libraspberrypi-bin to read its clock and reserved memory");
    }
    let drm = Path::new("/sys/class/drm").exists();
    let nvidia = which("nvidia-smi");
    match (drm, nvidia, cfg.gpu.nvidia_smi) {
        (_, true, true) => Check::new("gpu", Status::Ok, "nvidia-smi is on PATH and enabled"),
        (_, true, false) => Check::new("gpu", Status::Limited, "nvidia-smi is on PATH but off")
            .with_remedy("set [gpu] nvidia_smi = true to read NVIDIA cards (~50 ms a refresh)"),
        (true, false, _) => Check::new("gpu", Status::Ok, "/sys/class/drm is present"),
        (false, false, _) => {
            Check::new("gpu", Status::Unavailable, "no /sys/class/drm and no nvidia-smi")
        }
    }
}

/// Whether a command is somewhere on `PATH`.
fn which(cmd: &str) -> bool {
    let Ok(path) = std::env::var("PATH") else { return false };
    path.split(':').any(|dir| Path::new(dir).join(cmd).exists())
}

/// The three per-process reads that are opt-in, checked against a process
/// that is *not* ours — which is the case that actually fails.
#[cfg(target_os = "linux")]
fn other_users_process() -> Option<u32> {
    // SAFETY: `geteuid` reads a property of this process.
    let me = unsafe { libc::geteuid() };
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Ok(pid) = name.parse::<u32>() else { continue };
        let Ok(meta) = std::fs::metadata(format!("/proc/{pid}")) else { continue };
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != me {
            return Some(pid);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn other_users_process() -> Option<u32> {
    None
}

fn descriptors(cfg: &crate::config::Config) -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("fds", Status::Unavailable, "descriptor counts need Linux");
    }
    let asked = cfg.procs.fds;
    let Some(pid) = other_users_process() else {
        return Check::new("fds", Status::Ok, "every process on this machine is ours to read");
    };
    let readable_elsewhere = std::fs::read_dir(format!("/proc/{pid}/fd")).is_ok();
    match (readable_elsewhere, asked) {
        (true, _) => Check::new("fds", Status::Ok, "other users' fd tables are readable"),
        (false, true) => Check::new(
            "fds",
            Status::Unavailable,
            "[procs] fds is on, but other users' fd tables cannot be read: \
             their FD column, fd> filters and `kind = \"fd\"` rules see nothing",
        )
        .with_remedy("run as root, or accept that the count covers your own processes only"),
        (false, false) => Check::new(
            "fds",
            Status::Limited,
            "other users' fd tables are unreadable; [procs] fds is off anyway",
        ),
    }
}

fn proportional_memory(cfg: &crate::config::Config) -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("pss", Status::Unavailable, "smaps_rollup needs Linux");
    }
    if !Path::new("/proc/self/smaps_rollup").exists() {
        return Check::new(
            "pss",
            Status::Unavailable,
            "no smaps_rollup on this kernel; the PSS column cannot be filled",
        );
    }
    let ours = Status::Ok;
    let Some(pid) = other_users_process() else {
        return Check::new("pss", ours, "smaps_rollup is readable");
    };
    match readable(&format!("/proc/{pid}/smaps_rollup")) {
        true => Check::new("pss", Status::Ok, "other users' smaps_rollup is readable"),
        false if cfg.procs.pss => Check::new(
            "pss",
            Status::Limited,
            "[procs] pss is on, but only our own processes report PSS",
        ),
        false => Check::new("pss", Status::Limited, "PSS covers our own processes only"),
    }
}

/// `[procs] gpu`. Read once, for who can be looked at rather than for how
/// busy they are.
fn process_gpu(cfg: &crate::config::Config) -> Check {
    let id = "process-gpu";
    if !cfg!(target_os = "linux") {
        return Check::new(id, Status::Unavailable, "per-process GPU use needs Linux");
    }
    if !cfg.procs.gpu {
        return Check::new(id, Status::Limited, "off; set [procs] gpu = true for GPU% and GPUMEM");
    }
    let found =
        crate::metrics::gpuprocs::FdinfoReader::default().read(std::path::Path::new("/proc"));
    let drawing = found.values().filter(|u| u.mem != Some(0)).count();
    let nvidia = cfg.gpu.enabled && cfg.gpu.nvidia_smi;
    let nvidia = nvidia.then(crate::metrics::gpuprocs::read_nvidia);
    let mut detail = format!("{drawing} processes on an AMD or Intel GPU");
    match &nvidia {
        Some(Some(found)) => detail += &format!(", {} on an NVIDIA one", found.len()),
        Some(None) => detail += "; nvidia-smi pmon does not answer",
        None => {}
    }
    if nvidia.is_none() && which("nvidia-smi") {
        return Check::new(id, Status::Limited, detail + "; NVIDIA cards are not asked")
            .with_remedy("set [gpu] nvidia_smi = true to count those too");
    }
    match other_users_process().is_none_or(|pid| found.contains_key(&pid)) {
        true => Check::new(id, Status::Ok, detail),
        false => Check::new(id, Status::Limited, detail + ", of our own processes")
            .with_remedy("run as root to see every process's use of the GPU"),
    }
}

fn process_network(cfg: &crate::config::Config) -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("process-net", Status::Unavailable, "per-process traffic needs Linux");
    }
    if !crate::metrics::procnet::is_available() {
        return Check::new(
            "process-net",
            Status::Unavailable,
            "ss is not installed; the NET column cannot be filled",
        )
        .with_remedy("install iproute2");
    }
    // SAFETY: `geteuid` reads a property of this process and touches nothing.
    #[cfg(unix)]
    let root = unsafe { libc::geteuid() } == 0;
    #[cfg(not(unix))]
    let root = false;
    match (root, cfg.procs.net) {
        (true, _) => Check::new("process-net", Status::Ok, "ss is available and sees every socket"),
        (false, true) => Check::new(
            "process-net",
            Status::Limited,
            "[procs] net is on, but only our own processes' sockets are visible",
        ),
        (false, false) => Check::new(
            "process-net",
            Status::Limited,
            "ss is available; other users' processes need root",
        ),
    }
}

/// The board's own state, where there is a board: a Raspberry Pi's throttle
/// word and the clock ceiling. Nothing on a PC, so it is not an error there.
fn board() -> Check {
    let soc = crate::metrics::soc::read();
    match (soc.throttle, soc.is_available()) {
        (Some(t), _) if t.count_now() > 0 => {
            Check::new("board", Status::Limited, format!("{} right now", t.now().join(", ")))
        }
        (Some(_), _) => Check::new("board", Status::Ok, "the firmware reports no throttling"),
        (None, true) => {
            Check::new("board", Status::Limited, "a board, but no throttle word to read")
        }
        (None, false) => {
            Check::new("board", Status::Unavailable, "no Raspberry Pi firmware to ask")
        }
    }
}

/// The screen backlight: whether there is one to read, and whether `b`/`B`
/// may move it. Not an error on a machine without a panel.
fn backlight() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("backlight", Status::Unavailable, "backlights need Linux");
    }
    let lights = crate::metrics::backlight::read();
    let Some(first) = lights.first() else {
        return Check::new("backlight", Status::Unavailable, "no /sys/class/backlight device");
    };
    let path = Path::new("/sys/class/backlight").join(&first.name).join("brightness");
    let writable = std::fs::OpenOptions::new().write(true).open(&path).is_ok();
    match writable {
        true => Check::new(
            "backlight",
            Status::Ok,
            format!("{} is readable and adjustable", first.name),
        ),
        false => Check::new(
            "backlight",
            Status::Limited,
            format!("{} is readable; b and B cannot adjust it", first.name),
        )
        .with_remedy("add yourself to the video group or install a udev rule for the backlight"),
    }
}

fn process_io() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("process-io", Status::Limited, "per-process IO is read differently");
    }
    let Some(pid) = other_users_process() else {
        return Check::new("process-io", Status::Ok, "/proc/<pid>/io is readable");
    };
    match readable(&format!("/proc/{pid}/io")) {
        true => Check::new("process-io", Status::Ok, "other users' /proc/<pid>/io is readable"),
        false => Check::new(
            "process-io",
            Status::Limited,
            "other users' processes report zero disk IO, which is a permission, not a measurement",
        )
        .with_remedy("run as root to see their read and write rates"),
    }
}

fn interrupts() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("interrupts", Status::Unavailable, "/proc/interrupts needs Linux");
    }
    match (readable("/proc/interrupts"), readable("/proc/softirqs")) {
        (true, true) => Check::new(
            "interrupts",
            Status::Ok,
            "/proc/interrupts and /proc/softirqs are readable; the CPU layout shows where they land",
        ),
        (true, false) => Check::new(
            "interrupts",
            Status::Limited,
            "/proc/softirqs is not readable; only hardware interrupts are shown",
        ),
        _ => Check::new(
            "interrupts",
            Status::Unavailable,
            "/proc/interrupts is not readable; the interrupts panel is hidden",
        ),
    }
}

fn conntrack() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new("conntrack", Status::Unavailable, "connection tracking needs Linux");
    }
    let (count, max) = crate::metrics::netstat::read_conntrack();
    match (count, max) {
        (Some(n), Some(m)) if m > 0 => Check::new(
            "conntrack",
            Status::Ok,
            format!(
                "{n} of {m} tracked connections ({:.0}%); tcp:conntrack rules can watch it",
                n as f64 * 100.0 / m as f64
            ),
        ),
        // Not a fault: nothing loaded nf_conntrack, so no table can fill.
        _ => Check::new(
            "conntrack",
            Status::Unavailable,
            "nf_conntrack is not loaded (or this network namespace has none); there is no table to fill",
        ),
    }
}

/// `X` and `exits` rules: the kernel's record of every exit, which only root
/// on the host may hear.
fn process_exits(cfg: &crate::config::Config) -> Check {
    if !cfg.procs.exits {
        return Check::new("process-exits", Status::Unavailable, "[procs] exits is off");
    }
    match crate::metrics::exits::ExitReader::probe() {
        Ok(()) => Check::new(
            "process-exits",
            Status::Ok,
            "every process exit is counted, the short-lived ones included; X lists them",
        ),
        Err(why) => {
            let check = Check::new(
                "process-exits",
                Status::Unavailable,
                format!("{why}; the header's fork rate is all there is"),
            );
            if why.starts_with("needs root") {
                check.with_remedy("run as root to see which short-lived processes are spawned")
            } else {
                check
            }
        }
    }
}

fn kernel_stacks() -> Check {
    if !cfg!(target_os = "linux") {
        return Check::new(
            "kernel-stacks",
            Status::Unavailable,
            "wchan and kernel stacks need Linux",
        );
    }
    // Our own stack needs CAP_SYS_ADMIN like anyone's: a read of it is the
    // honest test, where a uid check would miss a capability-less root.
    if std::fs::read_to_string("/proc/self/stack").is_ok() {
        return Check::new(
            "kernel-stacks",
            Status::Ok,
            "wchan, system calls and kernel stacks are readable in the detail pane",
        );
    }
    Check::new(
        "kernel-stacks",
        Status::Limited,
        "wchan and system calls are shown for your own processes; kernel stacks need root",
    )
    .with_remedy("run as root (CAP_SYS_ADMIN) to see where a stuck process sits in the kernel")
}

#[cfg(target_os = "linux")]
fn deleted_files(cfg: &crate::config::Config) -> Check {
    if !cfg.deleted.enabled {
        return Check::new("deleted-files", Status::Unavailable, "[deleted] enabled is off");
    }
    let found = crate::metrics::deleted::scan();
    let detail = format!(
        "{} deleted files still in use hold {}",
        found.mounts.iter().map(|m| m.files).sum::<usize>(),
        crate::format::human_bytes(found.total())
    );
    match found.unreadable {
        0 => Check::new("deleted-files", Status::Ok, detail),
        n => Check::new(
            "deleted-files",
            Status::Limited,
            format!("{detail}, not counting {n} processes that could not be read"),
        )
        .with_remedy("run as root to look at every process"),
    }
}

#[cfg(not(target_os = "linux"))]
fn deleted_files(_cfg: &crate::config::Config) -> Check {
    Check::new("deleted-files", Status::Unavailable, "finding deleted files needs Linux")
}

fn clock() -> Check {
    use crate::metrics::clock::{ClockReader, daemon_named};
    let daemon = std::fs::read_dir("/proc").into_iter().flatten().flatten().find_map(|e| {
        daemon_named(std::fs::read_to_string(e.path().join("comm")).ok()?.trim_end())
    });
    match ClockReader::default().sample(daemon) {
        None => Check::new("clock", Status::Unavailable, "the kernel does not report on its clock"),
        Some(c) => match c.trouble() {
            Some(why) => Check::new("clock", Status::Limited, why)
                .with_remedy("start a time daemon, such as systemd-timesyncd or chrony"),
            None => Check::new(
                "clock",
                Status::Ok,
                format!(
                    "synchronized{}, wrong by at most {:.3} s",
                    daemon.map(|d| format!(" by {d}")).unwrap_or_default(),
                    c.max_error_secs
                ),
            ),
        },
    }
}

fn mounts() -> Check {
    let Some(found) = crate::metrics::mounts::MountReader::default().sample() else {
        return Check::new("mounts", Status::Unavailable, "watching mounts needs Linux");
    };
    let silent: Vec<&str> =
        found.iter().filter(|m| m.stale_secs.is_some()).map(|m| m.entry.mount.as_str()).collect();
    let stopped: Vec<&str> =
        found.iter().filter(|m| m.turned_read_only).map(|m| m.entry.mount.as_str()).collect();
    if !silent.is_empty() {
        let detail = format!("not responding: {}", silent.join(", "));
        return Check::new("mounts", Status::Limited, detail)
            .with_remedy("check the server behind it; everything else is measured without it");
    }
    if !stopped.is_empty() {
        let detail = format!("read-only and should not be: {}", stopped.join(", "));
        return Check::new("mounts", Status::Limited, detail)
            .with_remedy("look in the kernel log for the error that caused it, then run fsck");
    }
    Check::new("mounts", Status::Ok, format!("{} filesystems, all responding", found.len()))
}

fn kernel_limits() -> Check {
    match crate::metrics::limits::LimitReader::default().sample() {
        None => Check::new(
            "kernel-limits",
            Status::Unavailable,
            "the kernel does not report its limits",
        ),
        Some(l) => {
            let share = |name: &str| l.percent(name).unwrap_or(0.0);
            let detail = format!(
                "files {:.0}%, pids {:.0}%, threads {:.0}% in use",
                share("files"),
                share("pids"),
                share("threads")
            );
            Check::new("kernel-limits", Status::Ok, detail)
        }
    }
}

fn listeners(cfg: &crate::config::Config) -> Check {
    if !cfg.listen.enabled {
        return Check::new("listeners", Status::Unavailable, "[listen] enabled is off");
    }
    match crate::metrics::listen::read() {
        None => Check::new("listeners", Status::Unavailable, "ss is missing or did not run")
            .with_remedy("install iproute2 to see how full each listener's queue is"),
        Some(found) => {
            let detail = format!("{} listening sockets, from ss", found.len());
            Check::new("listeners", Status::Ok, detail)
        }
    }
}

fn hardware() -> Check {
    let Some(h) = crate::metrics::hardware::HardwareReader::default().read() else {
        let detail = "no memory error counters, throttle counters or fans (usual in a VM)";
        return Check::new("hardware", Status::Unavailable, detail);
    };
    let detail = format!(
        "memory errors {}, throttling {}, {} fans turning",
        if h.ecc { "counted" } else { "not counted (no ECC, or no EDAC driver)" },
        if h.throttled.is_some() { "counted" } else { "not counted" },
        h.fans.len()
    );
    match h.trouble() {
        Some((trouble, _)) => {
            Check::new("hardware", Status::Limited, format!("{trouble}; {detail}"))
        }
        None => Check::new("hardware", Status::Ok, detail),
    }
}

fn late_timers(cfg: &crate::config::Config) -> Option<Vec<crate::metrics::timers::LateTimer>> {
    crate::metrics::timers::read(&mut Default::default(), cfg.units.timers()?)
}

fn timers(cfg: &crate::config::Config) -> Check {
    if cfg.units.timers().is_none() {
        let detail = "[units] is off, or its timer_grace_secs is 0";
        return Check::new("timers", Status::Unavailable, detail);
    }
    match late_timers(cfg) {
        None => Check::new("timers", Status::Unavailable, "needs systemd 249 or later"),
        Some(late) if late.is_empty() => {
            Check::new("timers", Status::Ok, "no systemd timer is late")
        }
        Some(late) => {
            let all: Vec<String> =
                late.iter().map(|t| format!("{} {}", t.label(), t.story())).collect();
            Check::new("timers", Status::Limited, all.join("; "))
        }
    }
}

/// Run every one of `each` at once and collect what they say.
fn all_at_once<C: Sync, R: Send>(each: &[C], run: fn(&C) -> R) -> Vec<R> {
    std::thread::scope(|s| {
        let running: Vec<_> = each.iter().map(|c| s.spawn(move || run(c))).collect();
        running.into_iter().filter_map(|r| r.join().ok()).collect()
    })
}

/// Whether the side column has a place for the checks panel: a config written
/// before there was one lists the others and leaves it out.
fn undrawn(cfg: &crate::config::Config) -> &'static str {
    match cfg.panels.checks && !cfg.panel_order.iter().any(|p| p == "checks") {
        true => "; panel_order does not list \"checks\", so no panel shows them",
        false => "",
    }
}

/// Runs each command once, as sampling would.
fn custom_metrics(cfg: &crate::config::Config) -> Check {
    let id = "custom-metrics";
    if cfg.metrics.is_empty() {
        return Check::new(id, Status::Unavailable, "no [[metric]] is configured");
    }
    if let Err(why) = crate::metrics::custom::validate(&cfg.metrics) {
        return Check::new(id, Status::Unavailable, why);
    }
    let ran = all_at_once(&cfg.metrics, crate::metrics::custom::measure);
    let said: Vec<String> = ran
        .iter()
        .map(|m| match (&m.error, m.values.len()) {
            (Some(why), _) => format!("{}: {why}", m.name),
            (None, 1) => format!("{} ok", m.name),
            (None, n) => format!("{} ok, {n} values", m.name),
        })
        .collect();
    let detail = said.join("; ") + undrawn(cfg);
    match ran.iter().filter(|m| m.error.is_some()).count() {
        0 => Check::new(id, Status::Ok, detail),
        n if n < ran.len() => Check::new(id, Status::Limited, detail),
        _ => Check::new(id, Status::Unavailable, detail),
    }
}

/// Checks each service once. One that is down is a finding of the probe and
/// not a fault in it, so only a probe that could not be made is a problem.
fn probes(cfg: &crate::config::Config) -> Check {
    if cfg.probes.is_empty() {
        return Check::new("probes", Status::Unavailable, "no [[probe]] is configured");
    }
    if let Err(why) = crate::metrics::probe::validate(&cfg.probes) {
        return Check::new("probes", Status::Unavailable, why);
    }
    let snap = crate::metrics::Snapshot {
        probes: all_at_once(&cfg.probes, crate::metrics::probe::check),
        taken_at_unix: crate::metrics::sysinfo_source::now_unix(),
        ..Default::default()
    };
    let said: Vec<String> = crate::ui::checks::rows(&snap)
        .into_iter()
        .map(|c| format!("{} {}", c.name, c.text))
        .collect();
    let detail = said.join("; ") + undrawn(cfg);
    match snap.probes.iter().filter(|p| p.outcome.is_up().is_none()).count() {
        0 => Check::new("probes", Status::Ok, detail),
        n if n < snap.probes.len() => Check::new("probes", Status::Limited, detail),
        _ => Check::new("probes", Status::Unavailable, detail)
            .with_remedy("url probes are made by curl; is it installed?"),
    }
}

fn numa() -> Check {
    match crate::metrics::numa::NumaReader::default().sample(&[], 0.0).len() {
        0 => Check::new("numa", Status::Ok, "one node; there is nothing to break down"),
        n => Check::new("numa", Status::Ok, format!("{n} nodes, each with its memory and CPU use")),
    }
}

/// `p` in the detail pane and `--profile`.
#[cfg(target_os = "linux")]
fn cpu_profile() -> Check {
    match crate::profile::probe() {
        Ok(true) => {
            Check::new("cpu-profile", Status::Ok, "processes can be sampled, kernel time included")
        }
        Ok(false) => Check::new(
            "cpu-profile",
            Status::Limited,
            "your own processes can be sampled, without their time in the kernel",
        )
        .with_remedy("run as root to profile any process, kernel functions included"),
        Err(why) => Check::new("cpu-profile", Status::Unavailable, why)
            .with_remedy("run as root to see which functions a busy process is in"),
    }
}

#[cfg(not(target_os = "linux"))]
fn cpu_profile() -> Check {
    Check::new("cpu-profile", Status::Unavailable, "profiling needs Linux")
}

fn config_file(cfg: &crate::config::Config, path: &Path) -> Check {
    if !path.exists() {
        return Check::new(
            "config",
            Status::Ok,
            format!("no file at {}; built-in defaults in use", path.display()),
        );
    }
    let (_, error) = crate::config::load_checked(&path.to_path_buf());
    let unknown = crate::config::unknown_keys_in(path);
    match error {
        None if !unknown.is_empty() => Check::new(
            "config",
            Status::Unavailable,
            format!("{} has settings that do not exist: {}", path.display(), unknown.join(", ")),
        )
        .with_remedy("each is ignored, so whatever it was meant to change has not changed"),
        None => Check::new(
            "config",
            Status::Ok,
            format!(
                "{} parses; {} alert rule{}",
                path.display(),
                cfg.alerts.len(),
                if cfg.alerts.len() == 1 { "" } else { "s" }
            ),
        ),
        Some(e) => Check::new(
            "config",
            Status::Unavailable,
            format!("{} does not parse: {e}", path.display()),
        )
        .with_remedy("every setting in it is being ignored, alert rules included"),
    }
}

/// Rules that cannot measure anything here, which is the failure this whole
/// command exists to surface: a monitor whose alerts have quietly stopped
/// existing looks exactly like a monitor with nothing to report.
/// The mount points crabmon's disk panel lists — sysinfo's, which leave out
/// tmpfs and the other memory filesystems.
fn measured_mounts() -> Vec<String> {
    if let Some(mounts) = crate::metrics::mounts::MountReader::default().sample() {
        return mounts.into_iter().map(|m| m.entry.mount).collect();
    }
    sysinfo::Disks::new_with_refreshed_list()
        .map(|d| d.iter().map(|d| d.mount_point().to_string_lossy().to_string()).collect())
        .unwrap_or_default()
}

fn alert_rules(cfg: &crate::config::Config) -> Check {
    use crate::alerts::AlertKind;
    let mut inert: Vec<&str> = Vec::new();
    let mounts = measured_mounts();
    for rule in &cfg.alerts {
        let needs = match rule.kind {
            _ if rule.each && crate::subjects::refused(rule).is_some() => {
                Some("each = true has nothing to split here")
            }
            AlertKind::Deleted if !cfg.deleted.enabled => Some("[deleted] enabled is off"),
            AlertKind::Deleted if !cfg!(target_os = "linux") => {
                Some("finding deleted files needs Linux")
            }
            AlertKind::Clock
                if crate::metrics::clock::ClockReader::default()
                    .sample(None)
                    .is_none_or(|c| c.get(rule.target.trim()).is_none()) =>
            {
                Some("no such clock figure here")
            }
            AlertKind::Numa
                if crate::metrics::numa::NumaReader::default().sample(&[], 0.0).is_empty()
                    || crate::metrics::numa::split_target(rule.target.trim()).is_none() =>
            {
                Some("one NUMA node, or no such figure")
            }
            AlertKind::Disk | AlertKind::FillIn | AlertKind::Deleted | AlertKind::Mount
                if !rule.target.is_empty() && !mounts.contains(&rule.target) =>
            {
                Some("no measured filesystem is mounted there")
            }
            AlertKind::Limits
                if crate::metrics::limits::LimitReader::default().sample().is_none() =>
            {
                Some("the kernel does not report its limits")
            }
            AlertKind::Listen if !cfg.listen.enabled => Some("[listen] enabled is off"),
            AlertKind::Listen if crate::metrics::listen::read().is_none() => {
                Some("ss is not installed")
            }
            AlertKind::Loss if !readable("/proc/net/softnet_stat") => {
                Some("/proc/net/softnet_stat is unreadable")
            }
            AlertKind::PidLimit if !readable("/sys/fs/cgroup/cgroup.controllers") => {
                Some("no cgroup v2")
            }
            AlertKind::Hardware
                if crate::metrics::hardware::HardwareReader::default()
                    .read()
                    .is_none_or(|h| h.readings(rule.target.trim()).is_none()) =>
            {
                Some("nothing here reports that (see hardware)")
            }
            AlertKind::Timer if late_timers(cfg).is_none() => {
                Some("timers are not watched here (see timers)")
            }
            AlertKind::Custom
                if !cfg.metrics.iter().any(|m| {
                    let whole = rule.target.split('/').next().unwrap_or_default();
                    rule.target.is_empty() || m.name == whole
                }) =>
            {
                Some("no [[metric]] is called that")
            }
            AlertKind::Probe | AlertKind::Latency | AlertKind::Cert
                if !cfg.probes.iter().any(|p| rule.target.is_empty() || p.name == rule.target) =>
            {
                Some("no [[probe]] is called that")
            }
            AlertKind::Cert
                if !cfg.probes.iter().any(|p| {
                    p.url.to_ascii_lowercase().starts_with("https:")
                        && (rule.target.is_empty() || p.name == rule.target)
                }) =>
            {
                Some("no https:// probe there to have a certificate")
            }
            AlertKind::Fd if !cfg.procs.fds => Some("[procs] fds is off"),
            AlertKind::Psi if !readable("/proc/pressure/cpu") => Some("no pressure stall"),
            AlertKind::Kernel if !readable("/dev/kmsg") => Some("/dev/kmsg is unreadable"),
            AlertKind::Cputime if !readable("/proc/stat") => Some("/proc/stat is unreadable"),
            AlertKind::Vm if !readable("/proc/vmstat") => Some("/proc/vmstat is unreadable"),
            AlertKind::Tcp if !readable("/proc/net/snmp") => Some("/proc/net/snmp is unreadable"),
            AlertKind::Exits if !cfg.procs.exits => Some("[procs] exits is off"),
            AlertKind::Exits if crate::metrics::exits::ExitReader::probe().is_err() => {
                Some("exits cannot be counted here (see process-exits)")
            }
            AlertKind::Tcp
                if rule.target == "conntrack"
                    && crate::metrics::netstat::read_conntrack().1.is_none() =>
            {
                Some("nf_conntrack is not loaded")
            }
            AlertKind::Storage
                if crate::metrics::storage::read().is_empty() && !cfg.smart.enabled =>
            {
                Some("no md, ZFS or btrfs volumes, and [smart] is off")
            }
            AlertKind::Mem
                if !rule.target.is_empty()
                    && crate::metrics::meminfo::read().series(rule.target.trim(), 0).is_none() =>
            {
                Some("no such part of memory, or this kernel does not report it")
            }
            AlertKind::Unit if !cfg.units.enabled => Some("[units] enabled is off"),
            AlertKind::Unit if !cfg!(target_os = "linux") => Some("systemd needs Linux"),
            AlertKind::Battery if crate::metrics::power::read_batteries().is_empty() => {
                Some("no battery in /sys/class/power_supply")
            }
            AlertKind::Soc if !crate::metrics::soc::read().is_available() => {
                Some("no board firmware to ask (a Raspberry Pi's throttle word)")
            }
            AlertKind::Anomaly if !crate::alerts::anomaly_series_is_known(rule.target.trim()) => {
                Some("no such series to compare against")
            }
            AlertKind::OomKill if rule.target.is_empty() && !readable("/proc/vmstat") => {
                Some("/proc/vmstat is unreadable")
            }
            _ => None,
        };
        if needs.is_some() {
            inert.push(&rule.name);
        }
    }
    match inert.is_empty() {
        true => Check::new(
            "alert-rules",
            Status::Ok,
            format!("all {} rules can measure something here", cfg.alerts.len()),
        ),
        false => Check::new(
            "alert-rules",
            Status::Unavailable,
            format!("these rules measure nothing on this host: {}", inert.join(", ")),
        )
        .with_remedy("a rule that measures nothing never fires, which reads as a quiet machine"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn smart_advice_follows_the_error() {
        assert!(
            smart_remedy("sda: no SMART support (a virtual or USB-bridged disk)")
                .contains("devices")
        );
        assert!(
            smart_remedy("nvme0: Smartctl open device: /dev/nvme0 failed: Permission denied")
                .contains("root")
        );
        assert!(smart_remedy("sudo: a password is required").contains("sudoers"));
        assert!(
            smart_remedy("smartctl: No such file or directory (os error 2)").contains("install")
        );
    }

    use super::*;
    use crate::config::Config;

    /// Found on a real host: a string continuation without its backslash left
    /// eighteen spaces in the middle of a sentence.
    #[test]
    fn no_check_text_carries_a_run_of_spaces() {
        let report = run(&Config::default(), &crate::config::config_path());
        for c in &report.checks {
            assert!(!c.detail.contains("   "), "{}: {:?}", c.id, c.detail);
        }
        let names: Vec<_> = report.checks.iter().map(|c| c.id).collect();
        for wanted in ["interrupts", "conntrack", "kernel-stacks"] {
            assert!(names.contains(&wanted), "{names:?}");
        }
    }

    #[test]
    fn a_report_covers_every_check_and_renders_both_ways() {
        let report = run(&Config::default(), &crate::config::config_path());
        assert!(report.checks.len() >= 10, "{:?}", report.checks.len());

        let text = report.to_text();
        for check in &report.checks {
            assert!(text.contains(check.id), "the text report omits {}", check.id);
            assert!(!check.detail.is_empty(), "{} says nothing", check.id);
        }

        let json: serde_json::Value = serde_json::from_str(&report.to_json()).expect("valid JSON");
        assert_eq!(json["checks"].as_array().unwrap().len(), report.checks.len());
        assert!(json["crabmon_version"].is_string());
        assert!(json["problems"].is_boolean());
        for check in json["checks"].as_array().unwrap() {
            assert!(check["duration_seconds"].is_number());
            assert_eq!(check["last_success_unix"].is_null(), check["status"] == "unavailable");
        }
    }

    #[test]
    fn every_check_has_an_identifier_of_its_own() {
        let report = run(&Config::default(), &crate::config::config_path());
        let mut ids: Vec<&str> = report.checks.iter().map(|c| c.id).collect();
        let before = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), before, "two checks share an id");
    }

    /// A limitation nobody asked about is not a problem; one that makes a
    /// setting in the config do nothing is.
    #[test]
    fn only_an_unavailable_requirement_counts_as_a_problem() {
        let quiet = Report {
            checks: vec![
                Check::new("gpu", Status::Unavailable, "no GPU on this machine"),
                Check::new("kernel-events", Status::Unavailable, "/dev/kmsg is unreadable")
                    .with_remedy("run as root"),
                Check::new("pressure", Status::Unavailable, "no pressure stall")
                    .with_remedy("enable CONFIG_PSI"),
                Check::new("pss", Status::Limited, "only our own processes report PSS")
                    .with_required(true),
            ],
        };
        assert!(!quiet.has_problems());
        let json: serde_json::Value = serde_json::from_str(&quiet.to_json()).unwrap();
        assert_eq!(json["problems"], false);
        assert!(quiet.to_text().contains("run as root"));

        let loud = Report {
            checks: vec![
                Check::new("fds", Status::Unavailable, "asked for, cannot be read")
                    .with_required(true),
            ],
        };
        assert!(loud.has_problems());
        let json: serde_json::Value = serde_json::from_str(&loud.to_json()).unwrap();
        assert_eq!(json["problems"], true);
    }

    #[test]
    fn optional_host_limitations_do_not_fail_the_default_config() {
        let report = run(&Config::default(), Path::new("/nonexistent/crabmon.toml"));
        assert!(!report.has_problems(), "{}", report.to_text());
    }

    /// The one that matters most: a rule naming something this host cannot
    /// measure is a rule that never fires, and nothing else reports that.
    #[test]
    fn a_rule_that_cannot_measure_anything_here_is_named() {
        let mut cfg = Config { alerts: Vec::new(), ..Default::default() };
        cfg.procs.fds = false;
        cfg.alerts.push(crate::alerts::AlertRule {
            hysteresis: 0.0,
            name: "descriptors".into(),
            kind: crate::alerts::AlertKind::Fd,
            threshold: 90.0,
            for_secs: 0,
            over_secs: 0,
            below: false,
            target: String::new(),
            query: String::new(),
            command: String::new(),
            command_clear: String::new(),
            ..Default::default()
        });
        let check = alert_rules(&cfg);
        assert_eq!(check.status, Status::Unavailable);
        assert!(check.detail.contains("descriptors"), "{}", check.detail);
        assert!(!check.remedy.is_empty());

        // ...and with the setting it needs, it is fine.
        cfg.procs.fds = true;
        assert_eq!(alert_rules(&cfg).status, Status::Ok);
    }
}
