//! The live host implementation of `MetricSource`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sysinfo::{
    Components, CpuRefreshKind, Disks, MemoryRefreshKind, Networks, Pid, ProcessRefreshKind,
    ProcessStatus, ProcessesToUpdate, RefreshKind, System, UpdateKind, Users,
};

use super::diskstats::{self, DeviceRates, DiskCounters, DiskStats};
use super::fds::LimitCache;
use super::procgroup::CgroupPaths;
use super::{
    CpuSample, DiskRow, GpuInfo, HostInfo, MemSample, MetricSource, NetIface, ProcRow, Sensor,
    Snapshot, cgroup, containers, fds, gpu, identity, kmsg, kstat, meminfo, netclass, netns,
    netstat, power, procgroup, procnet, psi, rate, smaps, smart, storage, units,
};

/// Device lists (mounted filesystems, interfaces, sensors) are rescanned on this
/// cadence so hot-plugged disks and freshly created containers show up without
/// a restart. `refresh()` alone only updates entries already in the list.
const RELIST_EVERY: Duration = Duration::from_secs(5);

/// sysinfo needs at least this long between CPU samples for the numbers to mean
/// anything; the UI refuses to go faster.
pub const MIN_REFRESH: Duration = Duration::from_millis(200);

/// A sweep belongs to one source. Only a successful identity match can
/// reuse a value between sweeps. New tasks wait for the next full scan.
#[derive(Default)]
struct Sweep<T> {
    interval: Duration,
    last: Option<Instant>,
    age_ms: Option<u64>,
    values: HashMap<u32, (u64, T)>,
}

impl<T: Copy> Sweep<T> {
    fn begin(&mut self, now: Instant, enabled: bool) {
        if !enabled {
            self.age_ms = None;
            self.last = None;
            self.values.clear();
            return;
        }
        let elapsed = self.last.map(|last| now.saturating_duration_since(last));
        if let Some(dt) = elapsed
            && dt < self.interval
        {
            self.age_ms = Some((dt.as_millis() as u64).max(1));
        } else {
            self.last = Some(now);
            self.age_ms = Some(0);
            self.values.clear();
        }
    }

    fn sample(
        &mut self,
        pid: u32,
        ticks: Option<u64>,
        read: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        match self.age_ms? {
            0 => {
                let value = read()?;
                if !self.interval.is_zero()
                    && let Some(ticks) = ticks
                {
                    self.values.insert(pid, (ticks, value));
                }
                Some(value)
            }
            _ => {
                let (seen, value) = self.values.get(&pid)?;
                (*seen == ticks?).then_some(*value)
            }
        }
    }
}

pub struct SysinfoSource {
    health: Option<BTreeMap<&'static str, crate::health::Collector>>,
    /// Kept for the exporter, not only while somebody watches `timings`.
    keep_health: bool,
    timings: std::sync::Arc<crate::health::Timings>,
    sys: System,
    /// `None` where the platform cannot list them; everything else still works.
    networks: Option<Networks>,
    /// Not used on Linux, where one mount that does not answer would hold
    /// this up; see `mounts`.
    disks: Option<Disks>,
    mounts: super::mounts::MountReader,
    limits: super::limits::LimitReader,
    loss: super::loss::LossReader,
    listeners: Option<super::periodic::Periodic<Option<Vec<super::listen::Listener>>>>,
    hardware: Option<super::periodic::Periodic<Option<super::hardware::Hardware>>>,
    timers: Option<super::periodic::Periodic<Option<Vec<super::timers::LateTimer>>>>,
    custom: Option<super::custom::Commands>,
    gpu_procs: Option<super::gpuprocs::GpuProcs>,
    probes: Option<super::probe::Checks>,
    /// Each interface's link speed, read again at every relist.
    link_speeds: HashMap<String, Option<u32>>,
    components: Option<Components>,
    users: Option<Users>,
    last_relist: Instant,

    prev_net: BTreeMap<String, (u64, u64)>,
    prev_diskstats: DiskStats,
    prev_proc_io: HashMap<u32, (u64, u64, u64)>,
    /// device path → kernel name, cached because it hits the filesystem.
    dev_key_cache: HashMap<String, Option<String>>,
    /// pid → cgroup path, cached because reading it for every process on every
    /// tick would mean thousands of extra file reads a second.
    cgroup_paths: CgroupPaths,
    /// Fallback where stat is unavailable. A `getpriority` per process per tick costs a
    /// couple of percent of a core on a busy machine for a value that almost
    /// never changes, so it is refreshed on the relist cadence instead.
    nice_cache: HashMap<u32, (u64, Option<i32>)>,
    /// Threads share RLIMIT_NOFILE. Read it once per thread group per sweep.
    fd_limits: LimitCache,
    /// pid → what it exec'd into, for the processes whose name the sampler is
    /// still reporting from before the hand-off.
    execs: identity::ExecCache,
    /// pid → network namespace, cached on the same "read once per process"
    /// terms as the cgroup path: a process is put in its namespace at start
    /// and practically never moves.
    netns_of: HashMap<u32, (u64, Option<u64>)>,
    /// Cumulative per-namespace byte counters, for the rates.
    netns: netns::NetnsRates,
    /// The namespace crabmon itself is in, so the host's own traffic is not
    /// reported as another container's.
    host_netns: Option<u64>,
    prev_rapl_uj: Option<u64>,
    /// `/proc/stat` and `/proc/vmstat`, kept for the next sample's deltas.
    kstat: kstat::KstatReader,
    /// `/proc/net/snmp` and friends, kept for the next sample's deltas.
    tcp: netstat::TcpReader,
    /// `/proc/interrupts` and `/proc/softirqs`, kept for the next deltas.
    irq: super::irq::IrqReader,
    /// Follows `/dev/kmsg`. Opened once and drained per sample: the device
    /// replays the whole ring on open, which is what makes an OOM kill from
    /// twenty minutes ago visible the moment crabmon starts.
    kmsg: kmsg::KmsgReader,
    /// Last `usage_usec` per cgroup, so its CPU reads as a rate rather than
    /// as a total since the container started.
    prev_cgroup_usage: HashMap<String, cgroup::CgroupCounters>,
    /// Each cgroup's `memory.max` and `cpu.max`, read again at every relist
    /// rather than every sample: two of the eight files read per group, for
    /// settings that change when somebody runs `docker update`.
    cgroup_limits: HashMap<String, cgroup::CgroupLimits>,
    /// Container id → name, from the runtimes' own files.
    container_names: containers::ContainerNames,

    virtual_prefixes: Vec<String>,
    nvidia_smi: Option<gpu::NvidiaSmi>,
    /// `systemctl show`, on its own thread, when `[units]` is on.
    units: Option<units::UnitWatcher>,
    smart: Option<smart::SmartWatcher>,
    /// Count each process's open descriptors. Off by default: it is a
    /// `getdents` sweep per process per sample.
    count_fds: bool,
    fd_sweep: Sweep<(u32, Option<u64>)>,
    pss_sweep: Sweep<smaps::Rollup>,
    /// Read `/proc/<pid>/smaps_rollup` per process. Opt-in for the same
    /// reason the descriptor walk is: one more read per process per sample.
    read_pss: bool,
    /// Read per-process TCP byte rates from `ss`. Opt-in: one `ss` run per
    /// sample.
    read_net: bool,
    net: procnet::NetTracker,
    /// When the counters were last read, so the interval a rate is divided
    /// by can be the real one; see `effective_interval`.
    last_sampled: Option<Instant>,
    host: HostInfo,
    /// Each task's start time as the previous sample read it. A row gets a
    /// precise identity only if this sample reads the same: the same PID
    /// with the same start time is one process, alive the whole time, so
    /// nothing sysinfo read in between can belong to a replacement. This
    /// used to be a separate read of every task's `stat` before the refresh,
    /// which was a third read of the same file per task per sample.
    prev_ticks: HashMap<u32, u64>,
    /// Whether anything is showing thread rows: `H` in the interface, or a
    /// stream whose reader might press it. Shared, so the interface can flip
    /// it while sampling runs on another thread.
    threads_wanted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether the last refresh listed threads.
    threads_listed: bool,
    /// The processes and threads whose command line, executable, working
    /// directory and user have been read, by PID and sysinfo's start time,
    /// so a recycled PID is read again; see `read_new_identities`.
    identities_read: HashMap<u32, u64>,
    /// Each process's major-fault counter at the last sample, with the start
    /// time it belonged to, so a recycled PID starts a fresh rate.
    prev_majflt: HashMap<u32, (u64, u64)>,
    /// Read each task's run-queue wait from `schedstat`; see `[procs] wait`.
    read_wait: bool,
    /// Every exit, from the kernel; see `exits`. Off until `with_exits`.
    exits: super::exits::ExitReader,
    deleted: Option<super::deleted::DeletedWatcher>,
    clock: super::clock::ClockReader,
    numa: super::numa::NumaReader,
    /// Whether the kernel's block-IO delay accounting is on, checked again
    /// at every relist so `sysctl kernel.task_delayacct=1` takes effect.
    delayacct: bool,
    clock_ticks: f64,
    waits: super::waits::WaitTracker,
    churn: super::waits::ChurnTracker,
    /// `--annotate`'s inbox, when this source samples the local machine for
    /// real rather than for a test.
    notes: Option<crate::notes::Inbox>,
}

/// A container's root filesystem, mounted on the host.
///
/// Docker and containerd mount an `overlay` for every running container under
/// their state directory, and each one reports the size and usage of whatever
/// filesystem holds its upper layer — `/`, again, on most hosts. Listed as a
/// disk each, they pushed real mounts out of the panel and repeated `/`'s
/// figures once per container, in the panel, the diff and the exporter.
/// An overlay mounted *as* `/` is kept: that is crabmon running inside a
/// container, or a live system, and it is the only root there is.
pub(crate) fn is_container_overlay(mount: &str, fs: &str) -> bool {
    fs == "overlay" && mount != "/"
}

fn process_refresh_kind(threads: bool) -> ProcessRefreshKind {
    // The per-sample refresh reads only what changes: CPU and IO counters.
    // A process's command line, executable, working directory and user are
    // read once, when it is first seen; see `identity_refresh_kind`. Asked for
    // here as `OnlyIfNotSet`, sysinfo tried again on every sample wherever
    // the first try came back empty: every kernel thread (no executable, no
    // command line) and, run unprivileged, every other user's process
    // (`EACCES`), two or three failed reads each, a few thousand a second.
    // Asking for users also read every thread's `status` on every sample.
    let kind = ProcessRefreshKind::nothing().with_cpu().with_memory().with_disk_usage();
    // With tasks, sysinfo lists every thread as a process of its own and
    // reads its `stat`, `statm` and `io` on every sample: on a machine with two
    // threads per process, two thirds of the sampling cost, for rows nothing
    // shows until `H` is pressed. So they are listed only while something
    // wants them; see `SysinfoSource::threads_wanted`. `nothing()` turns
    // tasks *on* (sysinfo counts them as processes by default), so off has to
    // be said explicitly.
    with_tasks(kind, threads)
}

/// What is read once per process (or thread), the sample it first appears in.
/// Tasks are asked for exactly as the sample's own refresh did, because a
/// refresh of a process sets its task list to whatever this one found.
fn identity_refresh_kind(threads: bool) -> ProcessRefreshKind {
    let kind = ProcessRefreshKind::nothing()
        .with_user(UpdateKind::OnlyIfNotSet)
        .with_cmd(UpdateKind::OnlyIfNotSet)
        .with_exe(UpdateKind::OnlyIfNotSet)
        .with_cwd(UpdateKind::OnlyIfNotSet);
    with_tasks(kind, threads)
}

fn with_tasks(kind: ProcessRefreshKind, threads: bool) -> ProcessRefreshKind {
    if threads { kind.with_tasks() } else { kind.without_tasks() }
}

fn refresh_kind(threads: bool) -> RefreshKind {
    RefreshKind::nothing()
        .with_cpu(CpuRefreshKind::nothing().with_usage().with_frequency())
        .with_memory(MemoryRefreshKind::nothing().with_ram().with_swap())
        .with_processes(process_refresh_kind(threads))
}

/// The numeric user id, where the platform has one.
///
/// Unix identifies a user by a number; Windows identifies one by a SID, which
/// is not a number and does not fit the column. `None` there is the honest
/// answer — the user *name* is reported on both — rather than a fabricated 0,
/// which on Unix would read as root.
#[cfg(unix)]
fn uid_of(p: &sysinfo::Process) -> Option<u32> {
    p.user_id().map(|u| **u)
}

#[cfg(not(unix))]
fn uid_of(_p: &sysinfo::Process) -> Option<u32> {
    None
}

pub fn status_char(status: ProcessStatus) -> char {
    match status {
        ProcessStatus::Run => 'R',
        ProcessStatus::Sleep => 'S',
        ProcessStatus::Idle => 'I',
        ProcessStatus::Zombie => 'Z',
        ProcessStatus::Stop => 'T',
        ProcessStatus::Tracing => 't',
        ProcessStatus::Dead => 'X',
        ProcessStatus::Wakekill => 'K',
        ProcessStatus::Waking => 'W',
        ProcessStatus::Parked => 'P',
        ProcessStatus::LockBlocked => 'L',
        ProcessStatus::UninterruptibleDiskSleep => 'D',
        _ => '?',
    }
}

/// Cached `getpriority`, keyed by PID and start time so a recycled PID cannot
/// inherit the previous process's nice value.
fn nice_of(cache: &mut HashMap<u32, (u64, Option<i32>)>, pid: u32, start_time: u64) -> Option<i32> {
    match cache.get(&pid) {
        Some((seen, nice)) if *seen == start_time => *nice,
        _ => {
            let nice = get_priority(pid);
            cache.insert(pid, (start_time, nice));
            nice
        }
    }
}

// A recycled PID needs its own baseline even if its counters are higher.
fn io_rates(
    previous: Option<(u64, u64, u64)>,
    (start, read, written): (u64, u64, u64),
    secs: f64,
) -> (f64, f64) {
    match previous {
        Some((seen, pr, pw)) if seen == start => (rate(pr, read, secs), rate(pw, written, secs)),
        _ => (0.0, 0.0),
    }
}

pub(crate) fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl SysinfoSource {
    /// Fails only where sysinfo cannot read this platform at all, which since
    /// 0.40 it reports as an error rather than a `System` full of zeros.
    pub fn new(virtual_prefixes: Vec<String>, use_nvidia_smi: bool) -> anyhow::Result<Self> {
        use anyhow::Context;
        let unsupported = "this platform cannot be monitored";
        let _quiet = super::bsd::MuteStderr::new();
        // Without threads: whether they are wanted is only known once the
        // caller has said (`with_threads`), and the first sample lists them
        // if so. Listing them here cost two full passes over every thread
        // at every start, which a `--once` or `--watch-rule` pays in full.
        let mut sys = System::new_with_specifics(refresh_kind(false)).context(unsupported)?;
        sys.refresh_specifics(refresh_kind(false));
        // The start time each task had at construction, so the first sample
        // can already vouch for an identity; see `prev_ticks`.
        let prev_ticks = sys
            .processes()
            .keys()
            .filter_map(|pid| {
                super::control::start_ticks(pid.as_u32()).map(|ticks| (pid.as_u32(), ticks))
            })
            .collect();

        // The device lists are optional extras: a platform without networks
        // or sensors (sysinfo marks iOS networks unsupported, for one) still
        // has a process table worth showing.
        let networks = Networks::new_with_refreshed_list().ok();
        let disks = match cfg!(target_os = "linux") {
            true => None,
            false => Disks::new_with_refreshed_list().ok(),
        };
        let components = Components::new_with_refreshed_list().ok();
        let users = Users::new_with_refreshed_list().ok();

        let prev_net = networks
            .iter()
            .flat_map(|n| n.iter())
            .map(|(n, d)| {
                (n.to_string_lossy().to_string(), (d.total_received(), d.total_transmitted()))
            })
            .collect();
        let prev_proc_io = sys
            .processes()
            .iter()
            .map(|(pid, p)| {
                let du = p.disk_usage();
                (pid.as_u32(), (p.start_time(), du.total_read_bytes, du.total_written_bytes))
            })
            .collect();

        let host = HostInfo {
            hostname: System::host_name().unwrap_or_else(|_| "unknown".into()),
            os: super::bsd::host().os.clone().unwrap_or_else(|| {
                // `uname -v` style strings end in a newline on some systems.
                System::long_os_version()
                    .or_else(|_| System::name())
                    .unwrap_or_default()
                    .trim()
                    .to_string()
            }),
            kernel: super::bsd::host()
                .kernel
                .clone()
                .unwrap_or_else(|| System::kernel_version().unwrap_or_default()),
            arch: System::cpu_arch(),
            cpu_brand: sys
                .cpus()
                .first()
                .map(|c| c.brand().trim().to_string())
                .filter(|b| !b.is_empty())
                .or_else(|| super::bsd::host().cpu_model.clone())
                .unwrap_or_default(),
            logical_cores: sys.cpus().len(),
            physical_cores: System::physical_core_count().ok(),
            uptime_secs: System::uptime().unwrap_or(0),
            boot_time_unix: System::boot_time().unwrap_or(0),
            load: [0.0; 3],
        };

        Ok(Self {
            sys,
            networks,
            disks,
            mounts: Default::default(),
            limits: Default::default(),
            loss: Default::default(),
            listeners: None,
            hardware: None,
            timers: None,
            custom: None,
            gpu_procs: None,
            probes: None,
            link_speeds: HashMap::new(),
            health: None,
            keep_health: false,
            timings: Default::default(),
            components,
            users,
            last_relist: Instant::now(),
            prev_net,
            prev_diskstats: diskstats::read_diskstats(),
            prev_proc_io,
            dev_key_cache: HashMap::new(),
            cgroup_paths: CgroupPaths::default(),
            nice_cache: HashMap::new(),
            fd_limits: LimitCache::default(),
            execs: identity::ExecCache::default(),
            netns_of: HashMap::new(),
            netns: netns::NetnsRates::default(),
            host_netns: netns::id_of(std::process::id()),
            prev_rapl_uj: None,
            kstat: kstat::KstatReader::new(),
            tcp: netstat::TcpReader::new(),
            irq: super::irq::IrqReader::new(),
            kmsg: kmsg::KmsgReader::open(),
            prev_cgroup_usage: HashMap::new(),
            cgroup_limits: HashMap::new(),
            container_names: containers::ContainerNames::default(),
            virtual_prefixes,
            nvidia_smi: use_nvidia_smi.then(gpu::NvidiaSmi::spawn),
            units: None,
            smart: None,
            count_fds: false,
            fd_sweep: Sweep::default(),
            pss_sweep: Sweep::default(),
            read_pss: false,
            read_net: false,
            net: procnet::NetTracker::default(),
            last_sampled: None,
            host,
            prev_ticks,
            threads_wanted: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            threads_listed: false,
            identities_read: HashMap::new(),
            prev_majflt: HashMap::new(),
            read_wait: false,
            exits: super::exits::ExitReader::off("[procs] exits is off"),
            deleted: None,
            clock: Default::default(),
            numa: Default::default(),
            delayacct: super::waits::delayacct_on(),
            clock_ticks: super::waits::clock_ticks(),
            waits: super::waits::WaitTracker::default(),
            churn: super::waits::ChurnTracker::default(),
            notes: None,
        })
    }

    /// Whether thread rows are sampled. On by default; the interface turns it
    /// off while `H` hides them, and `--serve` never exports them. WAIT% and
    /// IOWAIT are sums over threads, so those keep threads listed whatever
    /// this says.
    pub fn with_threads(self, wanted: bool) -> SysinfoSource {
        self.threads_wanted.store(wanted, std::sync::atomic::Ordering::Relaxed);
        self
    }

    fn threads_needed(&self) -> bool {
        self.threads_wanted.load(std::sync::atomic::Ordering::Relaxed)
            || self.read_wait
            || self.delayacct
    }

    /// Watch systemd units for failures and restart loops. Linux only: there
    /// is no systemd anywhere else.
    pub fn with_units(mut self, settings: Option<units::UnitSettings>) -> SysinfoSource {
        if cfg!(target_os = "linux") {
            self.units = settings.map(units::UnitWatcher::spawn);
        }
        self
    }

    /// Read SMART on a thread of its own; see `[smart]`.
    pub fn with_smart(mut self, settings: Option<smart::SmartSettings>) -> SysinfoSource {
        self.smart = settings.map(smart::SmartWatcher::spawn);
        self
    }

    /// Look for deleted files still holding disk space; see `[deleted]`.
    #[cfg(target_os = "linux")]
    pub fn with_deleted(
        mut self,
        settings: Option<super::deleted::DeletedSettings>,
    ) -> SysinfoSource {
        self.deleted = settings.map(super::deleted::DeletedWatcher::spawn);
        self
    }

    #[cfg(not(target_os = "linux"))]
    pub fn with_deleted(self, _settings: Option<super::deleted::DeletedSettings>) -> SysinfoSource {
        self
    }

    /// Watch how full each listener's queue is; see `[listen]`.
    pub fn with_listeners(mut self, every: Option<Duration>) -> SysinfoSource {
        self.listeners = every
            .filter(|_| cfg!(target_os = "linux"))
            .map(|every| super::periodic::Periodic::spawn("listen", every, super::listen::read));
        self
    }

    /// Watch memory errors, throttling and fans. A thread of its own, because
    /// some sensor chips take milliseconds a reading.
    pub fn with_hardware(mut self) -> SysinfoSource {
        if cfg!(target_os = "linux") {
            let mut reader = super::hardware::HardwareReader::default();
            let read = move || reader.read();
            let every = super::hardware::INTERVAL;
            self.hardware = Some(super::periodic::Periodic::spawn("hardware", every, read));
        }
        self
    }

    /// Measure each process's use of the GPU; see `[procs] gpu`. `nvidia` is
    /// whether `nvidia-smi` may be asked.
    pub fn with_gpu_procs(mut self, read: bool, nvidia: bool) -> SysinfoSource {
        self.gpu_procs =
            (read && cfg!(target_os = "linux")).then(|| super::gpuprocs::GpuProcs::start(nvidia));
        self
    }

    /// Run the commands of `[[metric]]`. They come from this machine's own
    /// config and from nowhere else.
    pub fn with_metrics(mut self, metrics: &[super::custom::MetricConfig]) -> SysinfoSource {
        self.custom = (!metrics.is_empty()).then(|| super::custom::Commands::start(metrics));
        self
    }

    /// Check the services of `[[probe]]`.
    pub fn with_probes(mut self, probes: &[super::probe::ProbeConfig]) -> SysinfoSource {
        self.probes = (!probes.is_empty()).then(|| super::probe::Checks::start(probes));
        self
    }

    /// Wait for every command and probe to have answered once, for at most
    /// `limit`. For `--once`, which has no later sample to show them in.
    pub fn wait_for_checks(&self, limit: Duration) {
        let end = Instant::now() + limit;
        let answered = || {
            self.custom.as_ref().is_none_or(|c| c.all_answered())
                && self.probes.as_ref().is_none_or(|p| p.all_answered())
        };
        while !answered() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Watch for systemd timers that are late; see `[units]`.
    pub fn with_timers(mut self, settings: Option<super::timers::TimerSettings>) -> SysinfoSource {
        self.timers = settings.filter(|_| cfg!(target_os = "linux")).map(|settings| {
            let mut tracker = super::timers::TimerTracker::default();
            let read = move || super::timers::read(&mut tracker, settings);
            super::periodic::Periodic::spawn("timers", super::timers::INTERVAL, read)
        });
        self
    }

    pub fn with_pss(mut self, read_pss: bool) -> SysinfoSource {
        self.read_pss = read_pss;
        self
    }

    /// Measure each process's TCP traffic; see `[procs] net`.
    pub fn with_net(mut self, read_net: bool) -> SysinfoSource {
        self.read_net = read_net;
        self
    }

    /// Read each task's run-queue wait for the WAIT% column; see `[procs]
    /// wait`. Linux only.
    pub fn with_wait(mut self, read_wait: bool) -> SysinfoSource {
        self.read_wait = read_wait && cfg!(target_os = "linux");
        self
    }

    /// Hear about every process that exits; see `[procs] exits`.
    pub fn with_exits(mut self, on: bool) -> SysinfoSource {
        if on {
            self.exits = super::exits::ExitReader::start();
        }
        self
    }

    /// Take notes from `--annotate`'s inbox at `path`; see `notes`.
    pub fn with_notes(mut self, path: Option<std::path::PathBuf>) -> SysinfoSource {
        self.notes = path.map(crate::notes::Inbox::open);
        self
    }

    /// Enable descriptor counts and limits for the FD column.
    pub fn with_fds(mut self, count_fds: bool) -> SysinfoSource {
        self.count_fds = count_fds;
        self
    }

    /// Minimum spacing between enabled sweeps. Zero runs on every frame.
    pub fn with_scan_intervals(mut self, fds_ms: u64, pss_ms: u64) -> Self {
        self.fd_sweep.interval = Duration::from_millis(fds_ms);
        self.pss_sweep.interval = Duration::from_millis(pss_ms);
        self
    }

    /// Warm up rate counters without spending a sweep on an unseen frame.
    pub fn prime(&mut self) -> Snapshot {
        let (fds, pss) = (self.count_fds, self.read_pss);
        self.count_fds = false;
        self.read_pss = false;
        let frame = self.snapshot(Duration::ZERO);
        self.count_fds = fds;
        self.read_pss = pss;
        frame
    }

    pub fn enable_health(&mut self) {
        self.keep_health = true;
        self.health.get_or_insert_with(BTreeMap::new);
    }

    /// Time the sample about to be taken, if anyone wants to know.
    fn begin_timing(&mut self) {
        if self.keep_health {
            return;
        }
        self.health = self.timings.is_watched().then(BTreeMap::new);
    }

    fn end_timing(&self) {
        if self.timings.is_watched()
            && let Some(health) = &self.health
        {
            self.timings.add(health.iter().map(|(part, c)| (*part, c.duration)));
        }
    }

    pub fn collectors(
        &self,
    ) -> impl Iterator<Item = (&'static str, crate::health::Collector)> + '_ {
        self.health.iter().flatten().map(|(&key, &collector)| (key, collector))
    }

    fn start_timer(&self) -> Option<Instant> {
        self.health.as_ref().map(|_| Instant::now())
    }

    fn observe(&mut self, key: &'static str, start: Option<Instant>, available: bool) {
        if let (Some(health), Some(start)) = (&mut self.health, start) {
            health.entry(key).or_default().observe(start.elapsed(), available);
        }
    }

    pub fn host(&self) -> &HostInfo {
        &self.host
    }

    fn relist_if_due(&mut self) -> bool {
        if self.last_relist.elapsed() < RELIST_EVERY {
            return false;
        }
        self.last_relist = Instant::now();
        if let Some(u) = &mut self.users {
            u.refresh();
        }
        self.dev_key_cache.clear();
        self.cgroup_limits.clear();
        // Picks up nice values changed by anything other than crabmon.
        self.nice_cache.clear();
        self.delayacct = super::waits::delayacct_on();
        true
    }

    /// Read the command line, executable, working directory and user of the
    /// processes (and threads) this sample saw for the first time, in one
    /// refresh of just those. Once per process: a read that fails (a kernel
    /// thread has no executable; another user's is not ours to read) is not
    /// tried again on every sample. A process that execs is caught by
    /// `ExecCache`, from the `stat` the sample reads anyway.
    fn read_new_identities(&mut self) {
        let procs = self.sys.processes();
        let fresh: Vec<Pid> = procs
            .iter()
            .filter(|(pid, p)| self.identities_read.get(&pid.as_u32()) != Some(&p.start_time()))
            .map(|(pid, _)| *pid)
            .collect();
        self.identities_read.retain(|pid, _| procs.contains_key(&Pid::from_u32(*pid)));
        if fresh.is_empty() {
            return;
        }
        self.sys.refresh_processes_specifics(
            ProcessesToUpdate::Some(&fresh),
            false,
            identity_refresh_kind(self.threads_listed),
        );
        for pid in fresh {
            if let Some(p) = self.sys.process(pid) {
                self.identities_read.insert(pid.as_u32(), p.start_time());
            }
        }
    }

    fn device_key(&mut self, device: &str, stats: &DiskStats) -> Option<String> {
        if let Some(cached) = self.dev_key_cache.get(device) {
            return cached.clone();
        }
        let resolved = diskstats::resolve_device_key(device, stats, diskstats::canonicalize_dev);
        self.dev_key_cache.insert(device.to_string(), resolved.clone());
        resolved
    }

    fn collect_procs(&mut self, secs: f64) -> Vec<ProcRow> {
        let mut seen: HashSet<u32> = HashSet::with_capacity(self.sys.processes().len());
        let mut rows = Vec::with_capacity(self.sys.processes().len());
        // Per task, for WAIT% and IOWAIT; and each process's threads, which
        // those are summed over.
        let mut task_counters: HashMap<u32, super::waits::TaskCounters> = HashMap::new();
        let mut tasks_of: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut next_ticks: HashMap<u32, u64> = HashMap::with_capacity(self.prev_ticks.len());

        // One `ss` run for the whole table, before the loop. `None` where it
        // cannot be run, which leaves every row's figure unmeasured rather
        // than claiming the machine is idle.
        let net_rates = if self.read_net {
            let start = self.start_timer();
            let rates = self.net.sample(procnet::read().as_deref(), secs);
            self.observe("process_network", start, rates.is_some());
            rates
        } else {
            None
        };

        for (pid, p) in self.sys.processes() {
            let pid_u = pid.as_u32();
            seen.insert(pid_u);
            let du = p.disk_usage();
            let start_time = p.start_time();
            let current = (start_time, du.total_read_bytes, du.total_written_bytes);
            let (read_bps, write_bps) =
                io_rates(self.prev_proc_io.insert(pid_u, current), current, secs);

            let user = p
                .user_id()
                .and_then(|uid| self.users.as_ref()?.get_user_by_id(uid))
                .map(|u| u.name().to_string())
                .map(|n| super::bsd::user_name(uid_of(p), n));

            // Without tasks listed, sysinfo knows no threads at all, and every
            // entry is a process (with `tasks()` empty, not a thread's).
            let is_process = !self.threads_listed || p.tasks().is_some();
            let netns = match self.netns_of.get(&pid_u) {
                Some((seen, ns)) if *seen == start_time => *ns,
                _ => {
                    let ns = netns::id_of(pid_u);
                    self.netns_of.insert(pid_u, (start_time, ns));
                    ns
                }
            };
            let cgroup_path = self.cgroup_paths.get(pid_u, start_time).map(str::to_string);
            let service = cgroup_path.as_deref().and_then(procgroup::service_of);
            let container = cgroup_path.as_deref().and_then(procgroup::container_of);

            // One read of /proc/<pid>/stat answers both "is this still the
            // process we sampled?" and "how many major faults has it taken?".
            // Threads are skipped: their counters are the process's again.
            let stat = super::control::read_stat(pid_u);
            let task = stat.as_deref().and_then(super::control::parse_task_stat);
            let now_stat = task.map(|(counters, _)| counters);
            let ticks = now_stat.map(|c| c.start_ticks);
            if let Some(t) = ticks {
                next_ticks.insert(pid_u, t);
            }
            // setrlimit can change the denominator without changing the PID
            // or the number of open files. Keep count and limit together.
            let descriptors = self.fd_sweep.sample(pid_u, ticks, || {
                let count = fds::count(pid_u)?;
                let leader = if is_process {
                    None
                } else {
                    p.parent()
                        .and_then(|id| self.sys.process(id))
                        .filter(|proc| proc.tasks().is_some_and(|tasks| tasks.contains(pid)))
                };
                let owner = leader.unwrap_or(p);
                let limit = self.fd_limits.get(owner.pid().as_u32(), owner.start_time());
                Some((count, limit))
            });
            let fd_count = descriptors.map(|(count, _)| count);
            let fd_limit = descriptors.and_then(|(_, limit)| limit);
            // Threads share the process address space. Sampling them again
            // would multiply both the cost and the apparent memory usage.
            let rollup = if is_process {
                self.pss_sweep.sample(pid_u, ticks, || smaps::read(pid_u))
            } else {
                None
            };
            let nice = task
                .and_then(|(_, nice)| nice)
                .or_else(|| nice_of(&mut self.nice_cache, pid_u, start_time));
            let major_faults_ps = match now_stat.filter(|_| is_process) {
                Some(c) => match self.prev_majflt.insert(pid_u, (c.start_ticks, c.major_faults)) {
                    Some((seen, prev)) if seen == c.start_ticks => {
                        Some(rate(prev, c.major_faults, secs))
                    }
                    _ => None,
                },
                None => None,
            };
            if let Some(c) = now_stat {
                task_counters.insert(
                    pid_u,
                    super::waits::TaskCounters {
                        start_ticks: c.start_ticks,
                        blkio_ticks: c.blkio_ticks.filter(|_| self.delayacct),
                        wait_ns: self
                            .read_wait
                            .then(|| super::waits::read_schedstat(pid_u))
                            .flatten(),
                    },
                );
            }
            if let Some(tasks) = p.tasks() {
                tasks_of.insert(
                    pid_u,
                    tasks.iter().map(|t| t.as_u32()).filter(|t| *t != pid_u).collect(),
                );
            }

            // Detect exec from field 2 of the same stat read. Keep the
            // separate pre-refresh tick check for PID reuse.
            let identity::Identity { name, cmd, exe, cwd } = self.execs.resolve_comm(
                pid_u,
                start_time,
                identity::Identity {
                    name: p.name().to_string_lossy().to_string(),
                    cmd: p.cmd().iter().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" "),
                    exe: p.exe().map(|e| e.to_string_lossy().to_string()).unwrap_or_default(),
                    cwd: p.cwd().map(|c| c.to_string_lossy().to_string()).unwrap_or_default(),
                },
                stat.as_deref().and_then(super::control::stat_name),
            );

            let name = super::bsd::tidy_name(name, &exe);
            // Only FreeBSD reports an empty argument vector for a retitled
            // process; a Linux kernel thread's empty command line is real.
            let cmd = if cfg!(target_os = "freebsd") {
                super::bsd::fallback_cmd(cmd, &name, &exe)
            } else {
                cmd
            };
            rows.push(ProcRow {
                // Filled in once every row is there; see `gpu_procs`.
                gpu: None,
                gpu_mem: None,
                pid: pid_u,
                ppid: p.parent().map(|p| p.as_u32()),
                name,
                cpu: p.cpu_usage(),
                mem: p.memory(),
                pss: rollup.map(|r| r.pss),
                uss: rollup.map(|r| r.uss),
                swap: rollup.map(|r| r.swap),
                // A process with no sockets is a process moving nothing, which
                // is a measurement; only a failed `ss` leaves it blank.
                net_rx_bps: net_rates
                    .as_ref()
                    .filter(|_| is_process)
                    .map(|m| m.get(&pid_u).map_or(0.0, |r| r.rx_bps)),
                net_tx_bps: net_rates
                    .as_ref()
                    .filter(|_| is_process)
                    .map(|m| m.get(&pid_u).map_or(0.0, |r| r.tx_bps)),
                virt: p.virtual_memory(),
                state: status_char(p.status()),
                uid: uid_of(p),
                user,
                run_time: p.run_time(),
                start_time_unix: p.start_time(),
                // Only attach a precise identity if the incarnation survived
                // the whole refresh. A replacement during collection must not
                // acquire the old row's name and a new process's control token.
                start_time_ticks: self
                    .prev_ticks
                    .get(&pid_u)
                    .copied()
                    .filter(|ticks| now_stat.map(|c| c.start_ticks) == Some(*ticks)),
                major_faults_ps,
                cpu_wait: None,
                io_wait: None,
                // `+ 1` for the main thread: sysinfo's `tasks()` is the set
                // of *sub*tasks, so a single-threaded process reports an
                // empty set and every other one is short by itself. Without
                // this the column reads 0 for a live process, which is not a
                // number any process can have. (sysinfo 0.30 included the
                // main task; 0.33 onwards does not.)
                threads: match self.threads_listed {
                    true => p.tasks().map(|t| t.len() + 1),
                    // The kernel's own count, from the `stat` already read.
                    // Every entry is a process here, so one whose `stat` is
                    // gone (it exited mid-sample) still gets a count: `None`
                    // is what marks a thread row, and would hide it as one.
                    false => Some(now_stat.and_then(|c| c.threads).map_or(1, |n| n as usize)),
                },
                read_bps,
                write_bps,
                nice,
                fds: fd_count,
                fd_limit,
                service,
                container,
                container_name: None,
                netns,
                cmd,
                exe,
                cwd,
            });
        }

        self.prev_ticks = next_ticks;
        // Drop bookkeeping for processes that have exited so the map does not
        // grow without bound on a long-running session.
        self.prev_proc_io.retain(|pid, _| seen.contains(pid));
        self.cgroup_paths.retain_live(&|pid| seen.contains(&pid));
        self.nice_cache.retain(|pid, _| seen.contains(pid));
        self.execs.retain_live(&|pid| seen.contains(&pid));
        self.netns_of.retain(|pid, _| seen.contains(pid));
        self.prev_majflt.retain(|pid, _| seen.contains(pid));

        let waits = self.waits.update(&rows, task_counters, &tasks_of, secs, self.clock_ticks);
        for (row, (cpu_wait, io_wait)) in rows.iter_mut().zip(waits) {
            row.cpu_wait = cpu_wait;
            row.io_wait = io_wait;
        }
        rows
    }

    /// Per-namespace throughput, read once per namespace rather than once per
    /// process: the counters belong to the namespace, and every process in a
    /// container reports the same ones.
    fn collect_netns(&mut self, procs: &[ProcRow], secs: f64) -> Vec<netns::NetNamespace> {
        let members: Vec<netns::Member<'_>> = procs
            .iter()
            .map(|p| netns::Member {
                pid: p.pid,
                netns: p.netns,
                container: p.container.as_deref(),
            })
            .collect();
        self.netns.collect(&members, self.host_netns, secs, netns::counters_of)
    }

    /// Attach a name to every container id the runtimes' files can name.
    fn name_containers(&mut self, procs: &mut [ProcRow], cgroups: &mut [cgroup::CgroupStat]) {
        let live: HashSet<String> = procs.iter().filter_map(|p| p.container.clone()).collect();
        self.container_names.resolve(&live);
        if live.is_empty() {
            return;
        }
        for p in procs.iter_mut() {
            p.container_name = p
                .container
                .as_deref()
                .and_then(|id| self.container_names.get(id))
                .map(String::from);
        }
        for c in cgroups.iter_mut().filter(|c| c.container) {
            c.container_name = self.container_names.get(&c.name).map(String::from);
        }
    }

    /// Refresh whichever device lists this platform has. `relist` also
    /// discovers new entries, which costs a directory walk each.
    fn refresh_lists(&mut self, relist: bool) {
        if let Some(n) = &mut self.networks {
            n.refresh(relist);
        }
        if relist {
            self.link_speeds.clear();
        }
        if let Some(d) = &mut self.disks {
            d.refresh(relist);
        }
        if let Some(c) = &mut self.components {
            if relist {
                c.refresh(true);
            } else {
                // `Components::refresh` walks every sensor directory again
                // and re-reads each sensor's `name` and `device/model`, two
                // opens per sensor per sample for text that never changes;
                // a component's own refresh reads just its temperature.
                for sensor in c.iter_mut() {
                    sensor.refresh();
                }
            }
        }
    }

    fn collect_nets(&mut self, secs: f64) -> Vec<NetIface> {
        let mut out = Vec::new();
        let mut next = BTreeMap::new();
        for (name, d) in self.networks.iter().flat_map(|n| n.iter()) {
            // Interface names are `OsString` since sysinfo 0.40; Linux ones
            // are ASCII in practice, and a lossy one still keys consistently.
            let name = name.to_string_lossy();
            let name = name.as_ref();
            let (rx, tx) = (d.total_received(), d.total_transmitted());
            let (rx_bps, tx_bps) = match self.prev_net.get(name) {
                Some(&(prx, ptx)) => (rate(prx, rx, secs), rate(ptx, tx, secs)),
                None => (0.0, 0.0),
            };
            next.insert(name.to_string(), (rx, tx));
            out.push(NetIface {
                name: name.to_string(),
                rx_bps,
                tx_bps,
                rx_total: rx,
                tx_total: tx,
                mac: d.mac_address().to_string(),
                errors_rx: d.total_errors_on_received(),
                errors_tx: d.total_errors_on_transmitted(),
                drops_rx: netclass::sysfs_stat(name, "rx_dropped").unwrap_or(0),
                drops_tx: netclass::sysfs_stat(name, "tx_dropped").unwrap_or(0),
                speed_mbps: *self
                    .link_speeds
                    .entry(name.to_string())
                    .or_insert_with(|| netclass::link_speed(name)),
                virtual_iface: netclass::is_virtual(name, &self.virtual_prefixes),
            });
        }
        self.prev_net = next;
        out.sort_by(|a, b| {
            (b.rx_bps + b.tx_bps)
                .partial_cmp(&(a.rx_bps + a.tx_bps))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| (b.rx_total + b.tx_total).cmp(&(a.rx_total + a.tx_total)))
        });
        out
    }

    fn collect_disks(&mut self, secs: f64) -> Vec<DiskRow> {
        let stats = diskstats::read_diskstats();
        let mut io: BTreeMap<String, DeviceRates> = BTreeMap::new();
        for (dev, cur) in stats.iter() {
            if let Some(prev) = self.prev_diskstats.get(dev) {
                io.insert(dev.clone(), DiskCounters::rates(prev, cur, secs));
            }
        }
        // Where the counters could not be read at all (an `iostat` too old for
        // `-I`), fall back to FreeBSD's since-boot averages: rough, but not blank.
        if stats.is_empty() {
            io.extend(diskstats::read_rates_freebsd());
        }
        // `disks` is borrowed immutably below, so resolve device keys first.
        let listed = match self.mounts.sample() {
            Some(mounts) => mounts.into_iter().map(disk_row).collect(),
            None => self.listed_by_sysinfo(),
        };
        let mut out = Vec::with_capacity(listed.len());
        for row in listed {
            let kernel_name = self.device_key(&row.device, &stats).unwrap_or_default();
            let rates = io.get(&kernel_name).copied().unwrap_or_default();
            out.push(DiskRow {
                kernel_name,
                read_bps: rates.read_bps,
                write_bps: rates.write_bps,
                util: rates.util,
                await_ms: rates.await_ms,
                in_flight: rates.in_flight,
                ..row
            });
        }
        self.prev_diskstats = stats;
        out
    }

    /// The filesystems where there is no `/proc/self/mounts` to list them.
    fn listed_by_sysinfo(&self) -> Vec<DiskRow> {
        let mounted_from = diskstats::read_mount_devices();
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for d in self.disks.iter().flat_map(|d| d.iter()) {
            let mount = d.mount_point().to_string_lossy().to_string();
            let device = d.name().to_string_lossy().to_string();
            // `sysinfo` calls a FreeBSD root filesystem `root`; the mount table
            // knows the device.
            let device = match mounted_from.get(&mount) {
                Some(real) if !device.starts_with("/dev/") && real.starts_with("/dev/") => {
                    real.clone()
                }
                _ => device,
            };
            let fs = d.file_system().to_string_lossy().to_string();
            if is_container_overlay(&mount, &fs) || !seen.insert(mount.clone()) {
                continue;
            }
            let (inodes_total, inodes_used) = inode_usage(&mount);
            out.push(DiskRow {
                device,
                fs,
                kind: format!("{:?}", d.kind()),
                removable: d.is_removable(),
                total: d.total_space(),
                used: d.total_space().saturating_sub(d.available_space()),
                inodes_total,
                inodes_used,
                mount,
                ..Default::default()
            });
        }
        out
    }

    /// Read each container's and unit's own cgroup accounting.
    ///
    /// The paths come from the processes just collected, so nothing is
    /// enumerated that is not actually running, and the set is capped: a host
    /// with hundreds of containers must not turn a panel into hundreds of
    /// file reads per refresh.
    fn collect_cgroups(&mut self, secs: f64) -> Vec<cgroup::CgroupStat> {
        let mut paths: Vec<String> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for pid in self.sys.processes().keys() {
            let Some(path) = self.cgroup_paths.peek(pid.as_u32()) else { continue };
            // Only groups that are a container or a unit: the rest are slices
            // and scopes nobody is asking about.
            if procgroup::container_of(path).is_none() && procgroup::service_of(path).is_none() {
                continue;
            }
            if seen.insert(path) {
                paths.push(path.to_string());
                if paths.len() >= cgroup::MAX_CGROUPS {
                    break;
                }
            }
        }

        let mut out = Vec::with_capacity(paths.len());
        let mut usage: HashMap<String, cgroup::CgroupCounters> =
            HashMap::with_capacity(paths.len());
        let mut limits_now = HashMap::with_capacity(paths.len());
        for path in paths {
            let prev = self.prev_cgroup_usage.get(&path).copied();
            let known = self.cgroup_limits.get(&path).copied();
            let Some((stat, now, limits)) = cgroup::read_stat(&path, prev, secs, known) else {
                continue;
            };
            limits_now.insert(path.clone(), limits);
            usage.insert(path.clone(), now);
            if stat.is_interesting() {
                out.push(stat);
            }
        }
        // Dropped groups take their previous usage with them, so a container
        // id reused later starts a fresh rate rather than a huge delta.
        self.prev_cgroup_usage = usage;
        self.cgroup_limits = limits_now;
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    fn collect_sensors(&self) -> Vec<Sensor> {
        let mut out: Vec<Sensor> = self
            .components
            .iter()
            .flat_map(|c| c.iter())
            .filter_map(|c| {
                Some(Sensor {
                    label: c.label().to_string(),
                    // `None` is a sensor that could not be read, which is not
                    // a sensor reading zero.
                    temp: c.temperature()?,
                    critical: c.critical().filter(|c| *c > 0.0),
                })
            })
            .filter(|s| s.temp.is_finite() && s.temp > 0.0)
            .collect();
        out.sort_by(|a, b| b.temp.partial_cmp(&a.temp).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    fn collect_gpus(&self) -> Vec<GpuInfo> {
        gpu::read_all(self.nvidia_smi.as_ref())
    }
}

/// The interval to divide a counter's growth by: the time that really passed
/// between the two reads, never less than the caller's own figure.
///
/// The caller's `dt` is a promise about the gap between samples, and the
/// sampler thread kept it from the wrong clock — measured from when it
/// started, not from when the first sample was read — so the second sample of
/// every TUI run arrived with a gap of a few microseconds for a second's worth
/// of traffic. The result was a first network rate of 305 GiB/s on a 20 GiB
/// interface, which stayed in the chart's history and set its scale until it
/// scrolled out four minutes later. The source knows when it last read the
/// counters, so it checks the figure against that. Larger `dt` is kept — a
/// caller that measured a longer gap is not contradicted — and the first
/// sample, which has nothing to compare, keeps `dt`, which is zero and means
/// "learn the baseline, report no rates".
pub fn effective_interval(last: Option<Instant>, now: Instant, dt: Duration) -> Duration {
    match last {
        Some(prev) if !dt.is_zero() => dt.max(now.saturating_duration_since(prev)),
        _ => dt,
    }
}

impl MetricSource for SysinfoSource {
    fn threads_switch(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        Some(self.threads_wanted.clone())
    }

    fn timings(&self) -> Option<std::sync::Arc<crate::health::Timings>> {
        Some(self.timings.clone())
    }

    fn snapshot(&mut self, dt: Duration) -> Snapshot {
        self.begin_timing();
        let total = self.start_timer();
        let relist = self.relist_if_due();
        self.kmsg.drain();

        let quiet = super::bsd::MuteStderr::new();
        self.threads_listed = self.threads_needed();
        self.sys.refresh_specifics(refresh_kind(self.threads_listed));
        self.read_new_identities();
        drop(quiet);
        self.refresh_lists(relist);
        self.observe("refresh", total, !self.sys.cpus().is_empty());

        // Stamped here, after the slow part, because this is where the counters
        // below are read. Taken at the top instead, a refresh that stalled for
        // two seconds under heavy IO left the next interval at its nominal
        // quarter-second while the counters had moved for two: a 2.5 GB write
        // showed as 10 GB/s on a disk that does 1.4, and the frame after it as
        // zero. Found on FreeBSD under `dd`; the same arithmetic ran everywhere.
        let started = Instant::now();
        let secs = effective_interval(self.last_sampled, started, dt).as_secs_f64();
        self.last_sampled = Some(started);

        let start = self.start_timer();
        let mut host = self.host.clone();
        host.uptime_secs = System::uptime().unwrap_or(host.uptime_secs);
        // Windows has no load average and says so since sysinfo 0.40.
        host.load = System::load_average().map_or([0.0; 3], |l| [l.one, l.five, l.fifteen]);
        host.logical_cores = self.sys.cpus().len();

        let cpu = CpuSample {
            per_core: self.sys.cpus().iter().map(|c| c.usage().clamp(0.0, 100.0)).collect(),
            // sysinfo has no clock on FreeBSD; the nominal one stands in.
            freq_mhz: self
                .sys
                .cpus()
                .iter()
                .map(|c| match c.frequency() {
                    0 => super::bsd::host().mhz.unwrap_or(0),
                    f => f,
                })
                .collect(),
        };

        let mem = MemSample {
            // sysinfo 0.30 reports bytes, not KiB.
            total: self.sys.total_memory(),
            used: self.sys.used_memory(),
            available: self.sys.available_memory(),
            swap_total: self.sys.total_swap(),
            swap_used: self.sys.used_swap(),
            detail: meminfo::read(),
        };

        let (cpu_time, vm) = self.kstat.sample(secs);
        self.observe("cpu_memory", start, cpu_time.is_some());
        let start = self.start_timer();
        let tcp = self.tcp.sample(secs);
        let loss = self.loss.sample(self.tcp.snmp(), secs);
        let limits = self.limits.sample();
        self.observe("tcp", start, tcp.is_some());
        let start = self.start_timer();
        let irq = self.irq.sample();
        self.observe("irq", start, irq.is_some());
        let start = self.start_timer();
        self.fd_sweep.begin(started, self.count_fds);
        if self.fd_sweep.age_ms == Some(0) {
            self.fd_limits.clear();
        }
        self.pss_sweep.begin(started, self.read_pss);
        let mut procs = self.collect_procs(secs);
        self.observe("processes", start, !procs.is_empty());
        let start = self.start_timer();
        let churn = self.churn.update(&procs);
        let names: HashMap<u32, &str> = procs
            .iter()
            .filter(|r| r.threads.is_some())
            .map(|r| (r.pid, r.name.as_str()))
            .collect();
        let (exits, exits_unavailable) =
            self.exits.sample(secs, &|pid| names.get(&pid).map(|n| n.to_string()));
        drop(names);
        self.observe("exits", start, exits.is_some());
        let start = self.start_timer();
        let notes = self.notes.as_mut().map(|n| n.poll()).unwrap_or_default();
        let netns = self.collect_netns(&procs, secs);
        let mut cgroups = self.collect_cgroups(secs);
        self.name_containers(&mut procs, &mut cgroups);
        if let Some(found) = self.gpu_procs.as_ref().map(|w| w.latest()) {
            for p in procs.iter_mut().filter(|p| p.threads.is_some()) {
                let used = found.of(p.pid);
                (p.gpu, p.gpu_mem) = (used.percent, used.mem);
            }
        }
        self.observe("groups", start, !cgroups.is_empty() || !netns.is_empty());

        // Not watched is said as such, so a `unit` rule stays quiet and the
        // exporter leaves the series out rather than reporting zero failures
        // about units nobody looked at.
        let start = self.start_timer();
        let units_now = match &self.units {
            Some(w) => w.latest(),
            None if cfg!(target_os = "linux") => {
                (Vec::new(), Some("[units] enabled is off".into()))
            }
            None => (Vec::new(), Some("systemd is Linux-only".into())),
        };
        let mut storage = storage::read();
        let smart_unreadable = match &self.smart {
            Some(w) => {
                let (disks, why) = w.latest();
                storage.extend(disks);
                // Worst first across both, so a failing disk outranks a
                // healthy array in a short panel.
                storage.sort_by_key(|a| std::cmp::Reverse(a.state as u8));
                why
            }
            None => None,
        };
        self.observe("units_storage", start, units_now.1.is_none());
        let start = self.start_timer();
        let daemon = procs.iter().find_map(|p| super::clock::daemon_named(&p.name));
        let clock = self.clock.sample(daemon);
        self.observe("clock", start, clock.is_some());
        let start = self.start_timer();
        // By number, not by place: an offline CPU leaves a gap.
        let by_number: Vec<(u32, f32)> = self
            .sys
            .cpus()
            .iter()
            .filter_map(|c| Some((c.name().strip_prefix("cpu")?.parse().ok()?, c.usage())))
            .collect();
        let numa = self.numa.sample(&by_number, secs);
        self.observe("numa", start, !numa.is_empty());
        let start = self.start_timer();
        let deleted = self.deleted.as_ref().and_then(|w| w.latest());
        self.observe("deleted", start, deleted.is_some());
        let start = self.start_timer();
        let nets = self.collect_nets(secs);
        self.observe("interfaces", start, self.networks.is_some());
        let start = self.start_timer();
        let disks = self.collect_disks(secs);
        self.observe("disks", start, self.disks.is_some() || !disks.is_empty());
        let start = self.start_timer();
        let sensors = self.collect_sensors();
        self.observe("sensors", start, !sensors.is_empty());
        let start = self.start_timer();
        let gpus = self.collect_gpus();
        self.observe("gpu", start, !gpus.is_empty());
        let start = self.start_timer();
        let cgroup = cgroup::read().filter(|c| c.is_interesting());
        let psi = psi::read();
        self.observe("pressure", start, psi.is_available());
        let start = self.start_timer();
        let power = power::read(&mut self.prev_rapl_uj, secs);
        self.observe("power", start, power.is_available());
        // What threads of their own have found, which is only picked up here.
        let start = self.start_timer();
        let listeners = self.listeners.as_ref().and_then(|w| w.latest()).flatten();
        let hardware = self.hardware.as_ref().and_then(|w| w.latest()).flatten();
        let late_timers = self.timers.as_ref().and_then(|w| w.latest()).flatten();
        let custom = self.custom.as_ref().map(|c| c.latest()).unwrap_or_default();
        let probes = self.probes.as_ref().map(|p| p.latest()).unwrap_or_default();
        self.observe("workers", start, true);
        let snapshot = Snapshot {
            partial: None,
            fds_age_ms: self.fd_sweep.age_ms,
            pss_age_ms: self.pss_sweep.age_ms,
            host,
            cpu,
            mem,
            cgroup,
            cgroups,
            procs,
            nets,
            disks,
            sensors,
            gpus,
            psi,
            power,
            netns,
            kernel: self.kmsg.events().to_vec(),
            kernel_unreadable: self.kmsg.error.clone(),
            cpu_time,
            vm,
            tcp,
            irq,
            storage,
            smart_unreadable,
            units: units_now.0,
            units_unreadable: units_now.1,
            churn,
            exits,
            exits_unavailable,
            deleted,
            clock,
            numa,
            limits,
            loss,
            listeners,
            hardware,
            late_timers,
            custom,
            probes,
            notes,
            taken_at_unix: now_unix(),
        };
        self.observe(crate::health::TOTAL, total, true);
        self.end_timing();
        if let Some(health) = &mut self.health
            && let Some(inbox) = &self.notes
        {
            health.entry("snapshot").or_default().losses.dropped_notes = inbox.dropped;
        }
        snapshot
    }
}

/// Send a signal to a process. Unix only; a no-op error elsewhere.
#[cfg(unix)]
pub fn send_signal(pid: u32, sig: nix::sys::signal::Signal) -> std::io::Result<()> {
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), sig)
        .map_err(|e| std::io::Error::from_raw_os_error(e as i32))
}

#[cfg(not(unix))]
pub fn send_signal(_pid: u32, _sig: ()) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "signals are Unix-only"))
}

/// Change a process's nice value. Unix only.
#[cfg(unix)]
pub fn set_priority(pid: u32, nice: i32) -> std::io::Result<()> {
    // `pid as _`, not `pid as i32`: the `who` argument is `id_t` on Linux and
    // `int` on the BSDs, so naming either one breaks the build on the other.
    //
    // SAFETY: setpriority takes plain integers and reports failure via errno.
    let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, pid as _, nice) };
    if rc == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn set_priority(_pid: u32, _nice: i32) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "renice is Unix-only"))
}

/// Read a process's nice value.
///
/// `getpriority` returns -1 both for a genuine nice value of -1 and for an
/// error, so errno must be cleared beforehand to tell them apart. The way to
/// clear it is libc-specific, so only Linux gets the exact answer; elsewhere a
/// process niced to exactly -1 reads as unknown, which costs nothing but the
/// prompt's prefill.
#[cfg(target_os = "linux")]
pub fn get_priority(pid: u32) -> Option<i32> {
    // SAFETY: clearing errno and calling getpriority; neither touches Rust state.
    let v = unsafe {
        *libc::__errno_location() = 0;
        libc::getpriority(libc::PRIO_PROCESS, pid)
    };
    if v == -1 && std::io::Error::last_os_error().raw_os_error().unwrap_or(0) != 0 {
        None
    } else {
        Some(v)
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
pub fn get_priority(pid: u32) -> Option<i32> {
    // SAFETY: getpriority takes plain integers and touches no Rust state.
    let v = unsafe { libc::getpriority(libc::PRIO_PROCESS, pid as _) };
    (v != -1).then_some(v)
}

#[cfg(not(unix))]
pub fn get_priority(_pid: u32) -> Option<i32> {
    None
}

/// Pin a process to a set of CPUs. Linux only.
#[cfg(target_os = "linux")]
pub fn set_affinity(pid: u32, cpus: &[usize]) -> std::io::Result<()> {
    let mut set = nix::sched::CpuSet::new();
    for c in cpus {
        set.set(*c).map_err(|e| std::io::Error::from_raw_os_error(e as i32))?;
    }
    nix::sched::sched_setaffinity(nix::unistd::Pid::from_raw(pid as i32), &set)
        .map_err(|e| std::io::Error::from_raw_os_error(e as i32))
}

#[cfg(not(target_os = "linux"))]
pub fn set_affinity(_pid: u32, _cpus: &[usize]) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "affinity is Linux-only"))
}

/// A mount as the panel shows it, before its device's throughput is added.
fn disk_row(m: super::mounts::Mount) -> DiskRow {
    DiskRow {
        mount: m.entry.mount,
        device: m.entry.device,
        fs: m.entry.fs,
        kind: m.kind,
        removable: m.removable,
        total: m.space.total,
        used: m.space.total.saturating_sub(m.space.available),
        inodes_total: m.space.inodes,
        inodes_used: m.space.inodes.saturating_sub(m.space.inodes_free),
        read_only: m.entry.read_only,
        turned_read_only: m.turned_read_only,
        stale_secs: m.stale_secs,
        ..Default::default()
    }
}

/// Inode totals for a mount point. Linux/Unix only; zeroes elsewhere.
#[cfg(unix)]
fn inode_usage(mount: &str) -> (u64, u64) {
    use std::ffi::CString;
    let Ok(path) = CString::new(mount) else { return (0, 0) };
    // SAFETY: `statvfs` fills the struct or returns non-zero; the path is a
    // valid NUL-terminated C string for the duration of the call.
    let mut buf: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(path.as_ptr(), &mut buf) };
    if rc != 0 || buf.f_files == 0 {
        return (0, 0);
    }
    let total = buf.f_files as u64;
    (total, total.saturating_sub(buf.f_ffree as u64))
}

#[cfg(not(unix))]
fn inode_usage(_mount: &str) -> (u64, u64) {
    (0, 0)
}

/// Parse a CPU list like `0-3,8,10-11` into indices, rejecting out-of-range CPUs.
pub fn parse_cpu_list(s: &str, max_cpu: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let a: usize = a.trim().parse().map_err(|_| format!("bad range: {part}"))?;
                let b: usize = b.trim().parse().map_err(|_| format!("bad range: {part}"))?;
                if a > b {
                    return Err(format!("reversed range: {part}"));
                }
                // Bound-check *before* materialising: `0-4000000000` would
                // otherwise try to allocate 32 GB and abort the process, which
                // skips the panic hook and leaves the terminal in raw mode.
                if b >= max_cpu {
                    return Err(format!(
                        "cpu {b} does not exist (0-{})",
                        max_cpu.saturating_sub(1)
                    ));
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().map_err(|_| format!("bad cpu: {part}"))?),
        }
    }
    if out.is_empty() {
        return Err("no CPUs selected".into());
    }
    if let Some(bad) = out.iter().find(|c| **c >= max_cpu) {
        return Err(format!("cpu {bad} does not exist (0-{})", max_cpu.saturating_sub(1)));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn warmup_leaves_both_scans_fresh_for_the_first_sample() {
        let mut src = SysinfoSource::new(vec![], false)
            .unwrap()
            .with_pss(true)
            .with_fds(true)
            .with_scan_intervals(60000, 60000);
        let warm = src.prime();
        assert_eq!((warm.fds_age_ms, warm.pss_age_ms), (None, None));
        let first = src.snapshot(Duration::ZERO);
        assert_eq!((first.fds_age_ms, first.pss_age_ms), (Some(0), Some(0)));
        let next = src.snapshot(Duration::ZERO);
        assert!(next.fds_age_ms.unwrap() > 0 && next.pss_age_ms.unwrap() > 0);
        assert!(
            crate::serve::render_scan_ages(&next).contains("crabmon_collector_scan_age_seconds")
        );
    }

    #[test]
    fn disk_rates_start_over_when_the_pid_changes_owner() {
        let prev = Some((1, 10, 20));
        assert_eq!(super::io_rates(prev, (1, 30, 60), 2.0), (10.0, 20.0));
        assert_eq!(super::io_rates(prev, (2, 30, 60), 2.0), (0.0, 0.0));
    }

    #[test]
    fn container_rootfs_overlays_are_not_disks_but_an_overlay_root_is() {
        let layer = "/var/lib/docker/rootfs/overlayfs/6d537c7115ab7d2b1148bf6afb2445fc";
        assert!(is_container_overlay(layer, "overlay"));
        assert!(!is_container_overlay("/", "overlay"), "inside a container, / is the overlay");
        assert!(!is_container_overlay("/home", "ext4"));
    }

    /// The thread count has to be the number of threads the process has.
    ///
    /// sysinfo's `tasks()` is the set of *sub*tasks and excludes the main
    /// thread — 0.30 included it, 0.33 onwards does not — so the adapter
    /// adds one. A silent off-by-one here reads as 0 threads for a live
    /// process, and it is the sort of thing that only an upstream bump
    /// introduces and only a live check catches.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_thread_count_matches_what_proc_says() {
        use crate::metrics::MetricSource;

        let mut source = SysinfoSource::new(Vec::new(), false).unwrap();
        let snap = source.snapshot(Duration::from_millis(1));

        let mut checked = 0;
        for row in &snap.procs {
            // `None` is a thread, which has no thread count of its own.
            let Some(reported) = row.threads else { continue };
            let Ok(dir) = std::fs::read_dir(format!("/proc/{}/task", row.pid)) else {
                continue; // exited between the sample and now
            };
            let actual = dir.count();
            // Only processes that did not change shape in between.
            if actual == 0 {
                continue;
            }
            assert!(reported > 0, "{} (pid {}) reports no threads at all", row.name, row.pid);
            if reported == actual {
                checked += 1;
            }
        }
        assert!(checked > 0, "no process could be cross-checked against /proc");
    }

    /// Found measuring on a real host: with threads listed, sysinfo read four
    /// files for every thread on every sample, two thirds of the sampling
    /// cost on a box with two threads per process, for rows `H` hides.
    #[cfg(target_os = "linux")]
    #[test]
    fn threads_are_sampled_only_while_wanted_and_counted_either_way() {
        use crate::metrics::MetricSource;
        // This test binary runs its tests on threads of its own, so it has
        // thread rows to lose.
        let (tx, rx) = std::sync::mpsc::channel();
        let helper = std::thread::spawn(move || {
            let tid = std::fs::read_link("/proc/thread-self").unwrap();
            tx.send(tid.file_name().unwrap().to_string_lossy().parse::<u32>().unwrap()).unwrap();
            std::thread::sleep(Duration::from_secs(5));
        });
        let helper_tid = rx.recv().unwrap();
        let me = std::process::id();
        let mut source = SysinfoSource::new(Vec::new(), false).unwrap().with_threads(false);
        let snap = source.snapshot(Duration::from_millis(1));
        let mine: Vec<_> = snap.procs.iter().filter(|r| r.pid == me).collect();
        assert_eq!(mine.len(), 1, "this process is listed once");
        assert!(snap.procs.iter().all(|r| r.threads.is_some()), "a thread row was sampled");
        // Not merely unmarked: absent. Found on a real host, where sysinfo
        // went on listing every thread, which then passed for a process.
        assert!(
            !snap.procs.iter().any(|r| r.pid == helper_tid),
            "a thread was listed as a process"
        );
        // The other tests start and stop threads of their own meanwhile, so
        // the count is only known to include this one's helper.
        assert!(mine[0].threads.unwrap() >= 2, "{:?}", mine[0].threads);
        assert!(mine[0].start_time_ticks.is_some(), "the first sample vouches for identity");

        // Pressing H: the next sample lists them.
        source.threads_switch().unwrap().store(true, std::sync::atomic::Ordering::Relaxed);
        let snap = source.snapshot(Duration::from_millis(1));
        assert!(snap.procs.iter().any(|r| r.threads.is_none()), "no thread rows once wanted");
        let thread = snap.procs.iter().find(|r| r.pid == helper_tid).expect("thread row");
        assert!(thread.threads.is_none(), "a thread row is marked as one");
        // Read once, when the thread was first listed, like a process.
        assert!(thread.user.is_some() && !thread.exe.is_empty(), "{thread:?}");
        assert_eq!(snap.procs.iter().filter(|r| r.pid == me && r.threads.is_some()).count(), 1);
        // And hiding them again drops them.
        source.threads_switch().unwrap().store(false, std::sync::atomic::Ordering::Relaxed);
        let snap = source.snapshot(Duration::from_millis(1));
        let odd: Vec<_> = snap
            .procs
            .iter()
            .filter(|r| r.threads.is_none())
            .map(|r| (r.pid, r.name.clone(), r.state))
            .collect();
        assert!(odd.is_empty(), "{odd:?}");
        assert!(!snap.procs.iter().any(|r| r.pid == helper_tid), "hiding left the thread behind");
        assert!(
            snap.procs.iter().find(|r| r.pid == me).unwrap().start_time_ticks.is_some(),
            "identity survives the switch"
        );
        helper.join().unwrap();
    }

    /// The command line, executable, working directory and user are read once,
    /// in a refresh of just the processes new to the sample. That refresh
    /// must neither miss a process nor, with threads listed, turn it into a
    /// thread (sysinfo sets a refreshed process's task list to what that
    /// refresh found); and what it read must outlast later samples, which
    /// no longer ask for it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_process_started_mid_run_is_identified_once_and_stays_a_process() {
        use crate::metrics::MetricSource;
        let mut source = SysinfoSource::new(Vec::new(), false).unwrap().with_threads(true);
        source.snapshot(Duration::from_millis(1));
        let mut child = std::process::Command::new("sleep").arg("4.321").spawn().unwrap();
        let pid = child.id();
        for round in 0..3 {
            let snap = source.snapshot(Duration::from_millis(1));
            let row = snap.procs.iter().find(|r| r.pid == pid).expect("the child is listed");
            assert_eq!(row.threads, Some(1), "round {round}: {row:?}");
            assert!(row.cmd.contains("4.321"), "round {round}: {row:?}");
            assert!(row.exe.ends_with("sleep"), "round {round}: {row:?}");
            assert!(!row.cwd.is_empty() && row.user.is_some(), "round {round}: {row:?}");
            assert!(row.mem > 0 && row.virt >= row.mem, "round {round}: {row:?}");
        }
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    fn cpu_lists_accept_ranges_and_singletons() {
        assert_eq!(parse_cpu_list("0-3,8", 16).unwrap(), vec![0, 1, 2, 3, 8]);
        assert_eq!(parse_cpu_list("2", 16).unwrap(), vec![2]);
        assert_eq!(parse_cpu_list(" 1 , 1 , 0 ", 16).unwrap(), vec![0, 1]);
    }

    #[test]
    fn cpu_lists_reject_nonsense_before_it_reaches_the_kernel() {
        assert!(parse_cpu_list("", 16).is_err());
        assert!(parse_cpu_list("3-1", 16).is_err());
        assert!(parse_cpu_list("x", 16).is_err());
        assert!(parse_cpu_list("0-99", 16).is_err(), "must not pin to CPUs that do not exist");
    }

    #[test]
    fn an_enormous_range_is_rejected_without_being_materialised() {
        // The affinity prompt accepts digits and `-`, so this is three
        // keystrokes away. Expanding it first meant a 32 GB allocation and an
        // abort that skips the panic hook, leaving the terminal in raw mode.
        let start = std::time::Instant::now();
        assert!(parse_cpu_list("0-4000000000", 16).is_err());
        assert!(parse_cpu_list("0-18446744073709551615", 16).is_err());
        assert!(start.elapsed() < Duration::from_secs(2), "the range was expanded anyway");
    }

    #[test]
    fn status_letters_match_the_ps_convention() {
        assert_eq!(status_char(ProcessStatus::Run), 'R');
        assert_eq!(status_char(ProcessStatus::Sleep), 'S');
        assert_eq!(status_char(ProcessStatus::Zombie), 'Z');
        assert_eq!(status_char(ProcessStatus::UninterruptibleDiskSleep), 'D');
    }

    #[test]
    fn the_refresh_floor_matches_what_sysinfo_requires() {
        assert!(MIN_REFRESH >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);
    }

    #[test]
    fn a_tiny_gap_from_the_caller_is_raised_to_the_time_that_really_passed() {
        let t0 = Instant::now();
        let later = t0 + Duration::from_millis(900);
        // The sampler thread's second request: microseconds by its clock,
        // nearly a second by the counters'.
        assert_eq!(
            effective_interval(Some(t0), later, Duration::from_micros(5)),
            Duration::from_millis(900)
        );
        // A caller that measured a longer gap is not contradicted.
        assert_eq!(
            effective_interval(Some(t0), later, Duration::from_secs(2)),
            Duration::from_secs(2)
        );
    }

    #[test]
    fn the_first_sample_and_a_zero_gap_still_mean_no_rates() {
        let now = Instant::now();
        // Nothing to compare against: the caller's figure stands, and zero
        // makes every rate zero rather than the growth since boot.
        assert_eq!(effective_interval(None, now, Duration::ZERO), Duration::ZERO);
        assert_eq!(
            effective_interval(None, now, Duration::from_millis(5)),
            Duration::from_millis(5)
        );
        // Zero asked for explicitly stays zero even with a history.
        let t0 = now - Duration::from_secs(3);
        assert_eq!(effective_interval(Some(t0), now, Duration::ZERO), Duration::ZERO);
        // A clock that appears to run backwards does not underflow.
        assert_eq!(
            effective_interval(Some(now + Duration::from_secs(1)), now, Duration::from_millis(7)),
            Duration::from_millis(7)
        );
    }

    /// The whole path, against the real counters: a second sample taken after
    /// a real pause but announced as microseconds must report the traffic over
    /// the pause, not over the microseconds.
    #[test]
    fn a_second_sample_announced_as_instant_is_divided_by_the_real_gap() {
        let Ok(mut source) = SysinfoSource::new(vec![], false) else { return };
        let first = source.snapshot(Duration::ZERO);
        std::thread::sleep(Duration::from_millis(400));
        let second = source.snapshot(Duration::from_micros(2));
        for n in &second.nets {
            let Some(before) = first.nets.iter().find(|b| b.name == n.name) else { continue };
            let grew = n.rx_total.saturating_sub(before.rx_total) as f64;
            // The rate can be no more than the growth over the pause (a
            // little under 400 ms of it, allowing for the clock). Divided by
            // two microseconds it was two hundred thousand times that.
            assert!(
                n.rx_bps <= grew / 0.3 + 1.0,
                "{}: {} B/s from {} bytes over a 400 ms pause",
                n.name,
                n.rx_bps,
                grew
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn waits_churn_and_forks_are_measured_on_a_real_machine() {
        let Ok(source) = SysinfoSource::new(vec![], false) else { return };
        let mut source = source.with_wait(true);
        let _ = source.snapshot(Duration::ZERO);
        let mut child = std::process::Command::new("sleep").arg("2").spawn().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let snap = source.snapshot(Duration::from_millis(300));
        let _ = child.kill();
        let _ = child.wait();

        let me = snap.procs.iter().find(|p| p.pid == std::process::id()).unwrap();
        assert!(me.cpu_wait.is_some(), "schedstat was asked for: {me:?}");
        assert_eq!(me.io_wait.is_some(), super::super::waits::delayacct_on());
        let churn = snap.churn.expect("a second sample compares with the first");
        assert!(churn.started >= 1, "the child was started between samples");
        assert!(churn.spawners.iter().any(|s| s.pid == std::process::id()), "{churn:?}");
        let forks = snap.vm.and_then(|v| v.forks_ps).expect("/proc/stat has `processes`");
        assert!(forks > 0.0);
    }
}

#[cfg(test)]
mod sweep_tests {
    use super::*;
    #[test]
    fn independent_scans_use_elapsed_time_and_reject_reused_pids() {
        let mut fast = Sweep { interval: Duration::from_millis(500), ..Default::default() };
        let mut slow = Sweep { interval: Duration::from_secs(2), ..Default::default() };
        let t = Instant::now();
        for sweep in [&mut fast, &mut slow] {
            sweep.begin(t, true);
            assert_eq!(sweep.sample(42, Some(7), || Some(12)), Some(12));
            sweep.begin(t + Duration::from_millis(1), true);
            assert_eq!(sweep.sample(42, Some(8), || panic!()), None);
            assert_eq!(sweep.sample(42, None, || panic!()), None);
            assert_eq!(sweep.sample(43, Some(7), || panic!()), None);
            sweep.begin(t + Duration::from_millis(650), true);
        }
        assert_eq!(fast.sample(42, Some(7), || Some(15)), Some(15));
        assert_eq!(slow.sample(42, Some(7), || panic!()), Some(12));
        assert_eq!((fast.age_ms, slow.age_ms), (Some(0), Some(650)));
        slow.begin(t + Duration::from_secs(3), true);
        assert_eq!(slow.sample(42, Some(7), || None), None);
        slow.begin(t + Duration::from_secs(4), true);
        assert_eq!(slow.sample(42, Some(7), || panic!()), None);
    }
}
