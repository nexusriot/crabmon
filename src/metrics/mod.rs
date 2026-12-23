//! The metric layer: plain data types plus a `MetricSource` trait so the whole
//! app can be driven from a fixture in tests instead of the live host.

pub mod backlight;
pub mod bsd;
pub mod cgroup;
pub mod clock;
pub mod command;
pub mod containers;
pub mod control;
pub mod custom;
pub mod deleted;
pub mod diskstats;
pub mod exits;
pub mod fds;
pub mod gpu;
pub mod gpuprocs;
pub mod hardware;
pub mod identity;
pub mod ioprio;
pub mod irq;
pub mod kmsg;
pub mod kstack;
pub mod kstat;
pub mod limits;
pub mod listen;
pub mod loss;
pub mod meminfo;
pub mod mounts;
pub mod netclass;
pub mod netns;
pub mod netstat;
pub mod numa;
pub mod peers;
pub mod periodic;
pub mod power;
pub mod probe;
pub mod procdetail;
pub mod procfs;
pub mod procgroup;
pub mod procnet;
pub mod psi;
pub mod smaps;
pub mod smart;
pub mod soc;
pub mod socgpu;
pub mod sockets;
pub mod storage;
pub mod sysinfo_source;
pub mod timers;
pub mod units;
pub mod waits;

use serde::{Deserialize, Serialize};

pub use crate::fleet::FleetHost;
pub use cgroup::CgroupInfo;
pub use gpu::GpuInfo;
pub use kstat::{CpuModes, VmActivity};
pub use meminfo::MemDetail;
pub use netns::NetNamespace;
pub use netstat::TcpHealth;
pub use power::PowerSample;
pub use procgroup::GroupBy;
pub use psi::PsiSample;
pub use sysinfo_source::SysinfoSource;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HostInfo {
    pub hostname: String,
    pub os: String,
    pub kernel: String,
    pub arch: String,
    pub cpu_brand: String,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub uptime_secs: u64,
    pub boot_time_unix: u64,
    pub load: [f64; 3],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuSample {
    /// Per-core usage, 0..100.
    pub per_core: Vec<f32>,
    /// Per-core frequency in MHz (empty when the platform does not report it).
    pub freq_mhz: Vec<u64>,
}

impl CpuSample {
    pub fn avg(&self) -> f64 {
        if self.per_core.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.per_core.iter().sum();
        (sum as f64 / self.per_core.len() as f64).clamp(0.0, 100.0)
    }

    pub fn max_freq(&self) -> Option<u64> {
        self.freq_mhz.iter().copied().max().filter(|f| *f > 0)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemSample {
    pub total: u64,
    pub used: u64,
    pub available: u64,
    pub swap_total: u64,
    pub swap_used: u64,
    /// The buffers/cache breakdown that a used/total ratio hides.
    pub detail: MemDetail,
}

impl MemSample {
    pub fn ratio(&self) -> f64 {
        ratio(self.used, self.total)
    }
    pub fn swap_ratio(&self) -> f64 {
        ratio(self.swap_used, self.swap_total)
    }
}

/// Whether these rows let a thread be told from a process at all.
///
/// On Linux the sampler reports a task count for real processes and `None` for
/// their threads. Platforms that never report a task count would otherwise have
/// every row taken for a thread, so the distinction only applies where it
/// exists.
pub fn threads_are_distinguishable(procs: &[ProcRow]) -> bool {
    procs.iter().any(|p| p.threads.is_some())
}

/// Drop the thread rows, keeping every process.
///
/// Linux reports each thread as a task of its own, carrying its process's
/// memory, run time and IO. Anything that counts or ranks *processes* — a
/// `proc:` rule, a `--top` limit, the text report — would otherwise count a
/// 40-thread daemon forty times. A no-op where threads cannot be told apart.
pub fn retain_processes(procs: &mut Vec<ProcRow>) {
    if threads_are_distinguishable(procs) {
        procs.retain(|p| p.threads.is_some());
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcRow {
    pub pid: u32,
    pub ppid: Option<u32>,
    pub name: String,
    pub cpu: f32,
    pub mem: u64,
    pub virt: u64,
    /// Single-letter process state: R, S, D, Z, T, I, ?
    pub state: char,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uid: Option<u32>,
    /// Seconds since the process started.
    pub run_time: u64,
    pub start_time_unix: u64,
    /// Linux clock ticks since boot, distinguishing PID reuse within a second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_time_ticks: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    pub read_bps: f64,
    pub write_bps: f64,
    /// Scheduling priority, where the platform exposes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nice: Option<i32>,
    /// Open file descriptors. `None` when the walk is switched off (`[procs]
    /// fds`) or the process belongs to another user, which is not the same as
    /// a process holding none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fds: Option<u32>,
    /// Proportional set size: the process's private pages plus its share of
    /// every page it shares with another. `None` unless `[procs] pss` is on.
    ///
    /// RSS double-counts — a page shared by eight Chromium processes is in
    /// all eight figures — so adding up a tree's RSS can exceed the machine's
    /// memory. PSS adds up to something real.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pss: Option<u64>,
    /// Unique set size: what killing this process would actually free.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uss: Option<u64>,
    /// Anonymous memory this process has pushed to swap. `None` unless
    /// `[procs] pss` is on, since it comes from the same `smaps_rollup`
    /// read. The answer to "who is the swap *for*": the machine's swap gauge
    /// says how much is used, never by what, and RSS excludes it entirely, so
    /// a process can be enormous and nearly invisible in the memory column.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swap: Option<u64>,
    /// TCP bytes received per second, from `ss`. `None` unless `[procs] net`
    /// is on, and `None` for a process `ss` could not see the sockets of.
    /// TCP only, and only sockets that were open for the whole interval or
    /// opened within it; see `metrics::procnet`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_rx_bps: Option<f64>,
    /// TCP bytes sent per second; see `net_rx_bps`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_tx_bps: Option<f64>,
    /// The process's own `RLIMIT_NOFILE` soft limit, which is what `fds` runs
    /// out against — the system-wide total is nowhere near it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fd_limit: Option<u64>,
    /// systemd unit owning the process, e.g. `docker.service`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service: Option<String>,
    /// Short container id, when the process lives in one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// Major page faults per second: pages this process had to wait for disk
    /// or swap to supply. `None` for threads, on the first sample, and off
    /// Linux. Which process the machine's paging is hurting, where `vm`
    /// says only that something is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub major_faults_ps: Option<f64>,
    /// Time spent runnable but queued for a CPU, as a percentage of one
    /// CPU's time, summed over the threads. `None` unless `[procs] wait` is
    /// on, and on the first sample. See `metrics::waits`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_wait: Option<f32>,
    /// Time blocked on block IO, as a percentage of one CPU's time, summed
    /// over the threads. `None` unless the kernel's delay accounting is on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub io_wait: Option<f32>,
    /// Share of the busiest GPU engine this process keeps busy, percent.
    /// `None` unless `[procs] gpu` is on, for processes that cannot be looked
    /// at, and for threads. See `metrics::gpuprocs`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<f32>,
    /// GPU memory this process holds, bytes; see `gpu`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_mem: Option<u64>,
    /// What the container is called, where the runtime's files say —
    /// `postgres`, or `pod/container` under Kubernetes. Display and
    /// filtering only; `container` stays the identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
    /// The network namespace this process is in. Bytes are accounted to a
    /// namespace rather than to a process, so this is what joins a process to
    /// the traffic its container moved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub netns: Option<u64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cmd: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub exe: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cwd: String,
}

impl ProcRow {
    pub fn io_bps(&self) -> f64 {
        self.read_bps + self.write_bps
    }

    /// TCP bytes per second in both directions, where measured.
    pub fn net_bps(&self) -> Option<f64> {
        match (self.net_rx_bps, self.net_tx_bps) {
            (None, None) => None,
            (rx, tx) => Some(rx.unwrap_or(0.0) + tx.unwrap_or(0.0)),
        }
    }

    /// How close the process is to its own descriptor limit, 0..=1.
    ///
    /// The count alone says nothing: 4000 fds is unremarkable for a proxy with
    /// a limit of a million and fatal for a daemon left on the default 1024.
    /// `None` when either half is unknown, so an unreadable limit reads as no
    /// data rather than as headroom.
    /// The memory figure worth adding up: PSS where it was measured, RSS
    /// otherwise.
    ///
    /// Named rather than left to each caller so that "the total" means one
    /// thing everywhere — a per-container sum built from RSS and a panel
    /// built from PSS would disagree by a factor of the sharing.
    pub fn mem_share(&self) -> u64 {
        self.pss.unwrap_or(self.mem)
    }

    /// How much of this process's resident memory is shared with another,
    /// 0..=1. `None` unless PSS was measured.
    ///
    /// The answer to "why does killing this free so much less than its RSS".
    pub fn shared_ratio(&self) -> Option<f64> {
        let uss = self.uss?;
        (self.mem > 0).then(|| 1.0 - ratio(uss, self.mem))
    }

    pub fn fd_ratio(&self) -> Option<f64> {
        match (self.fds, self.fd_limit) {
            (Some(n), Some(limit)) if limit > 0 => Some(ratio(n as u64, limit)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NetIface {
    pub name: String,
    pub rx_bps: f64,
    pub tx_bps: f64,
    pub rx_total: u64,
    pub tx_total: u64,
    pub mac: String,
    pub errors_rx: u64,
    pub errors_tx: u64,
    /// Packets the interface or its driver dropped since boot, from sysfs.
    /// Some background count is normal — frames for protocols nobody is
    /// listening for — and a climbing one is a ring buffer overflowing.
    pub drops_rx: u64,
    pub drops_tx: u64,
    /// True for loopback, bridges, veth pairs, tunnels — excluded from the
    /// aggregate by default so VPN traffic is not counted twice.
    pub virtual_iface: bool,
    /// What the link runs at, in Mbit/s. `None` where that is not known,
    /// which is usual for Wi-Fi and tunnels, and where the link is down.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_mbps: Option<u32>,
}

impl NetIface {
    /// The busier direction as a share of the link's speed, 0..=1. Links are
    /// as fast each way, so the two are not added up.
    pub fn link_share(&self) -> Option<f64> {
        let bits = f64::from(self.speed_mbps.filter(|s| *s > 0)?) * 1e6;
        Some((self.rx_bps.max(self.tx_bps) * 8.0 / bits).clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskRow {
    pub mount: String,
    pub device: String,
    /// Kernel block-device name (`dm-0`, `nvme0n1p3`) once resolved.
    pub kernel_name: String,
    pub fs: String,
    pub kind: String,
    pub removable: bool,
    pub total: u64,
    pub used: u64,
    pub read_bps: f64,
    pub write_bps: f64,
    /// Fraction of the interval the device had IO in flight, 0..=1. This is
    /// what says a device is *saturated*; throughput does not. `None` where
    /// the platform does not publish it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub util: Option<f64>,
    /// Mean request service time in milliseconds, `None` when nothing
    /// completed in the interval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub await_ms: Option<f64>,
    /// Requests the device had outstanding at the moment of the reading.
    pub in_flight: u64,
    /// Inodes can run out long before bytes do.
    pub inodes_total: u64,
    pub inodes_used: u64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub read_only: bool,
    /// It stopped accepting writes, which filesystems do after an error.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub turned_read_only: bool,
    /// Set where the mount no longer answers: how many seconds ago the
    /// figures were true, or how long it has been silent if it never gave any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stale_secs: Option<u64>,
}

impl DiskRow {
    /// What is wrong with the mount itself, as opposed to how full it is.
    pub fn trouble(&self) -> Option<String> {
        if let Some(secs) = self.stale_secs {
            let age = crate::format::human_duration(secs);
            return Some(match self.total {
                0 => format!("not responding for {age}"),
                _ => format!("not responding, figures {age} old"),
            });
        }
        self.turned_read_only.then(|| "turned read-only".to_string())
    }

    pub fn ratio(&self) -> f64 {
        ratio(self.used, self.total)
    }

    pub fn inode_ratio(&self) -> f64 {
        ratio(self.inodes_used, self.inodes_total)
    }

    /// Inode exhaustion is only worth showing when it is worse than the bytes.
    pub fn inodes_are_the_problem(&self) -> bool {
        self.inodes_total > 0 && self.inode_ratio() > self.ratio() + 0.1
    }
}

/// Aggregate over distinct *devices*, not mounts.
///
/// A device carrying several mounts — the ordinary btrfs subvolume layout, and
/// every bind mount — publishes one set of counters that every one of its
/// mounts reports, so summing per mount multiplied the machine's disk
/// throughput by however many subvolumes happened to be mounted.
fn per_device<'a, T: 'a>(disks: &'a [DiskRow], pick: impl Fn(&'a DiskRow) -> Option<T>) -> Vec<T> {
    let mut seen = std::collections::HashSet::new();
    disks
        .iter()
        .filter(|d| {
            // An unresolved device has no counters to double-count, but it also
            // has no key to deduplicate on; fall back to the mount so two of
            // them are not collapsed into one.
            let key = if d.kernel_name.is_empty() { &d.mount } else { &d.kernel_name };
            seen.insert(key.as_str())
        })
        .filter_map(pick)
        .collect()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Sensor {
    pub label: String,
    pub temp: f32,
    pub critical: Option<f32>,
}

impl Sensor {
    /// Grouping key: the driver prefix, e.g. `coretemp Core 8` → `coretemp`.
    pub fn group(&self) -> &str {
        self.label.split_whitespace().next().unwrap_or(&self.label)
    }
}

/// One row of the sensor panel once per-core readings are collapsed.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorGroup {
    pub label: String,
    pub max_temp: f32,
    pub avg_temp: f32,
    pub critical: Option<f32>,
    pub count: usize,
}

/// Collapse `coretemp Core 0..N` style floods into one row per driver.
pub fn group_sensors(sensors: &[Sensor]) -> Vec<SensorGroup> {
    let mut order: Vec<String> = Vec::new();
    let mut acc: std::collections::HashMap<String, Vec<&Sensor>> = std::collections::HashMap::new();
    for s in sensors {
        let key = s.group().to_string();
        if !acc.contains_key(&key) {
            order.push(key.clone());
        }
        acc.entry(key).or_default().push(s);
    }
    let mut out: Vec<SensorGroup> = order
        .into_iter()
        .map(|key| {
            let members = &acc[&key];
            let max_temp = members.iter().map(|s| s.temp).fold(f32::MIN, f32::max);
            let sum: f32 = members.iter().map(|s| s.temp).sum();
            let critical = members.iter().filter_map(|s| s.critical).fold(None, |acc, c| {
                Some(match acc {
                    Some(a) => f32::min(a, c),
                    None => c,
                })
            });
            SensorGroup {
                label: key,
                max_temp,
                avg_temp: sum / members.len() as f32,
                critical,
                count: members.len(),
            }
        })
        .collect();
    out.sort_by(|a, b| b.max_temp.partial_cmp(&a.max_temp).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Cheap to pass between the SSH reader, sampler, fleet and UI. A consumer
/// editing a frame (for example to annotate it) gets a private copy.
#[derive(Clone, Debug, Default)]
pub struct SharedSnapshot(std::sync::Arc<Snapshot>);

impl From<Snapshot> for SharedSnapshot {
    fn from(snap: Snapshot) -> Self {
        Self(std::sync::Arc::new(snap))
    }
}

impl std::ops::Deref for SharedSnapshot {
    type Target = Snapshot;
    fn deref(&self) -> &Snapshot {
        &self.0
    }
}

impl std::ops::DerefMut for SharedSnapshot {
    fn deref_mut(&mut self) -> &mut Snapshot {
        std::sync::Arc::make_mut(&mut self.0)
    }
}

impl SharedSnapshot {
    pub fn into_owned(self) -> Snapshot {
        std::sync::Arc::unwrap_or_clone(self.0)
    }
}

/// One complete poll of the host. The UI renders only from this.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    /// Age at sample time. Zero means measured on this tick. Legacy frames
    /// omit these fields and keep their original every-tick semantics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fds_age_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pss_age_ms: Option<u64>,
    pub host: HostInfo,
    pub cpu: CpuSample,
    pub mem: MemSample,
    pub cgroup: Option<CgroupInfo>,
    pub procs: Vec<ProcRow>,
    pub nets: Vec<NetIface>,
    pub disks: Vec<DiskRow>,
    pub sensors: Vec<Sensor>,
    pub gpus: Vec<GpuInfo>,
    pub psi: PsiSample,
    pub power: PowerSample,
    /// Per-network-namespace throughput: one row per container, plus the
    /// host's own namespace, flagged.
    pub netns: Vec<NetNamespace>,
    /// Per-container and per-unit accounting, read from each cgroup's own
    /// files rather than summed from its processes — which is the only way
    /// to know what a group is *allowed*.
    pub cgroups: Vec<cgroup::CgroupStat>,
    /// Kernel events worth waking someone for — OOM kills, crashes, IO
    /// errors — newest last. Empty where `/dev/kmsg` cannot be read, which
    /// `kernel_unreadable` tells apart from a quiet machine.
    pub kernel: Vec<kmsg::KernelEvent>,
    /// Why the kernel log is not being read, when it is not.
    pub kernel_unreadable: Option<String>,
    /// Where the CPU time went — user, system, iowait, steal and the rest —
    /// from `/proc/stat`. `None` off Linux, on the first sample of a source
    /// with nothing to subtract, and in recordings that predate it.
    pub cpu_time: Option<CpuModes>,
    /// Swap traffic and major faults from `/proc/vmstat`: how hard memory is
    /// paging, which swap *usage* cannot say.
    pub vm: Option<VmActivity>,
    /// Retransmits, listen-queue drops, resets and connection states for
    /// crabmon's own network namespace — what throughput cannot show.
    pub tcp: Option<TcpHealth>,
    /// Hardware and soft interrupts per second, per CPU, and the busiest
    /// sources with the CPU each lands on. `None` off Linux, on a first
    /// sample, and in recordings that predate it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub irq: Option<irq::IrqSample>,
    /// md arrays, ZFS pools and btrfs filesystems, worst first. Empty on a
    /// machine with none, which is most of them.
    pub storage: Vec<storage::StorageArray>,
    /// Why `[smart]` produced no disks, when it is on and could read none —
    /// so a machine whose disks crabmon may not open does not read as one
    /// with healthy disks. `None` when SMART is off or something was read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smart_unreadable: Option<String>,
    /// systemd services that have failed, are restarting, or have restarted:
    /// worst first. Empty where systemd is not running or not readable,
    /// which `units_unreadable` tells apart from a healthy machine.
    pub units: Vec<units::UnitHealth>,
    /// A frame without this field — from a crabmon that predates unit
    /// watching, over `--remote` or in a recording — reads as "not
    /// reported", not as a machine with no failed services.
    #[serde(default = "units::not_reported")]
    pub units_unreadable: Option<String>,
    /// Processes started and gone since the last sample, and by whom. `None`
    /// on a first sample and from sources that predate it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub churn: Option<waits::Churn>,
    /// Every process that exited over the last minute, by command, from the
    /// kernel's per-exit accounting: the short-lived ones no sample sees.
    /// `None` where that cannot be read, which `exits_unavailable` says why.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exits: Option<exits::ExitSample>,
    /// Why there are no exits: not root, a container, not Linux, or switched
    /// off. `None` with `exits` also `None` is a source that predates them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exits_unavailable: Option<String>,
    /// Space held by deleted files still in use, from the last scan. `None`
    /// off Linux, where it is switched off, and until a first scan is done.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deleted: Option<deleted::DeletedSample>,
    /// Whether the machine's clock is being kept, and by what.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock: Option<clock::ClockSample>,
    /// Memory and CPU per NUMA node; empty on a machine with one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub numa: Vec<numa::NumaNode>,
    /// Open files, processes and threads against the kernel's own ceilings.
    /// `None` off Linux and in frames that predate it, as with those below.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<limits::SystemLimits>,
    /// Listening sockets, fullest queue first. `None` until first read and
    /// where `ss` is missing or `[listen]` is off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listeners: Option<Vec<listen::Listener>>,
    /// Packets lost outside TCP.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss: Option<loss::PacketLoss>,
    /// Memory errors, CPU throttling and fans, where the machine reports any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<hardware::Hardware>,
    /// systemd timers that are late. `None` where they are not watched, which
    /// is not the same as all being on time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub late_timers: Option<Vec<timers::LateTimer>>,
    /// What the commands of `[[metric]]` last said.
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "command::at_most::<_, _, { custom::MAX_METRICS }>"
    )]
    pub custom: Vec<custom::CustomMetric>,
    /// How the services of `[[probe]]` last answered.
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "command::at_most::<_, _, { probe::MAX_PROBES }>"
    )]
    pub probes: Vec<probe::Probe>,
    /// Notes taken in this sample — from `N`, or `--annotate` on this
    /// machine. Each note is in one frame only.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<crate::notes::Note>,
    /// Set where processes were left out because nobody was looking at them:
    /// a fleet host's summary, or the matches of a search. Without it an
    /// empty process list would read as a machine running nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial: Option<crate::link::Partial>,
    pub taken_at_unix: u64,
}

impl Snapshot {
    /// Copy host data with a selected process table. Avoid cloning thousands
    /// of discarded command lines and retaining their row capacity in a ring.
    pub(crate) fn with_procs(&self, procs: Vec<ProcRow>) -> Self {
        Self {
            fds_age_ms: self.fds_age_ms,
            pss_age_ms: self.pss_age_ms,
            host: self.host.clone(),
            cpu: self.cpu.clone(),
            mem: self.mem.clone(),
            cgroup: self.cgroup.clone(),
            procs,
            nets: self.nets.clone(),
            disks: self.disks.clone(),
            sensors: self.sensors.clone(),
            gpus: self.gpus.clone(),
            psi: self.psi,
            power: self.power.clone(),
            netns: self.netns.clone(),
            cgroups: self.cgroups.clone(),
            kernel: self.kernel.clone(),
            kernel_unreadable: self.kernel_unreadable.clone(),
            cpu_time: self.cpu_time,
            vm: self.vm,
            tcp: self.tcp,
            irq: self.irq.clone(),
            storage: self.storage.clone(),
            smart_unreadable: self.smart_unreadable.clone(),
            units: self.units.clone(),
            units_unreadable: self.units_unreadable.clone(),
            churn: self.churn.clone(),
            exits: self.exits.clone(),
            exits_unavailable: self.exits_unavailable.clone(),
            deleted: self.deleted.clone(),
            clock: self.clock.clone(),
            numa: self.numa.clone(),
            limits: self.limits,
            listeners: self.listeners.clone(),
            loss: self.loss,
            hardware: self.hardware.clone(),
            late_timers: self.late_timers.clone(),
            custom: self.custom.clone(),
            probes: self.probes.clone(),
            notes: self.notes.clone(),
            partial: self.partial.clone(),
            taken_at_unix: self.taken_at_unix,
        }
    }

    /// Take on the notes of a frame this one replaces unseen.
    ///
    /// Sources that sample on another thread, or read a stream, keep only
    /// the newest frame when several arrive between two looks. Everything
    /// else a frame carries is restated by the next one — the kernel ring,
    /// unit state, counters — but a note is in exactly one frame, so a
    /// frame skipped took its note with it. Found over `--remote` on a VPS,
    /// where a note written on the far end reached the viewer's recording
    /// only when the timing happened to line up.
    pub fn absorb_notes(&mut self, skipped: &mut Snapshot) {
        if skipped.notes.is_empty() {
            return;
        }
        let mut notes = std::mem::take(&mut skipped.notes);
        notes.append(&mut self.notes);
        self.notes = notes;
    }

    /// Processes rather than tasks: on Linux the sampler reports every thread
    /// as a row of its own, and a real process is the row with a task count.
    /// Where nothing reports one, every row is a process. A fleet's PROCS
    /// column and `--diff` counted threads — 286 "processes" on a VPS running
    /// 138, and a crabmon thread "started" in a diff. Found on a real host.
    pub fn processes(&self) -> impl Iterator<Item = &ProcRow> {
        let distinguishable = self.procs.iter().any(|p| p.threads.is_some());
        self.procs.iter().filter(move |p| !distinguishable || p.threads.is_some())
    }

    /// How many processes there are, also where they were not all sent.
    pub fn process_count(&self) -> usize {
        self.partial.as_ref().map_or_else(|| self.processes().count(), |p| p.processes)
    }

    /// A unit's health by its id, `nginx.service`.
    pub fn unit(&self, name: &str) -> Option<&units::UnitHealth> {
        self.units.iter().find(|u| u.name == name)
    }

    /// How many units are in a state, for the header and the exporter.
    pub fn units_in(&self, state: units::UnitState) -> usize {
        self.units.iter().filter(|u| u.state == state).count()
    }

    /// A group's own accounting, by container id or unit name.
    pub fn cgroup_named(&self, name: &str) -> Option<&cgroup::CgroupStat> {
        self.cgroups.iter().find(|c| c.is_named(name))
    }

    /// The newest kernel event of a kind, which is what a panel row and an
    /// alert message both want.
    pub fn newest_kernel_event(&self, kind: kmsg::EventKind) -> Option<&kmsg::KernelEvent> {
        self.kernel.iter().rev().find(|e| e.kind == kind)
    }

    /// How many kernel events of a kind this sample carries.
    pub fn kernel_count(&self, kind: kmsg::EventKind) -> usize {
        self.kernel.iter().filter(|e| e.kind == kind).count()
    }

    /// Aggregate network rate, optionally counting virtual interfaces.
    pub fn net_totals(&self, include_virtual: bool) -> (f64, f64) {
        self.nets
            .iter()
            .filter(|n| include_virtual || !n.virtual_iface)
            .fold((0.0, 0.0), |(rx, tx), n| (rx + n.rx_bps, tx + n.tx_bps))
    }

    pub fn disk_io_totals(&self) -> (f64, f64) {
        per_device(&self.disks, |d| Some((d.read_bps, d.write_bps)))
            .into_iter()
            .fold((0.0, 0.0), |(r, w), (dr, dw)| (r + dr, w + dw))
    }

    /// Traffic for a set of namespaces, counted once each.
    ///
    /// Every process in a container reports its namespace's counters, so a
    /// caller holding a group's processes has the same namespace several
    /// times over; summing as given would multiply the container's traffic by
    /// however many processes it happens to run.
    pub fn netns_totals(&self, ids: &std::collections::HashSet<u64>) -> (f64, f64) {
        self.netns
            .iter()
            .filter(|n| ids.contains(&n.id))
            .fold((0.0, 0.0), |(rx, tx), n| (rx + n.rx_bps, tx + n.tx_bps))
    }

    /// The busiest device's utilisation, which is the figure an aggregate
    /// cannot carry: two disks at 100% and 0% are not a machine at 50%.
    pub fn disk_util_max(&self) -> Option<f64> {
        per_device(&self.disks, |d| d.util)
            .into_iter()
            .fold(None, |acc: Option<f64>, u| Some(acc.map_or(u, |a| a.max(u))))
    }
}

/// Anything that can produce a `Snapshot`. Implemented by `SysinfoSource` for
/// the real host, `ReplaySource` for a recording, `RemoteSource` for another
/// machine, and by fixtures in the test-suite.
pub trait MetricSource {
    /// Sources that retain the last good measurement can share it with readers.
    fn shared_snapshot(&mut self, dt: std::time::Duration) -> SharedSnapshot {
        self.snapshot(dt).into()
    }

    /// Losses since the sampler's previous poll, before worker coalescing.
    fn take_losses(&mut self) -> crate::health::Losses {
        Default::default()
    }

    fn snapshot(&mut self, dt: std::time::Duration) -> Snapshot;

    /// `(position, length)` for sources backed by a finite timeline. Live
    /// sources return `None`, which is what makes the scrub keys inert for them.
    fn timeline(&self) -> Option<(usize, usize)> {
        None
    }

    /// When each frame of a recording was taken.
    fn frame_times(&self) -> Option<&[u64]> {
        None
    }

    /// Jump to a position on the timeline. A no-op for live sources.
    fn seek(&mut self, _position: usize) {}

    /// Read the current frame *without* advancing. Scrubbing needs this:
    /// calling `snapshot` after a `seek` would step past the frame just sought.
    /// Live sources have nothing to peek at.
    fn peek(&self) -> Option<Snapshot> {
        None
    }

    /// A one-line description for the status bar, e.g. the recording's path.
    fn label(&self) -> Option<String> {
        None
    }

    /// The switch that says whether thread rows are wanted, for sources that
    /// can skip sampling them. `None` for every source but this host's: a
    /// recording has what it has, and another host decides for itself.
    fn threads_switch(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        None
    }

    /// How long the parts of a sample take, for sources that take them here.
    fn timings(&self) -> Option<std::sync::Arc<crate::health::Timings>> {
        None
    }

    /// What to ask of a far end that takes requests, and what it has said of
    /// itself. `None` for every source that is not another crabmon.
    fn demand(&self) -> Option<crate::link::Demand> {
        None
    }

    /// What a fleet is to send of the hosts nobody has opened: everything, if
    /// `everything` is needed of each; else what a search matches, or no
    /// processes at all.
    fn ask_fleet(&mut self, _everything: bool, _search: Option<&str>) {}

    /// A short description of why this source cannot currently sample, or
    /// `None` when it can.
    ///
    /// `label` already says this for the status line, but as prose with the
    /// problem embedded in it. The fleet view needs the question answered
    /// rather than parsed: a row has to know whether to draw numbers or an
    /// explanation, and matching on the word "UNREACHABLE" inside a sentence
    /// is not a way to find out.
    fn error(&self) -> Option<String> {
        None
    }

    /// The hosts this source covers, for the fleet view. A source that
    /// monitors one machine returns an empty list, which is what keeps the
    /// fleet layout out of everyone else's way.
    fn fleet(&self) -> Vec<FleetHost> {
        Vec::new()
    }

    /// The target name of host `index`, without the frames `fleet` copies.
    /// Asked for several times per drawn frame, so a source that holds many
    /// hosts should answer it from the name alone.
    fn host_target(&self, index: usize) -> Option<String> {
        self.fleet().into_iter().nth(index).map(|h| h.target)
    }

    /// Make `index` the host that `snapshot` returns. A no-op for a source
    /// covering one machine.
    fn select_host(&mut self, _index: usize) {}

    /// Which host `snapshot` is currently returning.
    fn selected_host(&self) -> usize {
        0
    }

    /// Whether the frames this source hands back describe *this* machine.
    ///
    /// Everything crabmon does beyond drawing — signalling, renicing, setting
    /// affinity, reading a process's sockets, open files and listening ports —
    /// acts on the local host by PID. Under `--remote` or `--replay` the PIDs
    /// on screen belong to another machine, or to one as it was an hour ago,
    /// and a local PID that happens to match is an unrelated process. The
    /// answer has to come from the source, because nothing in a `Snapshot`
    /// says where it was taken.
    fn is_local(&self) -> bool {
        true
    }

    /// Identifies the frame `snapshot` last returned, for sources that sample
    /// asynchronously and hand the same frame out more than once.
    ///
    /// `None` — the default, and what every in-process source returns — means
    /// every call produces a genuinely new sample. `App` uses this to avoid
    /// recording one sample into the history several times while a slow source
    /// is still working on the next.
    fn frame_id(&self) -> Option<u64> {
        None
    }
}

pub fn ratio(used: u64, total: u64) -> f64 {
    if total == 0 { 0.0 } else { (used as f64 / total as f64).clamp(0.0, 1.0) }
}

/// Rate of a monotonic counter, guarding against counter resets and dt == 0.
pub fn rate(prev: u64, cur: u64, secs: f64) -> f64 {
    if secs <= 0.0 || cur < prev {
        return 0.0;
    }
    (cur - prev) as f64 / secs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn averages_and_ratios_survive_empty_inputs() {
        assert_eq!(CpuSample::default().avg(), 0.0);
        assert_eq!(MemSample::default().ratio(), 0.0);
        assert_eq!(ratio(5, 0), 0.0);
        assert_eq!(ratio(50, 100), 0.5);
        // Used > total (cgroup edge case) must not overflow the gauge.
        assert_eq!(ratio(200, 100), 1.0);
    }

    #[test]
    fn rate_ignores_counter_resets_and_zero_intervals() {
        assert_eq!(rate(100, 200, 1.0), 100.0);
        assert_eq!(rate(200, 100, 1.0), 0.0, "counter reset must not go negative");
        assert_eq!(rate(0, 100, 0.0), 0.0);
    }

    #[test]
    fn sensor_grouping_collapses_per_core_floods() {
        let sensors: Vec<Sensor> = (0..20)
            .map(|i| Sensor {
                label: format!("coretemp Core {i}"),
                temp: 50.0 + i as f32,
                critical: Some(110.0),
            })
            .chain([Sensor {
                label: "nvme Composite x temp1".into(),
                temp: 39.0,
                critical: Some(84.0),
            }])
            .chain([Sensor { label: "acpitz temp1".into(), temp: 66.0, critical: None }])
            .collect();

        let groups = group_sensors(&sensors);
        assert_eq!(groups.len(), 3, "one row per driver");
        assert_eq!(groups[0].label, "coretemp");
        assert_eq!(groups[0].count, 20);
        assert_eq!(groups[0].max_temp, 69.0);
        // acpitz (66) must still be visible above nvme (39) — the old flat list
        // pushed both off the panel entirely.
        assert_eq!(groups[1].label, "acpitz");
        assert_eq!(groups[2].label, "nvme");
        assert_eq!(groups[2].critical, Some(84.0));
    }

    #[test]
    fn a_swapless_machine_reports_no_swap_pressure_rather_than_dividing_by_zero() {
        let mem = MemSample { total: 16_000_000_000, used: 8_000_000_000, ..Default::default() };
        assert_eq!(mem.swap_ratio(), 0.0);
        assert_eq!(mem.ratio(), 0.5);
    }

    #[test]
    fn the_clock_readout_is_absent_rather_than_zero_when_the_platform_hides_it() {
        // sysinfo reports 0 MHz per core on platforms with no cpufreq; a header
        // that prints "0 MHz" looks like a stalled CPU rather than no data.
        assert_eq!(CpuSample { freq_mhz: vec![0, 0, 0], ..Default::default() }.max_freq(), None);
        assert_eq!(CpuSample::default().max_freq(), None);
        assert_eq!(
            CpuSample { freq_mhz: vec![800, 3800, 2400], ..Default::default() }.max_freq(),
            Some(3800),
        );
    }

    #[test]
    fn a_process_io_rate_is_the_two_directions_added_together() {
        let p = ProcRow { read_bps: 1024.0, write_bps: 2048.0, ..Default::default() };
        assert_eq!(p.io_bps(), 3072.0);
        assert_eq!(ProcRow::default().io_bps(), 0.0);
    }

    #[test]
    fn inode_exhaustion_is_only_flagged_when_it_is_worse_than_the_bytes() {
        // The failure mode a bytes-only gauge hides: 12% full, 99% of inodes
        // gone. `df` says there is room; the next write still fails.
        let starved = DiskRow {
            total: 100_000_000_000,
            used: 12_000_000_000,
            inodes_total: 65_536,
            inodes_used: 64_900,
            ..Default::default()
        };
        assert!(starved.inodes_are_the_problem());
        assert!(starved.inode_ratio() > starved.ratio());

        // A disk whose inodes track its bytes has nothing extra to say.
        let ordinary = DiskRow {
            total: 100,
            used: 50,
            inodes_total: 100,
            inodes_used: 52,
            ..Default::default()
        };
        assert!(!ordinary.inodes_are_the_problem(), "within the 10-point margin");

        // Filesystems that do not have inodes at all (FAT, and every mount on
        // Windows) must not be reported as starved of them.
        let inodeless = DiskRow { total: 100, used: 99, ..Default::default() };
        assert_eq!(inodeless.inode_ratio(), 0.0);
        assert!(!inodeless.inodes_are_the_problem());
    }

    #[test]
    fn aggregate_disk_io_adds_every_device() {
        let snap = Snapshot {
            disks: vec![
                DiskRow {
                    mount: "/".into(),
                    kernel_name: "dm-0".into(),
                    read_bps: 2048.0,
                    write_bps: 1_048_576.0,
                    ..Default::default()
                },
                DiskRow {
                    mount: "/boot".into(),
                    kernel_name: "nvme0n1p1".into(),
                    read_bps: 1024.0,
                    write_bps: 0.0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(snap.disk_io_totals(), (3072.0, 1_048_576.0));
        assert_eq!(Snapshot::default().disk_io_totals(), (0.0, 0.0));
    }

    #[test]
    fn one_device_carrying_several_mounts_is_counted_once() {
        // The ordinary btrfs subvolume layout, and every bind mount: one set
        // of kernel counters, reported by each mount that sits on it. Summing
        // per mount multiplied the machine's whole disk throughput by however
        // many subvolumes happened to be mounted.
        let subvol = |mount: &str| DiskRow {
            mount: mount.into(),
            kernel_name: "nvme0n1p2".into(),
            read_bps: 10_000.0,
            write_bps: 4_000.0,
            util: Some(0.5),
            ..Default::default()
        };
        let snap = Snapshot {
            disks: vec![subvol("/"), subvol("/home"), subvol("/var/log"), subvol("/.snapshots")],
            ..Default::default()
        };
        assert_eq!(snap.disk_io_totals(), (10_000.0, 4_000.0), "one device, read once");
        assert_eq!(snap.disk_util_max(), Some(0.5));
    }

    #[test]
    fn devices_with_no_resolved_kernel_name_are_still_counted_separately() {
        // Network filesystems and tmpfs have no block device to deduplicate
        // on. Collapsing them all onto the empty key would report one of them.
        let unresolved = |mount: &str, r: f64| DiskRow {
            mount: mount.into(),
            read_bps: r,
            ..Default::default()
        };
        let snap = Snapshot {
            disks: vec![unresolved("/mnt/nfs", 100.0), unresolved("/run", 25.0)],
            ..Default::default()
        };
        assert_eq!(snap.disk_io_totals().0, 125.0);
    }

    #[test]
    fn the_busiest_device_is_reported_rather_than_an_average_of_all_of_them() {
        // Two disks, one pinned and one idle, is not a machine at 50%: the
        // pinned one is still the bottleneck for whatever is waiting on it.
        let snap = Snapshot {
            disks: vec![
                DiskRow {
                    mount: "/".into(),
                    kernel_name: "sda".into(),
                    util: Some(1.0),
                    ..Default::default()
                },
                DiskRow {
                    mount: "/data".into(),
                    kernel_name: "sdb".into(),
                    util: Some(0.0),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(snap.disk_util_max(), Some(1.0));
        // A platform that publishes no utilisation says so, rather than 0%.
        assert_eq!(Snapshot::default().disk_util_max(), None);
    }

    #[test]
    fn aggregate_network_excludes_virtual_interfaces_by_default() {
        let snap = Snapshot {
            nets: vec![
                NetIface {
                    name: "wlp67s0".into(),
                    rx_bps: 1000.0,
                    tx_bps: 100.0,
                    ..Default::default()
                },
                NetIface {
                    name: "lo".into(),
                    rx_bps: 9000.0,
                    tx_bps: 9000.0,
                    virtual_iface: true,
                    ..Default::default()
                },
                NetIface {
                    name: "wg0".into(),
                    rx_bps: 900.0,
                    tx_bps: 90.0,
                    virtual_iface: true,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(snap.net_totals(false), (1000.0, 100.0));
        assert_eq!(snap.net_totals(true), (10900.0, 9190.0));
    }

    #[test]
    fn a_replaced_frame_passes_its_notes_on_in_order() {
        let note = |t: &str| crate::notes::Note { at_unix: 1, text: t.into() };
        let mut skipped = Snapshot { notes: vec![note("first")], ..Default::default() };
        let mut newer = Snapshot { notes: vec![note("second")], ..Default::default() };
        newer.absorb_notes(&mut skipped);
        assert_eq!(
            newer.notes.iter().map(|n| n.text.as_str()).collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert!(skipped.notes.is_empty(), "moved, not copied");
        newer.absorb_notes(&mut skipped);
        assert_eq!(newer.notes.len(), 2);
    }
}
