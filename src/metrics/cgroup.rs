//! cgroup v2/v1 awareness. Inside a container the host's totals say nothing
//! about what this process may use, so when a limit exists crabmon shows the
//! cgroup's own usage and quota in a panel of their own.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CgroupInfo {
    /// The cgroup path from `/proc/self/cgroup`.
    pub path: String,
    pub containerized: bool,
    pub mem_current: Option<u64>,
    /// `None` when the cgroup is unlimited (`max`).
    pub mem_max: Option<u64>,
    /// Effective CPU allowance in cores, e.g. `1.5` for `150000 100000`.
    pub cpu_quota_cores: Option<f64>,
}

impl CgroupInfo {
    pub fn mem_ratio(&self) -> Option<f64> {
        match (self.mem_current, self.mem_max) {
            (Some(c), Some(m)) if m > 0 => Some((c as f64 / m as f64).clamp(0.0, 1.0)),
            _ => None,
        }
    }

    /// Worth showing a panel for? A limitless root cgroup is just noise.
    pub fn is_interesting(&self) -> bool {
        self.containerized || self.mem_max.is_some() || self.cpu_quota_cores.is_some()
    }
}

/// Parse the unified (`0::/path`) or legacy (`N:ctrl:/path`) cgroup file.
pub fn parse_proc_cgroup(content: &str) -> Option<String> {
    let mut legacy = None;
    for line in content.lines() {
        let parts: Vec<&str> = line.splitn(3, ':').collect();
        if parts.len() != 3 {
            continue;
        }
        if parts[0] == "0" && parts[1].is_empty() {
            return Some(parts[2].to_string());
        }
        if parts[1].split(',').any(|c| c == "memory") {
            legacy = Some(parts[2].to_string());
        }
    }
    legacy
}

/// `max` means unlimited; anything else is a byte count.
pub fn parse_mem_max(content: &str) -> Option<u64> {
    let t = content.trim();
    if t == "max" {
        return None;
    }
    let v = t.parse::<u64>().ok()?;
    // cgroup v1 signals "unlimited" with a huge sentinel rather than `max`.
    if v >= u64::MAX / 4096 { None } else { Some(v) }
}

/// `"150000 100000"` → 1.5 cores; `"max 100000"` → unlimited.
pub fn parse_cpu_max(content: &str) -> Option<f64> {
    let mut it = content.split_whitespace();
    let quota = it.next()?;
    let period: f64 = it.next().unwrap_or("100000").parse().ok()?;
    if quota == "max" || period <= 0.0 {
        return None;
    }
    let quota: f64 = quota.parse().ok()?;
    Some(quota / period)
}

pub fn looks_containerized(cgroup_path: &str, dockerenv_exists: bool) -> bool {
    dockerenv_exists
        || ["/docker/", "/docker-", "kubepods", "/lxc/", "containerd", "/podman", "libpod"]
            .iter()
            .any(|m| cgroup_path.contains(m))
}

/// One cgroup's own accounting, as the kernel keeps it.
///
/// Summing per-process figures is the only way crabmon could describe a
/// container before this, and it is wrong in both directions: it misses
/// kernel memory, page cache and anything charged to the group rather than
/// to a task, it misses processes that came and went between samples, and —
/// the part that matters most — it cannot see the *limit*, so "this
/// container is at 94% of what it is allowed" was not expressible at all.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CgroupStat {
    /// The cgroup path, which is also its identity across samples.
    pub path: String,
    /// What to call it: a container id or a systemd unit.
    pub name: String,
    /// True when the name came from a container id rather than a unit.
    pub container: bool,
    pub mem_current: Option<u64>,
    /// `None` when unlimited.
    pub mem_max: Option<u64>,
    /// CPU used over the sampling interval, in cores.
    pub cpu_cores: Option<f64>,
    /// `None` when unlimited.
    pub cpu_quota_cores: Option<f64>,
    /// What the container is called — `postgres`, `web/nginx` — when the
    /// runtime's own files say. `name` stays the id, which is the identity.
    pub container_name: Option<String>,
    /// Share of CPU-quota periods in the last interval in which the group ran
    /// out of quota and was made to wait, 0..=1. `None` without a quota, or
    /// when no period elapsed.
    ///
    /// The figure average usage hides: a container using 40% of its quota on
    /// average can still be throttled in a third of its periods, because the
    /// quota is enforced per 100 ms, and every throttled period is latency.
    pub throttled_ratio: Option<f64>,
    /// OOM kills inside the group over its lifetime, from `memory.events`.
    /// The host can be fine while a container is killed at its own limit.
    pub oom_kills: Option<u64>,
    /// Processes and threads in the group, where it has a limit on them, and
    /// that limit. A container out of PIDs cannot fork, on a host with
    /// millions to spare.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pids: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pids_max: Option<u64>,
    /// How much of `mem_current` the kernel can take back when the group
    /// needs it: file cache and reclaimable slab. A group at its limit that
    /// is mostly this is using memory well; one that is not is about to be
    /// killed. Read only for groups with a memory limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_reclaimable: Option<u64>,
    /// Times a second the group was held back for going over `memory.high`,
    /// which slows it down instead of killing it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_high_ps: Option<f64>,
    /// Bytes read from and written to disks, per second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub io_read_bps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub io_write_bps: Option<f64>,
    /// The group's own pressure stall, from its `*.pressure` files.
    pub psi: crate::metrics::psi::PsiSample,
}

/// The cumulative counters a group's rates are computed from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CgroupCounters {
    pub usage_usec: Option<u64>,
    pub nr_periods: Option<u64>,
    pub nr_throttled: Option<u64>,
    pub mem_high: Option<u64>,
    pub io_read: Option<u64>,
    pub io_write: Option<u64>,
}

impl CgroupStat {
    /// What to call the group on screen: the container's name where it is
    /// known, otherwise the id or unit.
    pub fn label(&self) -> &str {
        self.container_name.as_deref().unwrap_or(&self.name)
    }

    /// Whether `name` refers to this group, by id, unit or container name.
    pub fn is_named(&self, name: &str) -> bool {
        self.name == name || self.container_name.as_deref() == Some(name)
    }

    /// How close the group is to its own memory limit, 0..=1. `None` when it
    /// has no limit, which is not the same as having room.
    pub fn mem_ratio(&self) -> Option<f64> {
        match (self.mem_current, self.mem_max) {
            (Some(c), Some(m)) if m > 0 => Some((c as f64 / m as f64).clamp(0.0, 1.0)),
            _ => None,
        }
    }

    /// The same, not counting what the kernel can take back.
    pub fn mem_pinned_ratio(&self) -> Option<f64> {
        let (used, max) = (self.mem_current?, self.mem_max.filter(|m| *m > 0)?);
        let pinned = used.saturating_sub(self.mem_reclaimable?);
        Some((pinned as f64 / max as f64).clamp(0.0, 1.0))
    }

    /// How close the group is to its limit on processes and threads, 0..=1.
    pub fn pids_ratio(&self) -> Option<f64> {
        let max = self.pids_max.filter(|m| *m > 0)?;
        Some((self.pids? as f64 / max as f64).clamp(0.0, 1.0))
    }

    /// How close it is to its CPU quota, 0..=1.
    pub fn cpu_ratio(&self) -> Option<f64> {
        match (self.cpu_cores, self.cpu_quota_cores) {
            (Some(c), Some(q)) if q > 0.0 => Some((c / q).clamp(0.0, 1.0)),
            _ => None,
        }
    }

    /// Worth a row: something is limited, or something is being used.
    pub fn is_interesting(&self) -> bool {
        self.mem_max.is_some() || self.cpu_quota_cores.is_some() || self.mem_current.is_some()
    }
}

/// One `key value` line out of a flat-keyed cgroup file such as `cpu.stat`
/// or `memory.events`.
pub fn flat_key(content: &str, key: &str) -> Option<u64> {
    content.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok())?
    })
}

/// `usage_usec 1234567` out of `cpu.stat`.
pub fn parse_cpu_usage_usec(content: &str) -> Option<u64> {
    flat_key(content, "usage_usec")
}

/// The counters `cpu.stat` carries. `nr_periods` and `nr_throttled` are only
/// there when the cpu controller is enabled for the group.
pub fn parse_cpu_counters(content: &str) -> CgroupCounters {
    CgroupCounters {
        usage_usec: flat_key(content, "usage_usec"),
        nr_periods: flat_key(content, "nr_periods"),
        nr_throttled: flat_key(content, "nr_throttled"),
        ..Default::default()
    }
}

/// Throttled periods as a share of the periods that elapsed between two
/// readings. `None` when no period elapsed — an idle group, or one with no
/// quota, whose period counter never moves — rather than a meaningless 0/0.
pub fn throttled_ratio(prev: &CgroupCounters, cur: &CgroupCounters) -> Option<f64> {
    let periods = cur.nr_periods?.checked_sub(prev.nr_periods?)?;
    let throttled = cur.nr_throttled?.checked_sub(prev.nr_throttled?)?;
    (periods > 0).then(|| (throttled as f64 / periods as f64).clamp(0.0, 1.0))
}

/// What of a group's memory can be taken back, from `memory.stat`. Memory
/// shared through tmpfs is counted under `file` and has nowhere to go.
pub fn parse_reclaimable(content: &str) -> Option<u64> {
    let file = flat_key(content, "file")?;
    let shmem = flat_key(content, "shmem").unwrap_or(0);
    Some(file.saturating_sub(shmem) + flat_key(content, "slab_reclaimable").unwrap_or(0))
}

/// Total bytes read and written, from `io.stat`.
///
/// A write to LVM is charged to the logical volume and again to the disk
/// under it, so `stacked` majors are left out unless there is nothing else.
pub fn parse_io_stat(content: &str, stacked: &[u32]) -> (u64, u64) {
    let (mut real, mut all, mut any_real) = ((0, 0), (0, 0), false);
    for line in content.lines() {
        let Some((device, rest)) = line.split_once(' ') else { continue };
        let Some(major) = device.split(':').next().and_then(|m| m.parse().ok()) else { continue };
        let value = |key: &str| {
            rest.split(' ').find_map(|f| f.strip_prefix(key)?.parse::<u64>().ok()).unwrap_or(0)
        };
        let (r, w) = (value("rbytes="), value("wbytes="));
        all = (all.0 + r, all.1 + w);
        if !stacked.contains(&major) {
            any_real = true;
            real = (real.0 + r, real.1 + w);
        }
    }
    if any_real { real } else { all }
}

/// Majors of devices made out of other devices, from `/proc/devices`.
fn stacked_majors() -> &'static [u32] {
    static MAJORS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    MAJORS.get_or_init(|| {
        fs::read_to_string("/proc/devices")
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.trim().split_once(' '))
            .filter(|(_, name)| matches!(*name, "device-mapper" | "md" | "loop" | "bcache"))
            .filter_map(|(major, _)| major.parse().ok())
            .collect()
    })
}

/// Cgroups read per sample. A machine running hundreds of containers would
/// otherwise turn a panel into a few hundred file reads every refresh.
pub const MAX_CGROUPS: usize = 128;

/// A cgroup's configured ceilings: `memory.max`, `cpu.max` and `pids.max`.
/// Settings rather than measurements, so a sampler can read them less often
/// than the counters; see `read_stat`. What its memory is made of comes with
/// them: that changes slowly, and is one more file.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CgroupLimits {
    pub mem_max: Option<u64>,
    pub cpu_quota_cores: Option<f64>,
    pub pids_max: Option<u64>,
    pub mem_reclaimable: Option<u64>,
}

fn read_limits(base: &Path) -> CgroupLimits {
    let read = |name: &str| super::procfs::read(base.join(name)).ok();
    let mem_max = read("memory.max").and_then(|s| parse_mem_max(&s));
    CgroupLimits {
        mem_max,
        cpu_quota_cores: read("cpu.max").and_then(|s| parse_cpu_max(&s)),
        pids_max: read("pids.max").and_then(|s| s.trim().parse().ok()),
        // Only a group with a limit can be near it.
        mem_reclaimable: mem_max
            .and_then(|_| read("memory.stat"))
            .and_then(|s| parse_reclaimable(&s)),
    }
}

/// Read one cgroup's files. `prev_usage` carries the last `usage_usec` so a
/// CPU figure can be a rate rather than a total since boot. `limits` are the
/// group's ceilings as last read, if the caller still trusts them; `None`
/// reads them again. They are returned either way, for the next call.
pub fn read_stat(
    path: &str,
    prev: Option<CgroupCounters>,
    secs: f64,
    limits: Option<CgroupLimits>,
) -> Option<(CgroupStat, CgroupCounters, CgroupLimits)> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let base: PathBuf = ["/sys/fs/cgroup", path.trim_start_matches('/')].iter().collect();
    let read = |name: &str| super::procfs::read(base.join(name)).ok();

    // `cpu.stat` is a core file, in every cgroup v2 group whether or not the
    // CPU controller is on, so failing to open it is the group being gone
    // (or a v1 hierarchy, which has no such path): the same answer an
    // existence check would give, without a `stat` of its own per group.
    let cpu_stat = match super::procfs::read(base.join("cpu.stat")) {
        Ok(s) => Some(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => None,
    };
    let mut counters = cpu_stat.as_deref().map(parse_cpu_counters).unwrap_or_default();
    let events = read("memory.events");
    counters.mem_high = events.as_deref().and_then(|s| flat_key(s, "high"));
    if let Some(io) = read("io.stat").map(|s| parse_io_stat(&s, stacked_majors())) {
        (counters.io_read, counters.io_write) = (Some(io.0), Some(io.1));
    }
    let per_sec = |pick: fn(&CgroupCounters) -> Option<u64>| {
        let (was, now) = (prev.as_ref().and_then(pick)?, pick(&counters)?);
        (secs > 0.0).then(|| super::rate(was, now, secs))
    };
    let usage = counters.usage_usec;
    let cpu_cores = match (prev.and_then(|p| p.usage_usec), usage) {
        // Microseconds of CPU per second of wall clock is cores.
        (Some(prev), Some(now)) if secs > 0.0 && now >= prev => {
            Some((now - prev) as f64 / 1_000_000.0 / secs)
        }
        _ => None,
    };
    let limits = limits.unwrap_or_else(|| read_limits(&base));

    let container = crate::metrics::procgroup::container_of(path);
    let name = container
        .clone()
        .or_else(|| crate::metrics::procgroup::service_of(path))
        .unwrap_or_else(|| path.to_string());

    let stat = CgroupStat {
        path: path.to_string(),
        name,
        container: container.is_some(),
        mem_current: read("memory.current").and_then(|s| s.trim().parse().ok()),
        mem_max: limits.mem_max,
        cpu_cores,
        cpu_quota_cores: limits.cpu_quota_cores,
        container_name: None,
        throttled_ratio: prev.and_then(|p| throttled_ratio(&p, &counters)),
        oom_kills: events.as_deref().and_then(|s| flat_key(s, "oom_kill")),
        pids: limits
            .pids_max
            .and_then(|_| read("pids.current"))
            .and_then(|s| s.trim().parse().ok()),
        pids_max: limits.pids_max,
        mem_reclaimable: limits.mem_reclaimable,
        mem_high_ps: per_sec(|c| c.mem_high),
        io_read_bps: per_sec(|c| c.io_read),
        io_write_bps: per_sec(|c| c.io_write),
        psi: crate::metrics::psi::PsiSample {
            cpu: read("cpu.pressure").and_then(|s| crate::metrics::psi::parse_pressure(&s)),
            memory: read("memory.pressure").and_then(|s| crate::metrics::psi::parse_pressure(&s)),
            io: read("io.pressure").and_then(|s| crate::metrics::psi::parse_pressure(&s)),
        },
    };
    Some((stat, counters, limits))
}

/// Read the calling process's cgroup. Linux only; `None` elsewhere.
pub fn read() -> Option<CgroupInfo> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let path = parse_proc_cgroup(&fs::read_to_string("/proc/self/cgroup").ok()?)?;
    let containerized = looks_containerized(&path, Path::new("/.dockerenv").exists());

    let base: PathBuf = ["/sys/fs/cgroup", path.trim_start_matches('/')].iter().collect();
    let read_u64 = |p: PathBuf| super::procfs::read(p).ok();

    let mem_current = read_u64(base.join("memory.current"))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .or_else(|| {
            read_u64(PathBuf::from("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
                .and_then(|s| s.trim().parse::<u64>().ok())
        });
    let mem_max = read_u64(base.join("memory.max")).and_then(|s| parse_mem_max(&s)).or_else(|| {
        read_u64(PathBuf::from("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
            .and_then(|s| parse_mem_max(&s))
    });
    let cpu_quota_cores = read_u64(base.join("cpu.max")).and_then(|s| parse_cpu_max(&s));

    Some(CgroupInfo { path, containerized, mem_current, mem_max, cpu_quota_cores })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_usage_is_read_out_of_cpu_stat() {
        let stat = "usage_usec 12345678\nuser_usec 10000000\nsystem_usec 2345678\n";
        assert_eq!(parse_cpu_usage_usec(stat), Some(12_345_678));
        assert_eq!(parse_cpu_usage_usec("nr_periods 0\n"), None);
        assert_eq!(parse_cpu_usage_usec(""), None);
        assert_eq!(parse_cpu_usage_usec("usage_usec notanumber"), None);
    }

    /// The question per-process sums cannot answer.
    // cpu.stat of a throttled container, cgroup v2.
    const CPU_STAT: &str = "usage_usec 12345678
user_usec 10000000
system_usec 2345678
nr_periods 1000
nr_throttled 120
throttled_usec 4567890
";

    #[test]
    fn throttling_is_a_share_of_the_periods_in_the_interval() {
        let a = parse_cpu_counters(CPU_STAT);
        assert_eq!((a.nr_periods, a.nr_throttled), (Some(1000), Some(120)));
        let b = CgroupCounters {
            usage_usec: Some(0),
            nr_periods: Some(1010),
            nr_throttled: Some(124),
            ..Default::default()
        };
        assert_eq!(throttled_ratio(&a, &b), Some(0.4));
        // No period elapsed: idle, or no quota. Not "never throttled".
        assert_eq!(throttled_ratio(&a, &a), None);
        // No cpu controller: the counters are absent, and so is the ratio.
        let bare = parse_cpu_counters("usage_usec 5\n");
        assert_eq!(throttled_ratio(&bare, &bare), None);
    }

    #[test]
    fn cache_near_a_limit_is_told_apart_from_memory_that_cannot_be_freed() {
        let stat = "anon 100\nfile 850\nshmem 50\nslab_reclaimable 20\n";
        let group = |reclaimable| CgroupStat {
            mem_current: Some(950),
            mem_max: Some(1000),
            mem_reclaimable: reclaimable,
            ..Default::default()
        };
        let cached = group(parse_reclaimable(stat));
        assert_eq!((cached.mem_ratio(), cached.mem_pinned_ratio()), (Some(0.95), Some(0.13)));
        assert_eq!(group(None).mem_pinned_ratio(), None);
    }

    #[test]
    fn a_disk_and_the_volume_on_it_are_not_added_up() {
        let stat = "259:2 rbytes=100 wbytes=7 rios=1 wios=0 dbytes=0 dios=0\n\
                    252:0 rbytes=100 wbytes=7 rios=1 wios=0 dbytes=0 dios=0\n";
        assert_eq!(parse_io_stat(stat, &[252]), (100, 7));
        assert_eq!(parse_io_stat("252:0 rbytes=5 wbytes=6\n", &[252]), (5, 6));
        assert_eq!(parse_io_stat("", &[]), (0, 0));
    }

    #[test]
    fn oom_kills_are_read_out_of_memory_events() {
        let events = "low 0\nhigh 14\nmax 3\noom 2\noom_kill 2\noom_group_kill 0\n";
        assert_eq!(flat_key(events, "oom_kill"), Some(2));
        // `oom` must not match `oom_kill`'s line or the other way round.
        assert_eq!(flat_key("oom_kill 7\n", "oom"), None);
    }

    #[test]
    fn a_container_is_found_by_its_id_or_its_name() {
        let s = CgroupStat {
            name: "3f9a1c2b4d5e".into(),
            container_name: Some("postgres".into()),
            ..Default::default()
        };
        assert!(s.is_named("3f9a1c2b4d5e") && s.is_named("postgres"));
        assert!(!s.is_named("postgre"));
        assert_eq!(s.label(), "postgres");
        assert_eq!(CgroupStat { name: "sshd".into(), ..Default::default() }.label(), "sshd");
    }

    #[test]
    fn a_group_reports_how_close_it_is_to_its_own_limits() {
        let s = CgroupStat {
            mem_current: Some(940),
            mem_max: Some(1000),
            cpu_cores: Some(1.8),
            cpu_quota_cores: Some(2.0),
            ..Default::default()
        };
        assert_eq!(s.mem_ratio(), Some(0.94));
        assert_eq!(s.cpu_ratio(), Some(0.9));

        // Unlimited is not the same as having room.
        let unlimited = CgroupStat { mem_current: Some(940), ..Default::default() };
        assert_eq!(unlimited.mem_ratio(), None);
        assert_eq!(unlimited.cpu_ratio(), None);
    }

    #[test]
    fn a_ratio_is_clamped_rather_than_exceeding_one() {
        let over = CgroupStat {
            mem_current: Some(2000),
            mem_max: Some(1000),
            cpu_cores: Some(9.0),
            cpu_quota_cores: Some(1.0),
            ..Default::default()
        };
        assert_eq!(over.mem_ratio(), Some(1.0));
        assert_eq!(over.cpu_ratio(), Some(1.0));
    }

    #[test]
    fn unified_hierarchy_wins_over_legacy_lines() {
        let v2 = "0::/user.slice/user-1000.slice/app.slice/app-Claude-6991.scope\n";
        assert_eq!(
            parse_proc_cgroup(v2).as_deref(),
            Some("/user.slice/user-1000.slice/app.slice/app-Claude-6991.scope")
        );
    }

    #[test]
    fn legacy_hierarchy_falls_back_to_the_memory_controller() {
        let v1 = "11:cpuset:/\n5:memory,cpu:/docker/abc123\n1:name=systemd:/init.scope\n";
        assert_eq!(parse_proc_cgroup(v1).as_deref(), Some("/docker/abc123"));
        assert_eq!(parse_proc_cgroup("garbage"), None);
    }

    #[test]
    fn unlimited_memory_reads_as_none_in_both_cgroup_versions() {
        assert_eq!(parse_mem_max("max\n"), None);
        assert_eq!(parse_mem_max("9223372036854771712\n"), None, "v1 sentinel");
        assert_eq!(parse_mem_max("536870912"), Some(536_870_912));
    }

    #[test]
    fn cpu_quota_converts_to_fractional_cores() {
        assert_eq!(parse_cpu_max("150000 100000"), Some(1.5));
        assert_eq!(parse_cpu_max("max 100000"), None);
        assert_eq!(parse_cpu_max("50000"), Some(0.5), "period defaults to 100000");
        assert_eq!(parse_cpu_max(""), None);
    }

    #[test]
    fn container_detection_uses_both_the_path_and_dockerenv() {
        assert!(looks_containerized("/docker/abc", false));
        assert!(looks_containerized("/kubepods/burstable/podxyz", false));
        assert!(looks_containerized("/user.slice", true));
        assert!(!looks_containerized("/user.slice/user-1000.slice", false));
    }

    #[test]
    fn a_limitless_root_cgroup_is_not_worth_a_panel() {
        let plain = CgroupInfo { path: "/user.slice".into(), ..Default::default() };
        assert!(!plain.is_interesting());
        assert_eq!(plain.mem_ratio(), None);

        let limited = CgroupInfo { mem_current: Some(512), mem_max: Some(2048), ..plain };
        assert!(limited.is_interesting());
        assert_eq!(limited.mem_ratio(), Some(0.25));
    }

    /// Limits are settings, read again only when the caller lets go of the
    /// ones it has; a group that is gone is `None` without a separate check.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_cgroup_reuses_the_limits_it_is_given_and_a_gone_one_is_none() {
        let own = fs::read_to_string("/proc/self/cgroup").unwrap();
        let Some(path) = parse_proc_cgroup(&own) else { return }; // cgroup v1 host
        let (first, counters, limits) = read_stat(&path, None, 1.0, None).expect("own cgroup");
        assert_eq!(
            (first.mem_max, first.cpu_quota_cores),
            (limits.mem_max, limits.cpu_quota_cores)
        );
        // Handed limits are used as they are, not read again.
        let made_up = CgroupLimits {
            mem_max: Some(12345),
            cpu_quota_cores: Some(0.25),
            ..Default::default()
        };
        let (second, _, kept) = read_stat(&path, Some(counters), 1.0, Some(made_up)).unwrap();
        assert_eq!((second.mem_max, second.cpu_quota_cores), (Some(12345), Some(0.25)));
        assert_eq!(kept, made_up);
        assert!(read_stat("/crabmon-no-such-group.scope", None, 1.0, None).is_none());
    }
}
