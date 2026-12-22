//! The parts of `/proc/meminfo` that a used/total gauge cannot express.
//!
//! "Used" on Linux is a derived number; what people actually want to know is
//! how much of it is reclaimable cache — and, when no process accounts for
//! the rest, which part of the kernel has it.

use std::fs;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemDetail {
    pub buffers: u64,
    pub cached: u64,
    /// Reclaimable slab, which `free` folds into its cache column.
    pub sreclaimable: u64,
    pub shmem: u64,
    pub dirty: u64,
    pub writeback: u64,
    pub swap_cached: u64,
    /// Pages nobody is using at all.
    pub free: u64,
    /// Processes' own memory: heaps, stacks, private copies.
    pub anon: u64,
    /// Kernel objects that cannot be dropped to make room. A driver or
    /// module leaking shows up here and in no process.
    pub sunreclaim: u64,
    pub kernel_stack: u64,
    /// The page tables themselves: gigabytes, where hundreds of processes
    /// each map the same large shared segment.
    pub page_tables: u64,
    pub percpu: u64,
    /// `vmalloc` allocations, kernel stacks included.
    pub vmalloc: u64,
    /// The hugetlb pool, in use or not: reserved at boot or by `sysctl`, and
    /// unavailable to anything that does not ask for it by name.
    pub hugetlb: u64,
    /// The part of that pool nothing has taken.
    pub hugetlb_free: u64,
    /// Anonymous memory backed by transparent huge pages; part of `anon`.
    pub anon_huge: u64,
    /// RAM holding compressed pages, and what those pages were before: swap
    /// on zram and zswap's pool together.
    pub compressed: u64,
    pub compressed_from: u64,
}

/// What a `mem` or `trend` rule can name besides memory as a whole.
pub const MEM_SERIES: [&str; 4] = ["slab", "pagetables", "hugepages", "kernel"];

/// One line of the breakdown.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// The label Prometheus and the panel both use.
    pub name: &'static str,
    pub bytes: u64,
    pub note: &'static str,
}

impl MemDetail {
    /// Whether this kernel gave enough to say where memory went. FreeBSD's
    /// counters do not, and nor does a recording from before 0.19.
    pub fn has_breakdown(&self) -> bool {
        self.anon > 0 && self.free > 0
    }

    /// `vmalloc` without the kernel stacks counted on their own.
    fn vmalloc_other(&self) -> u64 {
        self.vmalloc.saturating_sub(self.kernel_stack)
    }

    /// Where all of `total` is, in parts that do not overlap. The last is
    /// what is left: pages the kernel handed out without counting them
    /// anywhere, which is mostly drivers' buffers — a GPU's above all.
    pub fn breakdown(&self, total: u64) -> Vec<Part> {
        if !self.has_breakdown() {
            return Vec::new();
        }
        let part = |name, bytes, note| Part { name, bytes, note };
        let mut parts = vec![
            part("processes", self.anon, "heaps, stacks and private pages"),
            part(
                "cache",
                (self.buffers + self.cached).saturating_sub(self.shmem),
                "files; dropped when memory is needed",
            ),
            part("shared", self.shmem, "tmpfs and shared memory; swappable, not droppable"),
            part("slab_reclaimable", self.sreclaimable, "kernel caches; mostly droppable"),
            part("slab_unreclaimable", self.sunreclaim, "kernel objects; growth is a leak"),
            part("page_tables", self.page_tables, "mapping memory into processes"),
            part("kernel_stacks", self.kernel_stack, "one per thread"),
            part("percpu", self.percpu, "kernel per-CPU data"),
            part("vmalloc", self.vmalloc_other(), "modules, drivers and large kernel buffers"),
            part("hugepages", self.hugetlb, "reserved pool, used or not"),
            part("compressed_swap", self.compressed, "RAM holding zram and zswap pages"),
        ];
        let free = part("free", self.free, "");
        let known: u64 = parts.iter().map(|p| p.bytes).sum::<u64>() + free.bytes;
        parts.push(part(
            "unaccounted",
            total.saturating_sub(known),
            "not counted by the kernel; usually drivers and GPUs",
        ));
        parts.push(free);
        parts
    }

    /// Bytes of one of `MEM_SERIES`. `kernel` is everything the kernel holds
    /// and cannot give back, uncounted pages included.
    pub fn series(&self, name: &str, total: u64) -> Option<u64> {
        if !self.has_breakdown() {
            return None;
        }
        match name {
            "slab" => Some(self.sunreclaim),
            "pagetables" => Some(self.page_tables),
            "hugepages" => Some(self.hugetlb),
            "kernel" => Some(
                self.breakdown(total)
                    .iter()
                    .filter(|p| {
                        matches!(
                            p.name,
                            "slab_unreclaimable"
                                | "page_tables"
                                | "kernel_stacks"
                                | "percpu"
                                | "vmalloc"
                                | "unaccounted"
                        )
                    })
                    .map(|p| p.bytes)
                    .sum(),
            ),
            _ => None,
        }
    }

    /// What `free -h` calls "buff/cache".
    pub fn buff_cache(&self) -> u64 {
        self.buffers + self.cached + self.sreclaimable
    }

    pub fn is_available(&self) -> bool {
        self.buff_cache() > 0
    }
}

/// `/proc/meminfo` values are in kibibytes; everything crabmon carries is bytes.
pub fn parse(content: &str) -> MemDetail {
    let mut out = MemDetail::default();
    // These two are counts of pages, with no unit after them.
    let (mut huge_free, mut huge_size) = (0u64, 0u64);
    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let Some(kib) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        let bytes = kib.saturating_mul(1024);
        match key {
            "Buffers" => out.buffers = bytes,
            "Cached" => out.cached = bytes,
            "SReclaimable" => out.sreclaimable = bytes,
            "Shmem" => out.shmem = bytes,
            "Dirty" => out.dirty = bytes,
            "Writeback" => out.writeback = bytes,
            "SwapCached" => out.swap_cached = bytes,
            "MemFree" => out.free = bytes,
            "AnonPages" => out.anon = bytes,
            "SUnreclaim" => out.sunreclaim = bytes,
            "KernelStack" => out.kernel_stack = bytes,
            "PageTables" | "SecPageTables" => out.page_tables += bytes,
            "Percpu" => out.percpu = bytes,
            "VmallocUsed" => out.vmalloc = bytes,
            "Hugetlb" => out.hugetlb = bytes,
            "HugePages_Free" => huge_free = kib,
            "Hugepagesize" => huge_size = bytes,
            "AnonHugePages" => out.anon_huge = bytes,
            "Zswap" => out.compressed = bytes,
            "Zswapped" => out.compressed_from = bytes,
            _ => {}
        }
    }
    out.hugetlb_free = huge_free.saturating_mul(huge_size).min(out.hugetlb);
    out
}

/// `(original, in RAM)` bytes from a zram device's `mm_stat`: the first
/// field, and the third, which counts the allocator's overhead too.
pub fn parse_zram(mm_stat: &str) -> Option<(u64, u64)> {
    let mut fields = mm_stat.split_whitespace().map(|f| f.parse::<u64>().ok());
    let original = fields.next()??;
    fields.next()??;
    Some((original, fields.next()??))
}

#[cfg(target_os = "linux")]
fn read_zram() -> (u64, u64) {
    let Ok(devices) = fs::read_dir("/sys/block") else { return (0, 0) };
    devices
        .flatten()
        .filter(|d| d.file_name().to_string_lossy().starts_with("zram"))
        .filter_map(|d| parse_zram(&fs::read_to_string(d.path().join("mm_stat")).ok()?))
        .fold((0, 0), |(a, b), (original, held)| (a + original, b + held))
}

/// FreeBSD's equivalent, from its counters: the buffer cache is `buffers`, and
/// pages the VM has parked as inactive or cached are reclaimable on demand,
/// which is what Linux's `Cached` is. Page counts are in pages.
pub fn from_bsd_counters(
    bufspace: u64,
    inactive_pages: u64,
    cache_pages: u64,
    page_size: u64,
) -> MemDetail {
    MemDetail {
        buffers: bufspace,
        cached: inactive_pages.saturating_add(cache_pages).saturating_mul(page_size),
        ..MemDetail::default()
    }
}

/// One integer `sysctl`, whose width the kernel picks: counters are `u_int`,
/// sizes `u_long`. The length it hands back says which came.
#[cfg(target_os = "freebsd")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut buf = [0u8; 8];
    let mut len: libc::size_t = buf.len();
    // SAFETY: `buf` is `len` bytes, the name is NUL-terminated, and no new
    // value is passed in.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    match (rc, len) {
        (0, 4) => Some(u32::from_ne_bytes(buf[..4].try_into().ok()?) as u64),
        (0, 8) => Some(u64::from_ne_bytes(buf)),
        _ => None,
    }
}

pub fn read() -> MemDetail {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = super::procfs::read("/proc/meminfo") {
            let mut out = parse(&content);
            let (original, held) = read_zram();
            out.compressed_from += original;
            out.compressed += held;
            return out;
        }
    }
    #[cfg(target_os = "freebsd")]
    {
        if let (Some(buf), Some(page)) =
            (sysctl_u64("vfs.bufspace"), sysctl_u64("vm.stats.vm.v_page_size"))
        {
            let inactive = sysctl_u64("vm.stats.vm.v_inactive_count").unwrap_or(0);
            let cache = sysctl_u64("vm.stats.vm.v_cache_count").unwrap_or(0);
            return from_bsd_counters(buf, inactive, cache, page);
        }
    }
    let _ = fs::metadata("/proc/meminfo");
    MemDetail::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freebsd_counters_become_buffers_and_reclaimable_cache() {
        let d = from_bsd_counters(99_794_944, 1690, 10, 4096);
        assert_eq!(d.buffers, 99_794_944);
        assert_eq!(d.cached, 1700 * 4096);
        assert!(d.is_available());
        assert_eq!(from_bsd_counters(0, 0, 0, 4096), MemDetail::default());
        // Absurd counters saturate instead of wrapping.
        assert_eq!(from_bsd_counters(0, u64::MAX, 1, 4096).cached, u64::MAX);
    }

    // Verbatim from the development machine.
    const SAMPLE: &str = "MemTotal:       15659644 kB
MemAvailable:   10163940 kB
Buffers:         1014068 kB
Cached:          4748196 kB
SwapCached:            0 kB
Dirty:              1392 kB
Writeback:             0 kB
Shmem:            343952 kB
SReclaimable:     505528 kB
";

    #[test]
    fn kibibytes_are_converted_to_bytes() {
        let m = parse(SAMPLE);
        assert_eq!(m.buffers, 1_014_068 * 1024);
        assert_eq!(m.cached, 4_748_196 * 1024);
        assert_eq!(m.dirty, 1_392 * 1024);
        assert_eq!(m.writeback, 0);
    }

    #[test]
    fn buff_cache_matches_what_free_reports() {
        // free(1) sums Cached + Buffers + SReclaimable.
        let m = parse(SAMPLE);
        assert_eq!(m.buff_cache(), (1_014_068 + 4_748_196 + 505_528) * 1024);
        assert!(m.is_available());
    }

    const FULL: &str = "MemTotal:       31000000 kB
MemFree:        11000000 kB
Buffers:          500000 kB
Cached:         11000000 kB
Shmem:           1000000 kB
AnonPages:       6000000 kB
SReclaimable:     500000 kB
SUnreclaim:       300000 kB
KernelStack:       30000 kB
PageTables:        70000 kB
SecPageTables:      6000 kB
VmallocUsed:      190000 kB
Percpu:            24000 kB
HugePages_Total:     100
HugePages_Free:       40
Hugepagesize:       2048 kB
Hugetlb:          204800 kB
";

    #[test]
    fn the_breakdown_adds_up_to_all_of_memory_without_counting_twice() {
        let m = parse(FULL);
        let total = 31_000_000 * 1024;
        let parts = m.breakdown(total);
        assert_eq!(parts.iter().map(|p| p.bytes).sum::<u64>(), total);
        let of = |name| parts.iter().find(|p| p.name == name).unwrap().bytes / 1024;
        assert_eq!(of("cache"), 10_500_000, "shared memory is not also cache");
        assert_eq!(of("page_tables"), 76_000);
        assert_eq!(of("vmalloc"), 160_000, "kernel stacks are not also vmalloc");
        assert_eq!(of("unaccounted"), 1_205_200);
        assert_eq!(m.hugetlb_free, 40 * 2048 * 1024);
        assert_eq!(m.series("slab", total), Some(300_000 * 1024));
        assert_eq!(
            m.series("kernel", total),
            Some((300_000 + 76_000 + 30_000 + 24_000 + 160_000 + 1_205_200) * 1024)
        );
        assert_eq!(m.series("nonsense", total), None);
        for name in MEM_SERIES {
            assert!(m.series(name, total).is_some(), "{name}");
        }
    }

    #[test]
    fn no_breakdown_is_offered_where_the_kernel_did_not_give_one() {
        let bsd = from_bsd_counters(99_794_944, 1690, 10, 4096);
        assert!(bsd.breakdown(1 << 30).is_empty());
        assert_eq!(bsd.series("slab", 1 << 30), None, "not a slab of nothing");
    }

    #[test]
    fn zram_is_counted_by_what_it_holds_in_ram() {
        let stat = "  4096000  1000000  1200000        0  1300000  12  0  0  0\n";
        assert_eq!(parse_zram(stat), Some((4_096_000, 1_200_000)));
        assert_eq!(parse_zram("4096"), None);
        assert_eq!(parse_zram(""), None);
    }

    #[test]
    fn missing_and_malformed_lines_are_skipped() {
        let m = parse("Buffers: not-a-number kB\nCached:  100 kB\nnonsense\n");
        assert_eq!(m.buffers, 0);
        assert_eq!(m.cached, 102_400);
        assert!(!parse("").is_available());
    }
}
