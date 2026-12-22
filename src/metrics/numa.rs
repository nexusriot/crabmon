//! Memory and CPU per NUMA node.
//!
//! A server with two sockets has two pools of memory, and each CPU reaches
//! its own faster than the other's. The machine's gauges average them, which
//! hides both ways it goes wrong: one node full while the other is half
//! empty, so allocations spill across or the full one reclaims; and one
//! socket pinned by work bound to it while the other idles.
//!
//! Nothing is reported for a machine with one node, which is most of them.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// The figures a `numa` rule can name, each optionally for one node.
pub const NUMA_SERIES: [&str; 3] = ["mem", "cpu", "spill"];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NumaNode {
    pub id: u32,
    /// The CPUs on it, as the kernel writes them: `0-7,16-23`. Empty for
    /// memory with no CPU of its own, such as a CXL expander.
    pub cpus: String,
    /// Mean use of those CPUs. `None` where there are none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_percent: Option<f64>,
    pub mem_total: u64,
    /// In use and not reclaimable, as the machine's own gauge counts it.
    pub mem_used: u64,
    /// Bytes a second that were wanted here and had to go to another node.
    /// `None` on a first sample.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spill_bps: Option<f64>,
}

impl NumaNode {
    /// `None` for a node with CPUs and no memory.
    pub fn mem_percent(&self) -> Option<f64> {
        (self.mem_total > 0).then(|| self.mem_used as f64 * 100.0 / self.mem_total as f64)
    }
}

/// Split `mem.1` into the figure and the node.
pub fn split_target(target: &str) -> Option<(&str, Option<u32>)> {
    let (series, node) = match target.split_once('.') {
        Some((s, n)) => (s, Some(n.parse().ok()?)),
        None => (target, None),
    };
    let series = if series.is_empty() && node.is_none() { "mem" } else { series };
    NUMA_SERIES.contains(&series).then_some((series, node))
}

/// What a `numa` rule measures: the worst node, or the one it names.
pub fn measure(nodes: &[NumaNode], target: &str) -> Option<(f64, &'static str)> {
    let (series, node) = split_target(target)?;
    let values = nodes.iter().filter(|n| node.is_none_or(|id| n.id == id));
    let worst = values
        .filter_map(|n| match series {
            "mem" => n.mem_percent(),
            "cpu" => n.cpu_percent,
            _ => n.spill_bps,
        })
        .reduce(f64::max)?;
    Some((worst, if series == "spill" { "B/s" } else { "%" }))
}

/// `0-2,5` as numbers, in order and each once. Bounded, since the ranges come from a file.
pub fn parse_list(list: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in list.trim().split(',').filter(|p| !p.is_empty()) {
        let (from, to) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(from), Ok(to)) = (from.parse::<u32>(), to.parse::<u32>()) {
            out.extend(from..=to.min(from.saturating_add(65_535)));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// A node's own `meminfo`, whose lines start `Node 0 MemTotal:`.
fn parse_meminfo(text: &str) -> (u64, u64) {
    let mut of: HashMap<&str, u64> = HashMap::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace().skip(2);
        if let (Some(key), Some(Ok(kib))) = (fields.next(), fields.next().map(str::parse::<u64>)) {
            of.insert(key.trim_end_matches(':'), kib.saturating_mul(1024));
        }
    }
    let get = |key| of.get(key).copied().unwrap_or(0);
    // There is no per-node `MemAvailable`; this is what it is made of, less
    // the watermarks.
    let reclaimable =
        get("MemFree") + get("Active(file)") + get("Inactive(file)") + get("SReclaimable");
    let total = get("MemTotal");
    (total, total.saturating_sub(reclaimable))
}

/// Pages meant for this node that were allocated on another.
fn parse_foreign(numastat: &str) -> Option<u64> {
    numastat.lines().find_map(|l| l.strip_prefix("numa_foreign ")?.trim().parse().ok())
}

#[derive(Debug, Default)]
pub struct NumaReader {
    /// Each node's running count of pages that went elsewhere.
    foreign: HashMap<u32, u64>,
}

impl NumaReader {
    /// `cpus` is each CPU's number and how busy it is; numbers have gaps
    /// where a CPU is offline.
    pub fn sample(&mut self, cpus: &[(u32, f32)], secs: f64) -> Vec<NumaNode> {
        self.sample_at(Path::new("/sys/devices/system/node"), cpus, secs)
    }

    fn sample_at(&mut self, root: &Path, cpus: &[(u32, f32)], secs: f64) -> Vec<NumaNode> {
        let read = |path: &Path| std::fs::read_to_string(path).unwrap_or_default();
        let ids = parse_list(&read(&root.join("online")));
        if ids.len() < 2 {
            return Vec::new();
        }
        let mut nodes = Vec::new();
        for id in ids {
            let dir = root.join(format!("node{id}"));
            let (mem_total, mem_used) = parse_meminfo(&read(&dir.join("meminfo")));
            let list = read(&dir.join("cpulist")).trim().to_string();
            let own = parse_list(&list);
            let busy: Vec<f64> = cpus
                .iter()
                .filter(|(n, _)| own.binary_search(n).is_ok())
                .map(|(_, pct)| f64::from(*pct))
                .collect();
            if mem_total == 0 && list.is_empty() {
                continue;
            }
            let foreign = parse_foreign(&read(&dir.join("numastat")));
            let before = foreign.and_then(|now| self.foreign.insert(id, now));
            let spill_bps = match (before, foreign) {
                (Some(a), Some(b)) if secs > 0.0 => {
                    Some(b.saturating_sub(a) as f64 * page_size() as f64 / secs)
                }
                _ => None,
            };
            nodes.push(NumaNode {
                id,
                cpus: list,
                cpu_percent: (!busy.is_empty())
                    .then(|| busy.iter().sum::<f64>() / busy.len() as f64),
                mem_total,
                mem_used,
                spill_bps,
            });
        }
        nodes
    }
}

#[cfg(unix)]
fn page_size() -> u64 {
    // SAFETY: asks for a constant.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64
}

#[cfg(not(unix))]
fn page_size() -> u64 {
    4096
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(root: &Path, id: u32, cpus: &str, total: u64, free: u64, foreign: u64) {
        let dir = root.join(format!("node{id}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("cpulist"), format!("{cpus}\n")).unwrap();
        std::fs::write(
            dir.join("meminfo"),
            format!(
                "Node {id} MemTotal:       {total} kB\nNode {id} MemFree:        {free} kB\n\
                 Node {id} Active(file):   100 kB\nNode {id} SReclaimable:   50 kB\n\
                 Node {id} HugePages_Total:     0\n"
            ),
        )
        .unwrap();
        let stat = format!("numa_hit 5\nnuma_miss 7\nnuma_foreign {foreign}\n");
        std::fs::write(dir.join("numastat"), stat).unwrap();
    }

    #[test]
    fn nodes_are_read_with_their_own_cpus_and_memory() {
        let root = std::env::temp_dir().join(format!("crabmon-numa-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        node(&root, 0, "0-1,4", 1000, 250, 10);
        node(&root, 2, "2-3", 1000, 850, 0);
        // Memory with no CPU, and a node with neither.
        node(&root, 3, "", 4000, 3850, 0);
        node(&root, 4, "", 0, 0, 0);
        std::fs::write(root.join("online"), "0,2-4\n").unwrap();
        // CPU 1 is offline, so positions and numbers disagree.
        let cpus = [(0, 90.0), (2, 10.0), (3, 20.0), (4, 100.0)];
        let mut reader = NumaReader::default();
        let nodes = reader.sample_at(&root, &cpus, 0.0);
        let cpu: Vec<_> = nodes.iter().map(|n| (n.id, n.cpu_percent)).collect();
        assert_eq!(cpu, [(0, Some(95.0)), (2, Some(15.0)), (3, None)]);
        assert_eq!(nodes[0].mem_used, 600 * 1024);
        assert_eq!(nodes[0].spill_bps, None, "nothing to compare with yet");

        node(&root, 0, "0-1,4", 1000, 250, 30);
        let nodes = reader.sample_at(&root, &cpus, 2.0);
        assert_eq!(nodes[0].spill_bps, Some(10.0 * page_size() as f64));
        assert_eq!(measure(&nodes, ""), Some((60.0, "%")));
        assert_eq!(measure(&nodes, "mem.2"), Some((0.0, "%")));
        assert_eq!(measure(&nodes, "cpu").unwrap().0, 95.0);
        assert_eq!(measure(&nodes, "cpu.3"), None, "it has none");
        assert_eq!(measure(&nodes, "mem.9"), None);

        std::fs::write(root.join("online"), "0\n").unwrap();
        assert!(reader.sample_at(&root, &cpus, 1.0).is_empty(), "one node is the machine");
        std::fs::remove_dir_all(&root).unwrap();
        assert!(reader.sample_at(&root, &cpus, 1.0).is_empty());
        assert_eq!(measure(&[], ""), None);
    }

    #[test]
    fn targets_and_cpu_lists_are_checked() {
        assert_eq!(split_target(""), Some(("mem", None)));
        assert_eq!(split_target("cpu.1"), Some(("cpu", Some(1))));
        for bad in ["memory", "mem.x", "mem.", ".1", "mem.-1"] {
            assert_eq!(split_target(bad), None, "{bad}");
        }
        assert_eq!(parse_list("0-2,5\n"), [0, 1, 2, 5]);
        assert_eq!(parse_list("4,1-2,2"), [1, 2, 4]);
        assert!(parse_list("\n").is_empty());
        assert!(parse_list("x,3-1").is_empty());
        assert!(parse_list("0-4294967295").len() <= 65_536);
    }
}
