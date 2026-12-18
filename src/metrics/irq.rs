//! Where interrupts land: hardware IRQs from `/proc/interrupts` and softirqs
//! from `/proc/softirqs`, as rates per CPU.
//!
//! The CPU panel already says how much time went to `irq` and `si`. It cannot
//! say that all of it is on one core: a NIC whose queues all point at CPU 3
//! leaves that core at 100% `si` while the machine averages 6%, and
//! throughput tops out with fifteen cores idle. The fix is `irqbalance`,
//! RPS or an `smp_affinity` mask, and the thing that shows it is needed is a
//! table of where each source's interrupts went.
//!
//! The files are per-CPU counters since boot, so one reading is differenced
//! against the last. `/proc/interrupts` grows with CPUs × devices — a few KiB
//! on a laptop, hundreds on a 256-thread server — so a large one is read at
//! most every [`SLOW_INTERVAL`] instead of every sample.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Sources kept per sample, busiest first. The panel shows what fits; the
/// rest would only make every recorded frame bigger.
pub const MAX_SOURCES: usize = 12;

/// Above this many bytes, `/proc/interrupts` is read at most every
/// [`SLOW_INTERVAL`].
pub const LARGE_FILE: usize = 256 * 1024;
pub const SLOW_INTERVAL: Duration = Duration::from_secs(5);

/// A source is called lopsided when one CPU takes at least this share of it
/// and it is busy enough to matter. A timer at 40/s on one core is not news.
pub const LOPSIDED_SHARE: f64 = 0.8;
pub const LOPSIDED_MIN_RATE: f64 = 1000.0;

/// Interrupt rates over the last interval.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IrqSample {
    /// CPU numbers, in the column order of the files. Offline CPUs are not
    /// listed, so position and number can differ.
    pub cpus: Vec<u32>,
    /// Hardware interrupts per second on each CPU.
    pub hard_ps: Vec<f64>,
    /// Softirqs per second on each CPU.
    pub soft_ps: Vec<f64>,
    /// The busiest sources, hardware and soft together, busiest first.
    pub sources: Vec<IrqSource>,
}

/// One interrupt source and where it went.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IrqSource {
    /// `24 eth0-TxRx-0`, `LOC Local timer interrupts`, or a softirq name
    /// such as `NET_RX`.
    pub name: String,
    pub soft: bool,
    pub rate: f64,
    /// The CPU number that took the most of it, and what share that was.
    pub busiest_cpu: u32,
    pub busiest_share: f64,
}

impl IrqSource {
    /// Busy, and nearly all on one CPU, on a machine with more than one.
    pub fn is_lopsided(&self, cpus: usize) -> bool {
        cpus > 1 && self.rate >= LOPSIDED_MIN_RATE && self.busiest_share >= LOPSIDED_SHARE
    }
}

impl IrqSample {
    pub fn hard_total(&self) -> f64 {
        self.hard_ps.iter().sum()
    }
    pub fn soft_total(&self) -> f64 {
        self.soft_ps.iter().sum()
    }
}

/// One file's counters: the CPU columns, and per row its per-CPU counts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counters {
    pub cpus: Vec<u32>,
    /// Row key (`24`, `LOC`, `NET_RX`) → (display name, per-CPU counts).
    pub rows: HashMap<String, (String, Vec<u64>)>,
}

/// Parse `/proc/interrupts` or `/proc/softirqs`: a header of `CPUn` columns,
/// then `KEY: count count … [description]` rows. Rows with fewer counts than
/// CPUs (`ERR:`, `MIS:`) are machine-wide totals and are skipped.
pub fn parse(content: &str) -> Option<Counters> {
    let mut lines = content.lines();
    let cpus: Vec<u32> = lines
        .next()?
        .split_whitespace()
        .filter_map(|c| c.strip_prefix("CPU")?.parse().ok())
        .collect();
    if cpus.is_empty() {
        return None;
    }
    let mut rows = HashMap::new();
    for line in lines {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let key = key.trim();
        let mut tokens = rest.split_whitespace();
        let counts: Vec<u64> =
            tokens.by_ref().take(cpus.len()).map_while(|t| t.parse().ok()).collect();
        if counts.len() != cpus.len() {
            continue;
        }
        let desc: Vec<&str> = tokens.collect();
        rows.insert(key.to_string(), (display_name(key, &desc), counts));
    }
    Some(Counters { cpus, rows })
}

/// What a row is called in the panel.
///
/// A numbered IRQ's description is `chip hwirq-trigger action[, action]`:
/// `IR-PCI-MSI 524288-edge nvme0q0`. The action is the device and the part
/// worth reading, so it is what is kept, after the number. A named row
/// (`LOC`, `NMI`) keeps its whole description, because `LOC` alone means
/// nothing to most people reading it. A softirq has no description.
fn display_name(key: &str, desc: &[&str]) -> String {
    if key.chars().all(|c| c.is_ascii_digit()) {
        let action = match desc.len() {
            0 => String::new(),
            1 | 2 => desc[desc.len() - 1].to_string(),
            _ => desc[2..].join(" "),
        };
        return if action.is_empty() { key.to_string() } else { format!("{key} {action}") };
    }
    if desc.is_empty() { key.to_string() } else { format!("{key} {}", desc.join(" ")) }
}

/// The rates between two readings. `None` when no time passed or the CPU
/// columns changed (a CPU went on- or offline), which makes the columns
/// incomparable; the next pair will do.
pub fn between(
    prev_hard: &Counters,
    hard: &Counters,
    prev_soft: Option<&Counters>,
    soft: Option<&Counters>,
    secs: f64,
) -> Option<IrqSample> {
    if secs <= 0.0 || prev_hard.cpus != hard.cpus {
        return None;
    }
    let n = hard.cpus.len();
    let mut sample = IrqSample {
        cpus: hard.cpus.clone(),
        hard_ps: vec![0.0; n],
        soft_ps: vec![0.0; n],
        sources: Vec::new(),
    };
    let mut add = |prev: &Counters, cur: &Counters, soft: bool, per_cpu: &mut Vec<f64>| {
        for (key, (name, counts)) in &cur.rows {
            // A row new since the last reading (a device hot-plugged) has
            // nothing to subtract yet.
            let Some((_, before)) = prev.rows.get(key) else { continue };
            let deltas: Vec<f64> = counts
                .iter()
                .zip(before)
                .map(|(c, b)| c.saturating_sub(*b) as f64 / secs)
                .collect();
            for (slot, d) in per_cpu.iter_mut().zip(&deltas) {
                *slot += d;
            }
            let rate: f64 = deltas.iter().sum();
            if rate <= 0.0 {
                continue;
            }
            let (at, max) = deltas
                .iter()
                .enumerate()
                .fold((0, 0.0), |acc, (i, d)| if *d > acc.1 { (i, *d) } else { acc });
            sample.sources.push(IrqSource {
                name: name.clone(),
                soft,
                rate,
                busiest_cpu: cur.cpus[at],
                busiest_share: max / rate,
            });
        }
    };
    let mut hard_ps = std::mem::take(&mut sample.hard_ps);
    add(prev_hard, hard, false, &mut hard_ps);
    let mut soft_ps = std::mem::take(&mut sample.soft_ps);
    if let (Some(p), Some(c)) = (prev_soft, soft)
        && p.cpus == hard.cpus
        && c.cpus == hard.cpus
    {
        add(p, c, true, &mut soft_ps);
    }
    sample.hard_ps = hard_ps;
    sample.soft_ps = soft_ps;
    sample.sources.sort_by(|a, b| b.rate.total_cmp(&a.rate).then_with(|| a.name.cmp(&b.name)));
    sample.sources.truncate(MAX_SOURCES);
    Some(sample)
}

/// Keeps the last reading so each sample is a rate.
#[derive(Debug, Default)]
pub struct IrqReader {
    prev: Option<(Instant, Counters, Option<Counters>)>,
    last: Option<IrqSample>,
    /// Whether `/proc/interrupts` was large last time it was read.
    slow: bool,
}

impl IrqReader {
    pub fn new() -> Self {
        let mut r = Self::default();
        r.prev = r.read().map(|(h, s)| (Instant::now(), h, s));
        r
    }

    fn read(&mut self) -> Option<(Counters, Option<Counters>)> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        let hard = super::procfs::read("/proc/interrupts").ok()?;
        self.slow = hard.len() > LARGE_FILE;
        let soft = super::procfs::read("/proc/softirqs").ok().and_then(|s| parse(&s));
        Some((parse(&hard)?, soft))
    }

    pub fn sample(&mut self) -> Option<IrqSample> {
        if let Some((at, ..)) = &self.prev
            && self.slow
            && at.elapsed() < SLOW_INTERVAL
        {
            return self.last.clone();
        }
        let (hard, soft) = self.read()?;
        let now = Instant::now();
        if let Some((at, ph, ps)) = &self.prev {
            let secs = now.duration_since(*at).as_secs_f64();
            self.last = between(ph, &hard, ps.as_ref(), soft.as_ref(), secs);
        }
        self.prev = Some((now, hard, soft));
        self.last.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERRUPTS_A: &str = "           CPU0       CPU1       CPU2       CPU3
   0:         35          0          0          0   IO-APIC   2-edge      timer
  24:        100          0       5000          0   IR-PCI-MSI 524288-edge      eth0-TxRx-0
  25:         10         10         10         10   IR-PCI-MSI 524289-edge      nvme0q1
 NMI:          1          1          1          1   Non-maskable interrupts
 LOC:       1000       1000       1000       1000   Local timer interrupts
 ERR:          0
 MIS:          0
";
    const INTERRUPTS_B: &str = "           CPU0       CPU1       CPU2       CPU3
   0:         35          0          0          0   IO-APIC   2-edge      timer
  24:        100          0       7000          0   IR-PCI-MSI 524288-edge      eth0-TxRx-0
  25:         20         20         20         20   IR-PCI-MSI 524289-edge      nvme0q1
 NMI:          1          1          1          1   Non-maskable interrupts
 LOC:       1250       1250       1250       1250   Local timer interrupts
 ERR:          0
 MIS:          0
";
    const SOFT_A: &str = "                    CPU0       CPU1       CPU2       CPU3
          HI:          0          0          0          0
       TIMER:        100        100        100        100
      NET_RX:          0          0      10000          0
";
    const SOFT_B: &str = "                    CPU0       CPU1       CPU2       CPU3
          HI:          0          0          0          0
       TIMER:        110        110        110        110
      NET_RX:          0          0      13000          0
";

    #[test]
    fn rows_are_named_by_device_and_totals_are_skipped() {
        let c = parse(INTERRUPTS_A).unwrap();
        assert_eq!(c.cpus, vec![0, 1, 2, 3]);
        assert_eq!(c.rows["24"].0, "24 eth0-TxRx-0");
        assert_eq!(c.rows["LOC"].0, "LOC Local timer interrupts");
        assert!(!c.rows.contains_key("ERR"), "a machine-wide total has no CPU to put it on");
        assert_eq!(parse(SOFT_A).unwrap().rows["NET_RX"].0, "NET_RX");
    }

    #[test]
    fn a_nic_pinned_to_one_core_is_lopsided() {
        let s = between(
            &parse(INTERRUPTS_A).unwrap(),
            &parse(INTERRUPTS_B).unwrap(),
            Some(&parse(SOFT_A).unwrap()),
            Some(&parse(SOFT_B).unwrap()),
            1.0,
        )
        .unwrap();
        // NET_RX 3000/s, eth0 2000/s, LOC 1000/s, nvme 40/s, TIMER 40/s.
        assert_eq!(s.sources[0].name, "NET_RX");
        assert!(s.sources[0].soft);
        assert_eq!(s.sources[0].busiest_cpu, 2);
        assert!(s.sources[0].is_lopsided(4));
        assert_eq!(s.sources[1].name, "24 eth0-TxRx-0");
        assert!((s.sources[1].busiest_share - 1.0).abs() < 1e-9);
        let loc = s.sources.iter().find(|x| x.name.starts_with("LOC")).unwrap();
        assert!((loc.busiest_share - 0.25).abs() < 1e-9);
        assert!(!loc.is_lopsided(4), "an evenly spread timer is the healthy case");
        assert!(!s.sources.iter().any(|x| x.name.starts_with("NMI")), "idle rows are dropped");
        assert_eq!(s.hard_ps, vec![260.0, 260.0, 2260.0, 260.0]);
        assert_eq!(s.soft_ps[2], 3010.0);
        assert!(!s.sources[0].is_lopsided(1), "one CPU has nowhere else to put it");
    }

    #[test]
    fn a_cpu_going_offline_is_not_differenced_across() {
        let a = parse(INTERRUPTS_A).unwrap();
        let mut b = parse(INTERRUPTS_B).unwrap();
        b.cpus = vec![0, 1, 3, 4];
        assert_eq!(between(&a, &b, None, None, 1.0), None);
        assert_eq!(between(&a, &a, None, None, 0.0), None);
    }

    #[test]
    fn a_counter_reset_is_not_a_negative_rate() {
        let a = parse(INTERRUPTS_B).unwrap();
        let b = parse(INTERRUPTS_A).unwrap();
        let s = between(&a, &b, None, None, 1.0).unwrap();
        assert!(s.hard_ps.iter().all(|v| *v >= 0.0), "{:?}", s.hard_ps);
    }

    #[test]
    fn reading_this_machine_is_safe() {
        let mut r = IrqReader::new();
        std::thread::sleep(Duration::from_millis(20));
        let s = r.sample();
        #[cfg(target_os = "linux")]
        assert!(s.is_some_and(|s| !s.cpus.is_empty()), "Linux has /proc/interrupts");
        #[cfg(not(target_os = "linux"))]
        assert!(s.is_none());
    }
}
