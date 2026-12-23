//! What the hardware says is wrong with it: memory errors, a CPU slowing
//! itself down because it is hot, and fans that have stopped.
//!
//! ECC memory corrects a flipped bit and tells nobody. The kernel counts it
//! against the module it came from, and a module that keeps doing it is one
//! to replace before it does something that cannot be corrected.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

pub const HARDWARE_SERIES: [&str; 4] = ["ecc", "uncorrected", "throttle", "fan"];

/// Often enough for a fault, and seldom enough for slow sensor chips.
pub const INTERVAL: Duration = Duration::from_secs(10);

/// How far back throttling is counted.
const WINDOW: Duration = Duration::from_secs(60);

/// A memory module that has had errors since the machine started.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryErrors {
    /// The board's name for the slot where it has one, or `mc0 dimm2`.
    pub dimm: String,
    pub corrected: u64,
    pub uncorrected: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Fan {
    pub label: String,
    pub rpm: u64,
    /// Not turning, and seen turning earlier.
    pub stopped: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hardware {
    /// Whether anything here counts memory errors. Without it, no errors
    /// means nobody was looking.
    pub ecc: bool,
    pub memory: Vec<MemoryErrors>,
    /// Times a CPU slowed down for its temperature in the last minute.
    /// `None` where it does not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub throttled: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fans: Vec<Fan>,
}

impl Hardware {
    fn is_empty(&self) -> bool {
        !self.ecc && self.throttled.is_none() && self.fans.is_empty()
    }

    /// What a `hardware` rule's target covers, by name. `None` where nothing
    /// here reports it.
    pub fn readings(&self, target: &str) -> Option<Vec<(String, u64)>> {
        let memory = |pick: fn(&MemoryErrors) -> u64| {
            let list = self.memory.iter().map(|m| (m.dimm.clone(), pick(m)));
            self.ecc.then(|| list.collect::<Vec<_>>())
        };
        let fans = || {
            let list = self.fans.iter().map(|f| (f.label.clone(), u64::from(f.stopped)));
            (!self.fans.is_empty()).then(|| list.collect::<Vec<_>>())
        };
        let throttled = || self.throttled.map(|n| vec![("cpu".to_string(), n)]);
        match target {
            "ecc" => memory(|m| m.corrected),
            "uncorrected" => memory(|m| m.uncorrected),
            "throttle" => throttled(),
            "fan" => fans(),
            "" => {
                let parts = [memory(|m| m.corrected + m.uncorrected), throttled(), fans()];
                let known: Vec<_> = parts.into_iter().flatten().collect();
                (!known.is_empty()).then(|| known.concat())
            }
            _ => None,
        }
    }

    /// The worst thing to say, short enough for a panel's title, and whether
    /// it is more than a warning.
    pub fn trouble(&self) -> Option<(String, bool)> {
        if let Some(m) = self.memory.iter().find(|m| m.uncorrected > 0) {
            return Some((format!("{} memory errors {}", m.uncorrected, m.dimm), true));
        }
        if self.throttled.is_some_and(|n| n > 0) {
            return Some(("CPU throttling".into(), false));
        }
        if let Some(fan) = self.fans.iter().find(|f| f.stopped) {
            return Some((format!("{} stopped", fan.label), false));
        }
        let worst = self.memory.iter().filter(|m| m.corrected > 0).max_by_key(|m| m.corrected)?;
        Some((format!("{} ECC {}", worst.corrected, worst.dimm), false))
    }
}

fn text(path: PathBuf) -> Option<String> {
    Some(fs::read_to_string(path).ok()?.trim().to_string())
}

fn number(path: PathBuf) -> Option<u64> {
    text(path)?.parse().ok()
}

/// Entries of `dir` whose name is `prefix` and a number, in that order.
fn numbered(dir: &Path, prefix: &str) -> Vec<(u32, PathBuf)> {
    let mut out: Vec<(u32, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_str()?.strip_prefix(prefix)?.parse().ok()?;
            Some((n, e.path()))
        })
        .collect();
    out.sort();
    out
}

/// Modules with errors, and whether any memory controller counts them.
fn memory_errors(edac: &Path) -> (bool, Vec<MemoryErrors>) {
    let mut out = Vec::new();
    let controllers = numbered(edac, "mc");
    for (mc, dir) in &controllers {
        let (mut corrected, mut uncorrected) = (0, 0);
        // Some drivers list modules as `rankN`.
        for prefix in ["dimm", "rank"] {
            for (n, dimm) in numbered(dir, prefix) {
                let ce = number(dimm.join("dimm_ce_count")).unwrap_or(0);
                let ue = number(dimm.join("dimm_ue_count")).unwrap_or(0);
                corrected += ce;
                uncorrected += ue;
                if ce + ue > 0 {
                    let label = text(dimm.join("dimm_label")).filter(|l| !l.is_empty());
                    let dimm = label.unwrap_or_else(|| format!("mc{mc} {prefix}{n}"));
                    out.push(MemoryErrors { dimm, corrected: ce, uncorrected: ue });
                }
            }
        }
        // Errors the controller saw and could not place.
        let total = |name: &str| number(dir.join(name)).unwrap_or(0);
        let ce = total("ce_count").saturating_sub(corrected);
        let ue = total("ue_count").saturating_sub(uncorrected);
        if ce + ue > 0 {
            let dimm = format!("mc{mc}, module unknown");
            out.push(MemoryErrors { dimm, corrected: ce, uncorrected: ue });
        }
    }
    (!controllers.is_empty(), out)
}

/// Graphics cards stop their fans when they are cool, and mean to.
fn stops_by_design(chip: &str) -> bool {
    matches!(chip, "amdgpu" | "radeon" | "nouveau" | "nvidia" | "i915" | "xe")
}

pub struct HardwareReader {
    sys: PathBuf,
    /// The throttle counters as first read, or last seen; and when each new
    /// throttling was noticed.
    throttle: Option<u64>,
    recent: VecDeque<(Instant, u64)>,
    turning: HashSet<String>,
}

impl Default for HardwareReader {
    fn default() -> Self {
        Self::at("/sys")
    }
}

impl HardwareReader {
    pub fn at(sys: impl Into<PathBuf>) -> HardwareReader {
        HardwareReader {
            sys: sys.into(),
            throttle: None,
            recent: VecDeque::new(),
            turning: HashSet::new(),
        }
    }

    /// `None` where nothing here reports on itself: most virtual machines.
    pub fn read(&mut self) -> Option<Hardware> {
        let (ecc, memory) = memory_errors(&self.sys.join("devices/system/edac/mc"));
        let throttled = self.throttling(Instant::now());
        let fans = self.fans();
        Some(Hardware { ecc, memory, throttled, fans }).filter(|h| !h.is_empty())
    }

    /// The counters run from boot, and one hot afternoon in March is not
    /// news. Only what is added while watching counts.
    fn throttling(&mut self, now: Instant) -> Option<u64> {
        let total = numbered(&self.sys.join("devices/system/cpu"), "cpu")
            .into_iter()
            .filter_map(|(_, cpu)| number(cpu.join("thermal_throttle/core_throttle_count")))
            .fold(None, |sum: Option<u64>, n| Some(sum.unwrap_or(0) + n))?;
        // A CPU taken offline takes its count with it.
        let added = self.throttle.replace(total).map_or(0, |was| total.saturating_sub(was));
        if added > 0 {
            self.recent.push_back((now, added));
        }
        while self.recent.front().is_some_and(|(at, _)| now.duration_since(*at) > WINDOW) {
            self.recent.pop_front();
        }
        Some(self.recent.iter().map(|(_, n)| n).sum())
    }

    fn fans(&mut self) -> Vec<Fan> {
        let mut found: BTreeMap<String, Fan> = BTreeMap::new();
        for (n, chip_dir) in numbered(&self.sys.join("class/hwmon"), "hwmon") {
            let chip = text(chip_dir.join("name")).unwrap_or_else(|| format!("hwmon{n}"));
            for i in 1..=16 {
                let Some(rpm) = number(chip_dir.join(format!("fan{i}_input"))) else { continue };
                let name = text(chip_dir.join(format!("fan{i}_label")))
                    .filter(|l| !l.is_empty())
                    .unwrap_or_else(|| format!("fan{i}"));
                let mut label = format!("{chip} {name}");
                if found.contains_key(&label) {
                    label = format!("{label} #{n}");
                }
                if rpm > 0 && !stops_by_design(&chip) {
                    self.turning.insert(label.clone());
                }
                // An empty header reads zero for ever, and is not a fan.
                let stopped = rpm == 0 && self.turning.contains(&label);
                if rpm > 0 || stopped {
                    found.insert(label.clone(), Fan { label, rpm, stopped });
                }
            }
        }
        found.into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Sys(PathBuf);

    impl Sys {
        fn new(name: &str) -> Sys {
            let dir =
                std::env::temp_dir().join(format!("crabmon-hw-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            Sys(dir)
        }

        fn set(&self, path: &str, value: &str) {
            let path = self.0.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, format!("{value}\n")).unwrap();
        }
    }

    impl Drop for Sys {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_memory_error_names_the_module() {
        let sys = Sys::new("ecc");
        let mc = "devices/system/edac/mc/mc0";
        for (file, value) in [
            ("ce_count", "4"),
            ("ue_count", "0"),
            ("dimm0/dimm_ce_count", "3"),
            ("dimm0/dimm_ue_count", "0"),
            ("dimm0/dimm_label", "DIMM_A1"),
            ("dimm1/dimm_ce_count", "0"),
            ("dimm1/dimm_ue_count", "0"),
        ] {
            sys.set(&format!("{mc}/{file}"), value);
        }
        let mut r = HardwareReader::at(&sys.0);
        let h = r.read().unwrap();
        assert_eq!(h.memory.len(), 2, "{h:?}");
        assert_eq!((h.memory[0].dimm.as_str(), h.memory[0].corrected), ("DIMM_A1", 3));
        assert_eq!(h.memory[1].dimm, "mc0, module unknown");
        assert_eq!(h.trouble(), Some(("3 ECC DIMM_A1".into(), false)));

        sys.set(&format!("{mc}/dimm1/dimm_ue_count"), "1");
        let h = r.read().unwrap();
        assert_eq!(h.trouble(), Some(("1 memory errors mc0 dimm1".into(), true)));
        assert!(h.readings("uncorrected").unwrap().contains(&("mc0 dimm1".into(), 1)));
        assert_eq!(h.readings("throttle"), None, "not reported is not zero");
    }

    #[test]
    fn throttling_before_crabmon_started_does_not_count() {
        let sys = Sys::new("throttle");
        let file = "devices/system/cpu/cpu0/thermal_throttle/core_throttle_count";
        sys.set(file, "9000");
        let mut r = HardwareReader::at(&sys.0);
        let start = Instant::now();
        assert_eq!(r.throttling(start), Some(0));
        sys.set(file, "9002");
        assert_eq!(r.throttling(start), Some(2));
        assert_eq!(r.throttling(start + WINDOW), Some(2));
        assert_eq!(r.throttling(start + WINDOW * 2), Some(0), "and it is over when it stops");
    }

    #[test]
    fn a_fan_at_zero_matters_only_if_it_was_turning() {
        let sys = Sys::new("fan");
        sys.set("class/hwmon/hwmon2/name", "nct6775");
        sys.set("class/hwmon/hwmon2/fan1_input", "1200");
        sys.set("class/hwmon/hwmon2/fan1_label", "CPU Fan");
        sys.set("class/hwmon/hwmon2/fan2_input", "0");
        sys.set("class/hwmon/hwmon3/name", "amdgpu");
        sys.set("class/hwmon/hwmon3/fan1_input", "900");
        let mut r = HardwareReader::at(&sys.0);
        let fans = r.read().unwrap().fans;
        assert_eq!(fans.len(), 2, "an empty header is not a fan: {fans:?}");
        assert!(fans.iter().all(|f| !f.stopped));
        sys.set("class/hwmon/hwmon2/fan1_input", "0");
        sys.set("class/hwmon/hwmon3/fan1_input", "0");
        let h = r.read().unwrap();
        assert_eq!(h.trouble(), Some(("nct6775 CPU Fan stopped".into(), false)));
        assert_eq!(h.fans.len(), 1, "a graphics card means to stop its own: {h:?}");
    }

    #[test]
    fn a_machine_that_says_nothing_about_itself_has_no_reading() {
        let sys = Sys::new("none");
        assert_eq!(HardwareReader::at(&sys.0).read(), None);
    }
}
