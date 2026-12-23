//! What has been announced, kept across a restart.
//!
//! An exporter that is restarted while a disk is full used to page about it
//! again, and one that was down while the disk was emptied never said it was
//! over, which leaves an incident open in somebody's pager for good.
//!
//! One small JSON file per role, beside the events log, replaced whole each
//! time something changes. The interface and an exporter on one machine each
//! announce what they see, so each has its own.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::alerts::{AlertEngine, SavedAlert};

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct File {
    version: u32,
    hosts: BTreeMap<String, Vec<SavedAlert>>,
}

const VERSION: u32 = 1;

/// Largest state file read back: far above what the caps on rules and their
/// subjects can write.
const MAX_BYTES: u64 = 16 << 20;

#[derive(Debug)]
pub struct AlertStore {
    path: PathBuf,
    hosts: BTreeMap<String, Vec<SavedAlert>>,
    changed: bool,
    /// A write failed and that has been said.
    failing: bool,
}

/// Where the state of a crabmon doing `role` is kept. `identity` tells apart
/// two of one role, such as exporters with different configs.
pub fn path(cfg: &crate::config::EventsConfig, role: &str, identity: &str) -> PathBuf {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in identity.bytes() {
        hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
    }
    crate::eventlog::path(cfg).with_file_name(format!("alerts-{role}-{:08x}.json", hash as u32))
}

impl AlertStore {
    /// Read `path`. A file that is missing or cannot be understood starts
    /// clean, and the second value says so.
    pub fn open(path: &Path) -> (AlertStore, Option<String>) {
        let (hosts, note) = match read(path) {
            Ok(Some(hosts)) => (hosts, None),
            Ok(None) => (
                BTreeMap::new(),
                Some(format!("no saved alert state in {}; starting clean", path.display())),
            ),
            Err(e) => (
                BTreeMap::new(),
                Some(format!("alert state in {}: {e}; starting clean", path.display())),
            ),
        };
        (AlertStore { path: path.to_path_buf(), hosts, changed: false, failing: false }, note)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Hand `engine` what was remembered about `host`.
    pub fn restore(&self, host: &str, engine: &mut AlertEngine) {
        if let Some(saved) = self.hosts.get(host) {
            engine.restore(saved);
        }
    }

    /// Take down what `engine` has announced about `host`.
    pub fn note(&mut self, host: &str, engine: &AlertEngine) {
        let now = engine.saved();
        if self.hosts.get(host).map_or(now.is_empty(), |was| *was == now) {
            return;
        }
        match now.is_empty() {
            true => self.hosts.remove(host),
            false => self.hosts.insert(host.to_string(), now),
        };
        self.changed = true;
    }

    /// Write what changed, if anything did. Returns a line the first time it
    /// cannot be written, and again only after it has worked in between.
    pub fn flush(&mut self) -> Option<String> {
        if !self.changed {
            return None;
        }
        match self.write() {
            Ok(()) => {
                self.changed = false;
                self.failing = false;
                None
            }
            Err(e) if !self.failing => {
                self.failing = true;
                Some(format!(
                    "alert state could not be saved to {}: {e}; a restart may page again",
                    self.path.display()
                ))
            }
            Err(_) => None,
        }
    }

    fn write(&self) -> std::io::Result<()> {
        use std::io::Write;
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = File { version: VERSION, hosts: self.hosts.clone() };
        let tmp = self.path.with_extension(format!("json.{}.tmp", std::process::id()));
        // To disk before the rename, or a power cut can leave the new name on
        // an empty file.
        let written = std::fs::File::create(&tmp)
            .and_then(|mut f| {
                f.write_all(&serde_json::to_vec_pretty(&file)?)?;
                f.sync_all()
            })
            .and_then(|()| std::fs::rename(&tmp, &self.path));
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        written
    }
}

fn read(path: &Path) -> Result<Option<BTreeMap<String, Vec<SavedAlert>>>, String> {
    use std::io::Read;
    if !path.exists() {
        return Ok(None);
    }
    let file = crate::audit::open_regular(path).ok_or("not a readable file")?;
    let mut text = String::new();
    file.take(MAX_BYTES).read_to_string(&mut text).map_err(|e| e.to_string())?;
    let file: File = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    match file.version {
        VERSION => Ok(Some(file.hosts)),
        v => Err(format!("written by another version of crabmon (format {v})")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alerts::{AlertKind, AlertRule};
    use crate::metrics::{CpuSample, Snapshot};

    fn rule(threshold: f64) -> AlertRule {
        AlertRule { name: "hot".into(), kind: AlertKind::Cpu, threshold, ..Default::default() }
    }

    fn cpu(pct: f32, at: u64) -> Snapshot {
        Snapshot {
            cpu: CpuSample { per_core: vec![pct], freq_mhz: vec![] },
            taken_at_unix: at,
            ..Default::default()
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crabmon-state-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One life of an exporter: open, restore, see `frames`, save.
    fn run(path: &Path, rule: AlertRule, frames: &[Snapshot]) -> Vec<bool> {
        let (mut store, _) = AlertStore::open(path);
        let mut engine = AlertEngine::new(vec![rule]);
        store.restore("h", &mut engine);
        for f in frames {
            engine.evaluate(f, 0);
            store.note("h", &engine);
        }
        assert_eq!(store.flush(), None);
        engine.take_notices().iter().map(|c| c.firing).collect()
    }

    #[test]
    fn a_restart_neither_pages_again_nor_loses_the_recovery() {
        let dir = scratch("restart");
        let path = dir.join("s.json");
        assert_eq!(run(&path, rule(90.0), &[cpu(95.0, 1)]), [true]);
        assert_eq!(run(&path, rule(90.0), &[cpu(95.0, 2)]), [false; 0], "still firing is not news");
        assert_eq!(run(&path, rule(90.0), &[cpu(5.0, 3)]), [false], "it ended while down");
        assert_eq!(run(&path, rule(90.0), &[cpu(5.0, 4)]), [false; 0], "and that is said once");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_edited_rule_starts_afresh_and_an_edited_hook_does_not() {
        let dir = scratch("edited");
        let path = dir.join("s.json");
        assert_eq!(run(&path, rule(90.0), &[cpu(95.0, 1)]), [true]);
        let hook = AlertRule { command: "page".into(), ..rule(90.0) };
        assert_eq!(run(&path, hook, &[cpu(95.0, 2)]), [false; 0]);
        assert_eq!(run(&path, rule(80.0), &[cpu(95.0, 3)]), [true]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_damaged_file_starts_clean_and_says_so() {
        let dir = scratch("damaged");
        let path = dir.join("s.json");
        assert!(AlertStore::open(&path).1.unwrap().contains("no saved alert state"));
        for bad in ["", "{\"version\":1,\"hosts\":{", "{\"version\":99}", "\u{0}\u{0}"] {
            std::fs::write(&path, bad).unwrap();
            let (store, note) = AlertStore::open(&path);
            assert!(store.hosts.is_empty());
            assert!(note.unwrap().contains("starting clean"), "{bad:?}");
        }
        // And is replaced by a good one, with nothing left lying about.
        assert_eq!(run(&path, rule(90.0), &[cpu(95.0, 1)]), [true]);
        assert_eq!(AlertStore::open(&path).1, None);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn roles_and_configs_do_not_share_a_file() {
        let cfg = crate::config::EventsConfig::default();
        let a = path(&cfg, "tui", "/etc/a.toml");
        assert_ne!(a, path(&cfg, "serve", "/etc/a.toml"));
        assert_ne!(a, path(&cfg, "tui", "/etc/b.toml"));
        assert_eq!(a, path(&cfg, "tui", "/etc/a.toml"));
    }

    #[test]
    fn a_directory_that_cannot_be_written_is_reported_once() {
        let (mut store, _) = AlertStore::open(Path::new("/proc/nope/s.json"));
        let mut engine = AlertEngine::new(vec![rule(90.0)]);
        engine.evaluate(&cpu(95.0, 1), 0);
        store.note("h", &engine);
        assert!(store.flush().unwrap().contains("could not be saved"));
        assert_eq!(store.flush(), None);
    }
}
