//! Process-local diagnostics. These never travel in the sampled host's snapshot.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Losses {
    pub skipped_frames: u64,
    pub dropped_notes: u64,
}

impl Losses {
    pub fn add(&mut self, other: Self) {
        self.skipped_frames = self.skipped_frames.saturating_add(other.skipped_frames);
        self.dropped_notes = self.dropped_notes.saturating_add(other.dropped_notes);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Collector {
    pub duration: Duration,
    pub last_success: Option<u64>,
    pub available: bool,
    pub losses: Losses,
}

impl Collector {
    pub fn observe(&mut self, duration: Duration, available: bool) {
        self.duration = duration;
        self.available = available;
        if available {
            self.last_success =
                SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|t| t.as_secs());
        }
    }
}

/// The whole of one sample, as opposed to a part of it.
pub const TOTAL: &str = "snapshot";

/// A part timed inside another part, which must not be counted twice.
fn is_nested(part: &str) -> bool {
    part == "process_network"
}

/// How long each part of sampling takes, for whoever is looking. The same
/// timings as `[serve] collector_metrics`, added up while somebody is, and
/// not taken at all while nobody is. Nothing more is read for them.
#[derive(Debug, Default)]
pub struct Timings {
    watched: AtomicBool,
    spent: Mutex<Spent>,
}

/// Time by part, over some number of samples.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Spent {
    pub samples: u32,
    parts: BTreeMap<&'static str, Duration>,
}

impl Timings {
    /// Start adding up from nothing, or stop.
    pub fn watch(&self, on: bool) {
        if self.watched.swap(on, Ordering::Relaxed) != on
            && let Ok(mut spent) = self.spent.lock()
        {
            *spent = Spent::default();
        }
    }

    pub fn is_watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    /// Take in one sample's timings.
    pub fn add(&self, parts: impl IntoIterator<Item = (&'static str, Duration)>) {
        let Ok(mut spent) = self.spent.lock() else { return };
        spent.samples += 1;
        for (part, took) in parts {
            *spent.parts.entry(part).or_default() += took;
        }
    }

    pub fn spent(&self) -> Spent {
        self.spent.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

impl Spent {
    fn mean(&self, sum: Duration) -> Duration {
        sum / self.samples.max(1)
    }

    /// The average sample, from start to end.
    pub fn total(&self) -> Duration {
        self.mean(self.parts.get(TOTAL).copied().unwrap_or_default())
    }

    /// What each part of the average sample took, longest first. They leave
    /// out only what lies between one part and the next.
    pub fn parts(&self) -> Vec<(&'static str, Duration)> {
        let own = self.parts.iter().filter(|(part, _)| **part != TOTAL && !is_nested(part));
        let mut out: Vec<_> = own.map(|(part, sum)| (*part, self.mean(*sum))).collect();
        out.sort_by_key(|(_, took)| std::cmp::Reverse(*took));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timings_are_averaged_while_watched_and_forgotten_after() {
        let t = Timings::default();
        t.watch(true);
        let ms = Duration::from_millis;
        t.add([("processes", ms(6)), ("process_network", ms(4)), ("disks", ms(1)), (TOTAL, ms(8))]);
        t.add([
            ("processes", ms(8)),
            ("process_network", ms(4)),
            ("disks", ms(3)),
            (TOTAL, ms(12)),
        ]);
        t.watch(true);
        let spent = t.spent();
        assert_eq!((spent.samples, spent.total()), (2, ms(10)));
        assert_eq!(spent.parts(), [("processes", ms(7)), ("disks", ms(2))]);
        t.watch(false);
        assert_eq!(t.spent(), Spent::default());
        assert!(t.spent().parts().is_empty() && t.spent().total().is_zero());
    }
}
