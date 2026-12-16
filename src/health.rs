//! Process-local diagnostics. These never travel in the sampled host's snapshot.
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
