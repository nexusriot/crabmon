//! Something read every so often on a thread of its own.
//!
//! What runs a program, walks many files or asks a slow device has no place
//! in front of a sample. Each of these has a thread that reads, waits and
//! reads again, and the sample takes whatever was read last.

use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

pub struct Periodic<T> {
    shared: Arc<(Mutex<Option<T>>, Condvar)>,
    /// Until when a sample waits for the first reading, so `--once` has one.
    first_by: Instant,
    /// Dropped with this, which is how the thread learns to stop.
    _stop: mpsc::Sender<()>,
}

impl<T: Clone + Send + 'static> Periodic<T> {
    /// How long the first reading is waited for, all samples together.
    const FIRST_WAIT: Duration = Duration::from_secs(2);

    pub fn spawn(
        name: &str,
        interval: Duration,
        mut read: impl FnMut() -> T + Send + 'static,
    ) -> Periodic<T> {
        let shared = Arc::new((Mutex::new(None), Condvar::new()));
        let (stop, stopped) = mpsc::channel::<()>();
        let worker = shared.clone();
        let _ = std::thread::Builder::new().name(format!("crabmon-{name}")).spawn(move || {
            loop {
                let found = read();
                if let Ok(mut latest) = worker.0.lock() {
                    *latest = Some(found);
                }
                worker.1.notify_all();
                match stopped.recv_timeout(interval) {
                    Err(RecvTimeoutError::Timeout) => {}
                    _ => break,
                }
            }
        });
        Periodic { shared, first_by: Instant::now() + Self::FIRST_WAIT, _stop: stop }
    }

    /// The last reading, if there has been one.
    pub fn peek(&self) -> Option<T> {
        self.shared.0.lock().ok()?.clone()
    }

    /// Whether there has been a reading yet.
    pub fn has_read(&self) -> bool {
        self.shared.0.lock().is_ok_and(|v| v.is_some())
    }

    /// The last reading, waiting a little for the first. `None` if there has
    /// been none, which is not the same as one that found nothing.
    pub fn latest(&self) -> Option<T> {
        let latest = self.shared.0.lock().ok()?;
        if latest.is_some() {
            return latest.clone();
        }
        let left = self.first_by.saturating_duration_since(Instant::now());
        let unread = |v: &mut Option<T>| v.is_none();
        self.shared.1.wait_timeout_while(latest, left, unread).ok()?.0.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_reading_is_waited_for_and_later_ones_are_not() {
        let mut n = 0;
        let p = Periodic::spawn("test", Duration::from_millis(5), move || {
            std::thread::sleep(Duration::from_millis(20));
            n += 1;
            n
        });
        assert!(p.latest().is_some_and(|n| n >= 1));
        std::thread::sleep(Duration::from_millis(120));
        let start = Instant::now();
        assert!(p.latest().is_some_and(|n| n >= 2));
        assert!(start.elapsed() < Duration::from_millis(15));
    }
}
