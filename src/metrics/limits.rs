//! The kernel's own ceilings: open files, process ids and threads.
//!
//! Reaching one gives "Resource temporarily unavailable" or "Too many open
//! files in system" on a machine that looks idle, from programs that have
//! nothing to do with whichever used them up.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

pub const LIMIT_SERIES: [&str; 3] = ["files", "pids", "threads"];

/// From this share on, the header mentions one.
pub const LIMIT_WARN_PERCENT: f64 = 80.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SystemLimits {
    /// Open file handles, machine-wide.
    pub files: u64,
    pub files_max: u64,
    /// Processes and threads: each takes an id, and each counts against both
    /// of the ceilings below.
    pub tasks: u64,
    pub pid_max: u64,
    pub threads_max: u64,
}

impl SystemLimits {
    /// What a limit is called, how much of it is used, and what it is.
    pub fn each(&self) -> [(&'static str, u64, u64); 3] {
        [
            ("files", self.files, self.files_max),
            ("pids", self.tasks, self.pid_max),
            ("threads", self.tasks, self.threads_max),
        ]
    }

    pub fn percent(&self, name: &str) -> Option<f64> {
        let (_, used, max) = self.each().into_iter().find(|(n, ..)| *n == name)?;
        (max > 0).then(|| used as f64 * 100.0 / max as f64)
    }

    /// The one nearest its ceiling, from 80% on: `pids 84%`.
    pub fn trouble(&self) -> Option<String> {
        LIMIT_SERIES
            .into_iter()
            .filter_map(|n| Some((n, self.percent(n)?)))
            .filter(|(_, p)| *p >= LIMIT_WARN_PERCENT)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, p)| format!("{n} {p:.0}%"))
    }
}

/// `17213 0 9223372036854775807`: in use, free, ceiling.
fn parse_file_nr(text: &str) -> Option<(u64, u64)> {
    let mut it = text.split_whitespace().map(|v| v.parse().ok());
    let (used, free, max): (u64, u64, u64) = (it.next()??, it.next()??, it.next()??);
    Some((used.saturating_sub(free), max))
}

/// The task count in `/proc/loadavg`: `2.50 3.30 3.23 1/2320 153039`.
fn parse_tasks(text: &str) -> Option<u64> {
    text.split_whitespace().nth(3)?.split_once('/')?.1.parse().ok()
}

/// Ceilings are settings, and are read again only this often.
const SETTINGS_EVERY: Duration = Duration::from_secs(30);

#[derive(Default)]
pub struct LimitReader {
    ceilings: Option<(Instant, u64, u64)>,
}

impl LimitReader {
    /// `None` where the kernel does not say, which is anywhere but Linux.
    pub fn sample(&mut self) -> Option<SystemLimits> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        let read = |path: &str| super::procfs::read(path).ok();
        let (files, files_max) = parse_file_nr(&read("/proc/sys/fs/file-nr")?)?;
        let tasks = parse_tasks(&read("/proc/loadavg")?)?;
        let known = self.ceilings.filter(|(at, ..)| at.elapsed() < SETTINGS_EVERY);
        let (pid_max, threads_max) = match known {
            Some((_, pids, threads)) => (pids, threads),
            None => {
                let number = |path: &str| read(path)?.trim().parse().ok();
                let pids = number("/proc/sys/kernel/pid_max")?;
                let threads = number("/proc/sys/kernel/threads-max")?;
                self.ceilings = Some((Instant::now(), pids, threads));
                (pids, threads)
            }
        };
        Some(SystemLimits { files, files_max, tasks, pid_max, threads_max })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_figures_are_read_as_it_writes_them() {
        assert_eq!(
            parse_file_nr("17213\t0\t9223372036854775807\n"),
            Some((17213, i64::MAX as u64))
        );
        assert_eq!(parse_file_nr("17213\n"), None);
        assert_eq!(parse_tasks("2.50 3.30 3.23 1/2320 153039\n"), Some(2320));
        assert_eq!(parse_tasks(""), None);
    }

    #[test]
    fn only_the_limit_nearest_its_ceiling_is_mentioned_and_only_from_80() {
        let mut l =
            SystemLimits { files: 10, files_max: 100, tasks: 79, pid_max: 100, threads_max: 200 };
        assert_eq!(l.trouble(), None);
        l.tasks = 170;
        l.pid_max = 200;
        l.threads_max = 180;
        assert_eq!(l.trouble().as_deref(), Some("threads 94%"));
        assert_eq!(l.percent("sockets"), None);
        assert_eq!(SystemLimits::default().percent("pids"), None, "no ceiling is not 0%");
    }
}
