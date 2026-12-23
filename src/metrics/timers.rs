//! systemd timers that should have run and have not.
//!
//! A backup whose timer was stopped, or was left waiting by a job that never
//! ended, fails no unit: there is nothing to see but a last run that gets
//! older. systemd says when each timer runs next, so once that time has
//! passed and it has not run, it is late.

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const INTERVAL: Duration = Duration::from_secs(60);

/// Late timers listed, longest first.
const MAX_LISTED: usize = 50;

/// A timer past its next run by more than the grace period.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LateTimer {
    pub name: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub user: bool,
    /// When it was to run.
    pub due_unix: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_unix: Option<u64>,
    pub late_secs: u64,
}

impl LateTimer {
    pub fn label(&self) -> String {
        if self.user { format!("{} (user)", self.name) } else { self.name.clone() }
    }

    /// `3h late, last ran 1d 3h ago`.
    pub fn story(&self) -> String {
        let ago = |secs| crate::format::human_duration(secs);
        let now = self.due_unix + self.late_secs;
        match self.last_unix {
            Some(at) => {
                format!(
                    "{} late, last ran {} ago",
                    ago(self.late_secs),
                    ago(now.saturating_sub(at))
                )
            }
            None => format!("{} late, never ran", ago(self.late_secs)),
        }
    }
}

/// One timer as `systemctl show` describes it.
#[derive(Debug, Clone, Default, PartialEq)]
struct Timer {
    name: String,
    enabled: bool,
    active: bool,
    next_unix: Option<u64>,
    last_unix: Option<u64>,
}

/// `systemctl list-timers --all -o json`: when each runs next and last ran, in
/// microseconds, with 0 or null for never.
fn parse_list(text: &str) -> Option<Vec<Timer>> {
    let rows: Vec<serde_json::Value> = serde_json::from_str(text).ok()?;
    let secs = |v: &serde_json::Value| v.as_u64().map(|us| us / 1_000_000).filter(|s| *s > 0);
    let timers = rows.iter().filter_map(|r| {
        Some(Timer {
            name: r["unit"].as_str()?.to_string(),
            // Until said otherwise by `apply_states`.
            enabled: true,
            active: true,
            next_unix: secs(&r["next"]),
            last_unix: secs(&r["last"]),
        })
    });
    Some(timers.collect())
}

/// `systemctl show`: which of them are switched on, and running.
fn apply_states(timers: &mut [Timer], text: &str) {
    for block in text.split("\n\n") {
        let value = |key: &str| {
            block.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')).unwrap_or("")
        };
        let id = value("Id");
        if let Some(t) = timers.iter_mut().find(|t| t.name == id) {
            t.active = value("ActiveState") == "active";
            t.enabled = !matches!(value("UnitFileState"), "disabled" | "masked" | "bad");
        }
    }
}

/// Remembers when each timer was next due, because a timer that is stopped
/// forgets.
#[derive(Debug, Default)]
pub struct TimerTracker {
    due: HashMap<(String, bool), u64>,
}

impl TimerTracker {
    fn late(&mut self, timers: &[Timer], user: bool, now: u64, grace: u64) -> Vec<LateTimer> {
        let mut out = Vec::new();
        self.due.retain(|(name, u), _| *u != user || timers.iter().any(|t| t.name == *name));
        for t in timers {
            let key = (t.name.clone(), user);
            // Turned off on purpose.
            if !t.enabled && !t.active {
                self.due.remove(&key);
                continue;
            }
            let ran_since = |due: u64| t.last_unix.is_some_and(|last| last >= due);
            let due = match (self.due.get(&key).copied(), t.next_unix) {
                // Stopped, which makes systemd forget when it was due.
                (Some(was), None) if !ran_since(was) => Some(was),
                (_, next) => next.filter(|n| !ran_since(*n)),
            };
            let Some(due) = due else {
                self.due.remove(&key);
                continue;
            };
            self.due.insert(key, due);
            let late_secs = now.saturating_sub(due);
            if late_secs > grace {
                out.push(LateTimer {
                    name: t.name.clone(),
                    user,
                    due_unix: due,
                    last_unix: t.last_unix,
                    late_secs,
                });
            }
        }
        out
    }
}

fn systemctl(user: bool, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("systemctl");
    if user {
        cmd.arg("--user");
    }
    let child = cmd
        .args(args)
        .env("LC_ALL", "C")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    let out = crate::remote::wait_limited(child, Duration::from_secs(10), 4 << 20).ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn query(user: bool) -> Option<Vec<Timer>> {
    let list = systemctl(user, &["list-timers", "--all", "--no-pager", "-o", "json"])?;
    let mut timers = parse_list(&list)?;
    let states = ["show", "*.timer", "--property=Id,ActiveState,UnitFileState"];
    apply_states(&mut timers, &systemctl(user, &states)?);
    Some(timers)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimerSettings {
    pub grace: Duration,
    pub user: bool,
}

/// The late timers now. `None` where systemd is not running, or is too old
/// (before 249) to give times a program can read.
pub fn read(tracker: &mut TimerTracker, settings: TimerSettings) -> Option<Vec<LateTimer>> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let grace = settings.grace.as_secs();
    let mut late = Vec::new();
    for user in [false, true] {
        if user && !settings.user {
            continue;
        }
        let timers = match query(user) {
            Some(timers) => timers,
            // Root, or an SSH session, may well have no manager of its own.
            None if user => continue,
            None => return None,
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        late.extend(tracker.late(&timers, user, now, grace));
    }
    late.sort_by_key(|t| std::cmp::Reverse(t.late_secs));
    late.truncate(MAX_LISTED);
    Some(late)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timer(next: Option<u64>, last: Option<u64>) -> Timer {
        Timer {
            name: "backup.timer".into(),
            enabled: true,
            active: true,
            next_unix: next,
            last_unix: last,
        }
    }

    #[test]
    fn a_timer_that_missed_its_run_is_late_after_the_grace_period() {
        let mut t = TimerTracker::default();
        let mut late = |timer: Timer, now| t.late(&[timer], false, now, 600);
        assert!(late(timer(Some(10_000), Some(4000)), 9000).is_empty());
        assert!(late(timer(Some(10_000), Some(4000)), 10_500).is_empty(), "within the grace");
        let found = late(timer(Some(10_000), Some(4000)), 11_000);
        assert_eq!((found[0].late_secs, found[0].last_unix), (1000, Some(4000)));
        assert!(found[0].story().contains("last ran"), "{}", found[0].story());
        assert!(late(timer(Some(20_000), Some(11_100)), 11_200).is_empty(), "it ran after all");
    }

    /// `systemctl stop backup.timer`: still enabled, no failed unit, and
    /// systemd no longer says when it would have run.
    #[test]
    fn one_that_was_stopped_is_late_from_when_it_would_have_run() {
        let mut t = TimerTracker::default();
        t.late(&[timer(Some(10_000), Some(4000))], false, 9000, 600);
        let stopped = || Timer { active: false, ..timer(None, Some(4000)) };
        assert!(t.late(&[stopped()], false, 9500, 600).is_empty(), "its time has not come");
        let found = t.late(&[stopped()], false, 11_000, 600);
        assert_eq!((found[0].due_unix, found[0].late_secs), (10_000, 1000));
    }

    #[test]
    fn disabled_timers_and_those_never_due_are_left_out() {
        let mut t = TimerTracker::default();
        let off = Timer { enabled: false, active: false, ..timer(Some(10), None) };
        assert!(t.late(&[off], false, 99_999, 600).is_empty());
        assert!(t.late(&[timer(None, Some(5))], false, 99_999, 600).is_empty());
    }

    #[test]
    fn systemds_own_spelling_is_understood() {
        let list = r#"[{"next":1798052940000000,"left":1,"last":1798051145342202,"passed":5,
            "unit":"a.timer","activates":"a.service"},
            {"next":0,"last":null,"unit":"b.timer","activates":"b.service"}]"#;
        let mut found = parse_list(list).unwrap();
        assert_eq!(found[0].next_unix, Some(1_798_052_940));
        assert_eq!(found[0].last_unix, Some(1_798_051_145));
        assert_eq!((found[1].next_unix, found[1].last_unix), (None, None));
        apply_states(
            &mut found,
            "Id=b.timer\nActiveState=inactive\nUnitFileState=disabled\n\n\
             Id=a.timer\nActiveState=active\nUnitFileState=static\n",
        );
        assert!(found[0].enabled && found[0].active && !found[1].enabled && !found[1].active);
        // A systemd that knows no JSON answers with a table.
        assert_eq!(parse_list("NEXT LEFT LAST\n"), None);
    }
}
