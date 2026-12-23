//! The events timeline on disk: what `E` lists, kept across restarts.
//!
//! One JSON object per line, appended as each event happens, so a kill loses
//! nothing that was on screen. It is written and rotated by the same two
//! functions as the action log, and like that log it is best effort: a full
//! disk must not stop the monitoring.
//!
//! Every line names the machine it is about. One log serves this host, hosts
//! watched over `--remote` and whole fleets, and each session reads back only
//! the hosts it is watching.

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::events::{Event, Source};

/// How far apart two reports of one event may be and still be one event:
/// two crabmons on one machine sample it at different moments.
const SAME_WITHIN: u64 = 10;

/// The host a fleet's own actions are logged under; they are about none of
/// its machines in particular.
pub const FLEET: &str = "(fleet)";

/// Where a session's events go and come from.
#[derive(Debug, Clone)]
pub struct EventLog {
    path: PathBuf,
    max_bytes: u64,
    /// The name written for an event the timeline gives no host: this
    /// machine, or the one host `--remote` names.
    host: String,
}

impl EventLog {
    /// `None` when `[events] persist` is off.
    pub fn configured(cfg: &crate::config::EventsConfig, host: &str) -> Option<EventLog> {
        cfg.persist.then(|| EventLog {
            path: path(cfg),
            max_bytes: cfg.max_bytes,
            host: host.to_string(),
        })
    }

    pub fn append(&self, event: &Event) {
        let mut event = event.clone();
        if event.host.is_empty() {
            event.host = self.host.clone();
        }
        if let Ok(line) = serde_json::to_string(&event) {
            crate::audit::append(&self.path, &line, self.max_bytes);
        }
    }

    /// The last `limit` events about the hosts being watched, oldest first,
    /// with this session's own host left blank as the timeline has it.
    pub fn load(&self, fleet: &[String], limit: usize) -> Vec<Event> {
        let mut events = read(&self.path);
        events.retain(|e| e.host == self.host || fleet.contains(&e.host));
        let mut events = events.split_off(events.len().saturating_sub(limit));
        for e in events.iter_mut().filter(|e| e.host == self.host) {
            e.host.clear();
        }
        events
    }
}

/// This machine's name in the log.
pub fn local_host() -> String {
    sysinfo::System::host_name().unwrap_or_else(|_| "localhost".into())
}

/// The file `[events]` names, or the default beside the action log.
pub fn path(cfg: &crate::config::EventsConfig) -> PathBuf {
    match cfg.path.is_empty() {
        true => crate::audit::default_path().with_file_name("events.jsonl"),
        false => PathBuf::from(&cfg.path),
    }
}

/// Every event in the log, its rotated half included, oldest first and each
/// once. A line that does not parse is skipped: it is half a line from a
/// machine that lost power, or from a newer crabmon.
pub fn read(path: &Path) -> Vec<Event> {
    let mut events: Vec<Event> = Vec::new();
    for file in [crate::audit::rotated_path(path), path.to_path_buf()] {
        let mut bytes = Vec::new();
        if crate::audit::open_regular(&file)
            .and_then(|mut f| f.read_to_end(&mut bytes).ok())
            .is_none()
        {
            continue;
        }
        events.extend(
            bytes
                .split(|b| *b == b'\n')
                .filter_map(|line| serde_json::from_slice::<Event>(line).ok()),
        );
    }
    once_each(events)
}

/// Several logs' events as one timeline, oldest first and each once.
pub fn once_each(mut events: Vec<Event>) -> Vec<Event> {
    events.sort_by_key(|e| e.at_unix);
    let mut out: Vec<Event> = Vec::with_capacity(events.len());
    // The kernel numbers its messages, so one read again after a restart is
    // recognised however far its two timestamps are apart.
    let mut kernel: std::collections::HashMap<(String, u64), Vec<u64>> = Default::default();
    for e in events {
        if let Some(id) = e.kernel {
            let boots = kernel.entry((e.host.clone(), id.seq)).or_default();
            if boots.iter().any(|b| id.same_boot(*b)) {
                continue;
            }
            boots.push(id.boot);
        }
        let again =
            out.iter().rev().take_while(|o| e.at_unix - o.at_unix <= SAME_WITHIN).any(|o| {
                // Actions and notes are written once, by whoever made them.
                !matches!(e.source, Source::Action | Source::Note)
                    && e.kernel.is_none()
                    && same(o, &e)
            });
        if !again {
            out.push(e);
        }
    }
    out
}

fn same(a: &Event, b: &Event) -> bool {
    a.source == b.source && a.host == b.host && a.text == b.text
}

/// `--events`: one line per event, oldest first, the way a journal reads.
pub fn to_text(events: &[Event]) -> String {
    let width = events.iter().map(|e| e.host.chars().count()).max().unwrap_or(0).min(24);
    let mut out = String::new();
    for e in events {
        // Process names and unit descriptions are other people's text, and
        // this goes to a terminal.
        let clean = |s: &str| s.replace(|c: char| c.is_control(), " ");
        out.push_str(&format!(
            "{}  {:<width$}  {:<7}  {:<4}  {}\n",
            crate::incident::stamp(e.at_unix),
            clean(&e.host),
            e.source.label(),
            e.level.label(),
            clean(&e.text),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{KernelId, Level, Subject};

    fn scratch(tag: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("crabmon-events-{tag}-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(crate::audit::rotated_path(&path));
        path
    }

    fn log(path: &Path, host: &str) -> EventLog {
        EventLog { path: path.to_path_buf(), max_bytes: 0, host: host.into() }
    }

    fn event(at_unix: u64, host: &str, text: &str) -> Event {
        Event {
            at_unix,
            source: Source::Unit,
            level: Level::Crit,
            host: host.into(),
            text: text.into(),
            subject: Some(Subject::Unit { name: "db.service".into(), user: false }),
            kernel: None,
        }
    }

    #[test]
    fn a_session_reads_back_its_own_hosts_and_no_others() {
        let path = scratch("hosts");
        log(&path, "laptop").append(&event(1, "", "here"));
        log(&path, "web-1").append(&event(2, "", "there"));
        log(&path, FLEET).append(&event(3, "web-1", "in a fleet"));
        log(&path, FLEET).append(&event(4, "", "silenced"));

        assert_eq!(log(&path, "laptop").load(&[], 10), [event(1, "", "here")]);
        let one: Vec<_> = log(&path, "web-1").load(&[], 10).into_iter().map(|e| e.text).collect();
        assert_eq!(one, ["there", "in a fleet"]);
        let fleet = log(&path, FLEET).load(&["web-1".into()], 10);
        let hosts: Vec<_> = fleet.iter().map(|e| e.host.as_str()).collect();
        assert_eq!(hosts, ["web-1", "web-1", ""]);
        assert_eq!(log(&path, FLEET).load(&["web-1".into()], 1)[0].text, "silenced");
        std::fs::remove_file(path).unwrap();
    }

    /// Found on a real host: `--events` waited for ever on one.
    #[test]
    fn a_fifo_where_the_log_should_be_holds_nothing_up() {
        let path = scratch("fifo");
        assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
        let (tx, rx) = std::sync::mpsc::channel();
        let p = path.clone();
        std::thread::spawn(move || {
            log(&p, "h").append(&event(1, "", "x"));
            tx.send(read(&p).len() + crate::audit::tail(&p, 5).len()).unwrap();
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(10));
        std::fs::remove_file(path).unwrap();
        assert_eq!(got, Ok(0));
    }

    #[test]
    fn two_watchers_of_one_event_and_a_torn_line_leave_one_event() {
        let path = scratch("twice");
        let l = log(&path, "h");
        l.append(&event(100, "", "db.service failed"));
        l.append(&event(103, "", "db.service failed"));
        l.append(&event(200, "", "db.service failed"));
        // The same kernel message, dated by two different clocks.
        for (at, boot) in [(300, 59), (340, 60)] {
            let mut e = event(at, "", "OOM: x (1)");
            e.kernel = Some(KernelId { boot, seq: 9 });
            l.append(&e);
        }
        crate::audit::append(&path, "{\"at_unix\":5,\"sou", 0);
        let at: Vec<_> = read(&path).iter().map(|e| e.at_unix).collect();
        assert_eq!(at, [100, 200, 300]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_rotated_half_is_read_too_and_the_log_stays_bounded() {
        let path = scratch("rotate");
        let l = EventLog { max_bytes: 2000, ..log(&path, "h") };
        for n in 0..100 {
            l.append(&event(n * 60, "", "x"));
        }
        let kept = read(&path);
        assert_eq!(kept.last().unwrap().at_unix, 99 * 60);
        assert!(kept.len() > 10 && kept.len() < 50, "{}", kept.len());
        std::fs::remove_file(crate::audit::rotated_path(&path)).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn text_cannot_carry_an_escape_sequence_to_the_terminal() {
        let out = to_text(&[event(0, "h", "evil\u{1b}[2Jname\nsecond")]);
        assert!(!out.contains('\u{1b}'));
        assert_eq!(out.lines().count(), 1);
        assert!(out.starts_with("1970-01-01 00:00:00 UTC  h  unit     crit  evil"), "{out}");
    }
}
