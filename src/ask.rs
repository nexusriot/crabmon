//! One question put to other machines over ssh, and one answer from each.
//!
//! `--once`, `--doctor` and `--events` with `--remote` print a result per
//! host, in the order the hosts were named, each saying whose it is. A host
//! that cannot be reached says that in its place and changes the exit status:
//! a script must never take silence for "nothing wrong", nor one machine's
//! answer for another's.

use std::process::{Command, Stdio};
use std::time::Duration;

use crate::events::Event;
use crate::metrics::Snapshot;
use crate::remote::{ONE_SHOT_COMMAND, RemoteSource, ssh_args, wait_limited};

/// Exit status when a host could not be asked, so that no answer is told
/// apart from both of the answers a watch can give.
pub const UNREACHABLE: i32 = 3;

/// `--doctor` looks at everything there is, one thing after another.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(60);

/// How to reach a host: what every question to it has in common.
#[derive(Debug, Clone, Default)]
pub struct Road {
    pub ssh: Vec<String>,
    /// `--remote-command`, which says where crabmon is over there.
    pub command: Option<String>,
    pub max_bytes: usize,
}

/// The part of a `--remote-command` that starts crabmon: `sudo /opt/crabmon`
/// of `sudo /opt/crabmon --stream`. `None` if it is something else.
fn program(command: &str) -> Option<String> {
    let words: Vec<&str> = command.split_whitespace().collect();
    let at = words.iter().position(|w| w.rsplit('/').next().unwrap_or(w).starts_with("crabmon"))?;
    Some(words[..=at].join(" "))
}

impl Road {
    fn crabmon(&self) -> String {
        self.command.as_deref().and_then(program).unwrap_or_else(|| "crabmon".into())
    }

    /// One frame of the host, every process in it.
    pub fn snapshot(&self, target: &str) -> Result<Snapshot, String> {
        // A command that is not crabmon's prints the frame itself.
        let command = match self.command.as_deref().map(program) {
            Some(None) => self.command.clone().unwrap_or_default(),
            _ => ONE_SHOT_COMMAND.replacen("crabmon", &self.crabmon(), 1),
        };
        RemoteSource::new(target, Some(command), self.ssh.clone())
            .with_frame_limit(self.max_bytes)
            .fetch()
            .map_err(|e| e.strip_prefix(&format!("{target}: ")).map_or(e.clone(), String::from))
    }

    /// What crabmon prints over there and how it exits, given `args`. A run
    /// that got no answer, or a refusal, is an error.
    fn answer(&self, target: &str, before: &str, args: &str) -> Result<(String, i32), String> {
        let command = format!("{before}{} {args}", self.crabmon());
        let child = Command::new("ssh")
            .args(ssh_args(target, &self.ssh, &command))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("ssh: {e}"))?;
        let out = wait_limited(child, ANSWER_TIMEOUT, self.max_bytes)?;
        let code = out.status.code().unwrap_or(-1);
        // 1 is a doctor that found problems. ssh itself exits 255, a shell
        // that finds no crabmon 127, and a crabmon that refuses a flag 2.
        if code != 0 && code != 1 {
            let err = String::from_utf8_lossy(&out.stderr);
            let mut lines = err.lines().map(str::trim).filter(|l| !l.is_empty());
            let first = lines.next().map_or_else(|| format!("exit {code}"), String::from);
            return Err(first);
        }
        Ok((String::from_utf8_lossy(&out.stdout).into_owned(), code))
    }

    /// Its `--doctor` report as it printed it, and whether that found
    /// problems.
    pub fn doctor(&self, target: &str, json: bool) -> Result<(String, bool), String> {
        let args = if json { "--doctor --format json" } else { "--doctor" };
        self.answer(target, "", args).map(|(text, code)| (text, code == 1))
    }

    /// Its events timeline, under the name it goes by here.
    pub fn events(&self, target: &str, since: Option<u64>) -> Result<Vec<Event>, String> {
        let since =
            since.map_or_else(String::new, |s| format!(" --since {}m", s.div_ceil(60).max(1)));
        // The log names machines as they name themselves, and holds those
        // that one watches too.
        let args = format!("--events --format json{since}");
        let (text, _) = self.answer(target, "uname -n; ", &args)?;
        Ok(events_of(target, &text))
    }
}

fn events_of(target: &str, text: &str) -> Vec<Event> {
    let (own, lines) = text.split_once('\n').unwrap_or((text, ""));
    let named = |mut e: Event| {
        e.host = match e.host == own.trim() {
            true => target.to_string(),
            false => format!("{target}:{}", e.host),
        };
        e
    };
    lines.lines().filter_map(|l| serde_json::from_str(l).ok()).map(named).collect()
}

/// Put one question to every host at the same time. The answers are in the
/// order the hosts were named.
pub fn each<T: Send>(
    targets: &[String],
    ask: impl Fn(&str) -> Result<T, String> + Sync,
) -> Vec<(String, Result<T, String>)> {
    std::thread::scope(|s| {
        let asked: Vec<_> = targets.iter().map(|t| (t, s.spawn(|| ask(t)))).collect();
        asked
            .into_iter()
            .map(|(t, h)| (t.clone(), h.join().unwrap_or_else(|_| Err("stopped".into()))))
            .collect()
    })
}

/// What a host that did not answer has in the place of its result in JSON.
pub fn failure_json(target: &str, error: &str) -> String {
    serde_json::json!({ "remote": target, "error": error }).to_string() + "\n"
}

/// The line above a host's result in text.
pub fn heading(target: &str) -> String {
    format!("== {target} ==\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crabmon_is_found_in_the_command_that_starts_it() {
        assert_eq!(program("/opt/bin/crabmon --stream").as_deref(), Some("/opt/bin/crabmon"));
        assert_eq!(program("sudo -n crabmon-0.19 --feed").as_deref(), Some("sudo -n crabmon-0.19"));
        assert_eq!(program("cat /srv/frame.json"), None);
        assert_eq!(Road::default().crabmon(), "crabmon");
    }

    #[test]
    fn another_machines_events_go_by_the_name_it_was_asked_by() {
        let line = |host: &str| {
            let e = Event { host: host.into(), text: "t".into(), at_unix: 5, ..event() };
            serde_json::to_string(&e).unwrap()
        };
        let text = format!("db1.internal\n{}\nrubbish\n{}\n", line("db1.internal"), line("web"));
        let hosts: Vec<String> = events_of("db", &text).into_iter().map(|e| e.host).collect();
        assert_eq!(hosts, ["db", "db:web"]);
        assert!(events_of("db", "").is_empty());
    }

    fn event() -> Event {
        serde_json::from_str(r#"{"at_unix":1,"host":"","source":"note","level":"info","text":"x"}"#)
            .unwrap()
    }

    #[test]
    fn answers_keep_the_order_of_the_hosts_and_one_failure_hides_nothing() {
        let targets = ["slow", "bad", "quick"].map(String::from);
        let got = each(&targets, |t| match t {
            "bad" => Err("down".into()),
            "slow" => {
                std::thread::sleep(Duration::from_millis(50));
                Ok(1)
            }
            _ => Ok(2),
        });
        let want = [("slow", Ok(1)), ("bad", Err("down".to_string())), ("quick", Ok(2))];
        assert_eq!(got, want.map(|(t, r)| (t.to_string(), r)));
    }
}
