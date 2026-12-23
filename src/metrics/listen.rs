//! How full each listening socket's queue is.
//!
//! A connection waits in its listener's accept queue until the program takes
//! it. When the queue is full the kernel drops new ones, and says only that
//! it did, for the whole machine. `ss` knows each queue's length and limit,
//! so it can say which program is not keeping up while it still is only
//! nearly full.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// From this share on, the network panel names the fullest listener.
pub const LISTEN_SHOW_PERCENT: f64 = 50.0;
pub const LISTEN_WARN_PERCENT: f64 = 80.0;

/// Listeners kept, fullest first.
pub const MAX_LISTENERS: usize = 100;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Listener {
    /// As `ss` writes it: `0.0.0.0:5432`, `[::]:80`.
    pub address: String,
    pub port: u16,
    pub waiting: u64,
    pub limit: u64,
    /// Who is listening. Empty where that is another user's business, and
    /// while nothing is waiting, when it is not looked up.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub process: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

impl Listener {
    pub fn percent(&self) -> f64 {
        super::ratio(self.waiting, self.limit) * 100.0
    }

    /// `:5432 postgres 128/128`.
    pub fn label(&self) -> String {
        let who =
            if self.process.is_empty() { String::new() } else { format!("{} ", self.process) };
        format!(":{} {who}{}/{}", self.port, self.waiting, self.limit)
    }

    /// Whether a rule's target names it: a port, or a program.
    pub fn is_named(&self, target: &str) -> bool {
        target.is_empty()
            || target.trim_start_matches(':').parse() == Ok(self.port)
            || self.process == target
    }
}

/// `ss -Hltn`, with `-p` or without:
/// `LISTEN 0 128 0.0.0.0:22 0.0.0.0:* users:(("sshd",pid=1,fd=3))`.
pub fn parse_ss(text: &str) -> Vec<Listener> {
    let mut out: Vec<Listener> = text
        .lines()
        .filter_map(|line| {
            let mut f = line.split_whitespace();
            f.next().filter(|state| *state == "LISTEN")?;
            let (waiting, limit) = (f.next()?.parse().ok()?, f.next()?.parse().ok()?);
            let address = f.next()?.to_string();
            let port = address.rsplit(':').next()?.parse().ok()?;
            let users = line.split_once("users:((\"").map_or("", |(_, u)| u);
            let process = users.split('"').next().unwrap_or("").to_string();
            let pid = users.split_once("pid=").and_then(|(_, p)| p.split(',').next()?.parse().ok());
            Some(Listener { address, port, waiting, limit, process, pid })
        })
        .collect();
    out.sort_by(|a, b| b.percent().total_cmp(&a.percent()).then_with(|| a.port.cmp(&b.port)));
    out.truncate(MAX_LISTENERS);
    out
}

/// Every listener now. Finding the owners means reading every process's
/// descriptors, so they are asked for only when a queue has somebody in it.
pub fn read() -> Option<Vec<Listener>> {
    let run = |args: &str| -> Option<Vec<Listener>> {
        let child = std::process::Command::new("ss")
            .arg(args)
            .env("LC_ALL", "C")
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .ok()?;
        let out = crate::remote::wait_limited(child, Duration::from_secs(4), 4 << 20).ok()?;
        out.status.success().then(|| parse_ss(&String::from_utf8_lossy(&out.stdout)))
    };
    if !cfg!(target_os = "linux") {
        return None;
    }
    let found = run("-Hltn")?;
    match found.first() {
        Some(fullest) if fullest.waiting > 0 => run("-Hltnp").or(Some(found)),
        _ => Some(found),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fullest_listener_comes_first_with_its_owner() {
        let found = parse_ss(
            "LISTEN 0      4096   127.0.0.53%lo:53    0.0.0.0:*\n\
             LISTEN 129 128 [::]:5432 [::]:* users:((\"postgres\",pid=812,fd=6),(\"postgres\",pid=9,fd=6))\n\
             LISTEN 0 128 *:22 *:*\n\
             State Recv-Q Send-Q\n",
        );
        assert_eq!(found.len(), 3);
        assert_eq!(found[0].label(), ":5432 postgres 129/128");
        assert_eq!((found[0].pid, found[0].percent()), (Some(812), 100.0));
        assert_eq!(found[1].label(), ":22 0/128");
        assert!(found[0].is_named("postgres") && found[0].is_named("5432"));
        assert!(found[0].is_named(":5432") && !found[0].is_named("543"));
    }

    /// A real backlog: a listener that never accepts, and enough clients to
    /// fill its queue.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_backlog_that_is_really_full_is_reported() {
        use std::os::fd::AsRawFd;
        if std::process::Command::new("ss").arg("-V").output().is_err() {
            return;
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        // SAFETY: listening again on our own socket only changes its backlog.
        assert_eq!(unsafe { libc::listen(listener.as_raw_fd(), 2) }, 0);
        let at = listener.local_addr().unwrap();
        // The queue holds one more than its limit; the last try is dropped.
        let clients: Vec<_> = (0..4)
            .filter_map(|_| {
                std::net::TcpStream::connect_timeout(&at, Duration::from_millis(200)).ok()
            })
            .collect();
        let found = read().expect("ss ran");
        let ours = found.iter().find(|l| l.port == at.port()).expect("our listener");
        assert_eq!(ours.limit, 2);
        assert!(ours.waiting >= 2, "{ours:?} with {} clients", clients.len());
        assert_eq!((ours.percent(), ours.pid), (100.0, Some(std::process::id())));
    }
}
