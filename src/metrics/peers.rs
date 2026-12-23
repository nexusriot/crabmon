//! Who is talking to whom: the machine's connections, by process and peer.
//!
//! Ten thousand sockets are ten thousand lines; what is wanted is "the api
//! has 480 connections to the database, 3 of them stuck closing". `ss` lists
//! every connected socket with its owner, its counters and its round-trip
//! time, and this adds them up.
//!
//! It runs only while the popup is open, on a thread of its own, because
//! finding owners means `ss` reads the file table of every process. Nothing
//! here goes into a snapshot, so the addresses of a machine's peers are never
//! in a recording, on the wire or in an export.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use super::periodic::Periodic;
use super::sockets::port_of;

const INTERVAL: Duration = Duration::from_secs(2);

/// Connections of one process name with one peer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Peer {
    /// `None` where the owner could not be read.
    pub process: Option<String>,
    /// One of its processes, to go to.
    pub pid: Option<u32>,
    /// Where it connected to, with the port; or who connected to it, without,
    /// since theirs is picked at random for each connection.
    pub address: String,
    /// The local port, where the peer is the one who connected.
    pub to_port: Option<u16>,
    pub protocol: &'static str,
    pub count: usize,
    /// How many are in each TCP state, by `ss`'s names.
    pub states: BTreeMap<String, usize>,
    /// Bytes per second since the last look; `None` on the first.
    pub rx_bps: Option<f64>,
    pub tx_bps: Option<f64>,
    /// The slowest round trip among them, in milliseconds.
    pub rtt_ms: Option<f64>,
}

impl Peer {
    pub fn process_name(&self) -> &str {
        self.process.as_deref().unwrap_or(OTHER_USERS)
    }

    /// `→ 10.0.0.9:5432`, `← 10.0.0.7 on :443`.
    pub fn peer(&self) -> String {
        match self.to_port {
            Some(port) => format!("← {} on :{port}", self.address),
            None => format!("→ {}", self.address),
        }
    }

    /// `480 established, 3 close-wait`, the ordinary state left out when it is
    /// the only one.
    pub fn state_text(&self) -> String {
        let mut states: Vec<(&String, &usize)> = self.states.iter().collect();
        states.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        match states[..] {
            [(only, _)] => only.clone(),
            _ => states.iter().map(|(s, n)| format!("{n} {s}")).collect::<Vec<_>>().join(", "),
        }
    }

    pub fn mentions(&self, needle: &str) -> bool {
        needle.is_empty()
            || self.process_name().to_lowercase().contains(needle)
            || self.peer().to_lowercase().contains(needle)
            || self.states.keys().any(|s| s.contains(needle))
    }
}

pub const OTHER_USERS: &str = "(other users)";

/// Every connection at one moment, most connections first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Connections {
    pub sockets: usize,
    pub unowned: usize,
    pub peers: Vec<Peer>,
}

/// One connected socket, as `ss` tells it.
#[derive(Debug, Clone, PartialEq)]
struct Line<'a> {
    protocol: &'static str,
    state: String,
    local: &'a str,
    remote: &'a str,
    owner: Option<(&'a str, u32)>,
    inode: u64,
    sent: Option<u64>,
    received: Option<u64>,
    rtt_ms: Option<f64>,
}

fn after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    Some(&line[line.find(key)? + key.len()..])
}

fn number<T: std::str::FromStr>(text: &str) -> Option<T> {
    let end = text.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(text.len());
    text[..end].parse().ok()
}

/// `ss -tuniepH`: a line for the socket, then an indented one with its
/// counters.
fn parse_ss(output: &str) -> Vec<Line<'_>> {
    let mut out: Vec<Line> = Vec::new();
    for line in output.lines() {
        if line.starts_with(char::is_whitespace) {
            // Anchored on a space, or `bytes_sent` would be found in others.
            if let Some(last) = out.last_mut() {
                last.sent = after(line, " bytes_sent:").and_then(number);
                last.received = after(line, " bytes_received:").and_then(number);
                last.rtt_ms = after(line, " rtt:").and_then(number);
            }
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(protocol), Some(state)) = (fields.next(), fields.next()) else { continue };
        let (Some(local), Some(remote)) = (fields.nth(2), fields.next()) else { continue };
        let owner = after(line, "users:((\"").and_then(|rest| {
            let (name, rest) = rest.split_once('"')?;
            Some((name, number(after(rest, "pid=")?)?))
        });
        out.push(Line {
            protocol: if protocol == "udp" { "udp" } else { "tcp" },
            state: match state {
                "ESTAB" => "established".into(),
                other => other.to_lowercase(),
            },
            local,
            remote,
            owner,
            inode: after(line, " ino:").and_then(number).unwrap_or(0),
            sent: None,
            received: None,
            rtt_ms: None,
        });
    }
    out
}

/// Turns one look after another into groups with rates.
#[derive(Debug, Default)]
struct Tracker {
    seen: HashMap<u64, (u64, u64)>,
    looked: bool,
}

impl Tracker {
    fn update(&mut self, output: &str, listening: &[u16], secs: f64) -> Connections {
        let lines = parse_ss(output);
        let mut seen = HashMap::with_capacity(lines.len());
        let mut groups = HashMap::new();
        let mut out = Connections { sockets: lines.len(), ..Default::default() };
        for l in &lines {
            out.unowned += usize::from(l.owner.is_none());
            let (host, theirs) = l.remote.rsplit_once(':').unwrap_or((l.remote, ""));
            let ours = port_of(l.local);
            // Whose port is the service's: the one listened on. Its listener
            // may be gone, or another machine's address translated, so
            // failing that the lower one, as services are.
            let listened = ours.is_some_and(|p| listening.contains(&p));
            let lower =
                ours.zip(theirs.parse::<u16>().ok()).is_some_and(|(o, t)| o < 1024 && t >= 1024);
            let to_port = ours.filter(|_| listened || lower);
            let address = if to_port.is_some() { host } else { l.remote };
            let key = (l.owner.map(|o| o.0), address.to_string(), to_port, l.protocol);
            let peer = groups.entry(key).or_insert_with(|| Peer {
                process: l.owner.map(|o| o.0.to_string()),
                pid: l.owner.map(|o| o.1),
                address: address.to_string(),
                to_port,
                protocol: l.protocol,
                rx_bps: (self.looked && l.protocol == "tcp").then_some(0.0),
                tx_bps: (self.looked && l.protocol == "tcp").then_some(0.0),
                ..Default::default()
            });
            peer.count += 1;
            *peer.states.entry(l.state.clone()).or_default() += 1;
            peer.rtt_ms = peer.rtt_ms.into_iter().chain(l.rtt_ms).reduce(f64::max);
            let (Some(sent), Some(received)) = (l.sent, l.received) else { continue };
            if l.inode > 0 {
                seen.insert(l.inode, (sent, received));
            }
            // One not seen before is new, and all it moved is since then.
            let (was_sent, was_received) = self.seen.get(&l.inode).copied().unwrap_or((0, 0));
            if let (Some(tx), Some(rx), true) = (&mut peer.tx_bps, &mut peer.rx_bps, secs > 0.0) {
                *tx += sent.saturating_sub(was_sent) as f64 / secs;
                *rx += received.saturating_sub(was_received) as f64 / secs;
            }
        }
        self.seen = seen;
        self.looked = true;
        out.peers = groups.into_values().collect();
        out.peers.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.process.cmp(&b.process))
                .then_with(|| a.address.cmp(&b.address))
                .then_with(|| a.to_port.cmp(&b.to_port))
        });
        out
    }
}

/// Looks every two seconds until dropped.
pub struct Watcher(Periodic<Result<std::sync::Arc<Connections>, String>>);

impl Watcher {
    pub fn start() -> Watcher {
        let mut tracker = Tracker::default();
        let mut last: Option<Instant> = None;
        Watcher(Periodic::spawn("peers", INTERVAL, move || {
            let output = run_ss(&["-tuniepH"])?;
            let listening: Vec<u16> = run_ss(&["-tlnH"])
                .unwrap_or_default()
                .lines()
                .filter_map(|l| port_of(l.split_whitespace().nth(3)?))
                .collect();
            let now = Instant::now();
            let secs = last.replace(now).map_or(0.0, |t| (now - t).as_secs_f64());
            Ok(std::sync::Arc::new(tracker.update(&output, &listening, secs)))
        }))
    }

    /// The last look, without waiting for one: this is asked as the screen is
    /// drawn.
    pub fn latest(&self) -> Option<Result<std::sync::Arc<Connections>, String>> {
        self.0.peek()
    }
}

fn run_ss(args: &[&str]) -> Result<String, String> {
    if !cfg!(target_os = "linux") {
        return Err("listing connections needs Linux".into());
    }
    match std::process::Command::new("ss").args(args).output() {
        Ok(out) if out.status.success() => Ok(String::from_utf8_lossy(&out.stdout).into_owned()),
        Ok(out) => Err(format!("ss failed: {}", String::from_utf8_lossy(&out.stderr).trim())),
        Err(_) => Err("ss is not installed (it is in iproute2)".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real `ss -tuniepH` lines, with addresses changed.
    const SS: &str = "\
udp ESTAB 0 0 192.0.2.5%wlo1:68 192.0.2.1:67 ino:26 sk:1 cgroup:/system.slice/NetworkManager.service <->
\t
tcp ESTAB 0 0 192.0.2.5:49218 198.51.100.7:5432 users:((\"api\",pid=812,fd=34)) uid:127 ino:11 sk:55 cgroup:/x <->
\t cubic wscale:14,10 rto:422 rtt:21.14/3.56 mss:1380 cwnd:10 bytes_sent:1000 bytes_acked:1001 bytes_received:500 segs_out:43 minrtt:9
tcp ESTAB 0 0 192.0.2.5:49220 198.51.100.7:5432 users:((\"api\",pid=813,fd=34)) uid:127 ino:12 sk:56 cgroup:/x <->
\t cubic rto:422 rtt:2.5/1 bytes_sent:10 bytes_received:20
tcp CLOSE-WAIT 1 0 192.0.2.5:49222 198.51.100.7:5432 users:((\"api\",pid=812,fd=35)) uid:127 ino:13 sk:57 cgroup:/x -->
\t cubic rto:422 bytes_sent:5 bytes_received:5
tcp ESTAB 0 0 192.0.2.5:8080 203.0.113.9:40000 users:((\"web\",pid=900,fd=7),(\"web\",pid=901,fd=7)) uid:126 ino:14 sk:58 <->
\t ts sack cubic rtt:80/2 bytes_sent:7 bytes_received:7
tcp ESTAB 0 0 [2001:db8::1]:22 [2001:db8::9]:51000 uid:0 ino:15 sk:9 <->
\t cubic rtt:1/1 bytes_sent:100 bytes_received:200
";

    #[test]
    fn sockets_are_added_up_by_process_and_peer() {
        let c = Tracker::default().update(SS, &[8080], 0.0);
        assert_eq!((c.sockets, c.unowned), (6, 2));
        let api = &c.peers[0];
        assert_eq!((api.process_name(), api.count), ("api", 3));
        assert_eq!(api.peer(), "→ 198.51.100.7:5432");
        assert_eq!(api.state_text(), "2 established, 1 close-wait");
        assert_eq!(api.rtt_ms, Some(21.14));
        assert_eq!(api.rx_bps, None, "one look is not a rate");
        let find = |name: &str| c.peers.iter().find(|p| p.process_name() == name).unwrap();
        assert_eq!(find("web").peer(), "← 203.0.113.9 on :8080");
        let ssh = c.peers.iter().find(|p| p.address.contains("2001")).unwrap();
        assert_eq!(
            (ssh.process_name(), ssh.peer().as_str()),
            (OTHER_USERS, "← [2001:db8::9] on :22")
        );
        assert!(api.mentions("5432") && api.mentions("close") && !api.mentions("web"));
    }

    #[test]
    fn rates_come_from_what_each_socket_moved_since_the_last_look() {
        let mut t = Tracker::default();
        t.update(SS, &[], 0.0);
        let later = SS.replace("bytes_sent:1000", "bytes_sent:3000").replace("ino:13", "ino:99");
        let c = t.update(&later, &[], 2.0);
        // 2000 more on one, and a socket that was not there before.
        assert_eq!(c.peers[0].tx_bps, Some(1002.5));
        assert_eq!(c.peers[0].rx_bps, Some(2.5));
        let udp = c.peers.iter().find(|p| p.protocol == "udp").unwrap();
        assert_eq!(udp.rx_bps, None, "nobody counts them for UDP");
    }

    #[test]
    fn ten_thousand_sockets_are_grouped_before_the_next_look() {
        let mut text = String::new();
        for i in 0..10_000u32 {
            text.push_str(&format!(
                "tcp ESTAB 0 0 10.0.0.1:{} 10.{}.{}.7:443 users:((\"p{}\",pid={i},fd=3)) uid:1 ino:{} sk:1 <->\n\t cubic rtt:1.5/1 bytes_sent:{i} bytes_received:9\n",
                1024 + i, i % 7, i % 200, i % 40, i + 1
            ));
        }
        let start = Instant::now();
        let mut t = Tracker::default();
        t.update(&text, &[443], 0.0);
        let c = t.update(&text, &[443], 2.0);
        assert_eq!((c.sockets, c.peers.iter().map(|p| p.count).sum::<usize>()), (10_000, 10_000));
        // Two looks, in a debug build, with other tests running.
        assert!(start.elapsed() < 2 * INTERVAL, "{:?}", start.elapsed());
    }

    #[test]
    fn a_real_connection_is_found_with_its_owner() {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = server.local_addr().unwrap();
        let _client = std::net::TcpStream::connect(at).unwrap();
        let _accepted = server.accept().unwrap();
        let watcher = Watcher::start();
        let deadline = Instant::now() + Duration::from_secs(20);
        let found = loop {
            match watcher.latest() {
                Some(found) => break found,
                None if Instant::now() > deadline => panic!("ss never answered"),
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        // No `ss` here, or not Linux.
        let Ok(c) = found else { return };
        let arrow = format!("→ {at}");
        let peer = c.peers.iter().find(|p| p.peer() == arrow);
        assert!(peer.is_some_and(|p| p.pid == Some(std::process::id())), "{peer:?}");
        let other = format!("← 127.0.0.1 on :{}", at.port());
        assert!(c.peers.iter().any(|p| p.peer() == other));
    }
}
