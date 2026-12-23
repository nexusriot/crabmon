//! What two crabmons say to each other over ssh.
//!
//! `--stream` is a frame a line and nothing else, which is what scripts read
//! and what every earlier crabmon speaks. `--feed` is the same with a line in
//! front that says who is talking and what it can do, and with an ear: the
//! near end writes what it wants on the far end's stdin. A host nobody is
//! looking at then sends a summary, which is a frame without its processes —
//! nearly all of a frame's size — and a search sends the matches alone.
//!
//! A far end that is too old for `--feed` refuses the flag, and is asked to
//! `--stream` instead; see `RemoteSource`.

use std::io::{BufRead, Read, Write};
use std::process::ChildStdin;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::metrics::{MetricSource, ProcRow, Snapshot};
use crate::sampler::Pacer;

/// Raised when a frame changes so that an older reader would misread it.
pub const PROTOCOL: u32 = 1;

/// What this crabmon does when asked over a feed.
pub const CAN: [&str; 2] = ["summary", "search"];

/// Most matches a search sends from one host.
pub const MAX_MATCHES: usize = 200;

/// Longest first line that is looked at for a greeting.
const MAX_GREETING: usize = 4096;

/// What is known of the crabmon at the other end.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FarEnd {
    /// `None` where it is too old to say, or is not crabmon at all.
    pub crabmon: Option<String>,
    pub protocol: u32,
    pub can: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Greeting {
    hello: FarEnd,
}

impl FarEnd {
    pub fn this() -> FarEnd {
        FarEnd {
            crabmon: Some(env!("CARGO_PKG_VERSION").into()),
            protocol: PROTOCOL,
            can: CAN.map(String::from).to_vec(),
        }
    }

    /// The first line of a feed, or the `crabmon 0.18.0` an older one is
    /// asked to print before it streams.
    pub fn parse(line: &[u8]) -> Option<FarEnd> {
        if line.len() > MAX_GREETING {
            return None;
        }
        let line = std::str::from_utf8(line).ok()?.trim();
        if let Some(version) = line.strip_prefix("crabmon ") {
            return Some(FarEnd { crabmon: Some(version.to_string()), ..Default::default() });
        }
        let hello = line.starts_with("{\"hello\"");
        hello.then(|| serde_json::from_str::<Greeting>(line).ok().map(|g| g.hello))?
    }

    fn line(&self) -> String {
        serde_json::to_string(&Greeting { hello: self.clone() }).unwrap_or_default()
    }

    /// `0.19.0`, or `an older crabmon`; then what that one leaves out.
    pub fn describe(&self) -> String {
        let version = self.crabmon.as_deref().unwrap_or("an older crabmon");
        let missing: Vec<&str> = CAN
            .into_iter()
            .filter(|c| !self.can.iter().any(|has| has == c))
            .map(|c| match c {
                "summary" => "always sends everything",
                _ => "cannot search",
            })
            .collect();
        match missing.is_empty() {
            true => version.to_string(),
            false => format!("{version}, {}", missing.join(", ")),
        }
    }
}

/// What the near end wants of each frame.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "send", rename_all = "lowercase")]
pub enum Want {
    /// Every process.
    #[default]
    Full,
    /// None of them.
    Summary,
    /// Those that match.
    Search { query: String },
}

/// Marks a frame some processes were left out of, and how many there are.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Partial {
    pub processes: usize,
    /// The search those that are here match.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// How many matched, which can be more than were sent.
    pub matched: usize,
}

/// One frame as a line, cut down to what is wanted. `snap` is left as it was.
pub fn cut(snap: &mut Snapshot, want: &Want) -> serde_json::Result<String> {
    let filter = match want {
        Want::Full => return serde_json::to_string(snap),
        Want::Summary => None,
        // One this version cannot read is answered with everything, and the
        // near end does the searching.
        Want::Search { query } => match crate::filter::parse(query) {
            Ok(filter) => Some((query, filter)),
            Err(_) => return serde_json::to_string(snap),
        },
    };
    let mut partial = Partial { processes: snap.processes().count(), ..Default::default() };
    let mut found: Vec<ProcRow> = Vec::new();
    if let Some((query, filter)) = filter {
        let mut matches: Vec<&ProcRow> = snap.processes().filter(|p| filter.matches(p)).collect();
        matches.sort_by(|a, b| b.cpu.total_cmp(&a.cpu));
        partial.query = Some(query.clone());
        partial.matched = matches.len();
        found = matches.into_iter().take(MAX_MATCHES).cloned().collect();
    }
    let all = std::mem::replace(&mut snap.procs, found);
    snap.partial = Some(partial);
    let line = serde_json::to_string(snap);
    snap.procs = all;
    snap.partial = None;
    line
}

/// `--feed`: a greeting, then a frame per `refresh`, each cut to what stdin
/// last asked for. A new wish is answered at once from the last sample.
///
/// Ends when the near end hangs up. One that never asks for anything — its
/// stdin may be `/dev/null` — is sent full frames until it stops reading.
pub fn feed(
    source: &mut dyn MetricSource,
    refresh: Duration,
    redact: bool,
    asked: impl Read + Send + 'static,
    mut out: impl Write,
) -> serde_json::Result<()> {
    let (tx, rx) = mpsc::channel::<Want>();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(asked).lines() {
            let Ok(line) = line else { break };
            // A wish from a newer crabmon that means nothing here is not a
            // reason to stop.
            if let Ok(want) = serde_json::from_str(&line)
                && tx.send(want).is_err()
            {
                break;
            }
        }
    });
    let mut say = |line: &str| writeln!(out, "{line}").and_then(|()| out.flush()).is_ok();
    if !say(&FarEnd::this().line()) {
        return Ok(());
    }
    let mut pacer = Pacer::new(refresh);
    let (mut want, mut ever_asked) = (Want::Full, false);
    let mut last: Option<Snapshot> = None;
    loop {
        match rx.recv_timeout(pacer.remaining(Instant::now())) {
            Ok(next) => {
                ever_asked = true;
                let changed = next != want;
                want = next;
                if let Some(last) = last.as_mut().filter(|_| changed)
                    && !say(&cut(last, &want)?)
                {
                    return Ok(());
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) if ever_asked => return Ok(()),
            Err(RecvTimeoutError::Disconnected) => {
                std::thread::sleep(pacer.remaining(Instant::now()));
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        let mut snap = source.snapshot(pacer.mark(Instant::now()));
        crate::export::redact_in_place(&mut snap, redact);
        if !say(&cut(&mut snap, &want)?) {
            return Ok(());
        }
        // A note is in one frame only, and this one may be sent again.
        snap.notes.clear();
        last = Some(snap);
    }
}

#[derive(Debug, Default)]
struct Ends {
    want: Want,
    /// The far end's stdin, while there is a feed to write to.
    pipe: Option<ChildStdin>,
    far: Option<FarEnd>,
}

/// The near end's side of a feed: what it wants, and what it has been told.
/// Shared, because the source reading the feed is on a thread of its own and
/// what is wanted is decided by whoever is looking.
#[derive(Debug, Clone, Default)]
pub struct Demand(Arc<Mutex<Ends>>);

impl Demand {
    fn with<T>(&self, f: impl FnOnce(&mut Ends) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Ask for something else, if it is something else.
    pub fn set(&self, want: Want) {
        self.with(|ends| {
            if ends.want != want {
                ends.want = want;
                ends.send();
            }
        });
    }

    pub fn want(&self) -> Want {
        self.with(|ends| ends.want.clone())
    }

    /// A new session: what is wanted has to be said again.
    pub fn connect(&self, pipe: Option<ChildStdin>) {
        self.with(|ends| {
            ends.pipe = pipe;
            ends.send();
        });
    }

    /// Hang up, which is what tells the far end to stop.
    pub fn disconnect(&self) {
        self.with(|ends| ends.pipe = None);
    }

    pub fn meet(&self, far: FarEnd) {
        self.with(|ends| ends.far = Some(far));
    }

    /// `None` until it has said something.
    pub fn far_end(&self) -> Option<FarEnd> {
        self.with(|ends| ends.far.clone())
    }
}

impl Ends {
    fn send(&mut self) {
        let Some(pipe) = &mut self.pipe else { return };
        let line = serde_json::to_string(&self.want).unwrap_or_default();
        // A session that has died is reopened by its reader, and asked anew.
        if writeln!(pipe, "{line}").and_then(|()| pipe.flush()).is_err() {
            self.pipe = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> Snapshot {
        let row = |pid: u32, name: &str, cpu: f32, threads: Option<usize>| ProcRow {
            pid,
            name: name.into(),
            cpu,
            threads: threads.map(|t| t as _),
            ..Default::default()
        };
        Snapshot {
            procs: vec![
                row(1, "postgres", 5.0, Some(1)),
                row(2, "postgres", 50.0, Some(2)),
                row(3, "postgres", 50.0, None),
                row(4, "sshd", 0.0, Some(1)),
            ],
            taken_at_unix: 7,
            ..Default::default()
        }
    }

    fn text(snap: &Snapshot) -> String {
        serde_json::to_string(snap).unwrap()
    }

    fn sent(want: &Want) -> Snapshot {
        let mut snap = host();
        let line = cut(&mut snap, want).unwrap();
        assert_eq!(text(&snap), text(&host()), "the sample itself is not changed");
        serde_json::from_str(&line).unwrap()
    }

    #[test]
    fn a_frame_is_cut_to_what_is_wanted_and_says_so() {
        assert_eq!(text(&sent(&Want::Full)), text(&host()));
        let summary = sent(&Want::Summary);
        assert_eq!((summary.procs.len(), summary.process_count()), (0, 3));
        let query = "name:postgres".to_string();
        let found = sent(&Want::Search { query: query.clone() });
        let pids: Vec<u32> = found.procs.iter().map(|p| p.pid).collect();
        assert_eq!(pids, [2, 1], "busiest first, and no threads");
        let partial = found.partial.unwrap();
        assert_eq!((partial.query, partial.matched, partial.processes), (Some(query), 2, 3));
        // From a crabmon with a richer filter language than this one.
        let unread = sent(&Want::Search { query: "cpu>".into() });
        assert_eq!(text(&unread), text(&host()));
    }

    #[test]
    fn both_greetings_are_read_and_a_frame_is_not_one() {
        let this = FarEnd::this();
        assert_eq!(FarEnd::parse(this.line().as_bytes()), Some(this.clone()));
        assert_eq!(this.describe(), env!("CARGO_PKG_VERSION"));
        let old = FarEnd::parse(b"crabmon 0.18.0\r").unwrap();
        assert_eq!(old.describe(), "0.18.0, always sends everything, cannot search");
        assert_eq!(FarEnd::parse(b"{\"taken_at_unix\":1}"), None);
        // One that can do more than this knows of.
        let new =
            br#"{"hello":{"crabmon":"2.0.0","protocol":9,"can":["summary","search","x"],"y":1}}"#;
        assert_eq!(FarEnd::parse(new).unwrap().describe(), "2.0.0");
    }

    struct Counting(u64);
    impl MetricSource for Counting {
        fn snapshot(&mut self, _dt: Duration) -> Snapshot {
            self.0 += 1;
            Snapshot { taken_at_unix: self.0, ..host() }
        }
    }

    /// Reads what a channel says, as a pipe does, and ends when it does.
    struct Pipe(mpsc::Receiver<Vec<u8>>);
    impl Read for Pipe {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let Ok(bytes) = self.0.recv() else { return Ok(0) };
            buf[..bytes.len()].copy_from_slice(&bytes);
            Ok(bytes.len())
        }
    }

    struct Lines(mpsc::Sender<String>);
    impl Write for Lines {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let text = String::from_utf8(buf.to_vec()).unwrap();
            self.0.send(text).map_err(|_| std::io::ErrorKind::BrokenPipe)?;
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_wish_is_answered_at_once_and_hanging_up_ends_the_feed() {
        let (ask, asked) = mpsc::channel();
        let (out, lines) = mpsc::channel();
        let far = std::thread::spawn(move || {
            feed(&mut Counting(0), Duration::from_millis(400), false, Pipe(asked), Lines(out))
        });
        let mut text = String::new();
        let mut next = || {
            while !text.contains('\n') {
                text.push_str(&lines.recv_timeout(Duration::from_secs(10)).unwrap());
            }
            let rest = text.split_off(text.find('\n').unwrap() + 1);
            std::mem::replace(&mut text, rest)
        };
        assert!(FarEnd::parse(next().as_bytes()).is_some());
        let frame = |line: String| serde_json::from_str::<Snapshot>(&line).unwrap();
        assert_eq!(frame(next()).procs.len(), 4);
        ask.send(b"{\"send\":\"dance\"}\n{\"send\":\"summary\"}\n".to_vec()).unwrap();
        let summary = frame(next());
        assert_eq!(
            (summary.taken_at_unix, summary.procs.len()),
            (1, 0),
            "no new sample waited for"
        );
        assert_eq!(frame(next()).taken_at_unix, 2);
        ask.send(b"{\"send\":\"full\"}\n".to_vec()).unwrap();
        assert_eq!(frame(next()).procs.len(), 4);
        drop(ask);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !far.is_finished() {
            assert!(Instant::now() < deadline, "it went on with nobody listening");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
