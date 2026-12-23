//! Monitoring another machine over SSH.
//!
//! `crabmon --remote host` runs `crabmon --once` on the far end and parses its
//! JSON, so the whole UI works against a remote host with no daemon and no open
//! port. Where the far end is new enough it runs `crabmon --feed` instead, one
//! session for as long as it is watched; see `link`. The refresh interval is bounded by the SSH
//! round trip, not by the sampler.

use crate::frame::{self, Line};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Duration;

use crate::link::{Demand, FarEnd};
use crate::metrics::{MetricSource, SharedSnapshot, Snapshot};

/// Whether a `--remote-command` asks crabmon to go on: `--stream` or `--feed`
/// as a word of its own, `/opt/bin/crabmon --stream --refresh 1000`.
pub fn command_streams(command: &str) -> bool {
    command.split_whitespace().any(|w| w == "--stream" || w == "--feed")
}

/// Whether it also listens, and so is to have a stdin.
fn command_feeds(command: &str) -> bool {
    command.split_whitespace().any(|w| w == "--feed")
}

/// What the far end runs when it is only asked for a single frame.
pub const ONE_SHOT_COMMAND: &str = "crabmon --once --refresh 200 --format json --top 0 --filter=''";

/// How long a one-shot fetch may take before it is killed.
///
/// `ConnectTimeout` only bounds setting the connection up. Once SSH is
/// connected, a command that never returns — a `statvfs` on a wedged NFS mount
/// on the far end, or a `--remote-command` that streams instead of exiting —
/// used to hang forever, and the first sample is taken synchronously, so the
/// interface never appeared and there was nothing to press `q` in.
pub const FETCH_TIMEOUT: Duration = Duration::from_secs(15);

/// ...and when it can stream. One SSH session and one process start for the
/// whole session instead of one per sample, which is what made `--remote` feel
/// like a slideshow: every frame paid a TCP handshake, a key exchange and a
/// full crabmon startup.
pub fn stream_command(refresh_ms: u64) -> String {
    format!("crabmon --stream --refresh {refresh_ms}")
}

/// The same with requests; see `link`.
pub fn feed_command(refresh_ms: u64) -> String {
    format!("crabmon --feed --refresh {refresh_ms}")
}

/// What an older crabmon is asked instead. It has no greeting, so its version
/// is asked for first; every one has printed `crabmon X.Y.Z` for that.
fn versioned_stream_command(refresh_ms: u64) -> String {
    format!("crabmon --version; {}", stream_command(refresh_ms))
}

/// Whether an error from the far end means "this crabmon is too old for
/// `flag`" rather than something worth reporting.
///
/// Falling back on *any* failure would paper over a genuinely broken host; this
/// only matches the argument parser refusing the flag.
pub fn is_unsupported_flag(stderr: &str, flag: &str) -> bool {
    let s = stderr.to_lowercase();
    (s.contains("unknown option") || s.contains("unrecognized") || s.contains("unrecognised"))
        && s.contains(flag)
}

/// The line of an error output to act on: a refused flag wherever it is, since
/// ssh may have printed warnings of its own first; else the first there is.
fn telling_line(stderr: &str) -> Option<&str> {
    let lines = || stderr.lines().map(str::trim).filter(|l| !l.is_empty());
    let refused = |l: &&str| is_unsupported_flag(l, "feed") || is_unsupported_flag(l, "stream");
    lines().find(refused).or_else(|| lines().next())
}

/// A frame stream from one long-lived SSH session.
struct Stream {
    child: Child,
    frames: Receiver<Result<Snapshot, String>>,
    demand: Demand,
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.demand.disconnect();
        // The reader thread ends when the pipe closes, which killing the child
        // does; without this an abandoned ssh keeps running until the far end
        // notices.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Shortest gap between attempts to reopen a dropped stream, and the longest
/// it backs off to. A host that is down fails fast — `ConnectTimeout=5` or an
/// immediate refusal — so without a gap the UI spawned a fresh `ssh` (and two
/// reader threads) on every refresh, several times a second, for as long as
/// the host stayed unreachable.
pub const RECONNECT_MIN: Duration = Duration::from_secs(1);
pub const RECONNECT_MAX: Duration = Duration::from_secs(30);

/// How long to wait before the `n`th consecutive reconnect attempt.
pub fn reconnect_delay(failures: u32) -> Duration {
    let factor = 1u64.checked_shl(failures.min(16)).unwrap_or(u64::MAX);
    RECONNECT_MIN.saturating_mul(factor.min(u32::MAX as u64) as u32).min(RECONNECT_MAX)
}

pub struct RemoteSource {
    max_frame_bytes: usize,
    losses: crate::health::Losses,
    target: String,
    /// The command run on the far end; overridable for a non-standard path.
    remote_command: String,
    /// Read the command's output as a stream of frames rather than one.
    stream_wanted: bool,
    /// The command was chosen by us, for this refresh, and may be swapped for
    /// an older form when the far end is too old for it. An explicit
    /// `--remote-command` is never second-guessed.
    fall_back: Option<u64>,
    /// How often a host that has to be asked for each sample is asked, however
    /// often this is polled. Zero leaves that to whoever polls.
    ask_every: Duration,
    asked: Option<std::time::Instant>,
    demand: Demand,
    ssh_options: Vec<String>,
    stream: Option<Stream>,
    /// Earliest a dropped stream may be reopened, and how many times in a row
    /// it has dropped. Reset as soon as a frame arrives, so a single blip
    /// costs one second rather than the full backoff.
    retry_at: Option<std::time::Instant>,
    failures: u32,
    /// Bumped only when a *new* frame actually arrives. `last_good` is handed
    /// out again whenever the far end stalls, and a caller that cannot tell
    /// the two apart charts an outage as flat, real-looking measurement.
    frames: u64,
    last_good: Option<SharedSnapshot>,
    pub last_error: Option<String>,
}

/// Collect a child's output, killing it if it outlives `timeout`.
///
/// `Command::output()` waits forever, which is the wrong thing when the answer
/// is being read into a full-screen interface.
pub fn wait_with_timeout(
    child: std::process::Child,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    wait_limited(child, timeout, frame::DEFAULT_MAX_FRAME_BYTES)
}

pub(crate) fn wait_limited(
    mut child: Child,
    timeout: Duration,
    limit: usize,
) -> Result<std::process::Output, String> {
    // Drain both pipes on threads: a child that fills one and blocks would
    // never exit, so polling `try_wait` alone could not tell the difference
    // between "slow" and "deadlocked on a full pipe".
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_reader = std::thread::spawn(move || read_prefix(stdout, limit + 3));
    let err_reader = std::thread::spawn(move || read_prefix(stderr, 8192));

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => return Err(format!("ssh: {e}")),
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("no answer in {}s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    let stdout = out_reader.join().map_err(|_| "stdout reader stopped")?;
    let payload =
        stdout.strip_suffix(b"\r\n").or_else(|| stdout.strip_suffix(b"\n")).unwrap_or(&stdout);
    if payload.len() > limit {
        return Err(oversized(limit));
    }
    Ok(std::process::Output { status, stdout, stderr: err_reader.join().unwrap_or_default() })
}

fn read_prefix(pipe: Option<impl Read>, limit: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(mut pipe) = pipe {
        let _ = pipe.by_ref().take(limit as u64).read_to_end(&mut buf);
        let _ = std::io::copy(&mut pipe, &mut std::io::sink());
    }
    buf
}

/// Turn `ssh_config` options — `[remote] ssh_options` followed by every
/// `--ssh-option` — into the `-o KEY=VALUE` pairs `ssh` takes, refusing one
/// that is not an option at all.
///
/// An option is required to look like one (`Port=2222`, `Port 2222`) and not
/// to start with `-`: it is always passed after `-o`, so a stray `-p` would be
/// read by `ssh` as the *value* of an option it does not know and fail with a
/// message that names neither crabmon nor the setting that caused it.
pub fn ssh_option_args<'a>(
    options: impl IntoIterator<Item = &'a String>,
) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for opt in options {
        let opt = opt.trim();
        let key_len = opt.find(|c: char| c == '=' || c.is_whitespace()).unwrap_or(opt.len());
        let (key, value) = opt.split_at(key_len);
        let value = value.trim_start_matches(|c: char| c == '=' || c.is_whitespace());
        if key.is_empty() || value.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(format!("not an ssh option: {opt:?} (expected KEY=VALUE, e.g. Port=2222)"));
        }
        out.push("-o".into());
        out.push(opt.to_string());
    }
    Ok(out)
}

/// Build the argv for the SSH invocation.
pub fn ssh_args(target: &str, options: &[String], remote_command: &str) -> Vec<String> {
    // ssh keeps the *first* value it is given for an option, so order is
    // precedence. BatchMode leads and cannot be overridden: a password or
    // host-key prompt would be drawn over a full-screen interface that is
    // not reading the terminal. The caller's options come next, then the
    // defaults they are allowed to override — with them first, a
    // `ConnectTimeout` from the config or the command line was silently
    // ignored in favour of crabmon's own.
    let mut args: Vec<String> = vec!["-o".into(), "BatchMode=yes".into()];
    args.extend(options.iter().cloned());
    // Fail fast rather than hanging the UI on an unreachable host.
    args.extend(["-o".into(), "ConnectTimeout=5".into()]);
    args.push(target.to_string());
    args.push(remote_command.to_string());
    args
}

type Frame = Result<Snapshot, String>;

fn frame_channel() -> (mpsc::SyncSender<Frame>, Receiver<Frame>) {
    mpsc::sync_channel(2)
}

// Backpressure keeps paused or slow consumers from accumulating entire snapshots
// indefinitely. Dropping the receiver also releases a reader blocked in send.
const TOO_LARGE: &str = "frame exceeds max_frame_bytes";
fn oversized(limit: usize) -> String {
    format!("{TOO_LARGE} ({limit})")
}

fn forward_frames(
    mut reader: impl BufRead,
    tx: mpsc::SyncSender<Frame>,
    limit: usize,
    greeted: impl Fn(FarEnd),
) {
    let mut buf = Vec::new();
    loop {
        let frame = match frame::read_line(&mut reader, &mut buf, limit) {
            Ok(Line::End) => break,
            Ok(Line::Oversized(_)) => Err(oversized(limit)),
            Ok(Line::Data(_)) if buf.iter().all(u8::is_ascii_whitespace) => continue,
            Ok(Line::Data(_)) => {
                if let Some(far) = FarEnd::parse(&buf) {
                    greeted(far);
                    continue;
                }
                serde_json::from_slice::<Snapshot>(&buf)
                    .map_err(|e| format!("unparseable frame: {e}"))
            }
            Err(e) => {
                let _ = tx.send(Err(format!("stream read: {e}")));
                break;
            }
        };
        if tx.send(frame).is_err() {
            break;
        }
    }
}

impl RemoteSource {
    /// A process per sample, or — when an explicit command asks for
    /// `--stream` — one session read as a stream. That is the only way to
    /// reach a crabmon that is not on the far end's `PATH`, and running such
    /// a command as a one-shot waited 15 s for an exit that never comes, on
    /// every sample, reporting "no answer". Found against a real host.
    pub fn new(target: &str, remote_command: Option<String>, ssh_options: Vec<String>) -> Self {
        let streams = remote_command.as_deref().is_some_and(command_streams);
        RemoteSource {
            target: target.to_string(),
            max_frame_bytes: frame::DEFAULT_MAX_FRAME_BYTES,
            losses: Default::default(),
            remote_command: remote_command.unwrap_or_else(|| ONE_SHOT_COMMAND.to_string()),
            stream_wanted: streams,
            fall_back: None,
            ask_every: Duration::ZERO,
            asked: None,
            demand: Demand::default(),
            ssh_options,
            stream: None,
            retry_at: None,
            failures: 0,
            frames: 0,
            last_good: None,
            last_error: None,
        }
    }

    /// Hold one SSH session open and read frames from it. Falls back to
    /// `--stream`, and then to a process per sample, if that is all the far
    /// end understands.
    pub fn streaming(target: &str, refresh_ms: u64, ssh_options: Vec<String>) -> Self {
        RemoteSource {
            remote_command: feed_command(refresh_ms),
            stream_wanted: true,
            fall_back: Some(refresh_ms),
            ..RemoteSource::new(target, None, ssh_options)
        }
    }

    /// Poll as often as is useful for frames that arrive by themselves,
    /// without asking a host that sends none for more than one in `interval`.
    pub fn asked_every(mut self, interval: Duration) -> Self {
        self.ask_every = interval;
        self
    }

    pub fn with_frame_limit(mut self, limit: usize) -> Self {
        self.max_frame_bytes = limit.clamp(1, frame::MAX_FRAME_BYTES);
        self
    }

    pub fn command(&self) -> &str {
        &self.remote_command
    }

    /// Start (or restart) the SSH session behind a stream.
    fn open_stream(&mut self) -> Result<(), String> {
        let args = ssh_args(&self.target, &self.ssh_options, &self.remote_command);
        let feeds = command_feeds(&self.remote_command);
        let mut child = Command::new("ssh")
            .args(&args)
            .stdin(if feeds { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("ssh: {e}"))?;
        let stdout = child.stdout.take().ok_or("ssh produced no stdout")?;
        let stderr = child.stderr.take();
        let (tx, rx) = frame_channel();

        // stderr is drained on its own thread: a full pipe would otherwise
        // block the far end mid-frame and stall the stream silently.
        let err_tx = tx.clone();
        std::thread::spawn(move || {
            let prefix = read_prefix(stderr, 8192);
            if let Some(line) = telling_line(&String::from_utf8_lossy(&prefix)) {
                let _ = err_tx.send(Err(line.to_owned()));
            }
        });

        let limit = self.max_frame_bytes;
        let met = self.demand.clone();
        std::thread::spawn(move || {
            forward_frames(BufReader::new(stdout), tx, limit, |far| met.meet(far));
        });

        self.demand.connect(child.stdin.take());
        self.stream = Some(Stream { child, frames: rx, demand: self.demand.clone() });
        Ok(())
    }

    /// Newest frame the stream has produced, or `None` if it has produced none
    /// since the last call. Never blocks: a stream that is behind shows the
    /// previous frame rather than freezing the interface.
    fn drain_stream(&mut self) -> Option<Snapshot> {
        let mut newest = None;
        let (mut dead, mut fell_back) = (false, false);
        if let Some(stream) = &self.stream {
            loop {
                match stream.frames.try_recv() {
                    Ok(Ok(mut snap)) => {
                        if let Some(mut skipped) = newest.take() {
                            self.losses.skipped_frames += 1;
                            self.losses.dropped_notes +=
                                crate::sampler::carry_notes(&mut snap, &mut skipped);
                        }
                        newest = Some(snap);
                    }
                    Ok(Err(e)) if e.starts_with(TOO_LARGE) => {
                        self.losses.skipped_frames += 1;
                        self.last_error = Some(format!("{}: {e}", self.target));
                        // Keep the session alive and give the caller a chance
                        // to observe the diagnostic before the next good frame.
                        break;
                    }
                    Ok(Err(e)) => {
                        // An older crabmon on the far end: ask for what it can
                        // do rather than showing nothing at all.
                        let refused = |flag| is_unsupported_flag(&e, flag);
                        if let Some(refresh_ms) = self.fall_back
                            && (refused("feed") || refused("stream"))
                        {
                            fell_back = true;
                            self.demand.meet(FarEnd::default());
                            if refused("feed") {
                                self.remote_command = versioned_stream_command(refresh_ms);
                            } else {
                                self.remote_command = ONE_SHOT_COMMAND.to_string();
                                self.stream_wanted = false;
                                self.fall_back = None;
                            }
                        } else {
                            self.last_error = Some(format!("{}: {e}", self.target));
                        }
                        dead = true;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        dead = true;
                        break;
                    }
                }
            }
        }
        if dead {
            self.stream = None;
            self.failures = self.failures.saturating_add(1);
            self.retry_at = Some(std::time::Instant::now() + reconnect_delay(self.failures));
        }
        if fell_back {
            // It answered; there is nothing to wait for.
            self.failures = 0;
            self.retry_at = None;
        }
        if newest.is_some() {
            // A session that is producing frames is working; the next drop
            // should be retried promptly rather than at yesterday's backoff.
            self.failures = 0;
            self.retry_at = None;
        }
        newest
    }

    /// One fetch. Separated from `snapshot` so the error path is testable.
    pub fn fetch(&mut self) -> Result<Snapshot, String> {
        let args = ssh_args(&self.target, &self.ssh_options, &self.remote_command);
        let child = Command::new("ssh")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("ssh: {e}"))?;
        let out = wait_limited(child, FETCH_TIMEOUT, self.max_frame_bytes)
            .map_err(|e| format!("{}: {e}", self.target))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let first = err.lines().next().unwrap_or("ssh failed").trim();
            return Err(format!("{}: {first}", self.target));
        }
        parse_remote_output(&out.stdout).map_err(|e| format!("{}: {e}", self.target))
    }
}

/// Parse a remote `crabmon --once` response.
pub fn parse_remote_output(stdout: &[u8]) -> Result<Snapshot, String> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("no output — is crabmon installed on the remote host?".into());
    }
    serde_json::from_str::<Snapshot>(trimmed).map_err(|e| {
        if trimmed.starts_with("pid,") {
            "remote returned CSV; it needs --format json".to_string()
        } else {
            format!("unparseable response: {e}")
        }
    })
}

impl MetricSource for RemoteSource {
    fn take_losses(&mut self) -> crate::health::Losses {
        std::mem::take(&mut self.losses)
    }

    fn snapshot(&mut self, dt: Duration) -> Snapshot {
        self.shared_snapshot(dt).into_owned()
    }

    fn shared_snapshot(&mut self, _dt: Duration) -> SharedSnapshot {
        if self.stream_wanted {
            if self.stream.is_none() {
                // Back off between attempts. An unreachable host fails in
                // milliseconds, so reopening on every tick was a process and
                // two threads per refresh for as long as it stayed down.
                if self.retry_at.is_some_and(|at| std::time::Instant::now() < at) {
                    return self.last_good.clone().unwrap_or_default();
                }
                if let Err(e) = self.open_stream() {
                    self.last_error = Some(format!("{}: {e}", self.target));
                    self.failures = self.failures.saturating_add(1);
                    self.retry_at =
                        Some(std::time::Instant::now() + reconnect_delay(self.failures));
                    return self.last_good.clone().unwrap_or_default();
                }
            }
            if let Some(snap) = self.drain_stream() {
                self.last_error = None;
                self.frames = self.frames.wrapping_add(1);
                let snap = SharedSnapshot::from(snap);
                self.last_good = Some(snap.clone());
                return snap;
            }
            // Nothing new yet — the first frame is still in flight, the far end
            // is slower than we are asking, or the session has just died. In
            // every one of those cases keep what is on screen; `drain_stream`
            // clears `self.stream` when the session dies, so the next tick
            // reopens it.
            //
            // Falling through to `fetch()` from here ran the *streaming*
            // command as a one-shot — `ssh host crabmon --stream`, which by
            // definition never exits — so a session dropped for any reason
            // other than an old crabmon on the far end cost a full 15-second
            // fetch timeout and left a stray crabmon running over there. The
            // one case that *should* fall through is `drain_stream` having
            // given up on streaming, which also swaps in the one-shot command.
            if self.stream_wanted {
                return self.last_good.clone().unwrap_or_default();
            }
        }
        if self.asked.is_some_and(|at| at.elapsed() < self.ask_every) {
            return self.last_good.clone().unwrap_or_default();
        }
        self.asked = Some(std::time::Instant::now());
        match self.fetch() {
            Ok(snap) => {
                self.last_error = None;
                self.frames = self.frames.wrapping_add(1);
                let snap = SharedSnapshot::from(snap);
                self.last_good = Some(snap.clone());
                snap
            }
            Err(e) => {
                if e.contains(TOO_LARGE) {
                    self.losses.skipped_frames += 1;
                }
                self.last_error = Some(e);
                // Hold the last good frame so a transient network blip does not
                // blank every panel.
                self.last_good.clone().unwrap_or_default()
            }
        }
    }

    fn frame_id(&self) -> Option<u64> {
        Some(self.frames)
    }

    fn demand(&self) -> Option<Demand> {
        Some(self.demand.clone())
    }

    fn is_local(&self) -> bool {
        false
    }

    fn error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn label(&self) -> Option<String> {
        let how = if self.stream_wanted { "streaming" } else { "remote" };
        Some(match &self.last_error {
            Some(e) => format!("remote {} UNREACHABLE — {e}", self.target),
            None => format!("{how} {}", self.target),
        })
    }
}

#[cfg(test)]
mod tests {
    /// The backoff that stops an unreachable host costing an `ssh` process
    /// and two threads on every refresh.
    #[test]
    fn reconnect_backs_off_and_is_bounded() {
        use super::{RECONNECT_MAX, RECONNECT_MIN, reconnect_delay};
        assert_eq!(reconnect_delay(0), RECONNECT_MIN);
        assert!(reconnect_delay(1) > reconnect_delay(0));
        assert!(reconnect_delay(3) > reconnect_delay(2));
        // Including the arithmetic a long outage would otherwise overflow.
        for n in [8u32, 16, 64, 1000, u32::MAX] {
            assert_eq!(reconnect_delay(n), RECONNECT_MAX, "failures = {n}");
        }
    }

    use super::*;

    #[test]
    fn ssh_args_fail_fast_instead_of_hanging_the_ui() {
        let args = ssh_args("host", &[], "crabmon --once");
        assert!(args.windows(2).any(|w| w == ["-o", "BatchMode=yes"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ConnectTimeout=5"]));
        assert_eq!(args[args.len() - 2], "host");
        assert_eq!(args[args.len() - 1], "crabmon --once");
    }

    #[test]
    fn ssh_options_become_dash_o_pairs() {
        let opts = vec!["Port=2222".to_string(), "IdentityFile ~/.ssh/ops".to_string()];
        assert_eq!(
            ssh_option_args(&opts).unwrap(),
            ["-o", "Port=2222", "-o", "IdentityFile ~/.ssh/ops"]
        );
        assert!(ssh_option_args(&[]).unwrap().is_empty());
    }

    #[test]
    fn things_that_are_not_ssh_options_are_refused() {
        for bad in ["", "-p 2222", "Port", "Port=", "=2222", "Por-t=1"] {
            assert!(ssh_option_args(&[bad.to_string()]).is_err(), "{bad:?} was accepted");
        }
    }

    /// ssh keeps the first value given for each option, so a user's
    /// `ConnectTimeout` has to come before crabmon's default to mean
    /// anything — and BatchMode before the user's, so it cannot be undone.
    #[test]
    fn user_options_override_the_defaults_but_not_batch_mode() {
        let user =
            ssh_option_args(&["ConnectTimeout=2".to_string(), "BatchMode=no".to_string()]).unwrap();
        let args = ssh_args("host", &user, "crabmon --once");
        let first =
            |key: &str| args.iter().find(|a| a.starts_with(&format!("{key}="))).cloned().unwrap();
        assert_eq!(first("ConnectTimeout"), "ConnectTimeout=2");
        assert_eq!(first("BatchMode"), "BatchMode=yes");
    }

    #[test]
    fn extra_ssh_options_are_passed_before_the_target() {
        let args = ssh_args("user@host", &["-p".into(), "2222".into()], "crabmon --once");
        let p = args.iter().position(|a| a == "-p").unwrap();
        assert_eq!(args[p + 1], "2222");
        assert!(p < args.iter().position(|a| a == "user@host").unwrap());
    }

    #[test]
    fn a_valid_response_parses_into_a_snapshot() {
        let snap = Snapshot { taken_at_unix: 42, ..Default::default() };
        let json = serde_json::to_string(&snap).unwrap();
        assert_eq!(parse_remote_output(json.as_bytes()).unwrap().taken_at_unix, 42);
    }

    #[test]
    fn an_empty_response_says_what_is_probably_wrong() {
        let err = parse_remote_output(b"").unwrap_err();
        assert!(err.contains("is crabmon installed"), "{err}");
    }

    #[test]
    fn a_csv_response_names_the_actual_mistake() {
        let err = parse_remote_output(b"pid,ppid,name,cpu_percent\n1,,init,0.0\n").unwrap_err();
        assert!(err.contains("--format json"), "{err}");
    }

    #[test]
    fn garbage_is_reported_rather_than_silently_dropped() {
        assert!(parse_remote_output(b"bash: crabmon: command not found").is_err());
    }

    #[test]
    fn a_command_that_never_returns_is_killed_rather_than_waited_on_forever() {
        // The first sample is synchronous, so a far end that hangs used to mean
        // the interface never appeared and there was nothing to press `q` in.
        let child = Command::new("sleep")
            .arg("300")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        let err = wait_with_timeout(child, Duration::from_millis(300)).unwrap_err();
        assert!(err.contains("no answer"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
    }

    #[test]
    fn a_command_that_answers_in_time_is_collected_whole() {
        let child = Command::new("sh")
            .args(["-c", "printf hello; printf oops >&2"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let out = wait_with_timeout(child, Duration::from_secs(5)).unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"hello");
        assert_eq!(out.stderr, b"oops");
    }

    #[test]
    fn a_child_that_writes_more_than_a_pipe_holds_still_completes() {
        // Polling `try_wait` without draining the pipes would deadlock here:
        // the child blocks writing, so it never exits, so the wait never ends.
        let child = Command::new("sh")
            .args(["-c", "head -c 400000 /dev/zero | tr '\\0' 'x'"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let out = wait_with_timeout(child, Duration::from_secs(10)).unwrap();
        assert_eq!(out.stdout.len(), 400_000);
    }

    /// A held frame is not a measurement. Counting it as one charted an
    /// outage as a flat line of real-looking numbers and kept the
    /// `sampling…` notice off the screen for the whole of it.
    #[test]
    fn a_held_frame_is_not_reported_as_a_new_sample() {
        let mut src = RemoteSource::new("nonexistent.invalid", None, vec![]);
        src.last_good = Some(Snapshot { taken_at_unix: 99, ..Default::default() }.into());
        let before = src.frame_id();
        for _ in 0..3 {
            src.snapshot(Duration::ZERO);
            assert_eq!(src.frame_id(), before, "an outage was charted as measurement");
        }
    }

    #[test]
    fn a_failed_fetch_holds_the_previous_frame_instead_of_blanking_the_ui() {
        let mut src = RemoteSource::new("nonexistent.invalid", None, vec![]);
        src.last_good = Some(Snapshot { taken_at_unix: 99, ..Default::default() }.into());
        let snap = src.snapshot(Duration::ZERO);
        assert_eq!(snap.taken_at_unix, 99, "the stale frame is kept");
        assert!(src.last_error.is_some());
        let label = src.label().unwrap();
        assert!(label.contains("nonexistent.invalid"), "{label}");
        assert!(label.contains("UNREACHABLE"), "a blank UI must explain itself: {label}");
    }

    #[test]
    fn the_default_remote_command_asks_for_json_at_a_usable_interval() {
        let src = RemoteSource::new("host", None, vec![]);
        assert!(src.remote_command.contains("--once"));
        assert!(src.remote_command.contains("--refresh 200"));
    }

    #[test]
    fn a_streaming_source_runs_one_long_lived_command() {
        let src = RemoteSource::streaming("host", 1000, vec![]);
        assert_eq!(src.command(), "crabmon --feed --refresh 1000");
        assert!(src.label().unwrap().starts_with("streaming host"));
    }

    #[test]
    fn an_explicit_remote_command_is_never_second_guessed() {
        let src = RemoteSource::new("host", Some("/opt/crabmon --once".into()), vec![]);
        assert_eq!(src.command(), "/opt/crabmon --once");
        assert!(!src.stream_wanted, "an explicit command must not be swapped out");
    }

    #[test]
    fn an_explicit_streaming_command_is_read_as_a_stream_and_kept() {
        let cmd = "/tmp/cm/crabmon --stream --refresh 1000 --config /tmp/cm/cfg.toml";
        let mut src = RemoteSource::new("host", Some(cmd.into()), vec![]);
        assert!(src.stream_wanted, "a --stream command never exits; it is not a one-shot");
        assert!(!command_streams("/opt/crabmon --once --streaming-is-not-this"));

        // Even a far end that refuses the flag keeps the command it was given.
        let (tx, rx) = mpsc::channel();
        tx.send(Err("crabmon: unknown option: --stream".to_string())).unwrap();
        drop(tx);
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });
        assert!(src.drain_stream().is_none());
        assert_eq!(src.command(), cmd);
        assert!(src.last_error.is_some(), "and says why it has no frames");
    }

    #[test]
    fn only_the_parser_refusing_the_flag_triggers_a_fallback() {
        assert!(is_unsupported_flag("crabmon: unknown option: --stream", "stream"));
        assert!(is_unsupported_flag("CRABMON: UNRECOGNIZED OPTION --STREAM", "stream"));
        // Everything else is a real failure and must be reported, not hidden.
        assert!(!is_unsupported_flag("ssh: connect to host x port 22: No route to host", "stream"));
        assert!(!is_unsupported_flag("bash: crabmon: command not found", "stream"));
        assert!(!is_unsupported_flag("crabmon: unknown option: --nonsense", "stream"));
    }

    #[test]
    fn a_dead_stream_falls_back_to_one_shot_when_the_far_end_is_old() {
        let mut src = RemoteSource::streaming("host", 800, vec![]);
        let (tx, rx) = mpsc::channel();
        tx.send(Err("crabmon: unknown option: --stream".to_string())).unwrap();
        drop(tx);
        // A child we control, so the test never touches the network.
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });

        assert!(src.drain_stream().is_none());
        assert!(!src.stream_wanted, "it should stop asking for a stream");
        assert_eq!(src.command(), ONE_SHOT_COMMAND);
        assert!(src.last_error.is_none(), "an expected fallback is not an error");
    }

    #[test]
    fn a_far_end_too_old_to_be_asked_is_streamed_from_at_once() {
        let mut src = RemoteSource::streaming("host", 800, vec![]);
        let (tx, rx) = mpsc::channel();
        // ssh prints warnings of its own ahead of what crabmon said.
        let stderr = "Warning: Permanently added 'host'\ncrabmon: unknown option: --feed\nTry";
        tx.send(Err(telling_line(stderr).unwrap().to_string())).unwrap();
        drop(tx);
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });

        assert!(src.drain_stream().is_none());
        assert_eq!(src.command(), "crabmon --version; crabmon --stream --refresh 800");
        assert!(src.stream_wanted && src.last_error.is_none() && src.retry_at.is_none());
        assert_eq!(src.demand.far_end().unwrap(), FarEnd::default());
        assert_eq!(telling_line("\n one\ntwo"), Some("one"));
    }

    /// A stream that dies for a real reason must not be retried as a one-shot
    /// of the streaming command: `ssh host crabmon --stream` never exits, so
    /// every tick paid the 15-second fetch timeout and abandoned a crabmon on
    /// the far end. The session is simply reopened on the next tick.
    #[test]
    fn a_broken_stream_holds_the_last_frame_instead_of_running_the_stream_command_once() {
        let mut src = RemoteSource::streaming("nonexistent.invalid", 800, vec![]);
        src.last_good = Some(Snapshot { taken_at_unix: 77, ..Default::default() }.into());

        let (tx, rx) = mpsc::channel();
        tx.send(Err("ssh: Permission denied (publickey)".to_string())).unwrap();
        drop(tx);
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });

        let start = std::time::Instant::now();
        let snap = src.snapshot(Duration::ZERO);
        assert_eq!(snap.taken_at_unix, 77, "the last good frame must stay on screen");
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "it blocked for {:?}; a one-shot of --stream would hit the fetch timeout",
            start.elapsed()
        );
        assert!(src.stream_wanted, "a transport failure is not a reason to stop streaming");
        assert_eq!(src.command(), feed_command(800), "the command must not be swapped out");
        // The stream's own failure is what gets reported. Falling through to a
        // one-shot overwrote it with whatever that second ssh said, which is
        // how the real cause — a rejected key — came out as a DNS error.
        let err = src.last_error.clone().expect("the failure still has to be reported");
        assert!(err.contains("Permission denied"), "{err}");
    }

    #[test]
    fn a_real_stream_error_is_reported_rather_than_swallowed() {
        let mut src = RemoteSource::streaming("host", 800, vec![]);
        let (tx, rx) = mpsc::channel();
        tx.send(Err("ssh: Permission denied (publickey)".to_string())).unwrap();
        drop(tx);
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });

        src.drain_stream();
        let err = src.last_error.clone().expect("the failure must surface");
        assert!(err.contains("Permission denied"), "{err}");
    }

    #[test]
    fn a_large_line_reports_loss_then_recovers_on_the_same_stream() {
        let (tx, rx) = frame_channel();
        let input = format!("{}\n{{\"taken_at_unix\":42}}\n", "x".repeat(500_000));
        forward_frames(BufReader::with_capacity(128, input.as_bytes()), tx, 64, |_| {});
        let mut source = RemoteSource::streaming("host", 800, vec![]);
        let child = Command::new("true").spawn().unwrap();
        source.stream = Some(Stream { child, frames: rx, demand: Demand::default() });
        assert!(source.drain_stream().is_none());
        assert!(source.error().unwrap().contains("max_frame_bytes"));
        assert_eq!(source.take_losses().skipped_frames, 1);
        assert_eq!(source.take_losses().skipped_frames, 0);
        assert_eq!(source.snapshot(Duration::ZERO).taken_at_unix, 42);
        assert!(source.error().is_none());
    }

    #[test]
    fn a_large_one_shot_is_rejected_after_draining_the_pipe() {
        let child = Command::new("sh")
            .args(["-c", "head -c 400000 /dev/zero"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let err = wait_limited(child, Duration::from_secs(5), 128).unwrap_err();
        assert!(err.contains("max_frame_bytes"));
    }

    #[test]
    fn a_paused_stream_consumer_backpressures_the_reader_and_drop_releases_it() {
        use std::io::{Cursor, Read};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct Counted {
            input: Cursor<Vec<u8>>,
            bytes: Arc<AtomicUsize>,
        }
        impl Read for Counted {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.input.read(buf)?;
                self.bytes.fetch_add(n, Ordering::SeqCst);
                Ok(n)
            }
        }
        let line = format!("{}\n", serde_json::to_string(&Snapshot::default()).unwrap());
        let input = line.repeat(100).into_bytes();
        let total = input.len();
        let bytes = Arc::new(AtomicUsize::new(0));
        let reader = BufReader::with_capacity(
            1,
            Counted { input: Cursor::new(input), bytes: Arc::clone(&bytes) },
        );
        let (tx, rx) = frame_channel();
        let (done, finished) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            forward_frames(reader, tx, frame::DEFAULT_MAX_FRAME_BYTES, |_| {});
            done.send(()).unwrap();
        });
        // No consumer: an unbounded queue would read all 100 frames and finish.
        let early = finished.recv_timeout(Duration::from_millis(200));
        assert!(early.is_err(), "reader consumed the entire paused stream");
        assert!(bytes.load(Ordering::SeqCst) < total);
        drop(rx);
        finished.recv_timeout(Duration::from_secs(3)).expect("reader stuck after source drop");
        worker.join().unwrap();
    }

    #[test]
    fn cached_frames_share_process_storage_but_not_annotation_edits() {
        let mut src = RemoteSource::streaming("host", 800, vec![]);
        let (tx, rx) = frame_channel();
        tx.send(Ok(Snapshot {
            taken_at_unix: 1,
            procs: vec![Default::default()],
            ..Default::default()
        }))
        .unwrap();
        let child = Command::new("true").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });
        let mut first = src.shared_snapshot(Duration::ZERO);
        let id = src.frame_id();
        let second = src.shared_snapshot(Duration::ZERO);
        assert_eq!(first.procs.as_ptr(), second.procs.as_ptr());
        first.notes.push(crate::notes::Note { at_unix: 1, text: "private".into() });
        assert!(second.notes.is_empty());
        let third = src.shared_snapshot(Duration::ZERO);
        assert_eq!(third.procs.as_ptr(), second.procs.as_ptr());
        assert!(third.notes.is_empty());
        assert_eq!(src.frame_id(), id);
    }

    #[test]
    fn the_newest_frame_wins_when_the_stream_runs_ahead() {
        // Falling behind must not queue up stale frames and replay them slowly.
        let mut src = RemoteSource::streaming("host", 800, vec![]);
        let (tx, rx) = mpsc::channel();
        for n in 1..=3u64 {
            tx.send(Ok(Snapshot { taken_at_unix: n, ..Default::default() })).unwrap();
        }
        let child = Command::new("sleep").arg("30").spawn().unwrap();
        src.stream = Some(Stream { child, frames: rx, demand: Demand::default() });

        assert_eq!(src.drain_stream().unwrap().taken_at_unix, 3);
        assert!(src.drain_stream().is_none(), "nothing new yet");
        drop(tx);
    }
}
