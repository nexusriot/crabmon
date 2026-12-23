//! Running somebody else's program without trusting it to behave.
//!
//! `[[metric]]` runs whatever the config says and `[[probe]]` runs `curl`.
//! Either can hang, print without end, or leave children behind, so each run
//! has a time limit, a limit on what it may print, and a process group of its
//! own that is killed whole when the run is over.

use serde::{Deserialize, Deserializer};
use std::process::Command;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finished {
    /// `None` when a signal ended it.
    pub code: Option<i32>,
    pub stdout: String,
    /// The start of it: enough for an error message.
    pub stderr: String,
}

/// Most of standard error that is kept. The rest is read and thrown away.
#[cfg(unix)]
const MAX_STDERR: usize = 4096;

/// Runs one command after another, and remembers one that would not die.
///
/// A process waiting on a dead file server cannot be killed, not even by
/// `SIGKILL`. Starting the next run beside it would leave one more each time,
/// so there is no next run until it has gone.
#[derive(Default)]
pub struct Runner {
    #[cfg(unix)]
    stuck: Option<Running>,
}

/// How long what was killed gets to go. Ordinarily it takes a millisecond.
#[cfg(unix)]
const GRACE: Duration = Duration::from_millis(500);

/// Run `cmd` to its end, for at most `timeout`, reading at most `max_bytes`
/// of what it prints. Past either limit it is killed and the answer is why.
///
/// What it started is killed too, even when it finished in time: a command
/// that leaves something running behind it would leave one more each time.
#[cfg(unix)]
impl Runner {
    pub fn run(
        &mut self,
        mut cmd: Command,
        stdin: Option<&str>,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<Finished, String> {
        use std::io::Write;
        use std::os::unix::process::CommandExt;
        use std::process::Stdio;

        if let Some(mut last) = self.stuck.take()
            && !last.is_gone()
        {
            self.stuck = Some(last);
            return Err("the last run is still there and cannot be killed".into());
        }
        cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        die_with_us(&mut cmd);
        let mut child = Running::start(&mut cmd)?;
        if let (Some(text), Some(mut pipe)) = (stdin, child.child.stdin.take()) {
            // A few hundred bytes, well inside a pipe's buffer: it cannot block.
            let _ = pipe.write_all(text.as_bytes());
        }
        let ran = child.follow(timeout, max_bytes);
        let gone = child.finish();
        let code = child.status.and_then(|s| s.code());
        let lost = child.lost;
        if !gone {
            self.stuck = Some(child);
        }
        let (stdout, stderr) = match ran {
            Err(why) if gone => return Err(format!("{why}; killed")),
            Err(why) => return Err(format!("{why}, and cannot be killed")),
            Ok(_) if lost => return Err("how it ended could not be read".into()),
            Ok(printed) => printed,
        };
        Ok(Finished { code, stdout: lossy(stdout), stderr: lossy(stderr) })
    }
}

#[cfg(not(unix))]
impl Runner {
    pub fn run(
        &mut self,
        _: Command,
        _: Option<&str>,
        _: Duration,
        _: usize,
    ) -> Result<Finished, String> {
        Err("running commands is Unix-only".into())
    }
}

/// The process groups now running. `None` once crabmon is on its way out,
/// after which nothing more is started.
#[cfg(unix)]
static GROUPS: std::sync::Mutex<Option<Vec<i32>>> = std::sync::Mutex::new(Some(Vec::new()));

/// Kill whatever is still running, on the way out: the limits above are kept
/// by a thread that ends with the program.
#[cfg(unix)]
extern "C" fn stop_all() {
    // Not waited for without end: starting a program can hang as well, and
    // leaving must not.
    for _ in 0..100 {
        if let Ok(mut groups) = GROUPS.try_lock() {
            return groups.take().into_iter().flatten().for_each(kill_group);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn kill_group(pgid: i32) {
    use nix::sys::signal::{Signal, killpg};
    let _ = killpg(nix::unistd::Pid::from_raw(pgid), Signal::SIGKILL);
}

/// A child and its process group, killed and reaped however the run is left.
#[cfg(unix)]
struct Running {
    child: std::process::Child,
    out: Option<std::process::ChildStdout>,
    err: Option<std::process::ChildStderr>,
    reaped: bool,
    status: Option<std::process::ExitStatus>,
    /// Someone else reaped it. Its number may be anyone's by now.
    lost: bool,
}

#[cfg(unix)]
impl Running {
    fn start(cmd: &mut Command) -> Result<Running, String> {
        static AT_EXIT: std::sync::Once = std::sync::Once::new();
        // SAFETY: `stop_all` is a plain function that lives as long as the
        // program; it runs on every ordinary way out, `process::exit` too.
        AT_EXIT.call_once(|| unsafe {
            libc::atexit(stop_all);
        });
        // Held over the start, so that none slips in behind `stop_all`.
        let mut groups = GROUPS.lock().map_err(|e| e.to_string())?;
        let Some(groups) = groups.as_mut() else { return Err("crabmon is stopping".into()) };
        let mut child = cmd.spawn().map_err(|e| format!("could not be started: {e}"))?;
        groups.push(child.id() as i32);
        let (out, err) = (child.stdout.take(), child.stderr.take());
        Ok(Running { child, out, err, reaped: false, status: None, lost: false })
    }

    /// Read what it prints until it ends, or why that was not waited for.
    fn follow(&mut self, timeout: Duration, max: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let deadline = Instant::now() + timeout;
        for ready in [self.out.as_ref().map(nonblocking), self.err.as_ref().map(nonblocking)] {
            ready.unwrap_or(Ok(())).map_err(|e| e.to_string())?;
        }
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        loop {
            // Looked at before reading: what was printed by the time it had
            // ended is then all of what it printed.
            let ended = self.has_ended();
            let open = drain(&mut self.out, &mut stdout, max + 1);
            if stdout.len() > max {
                return Err(format!("printed more than {} KiB", max / 1024));
            }
            drain(&mut self.err, &mut stderr, MAX_STDERR);
            if ended {
                return Ok((stdout, stderr));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(format!("still running after {}s", timeout.as_secs()));
            }
            // Woken by output, else look again shortly to see whether it ended.
            let pipe = self.out.as_ref().filter(|_| open);
            wait_readable(pipe, left.min(Duration::from_millis(20)));
        }
    }

    /// Whether it has ended, leaving it unreaped: until it is, its number
    /// belongs to it, and killing its group cannot hit anyone else's.
    fn has_ended(&mut self) -> bool {
        // SAFETY: a zeroed siginfo_t is valid, and waitid only fills it in.
        let (rc, signal) = unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
            let rc = libc::waitid(libc::P_PID, self.child.id() as _, &mut info, flags);
            (rc, info.si_signo)
        };
        self.lost |=
            rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ECHILD);
        self.lost || signal != 0
    }

    /// Kill the group and wait a little for it to go. Whether it did.
    fn finish(&mut self) -> bool {
        self.has_ended();
        if !self.lost {
            kill_group(self.child.id() as i32);
        }
        let deadline = Instant::now() + GRACE;
        loop {
            if self.is_gone() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Whether nothing is left of it. Never waits.
    fn is_gone(&mut self) -> bool {
        if !self.reaped {
            if !self.has_ended() {
                return false;
            }
            // Held over the reaping, so `stop_all` never sees a number that
            // has stopped being ours. It has ended, so this does not wait.
            let mut groups = GROUPS.lock();
            self.status = self.child.wait().ok();
            self.lost |= self.status.is_none();
            self.reaped = true;
            let pgid = self.child.id() as i32;
            if let Ok(Some(groups)) = groups.as_deref_mut() {
                groups.retain(|g| *g != pgid);
            }
        }
        // What it started is there while the group is, and holds the pipes.
        // Both, because either alone can last for ever: the group of a zombie
        // nobody reaps, and the pipe of a daemon that left the group.
        let open =
            drain(&mut self.out, &mut Vec::new(), 0) | drain(&mut self.err, &mut Vec::new(), 0);
        !(open && group_exists(self.child.id() as i32))
    }
}

#[cfg(unix)]
impl Drop for Running {
    fn drop(&mut self) {
        if !self.reaped && !self.lost {
            kill_group(self.child.id() as i32);
            self.is_gone();
        }
    }
}

#[cfg(unix)]
fn group_exists(pgid: i32) -> bool {
    use nix::sys::signal::killpg;
    killpg(nix::unistd::Pid::from_raw(pgid), None) != Err(nix::errno::Errno::ESRCH)
}

/// Have the kernel kill the child if crabmon is killed outright, when
/// nothing is left to keep the time limit. Linux only.
#[cfg(unix)]
fn die_with_us(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    // SAFETY: prctl is a plain system call, safe between fork and exec.
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong);
            Ok(())
        });
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

#[cfg(unix)]
fn nonblocking(pipe: &impl std::os::fd::AsRawFd) -> std::io::Result<()> {
    let fd = pipe.as_raw_fd();
    // SAFETY: fcntl on a descriptor this process owns.
    let rc = unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK)
    };
    if rc < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

/// Read what is there, keeping up to `keep` bytes in all. Whether there may
/// be more later. At most a megabyte a call, so that a program printing as
/// fast as it is read still meets its time limit.
#[cfg(unix)]
fn drain(pipe: &mut Option<impl std::io::Read>, into: &mut Vec<u8>, keep: usize) -> bool {
    let Some(pipe) = pipe else { return false };
    let mut buf = [0u8; 8192];
    for _ in 0..128 {
        match pipe.read(&mut buf) {
            Ok(0) => return false,
            Ok(n) => {
                let room = keep.saturating_sub(into.len());
                into.extend_from_slice(&buf[..n.min(room)]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return e.kind() == std::io::ErrorKind::WouldBlock,
        }
    }
    true
}

#[cfg(unix)]
fn wait_readable(pipe: Option<&std::process::ChildStdout>, limit: Duration) {
    use std::os::fd::AsRawFd;
    let Some(pipe) = pipe else { return std::thread::sleep(limit) };
    let mut fd = libc::pollfd { fd: pipe.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd, for the duration of the call.
    unsafe { libc::poll(&mut fd, 1, limit.as_millis().max(1) as libc::c_int) };
}

#[cfg(unix)]
fn lossy(bytes: Vec<u8>) -> String {
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Text from outside made fit for a label or a line on the screen: no
/// control characters, which a terminal would obey, and no more than `max`
/// characters.
pub fn printable(text: &str, max: usize) -> String {
    let clean = |c: char| {
        !c.is_control() && !matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    };
    let mut out: String = text.trim().chars().filter(|c| clean(*c)).take(max + 1).collect();
    if out.chars().count() > max {
        out = out.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
    }
    out
}

/// For a list in a frame: keep the first `N` and read past the rest. A frame
/// comes from another host or a file, and either may hold any number.
pub fn at_most<'de, D, T, const N: usize>(from: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Few<T, const N: usize>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const N: usize> serde::de::Visitor<'de> for Few<T, N> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a list")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut out = Vec::new();
            while out.len() < N {
                match seq.next_element()? {
                    Some(v) => out.push(v),
                    None => return Ok(out),
                }
            }
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(out)
        }
    }
    from.deserialize_seq(Few::<T, N>(std::marker::PhantomData))
}

/// Text from a frame, made `printable` before anything else sees it.
#[derive(Deserialize)]
#[serde(from = "String")]
struct Text(String);

impl From<String> for Text {
    fn from(s: String) -> Text {
        Text(printable(&s, MAX_TEXT))
    }
}

/// How much of one piece of text in a frame is kept.
const MAX_TEXT: usize = 200;

pub fn text<'de, D: Deserializer<'de>>(from: D) -> Result<String, D::Error> {
    Text::deserialize(from).map(|t| t.0)
}

pub fn maybe_text<'de, D: Deserializer<'de>>(from: D) -> Result<Option<String>, D::Error> {
    Ok(Option::<Text>::deserialize(from)?.map(|t| t.0))
}

pub fn few_texts<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<String>, D::Error> {
    at_most::<D, Text, { super::custom::MAX_SERIES }>(from)
        .map(|all| all.into_iter().map(|t| t.0).collect())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str, timeout: Duration, max: usize) -> Result<Finished, String> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        run(cmd, None, timeout, max)
    }

    fn run(c: Command, i: Option<&str>, t: Duration, max: usize) -> Result<Finished, String> {
        Runner::default().run(c, i, t, max)
    }

    /// One waiting on a dead file server outlives `SIGKILL`. Here it is one
    /// that nobody has killed yet, which looks the same from outside.
    #[test]
    fn nothing_is_started_beside_a_run_that_will_not_die() {
        use std::os::unix::process::CommandExt;
        let piped = std::process::Stdio::piped;
        let hold = |script: &str| {
            let mut cmd = Command::new("sh");
            cmd.arg("-c").arg(script).process_group(0).stdout(piped()).stderr(piped());
            let run = Running::start(&mut cmd).unwrap();
            nonblocking(run.out.as_ref().unwrap()).unwrap();
            nonblocking(run.err.as_ref().unwrap()).unwrap();
            run
        };
        let echo = || {
            let mut cmd = Command::new("echo");
            cmd.arg("1");
            cmd
        };
        // The command itself, and then only something that it started.
        for script in ["exec sleep 30", "sleep 30 & exit 0"] {
            let stuck = hold(script);
            let pgid = stuck.child.id() as i32;
            std::thread::sleep(Duration::from_millis(100));
            let mut runner = Runner { stuck: Some(stuck) };
            let started = Instant::now();
            let second = runner.run(echo(), None, Duration::from_secs(5), 64);
            assert!(second.unwrap_err().contains("cannot be killed"), "{script}");
            assert!(started.elapsed() < Duration::from_millis(400), "it is not waited for");
            // Nor does it hold up anyone else.
            assert!(run(echo(), None, Duration::from_secs(5), 64).is_ok());
            kill_group(pgid);
            std::thread::sleep(Duration::from_millis(100));
            let third = runner.run(echo(), None, Duration::from_secs(5), 64);
            assert_eq!(third.unwrap().stdout, "1\n", "{script}");
        }
    }

    #[test]
    fn output_and_exit_status_come_back() {
        let f = sh("echo 5; echo no >&2; exit 3", Duration::from_secs(5), 1024).unwrap();
        assert_eq!((f.code, f.stdout.as_str(), f.stderr.as_str()), (Some(3), "5\n", "no\n"));
        let mut cat = Command::new("cat");
        cat.arg("-");
        let f = run(cat, Some("hello"), Duration::from_secs(5), 1024).unwrap();
        assert_eq!(f.stdout, "hello");
        assert!(run(Command::new("/no/such"), None, Duration::from_secs(1), 1).is_err());
    }

    /// Whether any process has `marker` as an argument.
    #[cfg(target_os = "linux")]
    fn is_running(marker: &str) -> bool {
        std::fs::read_dir("/proc").unwrap().flatten().any(|e| {
            std::fs::read(e.path().join("cmdline"))
                .is_ok_and(|c| c.split(|b| *b == 0).any(|a| a == marker.as_bytes()))
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn one_that_hangs_is_killed_with_everything_it_started() {
        let start = Instant::now();
        let why = sh("sleep 61.5131 & sleep 61.5131", Duration::from_millis(300), 1024);
        assert!(why.unwrap_err().contains("still running"));
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        std::thread::sleep(Duration::from_millis(100));
        assert!(!is_running("61.5131"), "a child outlived the command");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn one_that_leaves_a_child_holding_its_output_does_not_hang_the_reader() {
        let start = Instant::now();
        let f = sh("sleep 62.5132 & echo 7", Duration::from_secs(20), 1024).unwrap();
        assert_eq!(f.stdout, "7\n");
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        std::thread::sleep(Duration::from_millis(100));
        assert!(!is_running("62.5132"), "a child outlived the command");
    }

    #[test]
    fn one_that_prints_without_end_is_stopped_and_so_is_one_that_only_complains() {
        let start = Instant::now();
        assert!(sh("yes", Duration::from_secs(30), 65536).unwrap_err().contains("64 KiB"));
        assert!(sh("yes >&2", Duration::from_millis(300), 1024).is_err());
        assert!(start.elapsed() < Duration::from_secs(10));
        // Exactly the limit is within it.
        let f = sh("head -c 1024 /dev/zero | tr '\\0' x", Duration::from_secs(5), 1024);
        assert_eq!(f.unwrap().stdout.len(), 1024);
    }

    #[test]
    fn text_that_would_drive_a_terminal_is_disarmed() {
        assert_eq!(printable("\x1b[2Jqueue\r\n\u{202e}x", 64), "[2Jqueuex");
        assert_eq!(printable("abcdef", 4), "abc…");
        assert_eq!(printable("abcd", 4), "abcd");
    }
}
