//! Runs the real binary on this machine. Child workloads, configs and hook
//! markers are private to each test; SSH is a controlled local transport.
#![cfg(target_os = "linux")]

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_crabmon");

struct Workload(Child);
impl Drop for Workload {
    fn drop(&mut self) {
        // Every workload owns its process group, including transport helpers.
        unsafe {
            libc::kill(-(self.0.id() as i32), libc::SIGKILL);
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("crabmon-e2e-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn file(&self, name: &str) -> std::path::PathBuf {
        self.0.join(name)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spawn(command: &mut Command) -> Workload {
    // SAFETY: only an async-signal-safe syscall between fork and exec.
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    // Not this machine's own state directory: an alert remembered from an
    // earlier run would change what this one sends.
    let state = std::env::temp_dir().join(format!("crabmon-e2e-state-{}", std::process::id()));
    command.env("XDG_STATE_HOME", state);
    Workload(command.stdin(Stdio::null()).stderr(Stdio::null()).spawn().unwrap())
}

/// A webhook that collects the JSON bodies posted to it.
fn webhook() -> (String, mpsc::Receiver<serde_json::Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/hook", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().map_while(Result::ok) {
            let mut reader = BufReader::new(stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let mut stream = reader.into_inner();
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
            if tx.send(serde_json::from_slice(&body).unwrap()).is_err() {
                return;
            }
        }
    });
    (url, rx)
}

fn script(path: &std::path::Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn signal(child: &Workload, signal: i32) {
    // SAFETY: a signal to a process this test started and has not reaped.
    assert_eq!(unsafe { libc::kill(child.0.id() as i32, signal) }, 0);
}

fn free_addr() -> String {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string()
}

/// The whole of what alerting left alone has to do. No terminal, and nothing
/// scraping: two disks fill and both page, crabmon is restarted, one is
/// emptied while it is down and the other after. Four messages, no more.
#[test]
fn two_disks_page_and_recover_once_each_across_a_restart_with_no_scraper() {
    let dir = Scratch::new("left-alone");
    let (url, posts) = webhook();
    let frame = dir.file("frame.json");
    let fill = |a: u32, b: u32| {
        let disks = format!(
            r#"[{{"mount":"/a","total":100,"used":{a}}},{{"mount":"/b","total":100,"used":{b}}}]"#
        );
        // Renamed into place: the transport must never read half of one.
        let tmp = dir.file("frame.tmp");
        fs::write(&tmp, disks).unwrap();
        fs::rename(&tmp, &frame).unwrap();
    };
    let ssh = format!(
        "#!/bin/sh\nprintf '{{\"taken_at_unix\":%s,\"host\":{{\"hostname\":\"box\"}},\"disks\":%s}}\\n' \"$(date +%s)\" \"$(cat '{}')\"\n",
        frame.display()
    );
    script(&dir.file("ssh"), &ssh);
    let cfg = dir.file("config.toml");
    fs::write(
        &cfg,
        format!(
            "refresh_ms = 250\n[events]\npath = \"{}\"\n[[alert]]\nname = \"full\"\nkind = \"disk\"\n\
             threshold = 90\neach = true\n[[notify]]\nurl = \"{url}\"\n",
            dir.file("events.jsonl").display()
        ),
    )
    .unwrap();
    let addr = free_addr();
    let start = || {
        let path = format!("{}:{}", dir.0.display(), std::env::var("PATH").unwrap_or_default());
        spawn(
            Command::new(BIN)
                .args(["--serve", &addr, "--remote", "box", "--remote-command", "x"])
                .arg("--alerts")
                .arg("--config")
                .arg(&cfg)
                .env("PATH", path)
                .stdout(Stdio::null()),
        )
    };
    let next = || {
        let v = posts.recv_timeout(Duration::from_secs(20)).expect("a notification");
        (v["subject"].as_str().unwrap().to_string(), v["state"].as_str().unwrap().to_string())
    };
    let told = |subject: &str, state: &str| (subject.to_string(), state.to_string());

    fill(95, 50);
    let mut first = start();
    assert_eq!(next(), told("/a", "firing"));
    fill(95, 97);
    assert_eq!(next(), told("/b", "firing"));
    // Give the second one time to be remembered, then stop it properly.
    std::thread::sleep(Duration::from_millis(600));
    signal(&first, libc::SIGTERM);
    wait_until(|| first.0.try_wait().unwrap().is_some());

    fill(20, 97);
    let _second = start();
    assert_eq!(next(), told("/a", "cleared"));
    assert!(posts.recv_timeout(Duration::from_secs(1)).is_err(), "/b was announced already");
    fill(20, 20);
    assert_eq!(next(), told("/b", "cleared"));
    assert!(posts.recv_timeout(Duration::from_secs(1)).is_err());
}

/// SIGHUP swaps the rules without a restart, and refuses a broken file.
#[test]
fn a_reload_applies_new_rules_and_a_broken_file_changes_nothing() {
    let dir = Scratch::new("reload");
    let (url, posts) = webhook();
    let cfg = dir.file("config.toml");
    let write = |rules: &str| {
        let head = format!(
            "refresh_ms = 250\n[events]\npersist = false\npath = \"{}\"\n[[notify]]\nurl = \"{url}\"\n",
            dir.file("e.jsonl").display()
        );
        fs::write(&cfg, format!("{head}{rules}")).unwrap();
    };
    let rule =
        |name: &str| format!("[[alert]]\nname = \"{name}\"\nkind = \"mem\"\nthreshold = 0\n");
    write(&rule("first"));
    let addr = free_addr();
    let log = dir.file("log");
    let mut command = Command::new(BIN);
    command.args(["--serve", &addr, "--alerts", "--config"]).arg(&cfg).stdout(Stdio::null());
    command.env("XDG_STATE_HOME", dir.file("state"));
    command.stdin(Stdio::null()).stderr(File::create(&log).unwrap());
    let exporter = Workload(command.spawn().unwrap());
    let next =
        || posts.recv_timeout(Duration::from_secs(20)).expect("a notification")["rule"].clone();
    let logged = |text: &str| wait_until(|| fs::read_to_string(&log).unwrap().contains(text));
    assert_eq!(next(), "first");

    write("[[alert]\n");
    signal(&exporter, libc::SIGHUP);
    logged("config not reloaded");
    write(&(rule("first") + &rule("second")));
    signal(&exporter, libc::SIGHUP);
    // The rule that was there already keeps quiet.
    assert_eq!(next(), "second");
    logged("2 alert rules");
    assert!(posts.recv_timeout(Duration::from_millis(800)).is_err());
    let text = scrape(&addr).unwrap();
    assert!(text.contains("crabmon_alert_active{rule=\"first\",kind=\"mem\"} 1"), "{text}");
    assert!(text.contains("crabmon_sample_age_seconds"), "{text}");
}

/// The hold is judged on crabmon's own clock: nothing scrapes this one.
#[test]
fn an_unscraped_exporter_fires_its_rule_on_time_and_writes_the_dump() {
    let dir = Scratch::new("unscraped");
    let marker = dir.file("fired");
    let cfg = dir.file("config.toml");
    fs::write(
        &cfg,
        format!(
            "refresh_ms = 250\n[record]\nflight = 3\nflight_after = 0\nflight_dir = \"{0}\"\n\
             [[alert]]\nname = \"mem\"\nkind = \"mem\"\nthreshold = 0\nfor_secs = 2\n\
             command = \"touch '{1}'\"\n",
            dir.0.display(),
            marker.display()
        ),
    )
    .unwrap();
    let started = Instant::now();
    let _exporter = spawn(
        Command::new(BIN)
            .args(["--serve", &free_addr(), "--alerts", "--config"])
            .arg(&cfg)
            .stdout(Stdio::null()),
    );
    wait_until(|| marker.exists());
    assert!(started.elapsed() >= Duration::from_secs(2), "fired before it had held");
    let dumps = fs::read_dir(&dir.0).unwrap().flatten();
    assert!(dumps.into_iter().any(|e| e.file_name().to_string_lossy().starts_with("crabmon-mem")));
}

#[test]
fn a_live_process_can_change_its_fd_limit_between_sweeps() {
    use crabmon::{MetricSource, metrics::SysinfoSource};

    let dir = Scratch::new("fd-limit");
    let mut child = spawn(
        Command::new("sh")
            .current_dir(&dir.0)
            .args(["-ec", "ulimit -Sn 64; echo ready; while [ ! -f change ]; do sleep 0.05; done; ulimit -Sn 48; echo changed; sleep 30"])
            .stdout(Stdio::piped()),
    );
    let mut lines = BufReader::new(child.0.stdout.take().unwrap()).lines();
    let mut source = SysinfoSource::new(vec![], false).unwrap().with_fds(true);
    let mut limit = || {
        let snap = source.snapshot(Duration::ZERO);
        snap.procs.iter().find(|p| p.pid == child.0.id()).unwrap().fd_limit
    };
    assert_eq!(lines.next().unwrap().unwrap(), "ready");
    assert_eq!(limit(), Some(64));
    fs::write(dir.file("change"), "").unwrap();
    assert_eq!(lines.next().unwrap().unwrap(), "changed");
    assert_eq!(limit(), Some(48));
}

#[test]
fn stream_transports_every_process_and_the_full_command_despite_recording_limits() {
    let dir = Scratch::new("stream");
    let cfg = dir.file("config.toml");
    fs::write(&cfg, "[record]\ntop_n = 1\nomit_paths = true\nmax_cmd_len = 8\n").unwrap();
    let mut workloads = Vec::new();
    for _ in 0..105 {
        workloads.push(spawn(Command::new("sleep").arg("30")));
    }
    let long_name = format!("crabmon-long-{}", "x".repeat(600));
    workloads.push(spawn(Command::new("bash").args([
        "-c",
        "exec -a \"$1\" sleep 30",
        "test",
        &long_name,
    ])));
    let mut stream = spawn(
        Command::new(BIN)
            .args(["--stream", "--refresh", "200", "--config"])
            .arg(&cfg)
            .stdout(Stdio::piped()),
    );
    let reader = stream.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    let line = rx.recv_timeout(Duration::from_secs(15)).expect("stream's first frame");
    let frame: crabmon::Snapshot = serde_json::from_str(&line).unwrap();
    for child in &workloads {
        assert!(
            frame.procs.iter().any(|p| p.pid == child.0.id()),
            "transport dropped PID {}",
            child.0.id()
        );
    }
    let row = frame.procs.iter().find(|p| p.pid == workloads.last().unwrap().0.id()).unwrap();
    assert!(row.cmd.contains(&long_name), "transport truncated command: {}", row.cmd);
    assert!(!row.exe.is_empty(), "recording omit_paths affected transport");
}

fn scrape(addr: &str) -> Option<String> {
    let mut stream =
        TcpStream::connect_timeout(&addr.parse().unwrap(), Duration::from_millis(200)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    stream.write_all(b"GET /metrics HTTP/1.0\r\n\r\n").ok()?;
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    (!response.is_empty()).then_some(response)
}
fn wait_until(mut test: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !test() {
        assert!(Instant::now() < deadline, "timed out waiting for binary");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn fleet_exporter_does_not_page_on_connecting_stale_or_failed_hosts() {
    let dir = Scratch::new("fleet");
    let marker = dir.file("paged");
    let release = dir.file("release");
    let frame = dir.file("frame");
    fs::write(&frame, "{\"taken_at_unix\":1000,\"host\":{\"hostname\":\"fixture\"},\"cpu\":{\"per_core\":[99]}}\n").unwrap();
    let ssh = dir.file("ssh");
    // Every request is a real SSH source, reader thread and worker. A failed
    // host never produces a frame; the slow host releases exactly one at a time.
    fs::write(
        &ssh,
        format!(
            r#"#!/bin/sh
if [ "$5" = broken ]; then echo unreachable >&2; exit 1; fi
while [ ! -f '{release}' ]; do sleep 0.05; done
cat '{frame}'
while [ ! -f '{next}' ]; do sleep 0.05; done
cat '{frame}'
sleep 30
"#,
            release = release.display(),
            frame = frame.display(),
            next = dir.file("next").display()
        ),
    )
    .unwrap();
    fs::set_permissions(&ssh, fs::Permissions::from_mode(0o755)).unwrap();
    let cfg = dir.file("config.toml");
    fs::write(
        &cfg,
        format!(
            r#"refresh_ms = 200
[[alert]]
name = "absent"
kind = "proc"
query = "nginx"
threshold = 1
below = true
for_secs = 1
command = "touch {}"
"#,
            marker.display()
        ),
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    drop(listener);
    let path = format!("{}:{}", dir.0.display(), std::env::var("PATH").unwrap_or_default());
    let _exporter = spawn(
        Command::new(BIN)
            .args(["--serve", &addr, "--remote", "slow,broken", "--alerts", "--config"])
            .arg(&cfg)
            .env("PATH", path)
            .env_remove("CRABMON_SERVE_TOKEN")
            .current_dir(&dir.0)
            .stdout(Stdio::null()),
    );
    wait_until(|| scrape(&addr).is_some());
    for _ in 0..12 {
        let text = scrape(&addr).unwrap();
        assert!(text.contains("crabmon_up{host=\"slow\"} 0"), "{text}");
        assert!(!marker.exists(), "blank startup sample triggered absence hook");
        std::thread::sleep(Duration::from_millis(100));
    }
    fs::write(&release, "go").unwrap();
    wait_until(|| scrape(&addr).unwrap().contains("crabmon_up{host=\"slow\"} 1"));
    // Repeated scrapes must not turn the one delivered frame into a hold.
    let until = Instant::now() + Duration::from_millis(1400);
    while Instant::now() < until {
        let _ = scrape(&addr).unwrap();
        assert!(!marker.exists(), "duplicates completed an absence hold");
        std::thread::sleep(Duration::from_millis(80));
    }
    // Once expired, both availability and the hold must reset. A new frame
    // after the gap starts a new hold instead of immediately running a hook.
    wait_until(|| scrape(&addr).unwrap().contains("crabmon_up{host=\"slow\"} 0"));
    fs::write(dir.file("next"), "go").unwrap();
    wait_until(|| scrape(&addr).unwrap().contains("crabmon_up{host=\"slow\"} 1"));
    assert!(!marker.exists(), "reconnection inherited the pre-outage hold");
}

#[test]
fn replay_in_a_real_terminal_never_executes_alert_hooks_or_writes_flight_dumps() {
    let dir = Scratch::new("replay");
    let marker = dir.file("hook-ran");
    let cfg = dir.file("config.toml");
    fs::write(
        &cfg,
        format!(
            r#"refresh_ms = 200
[record]
flight = 2
flight_after = 1
flight_dir = "{}"
[[alert]]
name = "recorded-cpu"
kind = "cpu"
threshold = 1
command = "touch {}"
"#,
            dir.0.display(),
            marker.display()
        ),
    )
    .unwrap();
    let recording = dir.file("incident.jsonl");
    let frame = "{\"taken_at_unix\":1000,\"cpu\":{\"per_core\":[99]}}\n";
    fs::write(&recording, frame.repeat(10)).unwrap();
    let (mut master, slave) = open_pty();
    let input = slave.try_clone().unwrap();
    let output = slave.try_clone().unwrap();
    let mut command = Command::new(BIN);
    command
        .args(["--replay"])
        .arg(&recording)
        .arg("--config")
        .arg(&cfg)
        .arg("--no-mouse")
        .env("TERM", "xterm-256color")
        .current_dir(&dir.0)
        .stdin(Stdio::from(input))
        .stdout(Stdio::from(output))
        .stderr(Stdio::from(slave));
    // SAFETY: async-signal-safe terminal/session setup on the child's stdin.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut app = Workload(command.spawn().unwrap());
    let mut reader = master.try_clone().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        while let Ok(n) = reader.read(&mut buf) {
            if n == 0 {
                break;
            }
            let _ = tx.send(String::from_utf8_lossy(&buf[..n]).to_string());
        }
    });
    // Wait until the recorded alert is actually drawn, proving the TUI
    // sampled the replay and evaluated the configured rule.
    let mut screen = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !screen.contains("recorded-cpu") {
        assert!(Instant::now() < deadline, "replay alert never appeared: {screen}");
        screen.push_str(&rx.recv_timeout(Duration::from_secs(2)).expect("TUI output"));
    }
    master.write_all(b"q").unwrap();
    wait_until(|| app.0.try_wait().unwrap().is_some());
    assert!(app.0.wait().unwrap().success());
    assert!(!marker.exists(), "replay executed its hook");
    assert!(
        !fs::read_dir(&dir.0)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with("crabmon-recorded-cpu")),
        "replay wrote a flight dump"
    );
}

fn open_pty() -> (File, File) {
    let mut master: RawFd = -1;
    let mut slave: RawFd = -1;
    let size = libc::winsize { ws_row: 40, ws_col: 120, ws_xpixel: 0, ws_ypixel: 0 };
    // SAFETY: valid output fd pointers, default termios, fixed window size.
    let rc = unsafe {
        libc::openpty(&mut master, &mut slave, std::ptr::null_mut(), std::ptr::null(), &size)
    };
    assert_eq!(rc, 0, "openpty: {}", std::io::Error::last_os_error());
    // SAFETY: successful openpty transferred two fresh owned descriptors.
    unsafe { (File::from_raw_fd(master), File::from_raw_fd(slave)) }
}

#[test]
fn fleet_exporter_honors_custom_remote_command_and_exports_freshness() {
    let dir = Scratch::new("remote-command");
    let ssh = dir.file("ssh");
    fs::write(&ssh, "#!/bin/sh\nfor arg do last=$arg; done\n[ \"$last\" = 'chosen-command' ] || exit 1\nprintf '%s\\n' '{\"taken_at_unix\":100,\"host\":{\"hostname\":\"custom\"}}'\n").unwrap();
    fs::set_permissions(&ssh, fs::Permissions::from_mode(0o755)).unwrap();
    let cfg = dir.file("config.toml");
    fs::write(&cfg, "refresh_ms = 200\n[serve]\ncollector_metrics = true\n").unwrap();
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let path = format!("{}:{}", dir.0.display(), std::env::var("PATH").unwrap_or_default());
    let _app = spawn(
        Command::new(BIN)
            .args([
                "--serve",
                &addr,
                "--remote",
                "custom-host",
                "--remote-command",
                "chosen-command",
                "--config",
            ])
            .arg(cfg)
            .env("PATH", path)
            .stdout(Stdio::null())
            .stderr(Stdio::null()),
    );
    wait_until(|| {
        scrape(&addr).is_some_and(|s| {
            s.contains("crabmon_collector_available{host=\"custom-host\",collector=\"remote\"} 1")
                && s.contains("crabmon_collector_last_success_timestamp_seconds{host=\"custom-host\",collector=\"remote\"}")
                && s.contains("crabmon_up{host=\"custom-host\"} 1")
                && s.contains("crabmon_sample_stale{host=\"custom-host\"} 0")
                && s.contains("crabmon_sample_age_seconds{host=\"custom-host\"}")
        })
    });
}

/// SMART end to end through the real binary, with a stand-in `smartctl`
/// behind `[smart] command`: a disk that starts to fail is a degraded storage
/// row, a line in the text report and a match for a `storage` rule, and a
/// disk that cannot be opened is a reason — never a healthy row. The same
/// checks run against a real host in `scripts/e2e-ssh.py`.
#[test]
fn smart_disk_health_reaches_every_headless_output() {
    let dir = Scratch::new("smart");
    let disk = dir.file("disk.json");
    let fake = dir.file("smartctl");
    fs::write(
        &fake,
        format!(
            "#!/bin/sh\ncase \" $* \" in *\" --scan \"*) echo '{{\"devices\":[{{\"name\":\"/dev/sdz\",\"type\":\"sat\"}}]}}'; exit 0;; esac\ncat {}\n",
            disk.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&fake, fs::Permissions::from_mode(0o700)).unwrap();
    let json = |realloc: u32| {
        format!(
            r#"{{"smartctl":{{"exit_status":0}},"model_name":"WDC WD40EFRX","smart_support":{{"available":true,"enabled":true}},"smart_status":{{"passed":true}},"temperature":{{"current":38}},"ata_smart_attributes":{{"table":[{{"id":5,"raw":{{"value":{realloc}}}}}]}}}}"#
        )
    };
    let cfg = dir.file("config.toml");
    fs::write(
        &cfg,
        format!(
            "[smart]\nenabled = true\ninterval_secs = 60\ncommand = {:?}\n",
            fake.display().to_string()
        ),
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(BIN)
            .args(args)
            .arg("--config")
            .arg(&cfg)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };
    let snapshot = || -> serde_json::Value {
        serde_json::from_slice(&run(&["--once", "--format", "json"]).stdout).unwrap()
    };

    fs::write(&disk, json(0)).unwrap();
    let snap = snapshot();
    assert_eq!(snap["storage"][0]["state"], "healthy", "{}", snap["storage"]);
    assert!(run(&["--doctor"]).status.success());

    fs::write(&disk, json(8)).unwrap();
    assert_eq!(snapshot()["storage"][0]["state"], "degraded");
    let text = String::from_utf8(run(&["--once", "--format", "text"]).stdout).unwrap();
    assert!(text.contains("storage  sdz degraded 8 reallocated"), "{text}");
    let watch = run(&["--watch-rule", "storage>=1", "--watch-timeout", "20"]);
    assert_eq!(watch.status.code(), Some(1), "{}", String::from_utf8_lossy(&watch.stderr));

    fs::write(
        &disk,
        r#"{"smartctl":{"exit_status":2,"messages":[{"string":"Smartctl open device: /dev/sdz failed: Permission denied","severity":"error"}]}}"#,
    )
    .unwrap();
    let snap = snapshot();
    assert_eq!(snap["storage"], serde_json::json!([]));
    assert!(snap["smart_unreadable"].as_str().unwrap().contains("Permission denied"), "{snap}");
    let doctor = run(&["--doctor"]);
    assert_eq!(doctor.status.code(), Some(1), "[smart] on and nothing readable is a failed check");
    assert!(String::from_utf8_lossy(&doctor.stdout).contains("needs root"));
}

/// A directory with an `ssh` that runs its command here: host `new` has this
/// crabmon, `old` one from before `--feed`, and nothing else answers.
fn fake_hosts(name: &str) -> (Scratch, String) {
    let dir = Scratch::new(name);
    script(
        &dir.file("ssh"),
        &format!(
            "#!/bin/sh\nwhile [ \"$1\" = -o ]; do shift 2; done\nd='{0}'/bin-$1\n\
             [ -d \"$d\" ] || {{ echo \"ssh: Could not resolve hostname $1\" >&2; exit 255; }}\n\
             shift; echo \"$*\" >> '{0}'/asked\nXDG_STATE_HOME=$d; PATH=$d:$PATH\n\
             export XDG_STATE_HOME PATH\nexec sh -c \"$*\"\n",
            dir.0.display()
        ),
    );
    for host in ["new", "old"] {
        fs::create_dir_all(dir.file(&format!("bin-{host}"))).unwrap();
    }
    std::os::unix::fs::symlink(BIN, dir.file("bin-new").join("crabmon")).unwrap();
    // What 0.18 answers, warnings from ssh included.
    script(
        &dir.file("bin-old").join("crabmon"),
        &format!(
            "#!/bin/sh\ncase \"$1\" in\n--version) echo 'crabmon 0.18.0';;\n\
             --stream) exec '{BIN}' \"$@\";;\n--once) exec '{BIN}' \"$@\";;\n\
             *) echo 'Warning: Permanently added host' >&2; echo \"crabmon: unknown option: $1\" >&2\n\
             exit 2;;\nesac\n"
        ),
    );
    fs::write(dir.file("config.toml"), "refresh_ms = 250\n[events]\npersist = false\n").unwrap();
    let path = format!("{}:{}", dir.0.display(), std::env::var("PATH").unwrap_or_default());
    (dir, path)
}

fn ask_hosts(dir: &Scratch, path: &str, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(BIN)
        .args(args)
        .arg("--config")
        .arg(dir.file("config.toml"))
        .env("PATH", path)
        .env("XDG_STATE_HOME", &dir.0)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (out.status.code().unwrap(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn a_snapshot_of_another_host_names_it_in_every_format() {
    let (dir, path) = fake_hosts("ask-once");
    let ask = |more: &[&str]| ask_hosts(&dir, &path, &[&["--once", "--top", "2"], more].concat());
    let (code, out, err) = ask(&["--remote", "new"]);
    let json: serde_json::Value = serde_json::from_str(&out).expect(&err);
    assert_eq!((code, &json["remote"]), (0, &"new".into()));
    assert_eq!(json["procs"].as_array().unwrap().len(), 2);

    // One that is down does not hide the others, and is not passed over.
    let (code, out, err) = ask(&["--remote", "new,gone,old"]);
    assert_eq!(code, 3, "{err}");
    let all: Vec<serde_json::Value> =
        serde_json::Deserializer::from_str(&out).into_iter().map(Result::unwrap).collect();
    let names: Vec<_> = all.iter().map(|v| v["remote"].as_str().unwrap()).collect();
    assert_eq!(names, ["new", "gone", "old"]);
    assert!(all[1]["error"].as_str().unwrap().contains("Could not resolve"), "{}", all[1]);
    assert!(err.contains("gone: "), "{err}");

    let (_, csv, _) = ask(&["--remote", "new,old", "--format", "csv"]);
    let ends: Vec<_> = csv.lines().map(|l| l.rsplit(',').next().unwrap()).collect();
    assert_eq!(ends, ["remote", "new", "new", "old", "old"]);
    let (_, text, _) = ask(&["--remote", "new,old", "--format", "text"]);
    assert!(text.starts_with("== new ==\n") && text.contains("\n== old ==\n"), "{text}");
}

#[test]
fn a_watch_on_other_hosts_tells_a_match_from_a_host_it_never_saw() {
    let (dir, path) = fake_hosts("ask-watch");
    let ask = |args: &[&str]| ask_hosts(&dir, &path, args);
    let runs: Vec<(i32, String, String)> = std::thread::scope(|s| {
        let all: Vec<_> = [
            vec!["--remote", "gone,new", "--watch-rule", "mem>=0"],
            vec!["--remote", "gone", "--watch-rule", "mem>=0"],
            vec!["--remote", "old", "--watch-rule", "mem>=101", "--watch-timeout", "8"],
            vec!["--remote", "new,gone", "--watch-rule", "mem>=101", "--watch-timeout", "4"],
            vec!["--remote", "new", "--watch", "name:nosuchthing | name:crabmon"],
        ]
        .into_iter()
        .map(|args| s.spawn(move || ask(&args)))
        .collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let codes: Vec<i32> = runs.iter().map(|r| r.0).collect();
    assert_eq!(codes, [1, 3, 0, 3, 1], "{runs:?}");
    let matched: serde_json::Value = serde_json::from_str(&runs[0].1).unwrap();
    assert_eq!((&matched["remote"], &matched["rule"]), (&"new".into(), &"mem>=0".into()));
    assert!(runs[1].2.contains("gone: ssh: Could not resolve"), "{}", runs[1].2);
    assert!(runs[3].2.contains("not watched to the end: gone"), "{}", runs[3].2);
    let rows: serde_json::Value = serde_json::from_str(&runs[4].1).unwrap();
    assert_eq!(rows["remote"], "new");
    assert!(!rows["procs"].as_array().unwrap().is_empty());
}

/// Frames were looked for once a refresh, so a healthy host at a slow one was
/// given up on before its first frame was read.
#[test]
fn a_slow_refresh_does_not_make_a_host_look_lost() {
    let (dir, path) = fake_hosts("ask-slow");
    let started = Instant::now();
    std::thread::scope(|s| {
        for host in ["new", "old"] {
            let args = ["--remote", host, "--watch-rule", "mem>=0", "--refresh", "10000"];
            let (dir, path) = (&dir, &path);
            s.spawn(move || {
                let (code, _, err) = ask_hosts(dir, path, &args);
                assert_eq!(code, 1, "{host}: {err}");
            });
        }
    });
    assert!(started.elapsed() < Duration::from_secs(20), "{:?}", started.elapsed());
}

#[test]
fn the_doctor_and_the_timeline_are_the_other_machines_own() {
    let (dir, path) = fake_hosts("ask-rest");
    let (code, out, err) =
        ask_hosts(&dir, &path, &["--doctor", "--remote", "new,old", "--format", "json"]);
    assert_eq!(code, 3, "the old one here refuses it: {err}");
    let first: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(first["remote"], "new");
    assert!(first["doctor"].to_string().contains("\"id\""), "{first}");
    let (code, out, _) = ask_hosts(&dir, &path, &["--doctor", "--remote", "new"]);
    assert!(code < 2 && out.starts_with("== new ==\n"), "{code} {out}");

    // Its log names it as it names itself, and is read under the name asked.
    let own = Command::new("uname").arg("-n").output().unwrap().stdout;
    let own = String::from_utf8(own).unwrap();
    let line = |host: &str, text: &str| {
        format!(
            "{{\"at_unix\":1700000000,\"host\":\"{host}\",\"source\":\"note\",\
             \"level\":\"info\",\"text\":\"{text}\"}}\n"
        )
    };
    let logs = dir.file("bin-new").join("crabmon");
    // `crabmon` there is the binary itself, so its log is one level up.
    assert!(logs.is_symlink());
    fs::remove_file(&logs).unwrap();
    let state = dir.file("state");
    fs::create_dir_all(state.join("crabmon")).unwrap();
    fs::write(
        state.join("crabmon/events.jsonl"),
        line(own.trim(), "from there") + &line("cache-7", "of another"),
    )
    .unwrap();
    script(
        &logs,
        &format!("#!/bin/sh\nexport XDG_STATE_HOME='{}'\nexec '{BIN}' \"$@\"\n", state.display()),
    );
    let (code, out, err) = ask_hosts(&dir, &path, &["--events", "--remote", "new"]);
    assert_eq!(code, 0, "{err}");
    let hosts: Vec<_> = out.lines().map(|l| l.split_whitespace().nth(3).unwrap()).collect();
    assert_eq!(hosts, ["new", "new:cache-7"], "{out}");
}

#[test]
fn an_older_crabmon_is_streamed_from_and_a_new_one_is_fed_from() {
    let (dir, path) = fake_hosts("ask-feed");
    let addr = free_addr();
    let mut app = spawn(
        Command::new(BIN)
            .args(["--serve", &addr, "--remote", "new,old", "--config"])
            .arg(dir.file("config.toml"))
            .env("PATH", path)
            .stdout(Stdio::null()),
    );
    let up = |host: &str| format!("crabmon_up{{host=\"{host}\"}} 1");
    wait_until(|| scrape(&addr).is_some_and(|s| s.contains(&up("new")) && s.contains(&up("old"))));
    let asked = fs::read_to_string(dir.file("asked")).unwrap();
    let mut asked: Vec<_> = asked.lines().collect();
    asked.sort();
    assert_eq!(
        asked,
        [
            "crabmon --feed --refresh 250",
            "crabmon --feed --refresh 250",
            "crabmon --version; crabmon --stream --refresh 250",
        ],
        "one session each, after the older one refused"
    );
    signal(&app, libc::SIGTERM);
    wait_until(|| app.0.try_wait().unwrap().is_some());
}

/// An explicit `--remote-command` that streams — the way to reach a crabmon
/// that is not on the far end's `PATH` — is read as a stream. Run as a
/// one-shot it waited 15 s for an exit that never comes and the host never
/// came up. The stand-in `ssh` prints a frame a second and never exits.
#[test]
fn an_explicit_streaming_remote_command_is_read_as_a_stream() {
    let dir = Scratch::new("stream-command");
    let ssh = dir.file("ssh");
    fs::write(
        &ssh,
        "#!/bin/sh\nfor arg do last=$arg; done\ncase \"$last\" in *' --stream'*) ;; *) exit 1;; esac\n\
         n=100; while :; do n=$((n+1)); printf '%s\\n' \"{\\\"taken_at_unix\\\":$n,\\\"host\\\":{\\\"hostname\\\":\\\"s\\\"}}\"; sleep 1; done\n",
    )
    .unwrap();
    fs::set_permissions(&ssh, fs::Permissions::from_mode(0o755)).unwrap();
    let cfg = dir.file("config.toml");
    fs::write(&cfg, "refresh_ms = 200\n").unwrap();
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let path = format!("{}:{}", dir.0.display(), std::env::var("PATH").unwrap_or_default());
    let started = Instant::now();
    let _app = spawn(
        Command::new(BIN)
            .args(["--serve", &addr, "--remote", "h", "--remote-command"])
            .arg("/opt/crabmon/bin/crabmon --stream --refresh 1000")
            .arg("--config")
            .arg(cfg)
            .env("PATH", path)
            .stdout(Stdio::null())
            .stderr(Stdio::null()),
    );
    wait_until(|| scrape(&addr).is_some_and(|s| s.contains("crabmon_up{host=\"h\"} 1")));
    assert!(started.elapsed() < Duration::from_secs(12), "it waited out a one-shot timeout");
}

/// A watch carries its query in its own command line, so it used to match
/// itself on the first sample: `--watch 'cmd:backup'` exited 1 with no
/// backup running. Found on a real host.
#[test]
fn a_watch_never_matches_its_own_command_line() {
    // Made up here, so no other process's command line — the shell that ran
    // the test suite included — can contain it.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
    let query = format!("cmd:nothing-runs-{}-{}", std::process::id(), nanos.as_nanos());
    let out = Command::new(BIN)
        .args(["--watch", &query, "--watch-timeout", "2"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stdout));
}

/// systemd stops an exporter with SIGTERM; its Unix socket should go with it.
#[test]
fn the_exporter_removes_its_unix_socket_on_sigterm() {
    let dir = Scratch::new("unix-sock");
    let sock = dir.file("metrics.sock");
    let cfg = dir.file("config.toml");
    fs::write(&cfg, "refresh_ms = 200\n").unwrap();
    let app = spawn(
        Command::new(BIN)
            .arg("--serve")
            .arg(format!("unix:{}", sock.display()))
            .arg("--config")
            .arg(&cfg)
            .stdout(Stdio::null()),
    );
    wait_until(|| sock.exists());
    unsafe {
        libc::kill(app.0.id() as i32, libc::SIGTERM);
    }
    wait_until(|| !sock.exists());
}

#[test]
fn local_collector_metrics_are_opt_in() {
    let dir = Scratch::new("collector-metrics");
    let cfg = dir.file("config.toml");
    for enabled in [false, true] {
        let extra = if enabled { "[serve]\ncollector_metrics = true\n" } else { "" };
        fs::write(&cfg, format!("refresh_ms = 200\n{extra}")).unwrap();
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let _app = spawn(
            Command::new(BIN)
                .args(["--serve", &addr, "--config"])
                .arg(&cfg)
                .stdout(Stdio::null())
                .stderr(Stdio::null()),
        );
        wait_until(|| {
            scrape(&addr).is_some_and(|s| {
                s.contains("crabmon_cpu_usage_percent")
                    && s.contains("crabmon_collector_") == enabled
                    && (!enabled
                        || s.contains("crabmon_collector_available{collector=\"snapshot\"} 1"))
            })
        });
    }
}

#[test]
fn doctor_can_report_skips_in_a_recording() {
    let dir = Scratch::new("doctor-bounds");
    let cfg = dir.file("config.toml");
    let recording = dir.file("recording.jsonl");
    fs::write(&cfg, "max_frame_bytes = 64\n").unwrap();
    fs::write(&recording, format!("{}\n{{}}\n", "x".repeat(65))).unwrap();
    let out = Command::new(BIN)
        .args(["--doctor", "--format", "json", "--config"])
        .arg(cfg)
        .arg("--replay")
        .arg(recording)
        .output()
        .unwrap();
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let check =
        report["checks"].as_array().unwrap().iter().find(|c| c["id"] == "recording").unwrap();
    assert_eq!(check["skipped_frames"], 1);
    assert_eq!(check["status"], "limited");
}

/// Found on a real host: an interface run under `runuser` outlived its
/// terminal by hours, spinning at a third of a core. The hangup went to the
/// wrapper, which ignores it; crabmon itself never got SIGHUP. Here SIGHUP is
/// ignored outright, so only noticing the dead terminal can end it.
#[test]
fn the_interface_exits_when_its_terminal_hangs_up_without_a_sighup() {
    let dir = Scratch::new("hangup");
    let recording = dir.file("frames.jsonl");
    let frame = "{\"taken_at_unix\":1000,\"cpu\":{\"per_core\":[5]}}\n";
    fs::write(&recording, frame.repeat(10)).unwrap();
    let (mut master, slave) = open_pty();
    // `openpty` leaves both ends inheritable: without this the child holds a
    // copy of the master, and closing ours would hang nothing up.
    use std::os::fd::AsRawFd;
    // SAFETY: setting a descriptor flag on a descriptor this test owns.
    unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) };
    let input = slave.try_clone().unwrap();
    let output = slave.try_clone().unwrap();
    let mut command = Command::new(BIN);
    command
        .args(["--replay"])
        .arg(&recording)
        .arg("--no-mouse")
        .env("TERM", "xterm-256color")
        .env("XDG_CONFIG_HOME", &dir.0)
        .env("XDG_STATE_HOME", &dir.0)
        .stdin(Stdio::from(input))
        .stdout(Stdio::from(output))
        .stderr(Stdio::from(slave));
    // SAFETY: async-signal-safe session setup, and a disposition that
    // survives exec, between fork and exec.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
            Ok(())
        });
    }
    let mut app = Workload(command.spawn().unwrap());
    // Drop the command, and with it the parent's copies of the terminal, so
    // closing the master really hangs it up.
    drop(command);
    let mut screen = Vec::new();
    let mut buf = [0u8; 8192];
    while screen.len() < 2000 {
        let n = master.read(&mut buf).unwrap();
        assert!(n > 0, "the interface never drew");
        screen.extend_from_slice(&buf[..n]);
    }
    // Hung up mid-start-up, the first write fails and it exits on its own;
    // the bug is in an interface that is up and waiting for keys.
    std::thread::sleep(Duration::from_millis(1500));
    assert!(app.0.try_wait().unwrap().is_none(), "the interface exited before the hangup");
    drop(master);
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.0.try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline, "still running ten seconds after its terminal hung up");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A mount whose server stops, recovers, and then turns read-only, all for
/// real: see the script, which needs FUSE and an unprivileged namespace.
#[test]
fn a_mount_that_really_stops_answering_holds_up_nothing_and_is_reported() {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/e2e-mounts.py");
    let Ok(out) = Command::new("python3").arg(script).arg(BIN).output() else { return };
    if out.status.code() == Some(77) {
        return;
    }
    let said = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
}
