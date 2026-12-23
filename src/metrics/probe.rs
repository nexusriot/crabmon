//! `[[probe]]`: does a service answer, and how quickly?
//!
//! ```toml
//! [[probe]]
//! name = "api"
//! url = "https://api.example.com/health"
//!
//! [[probe]]
//! name = "postgres"
//! tcp = "db.internal:5432"
//! ```
//!
//! A TCP probe connects and hangs up. An HTTP one is a request made by
//! `curl`, as notifications are: crabmon links no HTTP or TLS stack. The
//! address goes to `curl` on standard input, never on its command line,
//! where every user could read it; and a snapshot carries the probe's name
//! and what came of it, never the address, which may hold a password or a
//! token.

use serde::{Deserialize, Serialize};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use super::command::{self, Runner};
use super::periodic::Periodic;

/// `[[probe]]` tables allowed, each a thread.
pub const MAX_PROBES: usize = 64;
/// What `curl` may report about one request, certificates included.
const MAX_REPORT: usize = 512 * 1024;
/// How much of a page is read before calling it answered.
const MAX_BODY: u64 = 1024 * 1024;

/// One service to check, from the config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProbeConfig {
    /// What it is called in the panel, in rules and as a label.
    pub name: String,
    /// `host:port` to connect to.
    pub tcp: String,
    /// `http://` or `https://` address to ask for.
    pub url: String,
    /// The HTTP status that counts as up. 0 is any from 200 to 399.
    pub status: u16,
    /// For `tcp`: wait for the service to say something, as SSH, SMTP and
    /// MySQL do. The kernel accepts connections for a program that hangs, so
    /// without it such a one looks up.
    pub greets: bool,
    /// From the end of one check to the start of the next.
    pub interval_secs: u64,
    /// No answer within this is no answer.
    pub timeout_secs: u64,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        ProbeConfig {
            name: String::new(),
            tcp: String::new(),
            url: String::new(),
            status: 0,
            greets: false,
            interval_secs: 30,
            timeout_secs: 5,
        }
    }
}

/// What came of a check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Up,
    /// Turned away: nothing is listening there.
    Refused,
    /// It took the connection and then said nothing.
    NoAnswer,
    /// No connection at all: no such host, no route, or no reply.
    Unreachable,
    /// It answered with a status that was not asked for.
    BadStatus,
    /// It answered, and TLS or the protocol failed.
    Failed,
    /// Not checked yet; it could not be, or by a crabmon that knows more
    /// outcomes than this one.
    #[default]
    #[serde(other)]
    Unknown,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Outcome::Up => "up",
            Outcome::Refused => "connection refused",
            Outcome::NoAnswer => "no answer",
            Outcome::Unreachable => "unreachable",
            Outcome::BadStatus => "bad status",
            Outcome::Failed => "failed",
            Outcome::Unknown => "unknown",
        }
    }

    /// Whether the service is up, where that was found out.
    pub fn is_up(self) -> Option<bool> {
        match self {
            Outcome::Unknown => None,
            other => Some(other == Outcome::Up),
        }
    }
}

/// The last check of one service.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Probe {
    #[serde(deserialize_with = "command::text")]
    pub name: String,
    pub outcome: Outcome,
    /// How long it took to answer, or for `tcp` to connect. `None` when it
    /// did neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f64>,
    /// The HTTP status, where there was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    /// When its certificate runs out, where the installed `curl` says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cert_expires_unix: Option<u64>,
    /// What went wrong, where the outcome does not say it all.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "command::maybe_text")]
    pub error: Option<String>,
    /// When it was checked. `None` before the first check is over.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at_unix: Option<u64>,
}

impl Probe {
    /// Days until the certificate runs out, as of `now`; negative after it.
    pub fn cert_days(&self, now: u64) -> Option<f64> {
        self.cert_expires_unix.map(|at| (at as f64 - now as f64) / 86_400.0)
    }

    /// What is wrong, or `None` for one that is up or not yet known.
    pub fn trouble(&self) -> Option<String> {
        (self.outcome.is_up() == Some(false)).then(|| match &self.error {
            Some(why) => format!("{}: {}", self.outcome.label(), command::printable(why, 120)),
            None => self.outcome.label().to_string(),
        })
    }

    fn ended(mut self, outcome: Outcome, why: impl Into<String>) -> Probe {
        self.outcome = outcome;
        self.error = Some(why.into());
        self
    }
}

/// Refuse what could not work, before anything is contacted. An address is
/// never repeated here: this goes to logs.
pub fn validate(probes: &[ProbeConfig]) -> Result<(), String> {
    if probes.len() > MAX_PROBES {
        return Err(format!("{} [[probe]] tables; at most {MAX_PROBES}", probes.len()));
    }
    for (i, p) in probes.iter().enumerate() {
        let bad = |why: &str| Err(format!("[[probe]] {:?}: {why}", p.name));
        if let Some(why) = super::custom::name_problem(&p.name) {
            // Not repeated: it may be an address in the wrong place.
            return Err(format!("[[probe]] number {}: {why}", i + 1));
        }
        if probes[..i].iter().any(|o| o.name == p.name) {
            return bad("another one has the same name");
        }
        match (p.tcp.is_empty(), p.url.is_empty()) {
            (true, true) => return bad("it needs tcp = \"host:port\" or url = \"https://…\""),
            (false, false) => return bad("it has both tcp and url; make it two probes"),
            _ => {}
        }
        if !p.tcp.is_empty() {
            let port = p.tcp.rsplit_once(':').filter(|(host, _)| !host.is_empty());
            if port.is_none_or(|(_, port)| port.parse::<u16>().unwrap_or(0) == 0) {
                return bad("tcp is host:port, such as \"db.internal:5432\" or \"[::1]:22\"");
            }
            if p.status != 0 {
                return bad("status is for url");
            }
        }
        if !p.url.is_empty() {
            let lower = p.url.to_ascii_lowercase();
            if !(lower.starts_with("http://") || lower.starts_with("https://")) {
                return bad("url must start with http:// or https://");
            }
            if p.url.chars().any(|c| c.is_control() || c.is_whitespace()) {
                return bad("url has a space or a control character in it");
            }
            if p.greets {
                return bad("greets is for tcp");
            }
        }
        if p.status != 0 && !(100..=599).contains(&p.status) {
            return bad("status is an HTTP status, such as 200");
        }
        if !(1..=86_400).contains(&p.interval_secs) {
            return bad("interval_secs is from 1 to 86400");
        }
        if !(1..=60).contains(&p.timeout_secs) {
            return bad("timeout_secs is from 1 to 60");
        }
    }
    Ok(())
}

/// Check one service now.
pub fn check(cfg: &ProbeConfig) -> Probe {
    check_with(&mut Runner::default(), cfg)
}

fn check_with(runner: &mut Runner, cfg: &ProbeConfig) -> Probe {
    let blank = Probe { name: cfg.name.clone(), ..Default::default() };
    let mut found = match cfg.url.is_empty() {
        true => check_tcp(cfg, blank),
        false => check_http(runner, cfg, blank),
    };
    found.at_unix = Some(super::sysinfo_source::now_unix());
    found
}

fn timeout(cfg: &ProbeConfig) -> Duration {
    Duration::from_secs(cfg.timeout_secs.clamp(1, 60))
}

fn check_tcp(cfg: &ProbeConfig, mut p: Probe) -> Probe {
    use std::io::{ErrorKind, Read};
    let limit = timeout(cfg);
    let addrs: Vec<_> = match cfg.tcp.to_socket_addrs() {
        Ok(found) => found.collect(),
        Err(_) => return p.ended(Outcome::Unreachable, "could not resolve the host"),
    };
    // From here, so that a slow name server is not a slow service.
    let start = Instant::now();
    let mut refused = false;
    let mut stream = None;
    for addr in &addrs {
        let left = limit.saturating_sub(start.elapsed());
        if left.is_zero() {
            break;
        }
        match TcpStream::connect_timeout(addr, left) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => refused |= e.kind() == ErrorKind::ConnectionRefused,
        }
    }
    let Some(mut stream) = stream else {
        return match (refused, start.elapsed() >= limit) {
            (true, _) => Probe { outcome: Outcome::Refused, ..p },
            (false, true) => {
                p.ended(Outcome::Unreachable, format!("no connection in {}s", limit.as_secs()))
            }
            (false, false) => p.ended(Outcome::Unreachable, "no route to the host"),
        };
    };
    if cfg.greets {
        let left = limit.saturating_sub(start.elapsed()).max(Duration::from_millis(1));
        let _ = stream.set_read_timeout(Some(left));
        match stream.read(&mut [0u8; 1]) {
            Ok(1..) => {}
            Ok(0) => return p.ended(Outcome::Failed, "hung up without a word"),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return p.ended(
                    Outcome::NoAnswer,
                    format!("connected, then nothing in {}s", limit.as_secs()),
                );
            }
            Err(_) => return p.ended(Outcome::Failed, "the connection broke"),
        }
    }
    p.latency_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
    p.outcome = Outcome::Up;
    p
}

/// What `curl` writes when it is done: a line of figures, then each
/// certificate. The marker keeps the figures apart from anything else.
const WRITE_OUT: &str =
    "crabmon %{http_code} %{time_connect} %{time_starttransfer} %{time_total}\\n%{certs}";

/// The `curl --config` text of one request.
fn curl_config(cfg: &ProbeConfig) -> String {
    let secs = cfg.timeout_secs.clamp(1, 60);
    let url = crate::notify::quoted(&cfg.url);
    format!(
        "url = {url}\nglobfree\nsilent\nproto = \"=http,https\"\nmax-time = {secs}\n\
         max-filesize = {MAX_BODY}\noutput = \"/dev/null\"\nuser-agent = \"crabmon\"\n\
         write-out = \"{WRITE_OUT}\"\n"
    )
}

/// A request for the headers of `/` at the same host and port. This is how a
/// certificate that did not verify is still read, and the server that has it is
/// told nothing of what the address held.
fn handshake_config(cfg: &ProbeConfig) -> Option<String> {
    let (scheme, host) = scheme_and_host(&cfg.url)?;
    let bare = ProbeConfig { url: format!("{scheme}://{host}"), ..cfg.clone() };
    Some(curl_config(&bare) + "insecure\nhead\n")
}

/// `https` and `host:port` out of an address, without the user and password
/// that may come before the host. A backslash ends the host for some readers
/// and not for others, so an address with one there has no host here.
fn scheme_and_host(url: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host = authority.rsplit('@').next()?;
    (!host.is_empty() && !authority.contains('\\')).then_some((scheme, host))
}

fn host_and_port(url: &str) -> Option<String> {
    let (scheme, host) = scheme_and_host(url)?;
    let after_ip = host.rsplit(']').next().unwrap_or(host);
    let port = if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 };
    Some(if after_ip.contains(':') { host.to_string() } else { format!("{host}:{port}") })
}

fn curl(runner: &mut Runner, config: &str, limit: Duration) -> Result<command::Finished, String> {
    let mut cmd = std::process::Command::new("curl");
    // `-q` first: a `.curlrc` that prints headers or follows redirects would
    // change what is being measured.
    cmd.args(["-q", "--config", "-"]);
    runner.run(cmd, Some(config), limit + Duration::from_secs(2), MAX_REPORT)
}

fn check_http(runner: &mut Runner, cfg: &ProbeConfig, p: Probe) -> Probe {
    let limit = timeout(cfg);
    let done = match curl(runner, &curl_config(cfg), limit) {
        Ok(done) => done,
        // Not the service's doing, so nothing is said about the service.
        Err(why) => return p.ended(Outcome::Unknown, format!("curl: {why}")),
    };
    let mut p = judge(p, cfg, done.code, &done.stdout);
    // curl has one exit status for refused and for unreachable.
    if done.code == Some(7)
        && let Some(tcp) = host_and_port(&cfg.url)
    {
        let blank = Probe { name: p.name.clone(), ..Default::default() };
        let direct = check_tcp(&ProbeConfig { tcp, greets: false, ..cfg.clone() }, blank);
        if direct.outcome == Outcome::Unreachable {
            return direct;
        }
    }
    if matches!(done.code, Some(51 | 60))
        && let Some(done) = handshake_config(cfg).and_then(|c| curl(runner, &c, limit).ok())
    {
        p.cert_expires_unix = expiry(&done.stdout);
        let now = super::sysinfo_source::now_unix();
        if p.cert_expires_unix.is_some_and(|at| at <= now) {
            p.error = Some("its certificate has expired".into());
        }
    }
    p
}

/// What a finished `curl` says about the service.
fn judge(mut p: Probe, cfg: &ProbeConfig, code: Option<i32>, report: &str) -> Probe {
    let figures = report.lines().find_map(|l| l.strip_prefix("crabmon "));
    let mut figures = figures.unwrap_or_default().split_whitespace();
    p.status = figures.next().and_then(|s| s.parse().ok()).filter(|s| *s > 0);
    let mut secs = || figures.next().and_then(|s| s.parse::<f64>().ok()).filter(|s| *s > 0.0);
    let (connected, first_byte, total) = (secs(), secs(), secs());
    p.cert_expires_unix = expiry(report);
    let within = cfg.timeout_secs;
    match (code, p.status) {
        // 63 is a page larger than is worth reading: it did answer.
        (Some(0 | 63), Some(status)) => {
            p.latency_ms = first_byte.or(total).map(|s| s * 1000.0);
            let wanted = match cfg.status {
                0 => (200..400).contains(&status),
                want => status == want,
            };
            if wanted {
                p.outcome = Outcome::Up;
                return p;
            }
            p.ended(Outcome::BadStatus, format!("HTTP {status}"))
        }
        (Some(28), Some(status)) => {
            p.ended(Outcome::NoAnswer, format!("HTTP {status}, then unfinished in {within}s"))
        }
        (Some(28), None) if connected.is_some() => {
            p.ended(Outcome::NoAnswer, format!("connected, then nothing in {within}s"))
        }
        (Some(28), None) => p.ended(Outcome::Unreachable, format!("no connection in {within}s")),
        (Some(6), _) => p.ended(Outcome::Unreachable, "could not resolve the host"),
        (Some(7), _) => Probe { outcome: Outcome::Refused, ..p },
        (Some(51 | 60), _) => p.ended(Outcome::Failed, "its certificate does not verify"),
        // An old curl, or one built without something asked of it here.
        (Some(1 | 2 | 4 | 26 | 27), _) => {
            p.ended(Outcome::Unknown, "the installed curl cannot make this request")
        }
        (Some(code), _) => p.ended(Outcome::Failed, crate::supervisor::curl_failure(code)),
        (None, _) => p.ended(Outcome::Unknown, "curl was killed"),
    }
}

/// When the server's own certificate, the first listed, runs out. The last
/// such line before its text ends: extensions come first, and one of those
/// can hold a line of any wording.
fn expiry(report: &str) -> Option<u64> {
    let own = report.split("-----BEGIN CERTIFICATE").next()?;
    let said = own.lines().rev().find_map(|l| l.trim().strip_prefix("Expire date:"))?;
    parse_cert_time(said.trim())
}

/// `Jan 12 20:39:13 2027 GMT`, or `2027-01-12 20:39:13 GMT` as other TLS
/// libraries have it, in unix time.
fn parse_cert_time(s: &str) -> Option<u64> {
    const MONTHS: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let words: Vec<&str> = s.split_whitespace().collect();
    let (y, m, d, clock) = match words[..] {
        [month, day, clock, year, ..] => {
            let m = MONTHS.iter().position(|n| *n == month)? as i64 + 1;
            (year.parse().ok()?, m, day.parse().ok()?, clock)
        }
        [date, clock, ..] => {
            let mut parts = date.split('-').map(|p| p.parse::<i64>().ok());
            (parts.next()??, parts.next()??, parts.next()??, clock)
        }
        _ => return None,
    };
    if !(1970..=9999).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let days = u64::try_from(crate::silence::days_from_civil(y, m, d)).ok()?;
    Some(days * 86_400 + crate::silence::time_of_day(clock)?)
}

/// The services of `[[probe]]`, each checked on its own thread.
pub struct Checks {
    workers: Vec<(String, Periodic<Probe>)>,
}

impl Checks {
    pub fn start(probes: &[ProbeConfig]) -> Checks {
        let workers = probes
            .iter()
            .take(MAX_PROBES)
            .map(|p| {
                let (cfg, every) = (p.clone(), Duration::from_secs(p.interval_secs.max(1)));
                (p.name.clone(), {
                    let mut runner = Runner::default();
                    Periodic::spawn("probe", every, move || check_with(&mut runner, &cfg))
                })
            })
            .collect();
        Checks { workers }
    }

    /// The last check of each. Never waits.
    pub fn latest(&self) -> Vec<Probe> {
        let unread = |name: &String| Probe { name: name.clone(), ..Default::default() };
        self.workers.iter().map(|(n, w)| w.peek().unwrap_or_else(|| unread(n))).collect()
    }

    pub fn all_answered(&self) -> bool {
        self.workers.iter().all(|(_, w)| w.has_read())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn tcp(port: u16) -> ProbeConfig {
        ProbeConfig {
            name: "t".into(),
            tcp: format!("127.0.0.1:{port}"),
            timeout_secs: 1,
            ..Default::default()
        }
    }

    fn http(port: u16, path: &str) -> ProbeConfig {
        let url = format!("http://127.0.0.1:{port}{path}");
        ProbeConfig { tcp: String::new(), url, ..tcp(port) }
    }

    /// A port nothing listens on.
    fn closed() -> u16 {
        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    /// Accepts, and does what it is told with each connection.
    fn serve(answer: impl Fn(&mut TcpStream) + Send + 'static) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let mut kept = Vec::new();
            for mut s in l.incoming().flatten() {
                answer(&mut s);
                kept.push(s);
            }
        });
        port
    }

    fn respond(status: &'static str) -> u16 {
        serve(move |s| {
            let _ = s.read(&mut [0u8; 2048]);
            let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: 2\r\n\r\nok");
        })
    }

    #[test]
    fn tcp_up_refused_and_silent_are_told_apart() {
        let silent = serve(|_| {});
        let up = check(&tcp(silent));
        assert_eq!((up.outcome, up.error.clone()), (Outcome::Up, None));
        assert!(up.latency_ms.is_some() && up.at_unix.is_some());

        let gone = check(&tcp(closed()));
        assert_eq!(gone.outcome, Outcome::Refused);
        assert_eq!(gone.latency_ms, None, "no latency is not a latency of nothing");

        // Accepted by the kernel for a program that says nothing.
        let waiting = ProbeConfig { greets: true, ..tcp(silent) };
        assert_eq!(check(&waiting).outcome, Outcome::NoAnswer);
        let greets = serve(|s| {
            let _ = s.write_all(b"SSH-2.0\r\n");
        });
        assert_eq!(check(&ProbeConfig { greets: true, ..tcp(greets) }).outcome, Outcome::Up);
    }

    fn has_curl() -> bool {
        std::process::Command::new("curl").arg("--version").output().is_ok()
    }

    #[cfg(unix)]
    #[test]
    fn http_up_bad_refused_and_silent_are_told_apart() {
        if !has_curl() {
            return;
        }
        let up = check(&http(respond("200 OK"), "/"));
        assert_eq!((up.outcome, up.status), (Outcome::Up, Some(200)), "{up:?}");
        assert!(up.latency_ms.is_some_and(|ms| ms > 0.0));

        let bad = check(&http(respond("503 Busy"), "/"));
        assert_eq!((bad.outcome, bad.status), (Outcome::BadStatus, Some(503)));
        assert_eq!(bad.trouble().as_deref(), Some("bad status: HTTP 503"));
        // A 401 is what a healthy service says to somebody with no password.
        let asked = ProbeConfig { status: 401, ..http(respond("401 Who"), "/") };
        assert_eq!(check(&asked).outcome, Outcome::Up);

        assert_eq!(check(&http(closed(), "/")).outcome, Outcome::Refused);
        let silent = check(&http(serve(|_| {}), "/"));
        assert_eq!(silent.outcome, Outcome::NoAnswer, "{silent:?}");
        assert!(silent.trouble().unwrap().contains("connected, then nothing"));
    }

    #[cfg(unix)]
    #[test]
    fn an_endless_page_is_an_answer_and_not_a_download() {
        if !has_curl() {
            return;
        }
        let port = serve(|s| {
            let _ = s.read(&mut [0u8; 2048]);
            let _ = write!(s, "HTTP/1.1 200 OK\r\n\r\n");
            let _ = s.set_write_timeout(Some(Duration::from_secs(1)));
            while s.write_all(&[b'x'; 65536]).is_ok() {}
        });
        let start = Instant::now();
        let p = check(&ProbeConfig { timeout_secs: 5, ..http(port, "/") });
        // An older curl reads until the time is up instead; it is told apart
        // from silence either way.
        assert!(matches!(p.outcome, Outcome::Up | Outcome::NoAnswer), "{p:?}");
        assert_eq!(p.status, Some(200));
        assert!(start.elapsed() < Duration::from_secs(8));
    }

    /// The address may hold a password and a token. It is not to be seen in
    /// the process list, in a frame, or in a refusal.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_address_is_in_neither_the_process_list_nor_the_frame() {
        let secret = "tok-7f3a91";
        let port = serve(|_| {});
        let cfg = http(port, &format!("/?key={secret}"));
        let cfg = ProbeConfig { url: cfg.url.replace("//", &format!("//bob:{secret}@")), ..cfg };
        let run = cfg.clone();
        let probing = std::thread::spawn(move || check(&run));
        let mut seen_curl = false;
        while !probing.is_finished() {
            for e in std::fs::read_dir("/proc").unwrap().flatten() {
                let Ok(cmd) = std::fs::read(e.path().join("cmdline")) else { continue };
                let cmd = String::from_utf8_lossy(&cmd).into_owned();
                seen_curl |= cmd.starts_with("curl\0-q\0");
                assert!(!cmd.contains(secret), "in the process list: {cmd:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(seen_curl || !has_curl());
        let frame = serde_json::to_string(&probing.join().unwrap()).unwrap();
        assert!(!frame.contains(secret) && !frame.contains("127.0.0.1"), "{frame}");
        let twice = validate(&[cfg.clone(), cfg.clone()]).unwrap_err();
        let odd = validate(&[ProbeConfig { url: format!("ftp://x/{secret}"), ..cfg.clone() }]);
        assert!(!twice.contains(secret) && !odd.unwrap_err().contains(secret));
        // Nor is it sent to a server whose certificate did not verify.
        let bare = handshake_config(&cfg).unwrap();
        assert!(!bare.contains(secret) && bare.contains(&format!("127.0.0.1:{port}")), "{bare}");
    }

    #[test]
    fn an_address_cannot_add_options_to_the_request() {
        let sneaky =
            ProbeConfig { url: "http://h/\"\noutput = \"/etc/passwd".into(), ..http(1, "/") };
        assert!(validate(std::slice::from_ref(&sneaky)).unwrap_err().contains("control"));
        // And were it to get past that, it is still one quoted line.
        assert_eq!(curl_config(&sneaky).matches("\noutput = ").count(), 1);
    }

    #[test]
    fn the_host_is_found_in_an_address_however_it_is_dressed() {
        let at = |url: &str| host_and_port(url).unwrap_or_default();
        assert_eq!(at("https://h/x?a=b@c"), "h:443");
        assert_eq!(at("http://u:p@h:81/x"), "h:81");
        assert_eq!(at("http://[::1]/"), "[::1]:80");
        assert_eq!(at("HTTPS://[::1]:8443"), "[::1]:8443");
        assert_eq!(at("https://h\\@evil/"), "");
    }

    #[test]
    fn certificate_dates_are_read_from_either_way_of_writing_them() {
        assert_eq!(parse_cert_time("Jan  1 00:00:10 1970 GMT"), Some(10));
        assert_eq!(parse_cert_time("Jan 12 20:39:13 2027 GMT"), Some(1_799_786_353));
        assert_eq!(parse_cert_time("2027-01-12 20:39:13 GMT"), Some(1_799_786_353));
        assert_eq!(parse_cert_time("soon"), None);
        assert_eq!(parse_cert_time("Foo 12 20:39:13 2027 GMT"), None);
        // A comment in the certificate holds a date line of its own, and the
        // issuer's certificate follows.
        let report = "crabmon 200 0.1 0.2 0.2\nSubject:CN = a\nNetscape Comment:hi\n\
                      Expire date:Jan  1 00:00:10 1972 GMT\n\
                      Expire date:Jan 12 20:39:13 2027 GMT\n\
                      -----BEGIN CERTIFICATE-----\nAA\n-----END CERTIFICATE-----\n\
                      Subject:CN = root\nExpire date:Jan  1 00:00:10 1970 GMT\n";
        let p = judge(Probe::default(), &http(1, "/"), Some(0), report);
        assert_eq!(p.cert_expires_unix, Some(1_799_786_353), "the server's own comes first");
        assert_eq!(p.cert_days(1_799_786_353 - 86_400), Some(1.0));
        // A curl too old to know %{certs} prints nothing for it.
        let p = judge(Probe::default(), &http(1, "/"), Some(0), "crabmon 200 0.1 0.2 0.2\n");
        assert_eq!((p.outcome, p.cert_expires_unix), (Outcome::Up, None));
    }

    #[test]
    fn settings_that_cannot_work_are_refused() {
        let ok = tcp(22);
        assert_eq!(validate(std::slice::from_ref(&ok)), Ok(()));
        let bad = |p: ProbeConfig| validate(&[p]).unwrap_err();
        assert!(bad(ProbeConfig { tcp: String::new(), ..ok.clone() }).contains("needs"));
        assert!(bad(ProbeConfig { url: "http://x".into(), ..ok.clone() }).contains("both"));
        assert!(bad(ProbeConfig { tcp: "host".into(), ..ok.clone() }).contains("host:port"));
        assert!(bad(ProbeConfig { tcp: "h:99999".into(), ..ok.clone() }).contains("host:port"));
        assert!(bad(ProbeConfig { status: 200, ..ok.clone() }).contains("url"));
        assert!(bad(ProbeConfig { timeout_secs: 0, ..ok.clone() }).contains("timeout"));
        assert!(bad(ProbeConfig { status: 42, ..http(1, "/") }).contains("HTTP status"));
        assert!(bad(ProbeConfig { greets: true, ..http(1, "/") }).contains("greets"));
    }

    #[test]
    fn an_outcome_from_a_newer_crabmon_is_unknown_and_not_a_lost_frame() {
        let p: Probe = serde_json::from_str(r#"{"name":"a","outcome":"throttled"}"#).unwrap();
        assert_eq!((p.outcome, p.outcome.is_up()), (Outcome::Unknown, None));
    }
}
