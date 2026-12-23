//! `[[metric]]`: numbers from commands of the user's own.
//!
//! ```toml
//! [[metric]]
//! name = "queue_depth"
//! command = "redis-cli llen jobs"
//! interval_secs = 30
//! ```
//!
//! Each command has a thread and a clock of its own, so one that hangs holds
//! up neither a sample nor the other commands. It prints either one number,
//! or lines of `name value`.
//!
//! The command itself never leaves the config: a snapshot carries the name,
//! the numbers, and, when there are none, why. A frame from another host or a
//! recording therefore has nothing in it that could be run.

use crate::export::redact_log;
use serde::{Deserialize, Serialize};
use std::time::Duration;

use super::command::{self, printable};
use super::periodic::Periodic;

/// `[[metric]]` tables allowed, each a thread and a process every so often.
pub const MAX_METRICS: usize = 32;
/// Values kept from one command.
pub const MAX_SERIES: usize = 32;
/// What one run may print.
pub const MAX_OUTPUT: usize = 64 * 1024;
/// How long a name may be, a metric's or a value's.
pub const MAX_NAME: usize = 64;

/// One command to run, from the config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricConfig {
    /// What it is called in the panel, in rules and as a label.
    pub name: String,
    /// Run through `sh -c`.
    pub command: String,
    /// From the end of one run to the start of the next.
    pub interval_secs: u64,
    /// A run longer than this is killed.
    pub timeout_secs: u64,
    /// Written after each value: `ms`, `jobs`. `B` and `%` are formatted as
    /// sizes and percentages.
    pub unit: String,
}

impl Default for MetricConfig {
    fn default() -> Self {
        MetricConfig {
            name: String::new(),
            command: String::new(),
            interval_secs: 30,
            timeout_secs: 10,
            unit: String::new(),
        }
    }
}

/// One number a command printed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Value {
    /// Empty when the command printed a number and nothing else.
    #[serde(skip_serializing_if = "String::is_empty", deserialize_with = "command::text")]
    pub name: String,
    pub value: f64,
}

/// What a command said when it was last run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomMetric {
    #[serde(deserialize_with = "command::text")]
    pub name: String,
    #[serde(skip_serializing_if = "String::is_empty", deserialize_with = "command::text")]
    pub unit: String,
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "command::at_most::<_, _, MAX_SERIES>"
    )]
    pub values: Vec<Value>,
    /// Why there are no values.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "command::maybe_text")]
    pub error: Option<String>,
    /// What it named the last time it worked, while it does not: values that
    /// are unknown for now, which is not the same as gone.
    #[serde(skip_serializing_if = "Vec::is_empty", deserialize_with = "command::few_texts")]
    pub missing: Vec<String>,
    /// Values past `MAX_SERIES`, which were not kept.
    #[serde(skip_serializing_if = "is_zero")]
    pub dropped: usize,
    /// When it was run. `None` before the first run is over.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at_unix: Option<u64>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl CustomMetric {
    /// The value a rule, a chart or the exporter calls `subject`:
    /// `queue_depth`, or `queue_depth/high` where the command names several.
    pub fn subject(&self, value: &str) -> String {
        match value.is_empty() {
            true => self.name.clone(),
            false => format!("{}/{value}", self.name),
        }
    }

    /// `1,204 jobs`, `3.2 GiB`, `98%`.
    pub fn text(&self, value: f64) -> String {
        let number = || number_text(value);
        match self.unit.as_str() {
            "" => number(),
            "B" | "bytes" if value >= 0.0 => crate::format::human_bytes(value as u64),
            "%" => format!("{}%", number()),
            unit => format!("{} {}", number(), printable(unit, 12)),
        }
    }
}

/// A number with as many decimals as it needs and no more than two.
pub fn number_text(v: f64) -> String {
    if v.abs() >= 1e15 || (v != 0.0 && v.abs() < 0.01) {
        return format!("{v:.2e}");
    }
    let text = format!("{v:.2}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Whether `name` will do for a metric or a probe: something a rule can name
/// without quoting.
pub fn name_problem(name: &str) -> Option<String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    if name.is_empty() {
        return Some("it needs a name".into());
    }
    if name.len() > MAX_NAME {
        return Some(format!("a name is at most {MAX_NAME} characters"));
    }
    (!name.chars().all(allowed))
        .then(|| "a name is made of letters, digits, '_', '-' and '.'".to_string())
}

/// Refuse what could not work, before anything is run.
pub fn validate(metrics: &[MetricConfig]) -> Result<(), String> {
    if metrics.len() > MAX_METRICS {
        return Err(format!("{} [[metric]] tables; at most {MAX_METRICS}", metrics.len()));
    }
    for (i, m) in metrics.iter().enumerate() {
        let bad = |why: String| Err(format!("[[metric]] {:?}: {why}", m.name));
        if let Some(why) = name_problem(&m.name) {
            // Not repeated: it may be an address or a command in the wrong place.
            return Err(format!("[[metric]] number {}: {why}", i + 1));
        }
        if metrics[..i].iter().any(|o| o.name == m.name) {
            return bad("another one has the same name".into());
        }
        if m.command.trim().is_empty() {
            return bad("it needs a command".into());
        }
        if m.command.contains('\0') {
            return bad("the command has a NUL in it".into());
        }
        if !(1..=86_400).contains(&m.interval_secs) {
            return bad("interval_secs is from 1 to 86400".into());
        }
        if !(1..=300).contains(&m.timeout_secs) {
            return bad("timeout_secs is from 1 to 300".into());
        }
        if m.unit.chars().count() > 12 || m.unit.chars().any(char::is_control) {
            return bad("a unit is at most 12 printable characters".into());
        }
    }
    Ok(())
}

/// Read what a command printed: one number, or lines of `name value`,
/// `name=value` or `name: value`. Blank lines and `#` comments are skipped.
/// Returns the values and how many more there were.
///
/// A line that is neither is an error rather than a line to skip. Numbers
/// taken from output nobody expected are worse than none.
pub fn parse(output: &str) -> Result<(Vec<Value>, usize), String> {
    let lines: Vec<&str> =
        output.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let number = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
    match lines[..] {
        [] => return Err("printed nothing".into()),
        [only] => {
            if let Some(value) = number(only) {
                return Ok((vec![Value { name: String::new(), value }], 0));
            }
        }
        _ => {}
    }
    let mut out: Vec<Value> = Vec::new();
    let mut dropped = 0;
    for line in lines {
        let read = line
            .rsplit_once(|c: char| c.is_whitespace() || c == '=')
            .or_else(|| line.rsplit_once(':'))
            .and_then(|(name, v)| {
                let name = name.trim_end_matches([' ', '\t', ':', '=']);
                let name = printable(&redact_log(name), MAX_NAME);
                Some((name, number(v)?)).filter(|(name, _)| !name.is_empty())
            });
        let Some((name, value)) = read else {
            // Hidden before it is cut: half an address does not look like one.
            return Err(format!("printed `{}`, not a number", printable(&redact_log(line), 40)));
        };
        if out.iter().any(|v| v.name == name) {
            return Err(format!("printed `{name}` twice"));
        }
        match out.len() < MAX_SERIES {
            true => out.push(Value { name, value }),
            false => dropped += 1,
        }
    }
    Ok((out, dropped))
}

/// Run one command now.
pub fn measure(cfg: &MetricConfig) -> CustomMetric {
    measure_with(&mut command::Runner::default(), cfg)
}

fn measure_with(runner: &mut command::Runner, cfg: &MetricConfig) -> CustomMetric {
    let mut cmd = std::process::Command::new("sh");
    cmd.arg("-c").arg(&cfg.command);
    let timeout = Duration::from_secs(cfg.timeout_secs.clamp(1, 300));
    let read = runner.run(cmd, None, timeout, MAX_OUTPUT).and_then(|f| match f.code {
        Some(0) => parse(&f.stdout),
        code => {
            let how = code.map_or("killed by a signal".into(), |c| format!("exit {c}"));
            Err(match f.stderr.lines().map(str::trim).rfind(|l| !l.is_empty()) {
                Some(said) => format!("{how}: {said}"),
                None => how,
            })
        }
    });
    let (values, dropped, error) = match read {
        Ok((values, dropped)) => (values, dropped, None),
        // It is shown, sent and recorded, and a client that cannot log in
        // may well print how it tried to.
        Err(why) => (Vec::new(), 0, Some(printable(&redact_log(&why), 160))),
    };
    CustomMetric {
        name: cfg.name.clone(),
        unit: cfg.unit.clone(),
        values,
        error,
        missing: Vec::new(),
        dropped,
        at_unix: Some(super::sysinfo_source::now_unix()),
    }
}

/// The commands of `[[metric]]`, each on its own thread.
pub struct Commands {
    workers: Vec<(MetricConfig, Periodic<CustomMetric>)>,
}

impl Commands {
    pub fn start(metrics: &[MetricConfig]) -> Commands {
        let workers = metrics
            .iter()
            .take(MAX_METRICS)
            .map(|m| {
                let (cfg, every) = (m.clone(), Duration::from_secs(m.interval_secs.max(1)));
                let mut known: Vec<String> = Vec::new();
                let mut runner = command::Runner::default();
                let run = move || {
                    let mut m = measure_with(&mut runner, &cfg);
                    match m.error {
                        None => known = m.values.iter().map(|v| v.name.clone()).collect(),
                        Some(_) => m.missing = known.clone(),
                    }
                    m
                };
                (m.clone(), Periodic::spawn("metric", every, run))
            })
            .collect();
        Commands { workers }
    }

    /// The last answer of each. Never waits: one that has not answered yet
    /// is there without values.
    pub fn latest(&self) -> Vec<CustomMetric> {
        let unread = |m: &MetricConfig| CustomMetric { name: m.name.clone(), ..Default::default() };
        self.workers.iter().map(|(m, w)| w.peek().unwrap_or_else(|| unread(m))).collect()
    }

    /// Whether each has answered at least once.
    pub fn all_answered(&self) -> bool {
        self.workers.iter().all(|(_, w)| w.has_read())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(command: &str) -> MetricConfig {
        MetricConfig { name: "m".into(), command: command.into(), ..Default::default() }
    }

    fn pairs(output: &str) -> Vec<(String, f64)> {
        parse(output).unwrap().0.into_iter().map(|v| (v.name, v.value)).collect()
    }

    #[test]
    fn a_number_alone_or_named_numbers_are_read() {
        assert_eq!(pairs(" 42 \n"), [(String::new(), 42.0)]);
        assert_eq!(pairs("-1.5e3"), [(String::new(), -1500.0)]);
        let named = [("high".to_string(), 3.0), ("low".to_string(), 4.5)];
        assert_eq!(pairs("high 3\nlow 4.5\n"), named);
        assert_eq!(pairs("# HELP x\nhigh=3\n\nlow = 4.5"), named);
        assert_eq!(pairs("high: 3\nlow:4.5"), named);
        assert_eq!(pairs("jobs{q=\"a b\"} 7"), [("jobs{q=\"a b\"}".to_string(), 7.0)]);
    }

    #[test]
    fn nonsense_is_an_error_that_says_what_was_printed() {
        assert_eq!(parse("  \n"), Err("printed nothing".into()));
        assert!(parse("connection refused").unwrap_err().contains("connection refused"));
        assert!(parse("high 3\noops").unwrap_err().contains("oops"));
        assert!(parse("NaN").is_err(), "not a number is not a number");
        assert!(parse("inf").is_err());
        assert!(parse("a 1\na 2").unwrap_err().contains("twice"));
        assert!(!parse("\x1b[31mred").unwrap_err().contains('\x1b'));
    }

    #[test]
    fn what_was_printed_by_mistake_is_shown_without_its_passwords() {
        for out in [
            "postgres://reporter:S3cretPassw0rdLongEnough@db.internal/x",
            "password=\"S3cret\"",
            "ok 1\npassword=S3cret failed",
            "postgres://u:S3cret@h 1\npostgres://u:S3cret@h 2",
        ] {
            let why = parse(out).unwrap_err();
            assert!(why.contains("[REDACTED]") && !why.contains("S3cret"), "{why}");
            assert_eq!(redact_log(&why), why, "hidden once is hidden");
        }
        assert!(!parse("postgres://u:S3cret@h 1").unwrap().0[0].name.contains("S3cret"));
    }

    #[test]
    fn only_so_many_values_are_kept_and_the_rest_are_counted() {
        let many: String = (0..100).map(|i| format!("v{i} {i}\n")).collect();
        let (kept, dropped) = parse(&many).unwrap();
        assert_eq!((kept.len(), dropped), (MAX_SERIES, 100 - MAX_SERIES));
    }

    #[cfg(unix)]
    #[test]
    fn a_command_that_fails_says_why_and_not_with_what_password() {
        let m = measure(&cfg("echo 5"));
        assert_eq!((m.values[0].value, m.error.clone()), (5.0, None));
        assert!(m.at_unix.is_some());
        let m = measure(&cfg("echo starting >&2; echo cannot connect >&2; exit 2"));
        assert_eq!(m.error.as_deref(), Some("exit 2: cannot connect"));
        assert!(m.values.is_empty());
        let m = measure(&cfg("echo 'postgres://bob:hunter2@db/x password=hunter2' >&2; exit 1"));
        assert!(!m.error.clone().unwrap().contains("hunter2"), "{m:?}");
        let m = measure(&MetricConfig { timeout_secs: 1, ..cfg("sleep 63.5") });
        assert!(m.error.unwrap().contains("still running after 1s"));
    }

    #[cfg(unix)]
    #[test]
    fn a_slow_command_holds_up_neither_the_sample_nor_the_others() {
        let slow = MetricConfig { name: "slow".into(), ..cfg("sleep 3; echo 1") };
        let c = Commands::start(&[slow, cfg("echo 2")]);
        let start = std::time::Instant::now();
        assert_eq!(c.latest().len(), 2);
        assert!(start.elapsed() < Duration::from_millis(100));
        while c.latest()[1].values.is_empty() {
            assert!(start.elapsed() < Duration::from_secs(2), "held up by the slow one");
            std::thread::sleep(Duration::from_millis(5));
        }
        let slow = &c.latest()[0];
        assert!(slow.values.is_empty() && slow.error.is_none() && slow.at_unix.is_none());
        assert!(!c.all_answered());
    }

    #[cfg(unix)]
    #[test]
    fn one_that_stops_working_still_says_which_values_are_missing() {
        let flag = std::env::temp_dir().join(format!("crabmon-metric-{}", std::process::id()));
        std::fs::write(&flag, "high 1\nlow 2\n").unwrap();
        let c = Commands::start(&[MetricConfig {
            interval_secs: 1,
            ..cfg(&format!("cat {}", flag.display()))
        }]);
        let until = |done: &dyn Fn(&CustomMetric) -> bool| {
            let start = std::time::Instant::now();
            loop {
                let m = c.latest().remove(0);
                if done(&m) {
                    return m;
                }
                assert!(start.elapsed() < Duration::from_secs(10), "{m:?}");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        until(&|m| m.values.len() == 2);
        std::fs::remove_file(&flag).unwrap();
        let m = until(&|m| m.error.is_some());
        assert!(m.values.is_empty(), "an old number is not a current one");
        assert_eq!(m.missing, ["high", "low"]);
    }

    /// A frame is whatever another host or a file says it is.
    #[test]
    fn a_frame_can_hold_neither_more_nor_worse_than_a_command_could_give() {
        let value = r#"{"name":"a\u001b[2J","value":1}"#;
        let metric = format!(
            r#"{{"name":"{}\u0007","error":"\u001b]0;x","missing":[{}],"values":[{}]}}"#,
            "n".repeat(5000),
            vec!["\"m\\n\""; 100].join(","),
            vec![value; 100].join(",")
        );
        let probe = r#"{"name":"p\u001b","error":"\u202e"}"#;
        let frame = format!(
            r#"{{"custom":[{}],"probes":[{}],"taken_at_unix":7}}"#,
            vec![metric.as_str(); 1000].join(","),
            vec![probe; 1000].join(",")
        );
        let snap: crate::Snapshot = serde_json::from_str(&frame).unwrap();
        assert_eq!(snap.taken_at_unix, 7, "what follows is still read");
        assert_eq!(
            (snap.custom.len(), snap.probes.len()),
            (MAX_METRICS, super::super::probe::MAX_PROBES)
        );
        let m = &snap.custom[0];
        assert_eq!((m.values.len(), m.missing.len()), (MAX_SERIES, MAX_SERIES));
        assert!(m.name.chars().count() <= 200);
        let all = format!("{:?}", (&snap.custom, &snap.probes));
        assert!(!all.contains("\\u{"), "a control character got through");
        // What a command gives survives the trip unchanged.
        let own = CustomMetric { unit: "%".into(), values: vec![Value::default()], ..m.clone() };
        let back: CustomMetric =
            serde_json::from_str(&serde_json::to_string(&own).unwrap()).unwrap();
        assert_eq!(back, own);
    }

    #[test]
    fn settings_that_cannot_work_are_refused() {
        let ok = cfg("true");
        assert_eq!(validate(std::slice::from_ref(&ok)), Ok(()));
        let bad = |m: MetricConfig| validate(&[m]).unwrap_err();
        assert!(bad(MetricConfig { name: "a b".into(), ..ok.clone() }).contains("letters"));
        assert!(bad(MetricConfig { name: String::new(), ..ok.clone() }).contains("name"));
        assert!(bad(MetricConfig { command: " ".into(), ..ok.clone() }).contains("command"));
        assert!(bad(MetricConfig { interval_secs: 0, ..ok.clone() }).contains("interval"));
        assert!(bad(MetricConfig { timeout_secs: 999, ..ok.clone() }).contains("timeout"));
        assert!(validate(&[ok.clone(), ok.clone()]).unwrap_err().contains("same name"));
        assert!(validate(&vec![ok; 40]).unwrap_err().contains("at most"));
    }

    #[test]
    fn values_are_written_in_their_unit() {
        let m = |unit: &str| CustomMetric { unit: unit.into(), ..Default::default() };
        assert_eq!(m("").text(1204.0), "1204");
        assert_eq!(m("jobs").text(1.5), "1.5 jobs");
        assert_eq!(m("%").text(98.0), "98%");
        assert_eq!(m("B").text(1024.0 * 1024.0), crate::format::human_bytes(1 << 20));
        assert_eq!(number_text(0.0), "0");
        assert_eq!(number_text(0.0001), "1.00e-4");
        assert_eq!(number_text(-3.10), "-3.1");
    }
}
