//! Hand-rolled argument parsing. Small enough to stay dependency-light and
//! fully testable without spawning a process.

use crate::export::ExportFormat;
use crate::sort::SortBy;
use crate::ui::Layout;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Every long flag the parser accepts. The docs tests check this against the
/// README, the man page and the shell completions.
pub const LONG_FLAGS: [&str; 44] = [
    "--refresh",
    "--sort",
    "--ascending",
    "--descending",
    "--filter",
    "--columns",
    "--tree",
    "--layout",
    "--theme",
    "--no-color",
    "--no-mouse",
    "--once",
    "--format",
    "--top",
    "--config",
    "--group",
    "--record",
    "--record-rotate",
    "--replay",
    "--remote",
    "--remote-command",
    "--ssh-option",
    "--serve",
    "--stream",
    "--feed",
    "--alerts",
    "--diff",
    "--report",
    "--test-rules",
    "--from",
    "--to",
    "--doctor",
    "--annotate",
    "--events",
    "--since",
    "--profile",
    "--stacks",
    "--watch",
    "--watch-rule",
    "--watch-for",
    "--watch-timeout",
    "--help",
    "--version",
    "--no-colour",
];

/// How `--stacks` prints call stacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stacks {
    Tree,
    Folded,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Args {
    pub refresh_ms: Option<u64>,
    pub sort: Option<SortBy>,
    pub sort_desc: Option<bool>,
    pub filter: Option<String>,
    /// Explicit process-table columns, overriding `[procs] columns`.
    pub columns: Option<Vec<String>>,
    pub theme: Option<String>,
    pub layout: Option<Layout>,
    pub tree: Option<bool>,
    pub no_color: bool,
    pub no_mouse: bool,
    /// Print one snapshot and exit instead of starting the TUI.
    pub once: bool,
    pub format: Option<ExportFormat>,
    pub top: Option<usize>,
    pub config: Option<String>,
    /// Record every sampled snapshot to this file, replacing any file there.
    pub record: Option<String>,
    /// Keep a rotating recording in this directory, so a replay of the last
    /// hour is always available without having predicted the incident.
    pub record_rotate: Option<String>,
    /// Drive the UI from a recording instead of the live host.
    pub replay: Option<String>,
    /// Serve Prometheus metrics on this address, headless.
    pub serve: Option<String>,
    /// Write one JSON snapshot per line forever. What `--remote` runs on the
    /// far end, and usable on its own as a poor man's collector.
    pub stream: bool,
    /// `--stream` for another crabmon, which says what it wants on stdin.
    pub feed: bool,
    /// Evaluate alert rules in `--serve` and `--stream`: run the hooks, write
    /// flight recordings, and export the rule state.
    pub alerts: bool,
    /// Compare two snapshots, or the ends of one recording.
    pub diff: Option<(String, Option<String>)>,
    /// Write a recording as a self-contained HTML report to stdout.
    pub report: Option<String>,
    /// Run the config's rules over a recording and say which would have fired.
    pub test_rules: Option<String>,
    /// The part of a recording to read.
    pub from: Option<crate::segments::When>,
    pub to: Option<crate::segments::When>,
    /// Report what this machine will and will not let crabmon see.
    pub doctor: bool,
    /// Leave a note for every crabmon sampling this machine, and exit.
    pub annotate: Option<String>,
    /// Print the events kept from this and earlier sessions, and exit.
    pub events: bool,
    /// Only the events of the last this many seconds.
    pub since: Option<u64>,
    /// Sample what this process is spending its CPU time on, and exit.
    pub profile: Option<u32>,
    /// `--profile` with who called what: as a tree, or folded.
    pub stacks: Option<Stacks>,
    /// Headless: watch for processes matching this query.
    pub watch: Option<String>,
    /// Headless: watch for a metric condition, e.g. `cpu>=90` or `proc:nginx<1`.
    pub watch_rule: Option<String>,
    /// How long the watch condition must hold before it counts.
    pub watch_for: Option<u64>,
    /// Give up waiting after this many seconds. 0 waits forever.
    pub watch_timeout: Option<u64>,
    /// Monitor another host over SSH.
    pub remote: Option<String>,
    /// Command run on the far end of `--remote`.
    pub remote_command: Option<String>,
    /// Extra `ssh -o` options for `--remote`, repeatable.
    pub ssh_options: Vec<String>,
    pub group: Option<crate::metrics::GroupBy>,
}

#[derive(Debug, PartialEq)]
pub enum Parsed {
    Run(Box<Args>),
    Help,
    Version,
}

pub fn help_text() -> String {
    format!(
        "crabmon {VERSION} — terminal system monitor

USAGE:
    crabmon [OPTIONS]

OPTIONS:
    -r, --refresh <MS>       Refresh interval, {min}-{max} ms
    -s, --sort <KEY>         pid|name|cpu|mem|virt|disk|time|user|state|threads|nice|fds|pss|growth|majflt|swap|net|wait|iowait|gpu|gpumem
    -a, --ascending          Sort ascending
    -d, --descending         Sort descending (the default)
    -f, --filter <QUERY>     Initial process filter, e.g. 'user:root cpu>5'
        --columns <LIST>     Process-table columns, e.g. 'pid,user,cpu,mem,name'
    -t, --tree               Start in process-tree view
    -l, --layout <NAME>      dashboard|processes|cpu|io|fleet
        --theme <NAME>       default|mono|nord|solarized|gruvbox
        --no-color           Disable colour (same as --theme mono)
        --no-mouse           Do not capture mouse events
    -1, --once               Print a single snapshot and exit
        --format <FMT>       json|csv|text for --once, --watch and --diff
    -n, --top <N>            Limit --once output to the top N processes
    -c, --config <PATH>      Use an alternate config file
    -g, --group <BY>         Group processes: none|service|container|user
        --record <PATH>      Record every sample to a JSONL file (replaces it),
                             gzipped if PATH ends in .gz
        --record-rotate <DIR>  Keep a rotating recording in DIR: the last
                             [record] rotate_keep segments of rotate_frames
                             frames each, oldest deleted
        --replay <PATH>      Replay a recording instead of sampling this host
        --remote <TARGET>    Monitor TARGET over SSH (needs crabmon installed there);
                             a,b,c for a fleet, @name for a [[fleet]] group
        --remote-command <C> Command to run on the remote host
        --ssh-option <OPT>   Pass -o OPT to ssh for --remote; repeatable
        --serve <ADDR>       Serve Prometheus metrics on ADDR: :9100, or a
                             socket path like unix:/run/crabmon.sock
        --stream             Print a JSON snapshot per line forever
        --feed               ...for another crabmon's --remote: says what it is
                             first, and takes requests on stdin
        --alerts             With --serve/--stream: run alert rules headlessly
        --diff <A> [B]       Compare two snapshots, or one recording end to end
        --report <PATH>      Write a recording as one self-contained HTML page
                             to stdout: charts, alerts, kernel events, notes
        --test-rules <PATH>  Say when each alert rule would have fired during a
                             recording; exits 1 if any did
        --from <TIME>        Read a recording from TIME: '2026-12-22 03:00', 03:00
                             (UTC), or 2h for the last two hours of it
        --to <TIME>          ...and up to TIME
        --doctor             Report what this host lets crabmon measure, and exit
        --annotate <TEXT>    Note TEXT on the timeline and in the recordings of
                             every crabmon sampling this host, and exit
        --events             Print the events timeline, kept across restarts
        --since <AGE>        ...only the last AGE of it, e.g. 2h
        --profile <PID>      Sample what PID spends its CPU time on, for 5 s (Linux)
        --stacks <FORM>      ...with who called what: tree, or folded for flame
                             graph tools
        --watch <QUERY>      Wait for processes matching QUERY, then exit 1
        --watch-rule <EXPR>  ...or for a metric: 'cpu>=90', 'proc:nginx<1'
        --watch-for <SECS>   ...only if the match holds this long
        --watch-timeout <S>  ...and give up after this long (0 waits forever)
    -h, --help               Show this help
    -V, --version            Show version

KEYS (in the TUI, press ? for the full list):
    q            quit                 /      filter      1-9  saved filters
    j/k, arrows  move selection       Enter  process detail
    c m p n      sort by cpu/mem/pid/name    < >  cycle sort column
    s            reverse sort         T      tree view   H    show threads
    Tab          cycle layout         +/-    refresh faster/slower
    t            signal menu          r      renice      A    CPU affinity
    Space        tag for bulk action  G      group by    z    pause
    f/F          pin / unpin all      [ ]    scrub a recording
    y            copy cmd             L      action log
    P            export snapshot      ?      help
",
        min = crate::MIN_REFRESH_MS,
        max = crate::MAX_REFRESH_MS,
    )
}

pub fn version_text() -> String {
    format!("crabmon {VERSION}")
}

/// Parse an argv tail (without the program name).
pub fn parse<I, S>(argv: I) -> Result<Parsed, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = argv.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut out = Args::default();
    let mut i = 0;

    // `--opt=value` is accepted alongside `--opt value`.
    let take_value =
        |i: &mut usize, args: &[String], inline: Option<String>, flag: &str| match inline {
            Some(v) => Ok(v),
            None => {
                *i += 1;
                let v = args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))?;
                // `crabmon --serve --stream` used to read "--stream" as the
                // bind address: the exclusivity checks below then never saw
                // --stream at all, and the run died much later with an
                // unrelated "invalid port". Only crabmon's own long flags are
                // refused here — `--ssh-option -oBatchMode=yes` is a real and
                // legitimate value that begins with a dash.
                if LONG_FLAGS.contains(&v.as_str()) {
                    return Err(format!("{flag} needs a value, but {v} is a flag"));
                }
                Ok(v)
            }
        };

    while i < args.len() {
        let raw = args[i].clone();
        let (flag, inline) = match raw.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (raw.clone(), None),
        };

        match flag.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "-V" | "--version" => return Ok(Parsed::Version),
            "-r" | "--refresh" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                let ms: u64 = v.parse().map_err(|_| format!("bad refresh interval: {v}"))?;
                out.refresh_ms = Some(ms.clamp(crate::MIN_REFRESH_MS, crate::MAX_REFRESH_MS));
            }
            "-s" | "--sort" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.sort = Some(SortBy::parse(&v).ok_or_else(|| format!("unknown sort key: {v}"))?);
            }
            "-a" | "--ascending" => out.sort_desc = Some(false),
            "-d" | "--descending" => out.sort_desc = Some(true),
            "-f" | "--filter" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                // An unparseable filter used to degrade to the empty filter,
                // which matches *everything* — so `--once --filter 'cpu>'`
                // printed the whole process table with exit 0. Its sibling
                // `--watch` has always rejected the same string.
                crate::filter::parse(&v).map_err(|e| format!("bad --filter: {e}"))?;
                out.filter = Some(v);
            }
            "--columns" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                // Validated here rather than dropped later: a mistyped column
                // name silently narrows the table, and the one place you would
                // look for the reason is the list you just typed.
                let mut cols = Vec::new();
                for name in v.split(',').map(str::trim).filter(|c| !c.is_empty()) {
                    if crate::ui::procs::column_by_name(name).is_none() {
                        return Err(format!(
                            "unknown column: {name}\nknown columns: {}",
                            crate::ui::procs::ALL_COLUMNS
                                .iter()
                                .map(|c| c.id)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    cols.push(name.to_string());
                }
                if cols.is_empty() {
                    return Err("--columns needs at least one column".into());
                }
                out.columns = Some(cols);
            }
            "-t" | "--tree" => out.tree = Some(true),
            "-l" | "--layout" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.layout = Some(Layout::parse(&v).ok_or_else(|| format!("unknown layout: {v}"))?);
            }
            "--theme" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                if crate::theme::Theme::preset(&v).is_none() {
                    return Err(format!("unknown theme: {v}"));
                }
                out.theme = Some(v);
            }
            "--no-color" | "--no-colour" => out.no_color = true,
            "--no-mouse" => out.no_mouse = true,
            "-1" | "--once" => out.once = true,
            "--format" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.format =
                    Some(ExportFormat::parse(&v).ok_or_else(|| format!("unknown format: {v}"))?);
            }
            "-n" | "--top" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.top = Some(v.parse().map_err(|_| format!("bad process count: {v}"))?);
            }
            "-c" | "--config" => out.config = Some(take_value(&mut i, &args, inline, &flag)?),
            "-g" | "--group" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.group = Some(
                    crate::metrics::GroupBy::parse(&v)
                        .ok_or_else(|| format!("unknown grouping: {v}"))?,
                );
            }
            "--record" => out.record = Some(take_value(&mut i, &args, inline, &flag)?),
            "--record-rotate" => {
                out.record_rotate = Some(take_value(&mut i, &args, inline, &flag)?)
            }
            "--replay" => out.replay = Some(take_value(&mut i, &args, inline, &flag)?),
            "--remote" => out.remote = Some(take_value(&mut i, &args, inline, &flag)?),
            "--remote-command" => {
                out.remote_command = Some(take_value(&mut i, &args, inline, &flag)?)
            }
            "--ssh-option" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                crate::remote::ssh_option_args([&v])?;
                out.ssh_options.push(v);
            }
            "--serve" => out.serve = Some(take_value(&mut i, &args, inline, &flag)?),
            "--stream" => out.stream = true,
            "--feed" => out.feed = true,
            "--doctor" => out.doctor = true,
            "--annotate" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                if crate::notes::clean(&v).is_none() {
                    return Err("--annotate needs some text".into());
                }
                out.annotate = Some(v);
            }
            "--events" => out.events = true,
            "--since" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.since = Some(
                    crate::format::parse_duration(&v)
                        .ok_or_else(|| format!("bad duration: {v} (expected e.g. 90m, 2h, 1d)"))?,
                );
            }
            "--profile" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                let pid = v.parse().ok().filter(|p| *p > 0 && *p <= i32::MAX as u32);
                out.profile = Some(pid.ok_or_else(|| format!("bad pid: {v}"))?);
            }
            "--stacks" => {
                out.stacks = Some(match take_value(&mut i, &args, inline, &flag)?.as_str() {
                    "tree" => Stacks::Tree,
                    "folded" => Stacks::Folded,
                    v => return Err(format!("bad --stacks: {v} (expected tree or folded)")),
                });
            }
            "--alerts" => out.alerts = true,
            "--report" => out.report = Some(take_value(&mut i, &args, inline, &flag)?),
            "--test-rules" => out.test_rules = Some(take_value(&mut i, &args, inline, &flag)?),
            "--from" | "--to" => {
                let when =
                    crate::segments::When::parse(&take_value(&mut i, &args, inline, &flag)?)?;
                match flag == "--from" {
                    true => out.from = Some(when),
                    false => out.to = Some(when),
                }
            }
            "--diff" => {
                let a = take_value(&mut i, &args, inline, &flag)?;
                // A second path may follow; one on its own means "this
                // recording's first frame against its last".
                let b = args.get(i + 1).filter(|v| !v.starts_with('-')).cloned();
                if b.is_some() {
                    i += 1;
                }
                out.diff = Some((a, b));
            }
            "--watch" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                // A query that does not parse makes an inert rule: the watch
                // waits out its whole timeout and then reports, truthfully,
                // that nothing ever matched. `--filter` and `--watch-rule`
                // are both checked here for the same reason.
                crate::filter::parse_headless(&v).map_err(|e| format!("bad --watch: {e}"))?;
                out.watch = Some(v);
            }
            "--watch-rule" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                // Rejected here rather than left to block: a rule that cannot
                // be meant is a watch that waits out its timeout and then
                // reports, truthfully, that nothing happened.
                crate::watch::parse_rule(&v, 0).map_err(|e| format!("bad --watch-rule: {e}"))?;
                out.watch_rule = Some(v);
            }
            "--watch-for" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.watch_for = Some(v.parse().map_err(|_| format!("bad duration: {v}"))?);
            }
            "--watch-timeout" => {
                let v = take_value(&mut i, &args, inline, &flag)?;
                out.watch_timeout = Some(v.parse().map_err(|_| format!("bad duration: {v}"))?);
            }
            other => return Err(format!("unknown option: {other}\nTry 'crabmon --help'.")),
        }
        i += 1;
    }

    if out.no_color {
        out.theme = Some("mono".into());
    }
    // Sources are mutually exclusive: each replaces where snapshots come from.
    let sources = [out.replay.is_some(), out.remote.is_some()];
    if sources.iter().filter(|s| **s).count() > 1 {
        return Err("--replay and --remote cannot be combined".into());
    }
    if !out.ssh_options.is_empty() && out.remote.is_none() {
        return Err("--ssh-option only applies to --remote".into());
    }
    if out.replay.is_some() && out.record.is_some() {
        return Err("--record and --replay cannot be combined".into());
    }
    // A replay has no "now" to scrape: a Prometheus series from a recording
    // would be last Tuesday's numbers stamped with today's time.
    if out.serve.is_some() && out.replay.is_some() {
        return Err("--serve samples live hosts; it cannot be combined with --replay".into());
    }
    // Modes that sample this host. Accepting `--remote` alongside one used to
    // print the *local* machine's snapshot with exit 0, which is a worse
    // failure than refusing: a script gets plausible data about the wrong host
    // and never finds out.
    for (name, on) in [
        ("--once", out.once),
        // `--serve` is not on this list: it can export a fleet, with every
        // series labelled by host.
        ("--stream", out.stream),
        ("--feed", out.feed),
        ("--watch", out.watch.is_some()),
        ("--watch-rule", out.watch_rule.is_some()),
        ("--profile", out.profile.is_some()),
        ("--events", out.events),
        // Not `--doctor --replay`, which checks a recording on this machine.
        ("--doctor", out.doctor && out.remote.is_some()),
    ] {
        if !on {
            continue;
        }
        // These are asked of the other machine, and say whose answer it is.
        let asked =
            out.once || out.watch.is_some() || out.watch_rule.is_some() || out.doctor || out.events;
        if out.remote.is_some() && !asked {
            return Err(format!("{name} samples this host; it cannot be combined with --remote"));
        }
        if out.replay.is_some() {
            return Err(format!("{name} samples this host; it cannot be combined with --replay"));
        }
    }
    // A report reads the recording it names. A second source would be
    // ignored, and a flag that silently does nothing is worse than an error.
    for (name, on) in
        [("--report", out.report.is_some()), ("--test-rules", out.test_rules.is_some())]
    {
        if on && (out.remote.is_some() || out.replay.is_some()) {
            return Err(format!(
                "{name} reads the recording it names; it cannot be combined with --remote or \
                 --replay"
            ));
        }
        if on && (out.record.is_some() || out.record_rotate.is_some()) {
            return Err(format!("{name} reads a recording; it does not sample anything to record"));
        }
    }
    if out.from.is_some() || out.to.is_some() {
        if matches!(out.diff, Some((_, Some(_)))) {
            return Err("--from and --to pick part of one recording; --diff was given two".into());
        }
        let reads = [&out.replay, &out.report, &out.test_rules];
        if out.diff.is_none() && reads.iter().all(|r| r.is_none()) {
            return Err(
                "--from and --to need a recording: --replay, --report, --diff or --test-rules"
                    .into(),
            );
        }
    }
    if out.test_rules.is_some() && out.format == Some(ExportFormat::Csv) {
        return Err("--test-rules prints text or json".into());
    }
    let headless = [
        out.report.is_some(),
        out.test_rules.is_some(),
        out.once,
        out.serve.is_some(),
        out.stream,
        out.feed,
        out.watch.is_some() || out.watch_rule.is_some(),
        out.diff.is_some(),
        out.doctor,
        out.annotate.is_some(),
        out.events,
        out.profile.is_some(),
    ];
    if headless.iter().filter(|s| **s).count() > 1 {
        return Err("--once, --serve, --stream, --feed, --watch, --diff, --report, --test-rules, \
                    --doctor, --annotate, --events and --profile are mutually exclusive"
            .into());
    }
    if out.since.is_some() && !out.events {
        return Err("--since only applies to --events".into());
    }
    if (out.events || out.profile.is_some()) && out.format == Some(ExportFormat::Csv) {
        return Err("--events and --profile print text or json".into());
    }
    if out.stacks.is_some() && out.profile.is_none() {
        return Err("--stacks only applies to --profile".into());
    }
    if out.stacks == Some(Stacks::Folded) && out.format.is_some() {
        return Err("--stacks folded is a format of its own; drop --format".into());
    }
    if out.watch.is_some() && out.watch_rule.is_some() {
        return Err("--watch and --watch-rule cannot be combined".into());
    }
    // `--alerts` on its own would be a flag that silently does nothing: the
    // TUI always evaluates rules, and a single `--once` sample cannot satisfy
    // a hold time, so neither is a mode it means anything in.
    if out.alerts && !(out.serve.is_some() || out.stream) {
        return Err("--alerts needs --serve or --stream".into());
    }
    // A recording is a sequence of frames, so the modes that take exactly one
    // sample have nothing to record — and a flag that silently does nothing is
    // worse than one that is refused, the more so here because the file that
    // was asked for by name simply never appears.
    if let Some(flag) =
        [("--record", out.record.is_some()), ("--record-rotate", out.record_rotate.is_some())]
            .into_iter()
            .find_map(|(name, on)| on.then_some(name))
    {
        for (mode, on) in [
            ("--once", out.once),
            ("--feed", out.feed),
            ("--diff", out.diff.is_some()),
            ("--events", out.events),
            ("--profile", out.profile.is_some()),
        ] {
            if on {
                return Err(format!(
                    "{flag} needs a sequence of samples; {mode} does not take one"
                ));
            }
        }
    }
    Ok(Parsed::Run(Box::new(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(argv: &[&str]) -> Args {
        match parse(argv).unwrap() {
            Parsed::Run(a) => *a,
            other => panic!("expected Run, got {other:?}"),
        }
    }

    /// A report reads the recording it names; anything that would supply or
    /// record other frames beside it would be silently ignored.
    #[test]
    fn a_report_takes_a_path_and_refuses_a_second_source() {
        assert_eq!(run(&["--report", "rec.jsonl"]).report.as_deref(), Some("rec.jsonl"));
        for other in [
            vec!["--replay", "r.jsonl"],
            vec!["--remote", "box"],
            vec!["--record", "x.jsonl"],
            vec!["--once"],
            vec!["--diff", "a.json"],
        ] {
            let mut argv = vec!["--report", "rec.jsonl"];
            argv.extend(other.iter());
            assert!(parse(argv.clone()).is_err(), "{argv:?} was accepted");
        }
        assert!(parse(["--report"]).is_err(), "--report needs a path");
    }

    /// A query that cannot be parsed makes a rule that can never fire, so the
    /// watch blocks for its whole timeout and then exits 0 — "nothing
    /// happened" — which is the one answer a monitor must not give wrongly.
    #[test]
    fn a_watch_query_that_cannot_parse_is_refused_before_anything_blocks() {
        let err = parse(["--watch", "re:[unclosed"]).unwrap_err();
        assert!(err.contains("bad --watch"), "{err}");
        assert!(err.contains("regex"), "{err}");
        assert!(parse(["--watch", "cpu>abc"]).is_err());
        // ...and a query that does parse is kept exactly as written.
        assert_eq!(run(&["--watch", "nginx cpu>5"]).watch.as_deref(), Some("nginx cpu>5"));
    }

    #[test]
    fn a_rule_watch_is_checked_the_same_way() {
        assert!(parse(["--watch-rule", "nonsense>1"]).unwrap_err().contains("unknown kind"));
        assert!(parse(["--watch-rule", "cpu"]).unwrap_err().contains("no comparison"));
        assert_eq!(run(&["--watch-rule", "cpu>=90"]).watch_rule.as_deref(), Some("cpu>=90"));
    }

    #[test]
    fn the_two_watch_forms_are_not_combined() {
        let err = parse(["--watch", "nginx", "--watch-rule", "cpu>=90"]).unwrap_err();
        assert!(err.contains("cannot be combined"), "{err}");
    }

    #[test]
    fn alerts_can_be_asked_for_in_the_modes_that_can_run_them() {
        assert!(run(&["--serve", ":9100", "--alerts"]).alerts);
        assert!(run(&["--stream", "--alerts"]).alerts);
        assert!(!run(&["--stream"]).alerts);
    }

    /// A flag that quietly does nothing is worse than one that is refused.
    /// The TUI always evaluates rules, and one `--once` sample cannot satisfy
    /// a hold time, so `--alerts` means nothing in either.
    #[test]
    fn alerts_is_refused_where_it_would_do_nothing() {
        for argv in [vec!["--alerts"], vec!["--once", "--alerts"], vec!["--alerts", "--tree"]] {
            let err = parse(&argv).unwrap_err();
            assert!(err.contains("--serve or --stream"), "{argv:?}: {err}");
        }
    }

    /// A flag that silently does nothing is worse than one that is refused,
    /// the more so for a recording: `crabmon --once --record run.jsonl` wrote
    /// no file, said nothing and exited 0, so it looked like it had worked.
    #[test]
    fn a_recording_flag_is_refused_where_there_is_no_sequence_to_record() {
        for flag in ["--record", "--record-rotate"] {
            for mode in [vec!["--once"], vec!["--diff", "a.json", "b.json"]] {
                let mut argv = mode.clone();
                argv.extend([flag, "out"]);
                let err = parse(&argv).unwrap_err();
                assert!(err.contains("needs a sequence of samples"), "{argv:?} gave: {err}");
                assert!(err.contains(flag), "the error should name the flag: {err}");
            }
            // ...but a fleet export is fine: each host records under its own
            // name, which is what makes three machines in one directory
            // replay as three machines.
            assert!(parse(["--serve", ":9100", "--remote", "a,b", flag, "out"]).is_ok());
        }
    }

    /// ...and every mode that *does* sample on a loop records, which is the
    /// whole point: an always-on recorder must not need a terminal in front
    /// of it.
    #[test]
    fn every_mode_that_samples_on_a_loop_accepts_a_recording_flag() {
        for mode in [
            vec![],
            vec!["--stream"],
            vec!["--serve", ":9100"],
            vec!["--watch", "nginx"],
            vec!["--watch-rule", "cpu>=90"],
            vec!["--remote", "box"],
        ] {
            let mut argv = mode.clone();
            argv.extend(["--record", "run.jsonl"]);
            assert_eq!(
                run(&argv).record.as_deref(),
                Some("run.jsonl"),
                "{mode:?} refused --record"
            );

            let mut argv = mode.clone();
            argv.extend(["--record-rotate", "/var/log/crabmon"]);
            assert_eq!(
                run(&argv).record_rotate.as_deref(),
                Some("/var/log/crabmon"),
                "{mode:?} refused --record-rotate"
            );
        }
    }

    #[test]
    fn columns_can_be_chosen_on_the_command_line() {
        let a = run(&["--columns", "pid,user,cpu,name"]);
        assert_eq!(a.columns, Some(vec!["pid".into(), "user".into(), "cpu".into(), "name".into()]));
        // Spacing and case are what someone actually types.
        assert_eq!(run(&["--columns=PID, MEM"]).columns, Some(vec!["PID".into(), "MEM".into()]));
    }

    /// A mistyped column used to be dropped silently by `sanitize`, which
    /// narrows the table with the reason nowhere on screen. On the command
    /// line the list is right there, so say which name is wrong.
    #[test]
    fn an_unknown_column_is_named_rather_than_quietly_dropped() {
        let err = parse(["--columns", "pid,nonsense"]).unwrap_err();
        assert!(err.contains("unknown column: nonsense"), "{err}");
        assert!(err.contains("known columns"), "{err}");
        assert!(err.contains("pid"), "the error should list what is accepted: {err}");

        assert!(parse(["--columns", ""]).unwrap_err().contains("at least one"));
        assert!(parse(["--columns", " , "]).unwrap_err().contains("at least one"));
    }

    #[test]
    fn no_arguments_means_all_defaults() {
        assert_eq!(run(&[]), Args::default());
    }

    #[test]
    fn help_and_version_short_circuit() {
        assert_eq!(parse(["--help"]).unwrap(), Parsed::Help);
        assert_eq!(parse(["-h"]).unwrap(), Parsed::Help);
        assert_eq!(parse(["-V"]).unwrap(), Parsed::Version);
        // Even alongside other flags.
        assert_eq!(parse(["--tree", "--version"]).unwrap(), Parsed::Version);
    }

    #[test]
    fn values_may_be_separate_or_inline() {
        assert_eq!(run(&["--refresh", "1500"]).refresh_ms, Some(1500));
        assert_eq!(run(&["--refresh=1500"]).refresh_ms, Some(1500));
        assert_eq!(run(&["--filter=user:root cpu>5"]).filter.as_deref(), Some("user:root cpu>5"));
    }

    #[test]
    fn the_refresh_floor_is_applied_at_the_command_line_too() {
        assert_eq!(run(&["-r", "10"]).refresh_ms, Some(crate::MIN_REFRESH_MS));
        assert_eq!(run(&["-r", "99999"]).refresh_ms, Some(crate::MAX_REFRESH_MS));
    }

    #[test]
    fn sort_layout_theme_and_format_are_validated() {
        assert_eq!(run(&["-s", "mem"]).sort, Some(SortBy::Mem));
        assert_eq!(run(&["-l", "processes"]).layout, Some(Layout::Processes));
        assert_eq!(run(&["--theme", "nord"]).theme.as_deref(), Some("nord"));
        assert_eq!(run(&["--format", "csv"]).format, Some(ExportFormat::Csv));

        assert!(parse(["-s", "nope"]).is_err());
        assert!(parse(["-l", "nope"]).is_err());
        assert!(parse(["--theme", "nope"]).is_err());
        assert!(parse(["--format", "nope"]).is_err());
    }

    #[test]
    fn no_color_selects_the_mono_theme() {
        assert_eq!(run(&["--no-color"]).theme.as_deref(), Some("mono"));
    }

    #[test]
    fn missing_values_and_unknown_flags_are_errors() {
        assert!(parse(["--refresh"]).unwrap_err().contains("needs a value"));
        assert!(parse(["--wat"]).unwrap_err().contains("unknown option"));
        assert!(parse(["-r", "abc"]).is_err());
        assert!(parse(["-n", "abc"]).is_err());
    }

    #[test]
    fn headless_mode_combines_once_format_and_top() {
        let a = run(&["--once", "--format", "csv", "--top", "10"]);
        assert!(a.once);
        assert_eq!(a.format, Some(ExportFormat::Csv));
        assert_eq!(a.top, Some(10));
    }

    #[test]
    fn help_text_documents_every_long_flag_it_accepts() {
        let help = help_text();
        for flag in [
            "--refresh",
            "--sort",
            "--ascending",
            "--filter",
            "--tree",
            "--layout",
            "--theme",
            "--no-color",
            "--no-mouse",
            "--once",
            "--format",
            "--top",
            "--config",
            "--help",
            "--version",
        ] {
            assert!(help.contains(flag), "{flag} is undocumented");
        }
    }

    #[test]
    fn a_time_range_needs_one_recording_to_pick_from() {
        for flag in ["--replay", "--report", "--test-rules", "--diff"] {
            let args = run(&[flag, "rec", "--from", "2h", "--to", "03:00"]);
            assert!(args.from.is_some() && args.to.is_some(), "{flag}");
        }
        assert!(parse(["--from", "2h"]).is_err());
        assert!(parse(["--diff", "a", "b", "--from", "2h"]).is_err());
        assert!(parse(["--replay", "a", "--from", "soon"]).is_err());
        assert!(parse(["--test-rules", "a", "--remote", "box"]).is_err());
        assert!(parse(["--test-rules", "a", "--format", "csv"]).is_err());
    }

    /// `--version` is what a bug report quotes; it has to name the build that
    /// is actually running, not a string frozen at the last manual edit.
    #[test]
    fn the_version_string_comes_from_the_crate_itself() {
        let text = version_text();
        assert_eq!(text, format!("crabmon {}", env!("CARGO_PKG_VERSION")));
        assert!(!text.ends_with(' '), "a trailing space breaks scripted parsing");
        assert!(text.starts_with("crabmon "), "{text}");
    }

    /// `--once --remote` once printed this machine's figures, and `--watch`
    /// paged on them, with nothing said about whose they were.
    #[test]
    fn every_mode_that_samples_this_host_refuses_remote_and_replay() {
        for mode in [vec!["--stream"], vec!["--feed"], vec!["--profile", "1"]] {
            for elsewhere in [vec!["--remote", "box"], vec!["--replay", "r.jsonl"]] {
                let argv: Vec<&str> = mode.iter().chain(elsewhere.iter()).copied().collect();
                assert!(parse(&argv).is_err(), "{argv:?} was accepted");
            }
        }
        // These ask the other machine. A recording cannot be asked.
        for mode in [vec!["--once"], vec!["--watch", "state:D"], vec!["--watch-rule", "cpu>1"]] {
            let with = |more: [&'static str; 2]| parse([mode.clone(), more.to_vec()].concat());
            assert!(with(["--remote", "box"]).is_ok(), "{mode:?}");
            assert!(with(["--replay", "r.jsonl"]).is_err(), "{mode:?}");
        }
        assert!(parse(["--doctor", "--remote", "a,b"]).is_ok());
        assert!(parse(["--events", "--remote", "a", "--since", "2h"]).is_ok());
    }

    /// `--serve` is the exception: it can export a fleet, labelling every
    /// series by host. A replay still has no "now" to scrape.
    #[test]
    fn serve_exports_a_fleet_but_refuses_a_recording() {
        assert!(parse(["--serve", "9100", "--remote", "web-1,db-1"]).is_ok());
        assert!(parse(["--serve", "9100", "--replay", "r.jsonl"]).is_err());
    }

    /// An unparseable filter used to degrade to the empty filter, which matches
    /// everything: `--once --filter 'cpu>'` printed the whole process table
    /// with exit 0, while `--watch 'cpu>'` rejected the identical string.
    #[test]
    fn a_malformed_filter_is_refused_rather_than_matching_everything() {
        for bad in ["cpu>", "cpu>abc", "mem>>5"] {
            let err = parse(["--filter", bad]).unwrap_err();
            assert!(err.contains("--filter"), "{bad}: {err}");
        }
        assert_eq!(run(&["--filter", "cpu>5"]).filter.as_deref(), Some("cpu>5"));
        assert_eq!(run(&["--filter=cpu>5"]).filter.as_deref(), Some("cpu>5"));
    }

    /// A value-taking flag that swallows the next flag skips the mutual
    /// exclusion checks entirely and fails much later for an unrelated reason.
    #[test]
    fn a_flag_is_never_consumed_as_another_flags_value() {
        for argv in [
            ["--serve", "--stream"],
            ["--filter", "--once"],
            ["--record", "--once"],
            ["--config", "--tree"],
        ] {
            let err = parse(argv).unwrap_err();
            assert!(err.contains("is a flag"), "{argv:?} gave: {err}");
        }
        // A value that merely looks flag-ish is still a value.
        assert_eq!(run(&["--filter", "name:-x"]).filter.as_deref(), Some("name:-x"));
    }

    #[test]
    fn annotate_takes_a_note_and_nothing_else() {
        assert_eq!(
            run(&["--annotate", "deployed v2.3"]).annotate.as_deref(),
            Some("deployed v2.3")
        );
        assert!(parse(["--annotate", "  "]).unwrap_err().contains("needs some text"));
        assert!(parse(["--annotate", "x", "--once"]).unwrap_err().contains("mutually exclusive"));
    }
}
