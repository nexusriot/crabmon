//! Terminal setup/teardown and the event loop.

use std::io::{self, Write};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind};
use crossterm::{
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crabmon::app::{Action, App};
use crabmon::cli::{self, Args, Parsed};
use crabmon::config::{self, Config};
use crabmon::export;
use crabmon::metrics::{MetricSource, SysinfoSource};
use crabmon::record::{FlightRecorder, ReplaySource};
use crabmon::remote::RemoteSource;
use crabmon::sampler::{Pacer, ThreadedSource};
use crabmon::segments::Recording;
use crabmon::supervisor;

fn main() -> Result<()> {
    // Some supervisors start their children with this ignored, and then how a
    // program ended cannot be asked: every one would seem to have succeeded.
    #[cfg(unix)]
    // SAFETY: the default action, set before there is another thread.
    unsafe {
        use nix::sys::signal::{SigHandler, Signal, signal};
        let _ = signal(Signal::SIGCHLD, SigHandler::SigDfl);
    }
    match run() {
        // A reader that stopped reading — `crabmon --once | head`, a
        // `--stream` consumer that went away — is the ordinary end of a
        // pipeline, not a failure: Rust ignores SIGPIPE, so without this the
        // write surfaced as `Error: Broken pipe (os error 32)` and exit 1.
        Err(e) if is_broken_pipe(&e) => Ok(()),
        other => other,
    }
}

fn is_broken_pipe(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|io| io.kind() == io::ErrorKind::BrokenPipe)
    })
}

fn run() -> Result<()> {
    let args = match cli::parse(std::env::args().skip(1)) {
        Ok(Parsed::Help) => {
            print!("{}", cli::help_text());
            return Ok(());
        }
        Ok(Parsed::Version) => {
            println!("{}", cli::version_text());
            return Ok(());
        }
        Ok(Parsed::Run(a)) => *a,
        Err(e) => {
            eprintln!("crabmon: {e}");
            std::process::exit(2);
        }
    };

    let path = config_path(&args);
    let (loaded, cfg_error) = config::load_checked(&path);
    if let Some(e) = &cfg_error {
        // Loud, and on stderr, because the alternative is a monitor running
        // with none of the alert rules the file defines and no sign of it.
        eprintln!("crabmon: {}: {e}", path.display());
        eprintln!("crabmon: using built-in defaults; nothing from that file was applied");
    }
    // Said and carried on from: a config from a newer crabmon must not stop an
    // older one from monitoring.
    let unknown = config::unknown_keys_in(&path);
    for key in &unknown {
        eprintln!("crabmon: {}: unknown setting ignored: {key}", path.display());
    }
    let cfg = apply_args(loaded, &args);

    // Before everything else that samples: the whole question is what this
    // machine will let crabmon see, and the answer must not depend on having
    // got far enough to take a sample.
    if args.doctor {
        if args.remote.is_some() {
            return print_remote_doctor(&cfg, &args);
        }
        return print_doctor(&cfg, &args);
    }
    if let Some(text) = &args.annotate {
        let path = crabmon::notes::default_path();
        if let Err(e) = crabmon::notes::append(&path, unix_now(), text) {
            eprintln!("crabmon: {}: {e}", path.display());
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.events {
        return print_events(&cfg, &args);
    }
    if let Some(pid) = args.profile {
        return print_profile(pid, &args);
    }
    // Refused here, by name, rather than discovered at three in the morning by
    // the alert it failed to send.
    if let Err(e) = cfg.validate() {
        eprintln!("crabmon: {}: {e}", path.display());
        std::process::exit(2);
    }
    // The headless modes. `cli::parse` refuses to combine those that sample
    // this host with `--remote` or `--replay`.
    if let Some((a, b)) = &args.diff {
        return print_diff(a, b.as_deref(), &args, cfg.max_frame_bytes);
    }
    if let Some(path) = &args.test_rules {
        return test_rules(path, &cfg, &args);
    }
    if let Some(path) = &args.report {
        // Today's rules, run over the recording on its own clock — the same
        // markers a replay's timeline shows.
        let html = crabmon::report::from_file(
            find_recording(path, &cfg, &args)?,
            cfg.alerts.clone(),
            cfg.max_frame_bytes,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        print!("{html}");
        io::stdout().flush()?;
        return Ok(());
    }
    if let Some(addr) = &args.serve {
        return serve_metrics(addr, &cfg, &args);
    }
    if args.stream {
        return stream_frames(&cfg, &args);
    }
    if args.feed {
        let mut source = live_source(&cfg)?;
        source.prime();
        let refresh = Duration::from_millis(cfg.refresh_ms);
        let redact = cfg.export.redact_commands;
        return Ok(crabmon::link::feed(
            &mut source,
            refresh,
            redact,
            io::stdin(),
            io::stdout().lock(),
        )?);
    }
    let hold = args.watch_for.unwrap_or(0);
    if let Some(query) = &args.watch {
        // Validated here rather than left to the engine: an unparseable query
        // became a rule that measures nothing, which never fires, so a typo
        // waited out the whole timeout and then exited 0 — "nothing went
        // wrong" — instead of saying the query was wrong.
        if let Err(e) = crabmon::filter::parse(query) {
            fail_watch(&format!("bad watch query: {e}"));
        }
        return watch_for(crabmon::watch::process_rule(query, hold), &cfg, &args)
            .or_else(|e| fail_watch(&e.to_string()));
    }
    if let Some(expr) = &args.watch_rule {
        // Not `?`: returning an error from `main` exits 1, which is also what
        // a *successful* watch exits with, so `--watch-rule 'psi:oi>20' ||
        // page-oncall` paged on a typo rather than reporting it.
        let rule = match crabmon::watch::parse_rule(expr, hold) {
            Ok(rule) => rule,
            Err(e) => fail_watch(&e),
        };
        return watch_for(rule, &cfg, &args).or_else(|e| fail_watch(&e.to_string()));
    }
    if args.once && args.remote.is_some() {
        return print_remote_once(&cfg, &args);
    }
    if args.once {
        let mut source = live_source(&cfg)?;
        return print_once(&cfg, &args, &mut source);
    }

    let mut recording =
        args.replay.as_ref().map(|path| find_recording(path, &cfg, &args)).transpose()?;
    let source = build_source(&cfg, &args, recording.as_mut())?;
    run_tui(cfg, source, recording, &args, path, cfg_error.is_none(), &unknown)
}

fn live_source(cfg: &Config) -> Result<SysinfoSource> {
    Ok(SysinfoSource::new(
        cfg.virtual_iface_prefixes.clone(),
        cfg.gpu.enabled && cfg.gpu.nvidia_smi,
    )?
    .with_fds(cfg.procs.fds)
    .with_pss(cfg.procs.pss)
    .with_scan_intervals(cfg.procs.fds_interval_ms, cfg.procs.pss_interval_ms)
    .with_net(cfg.procs.net)
    .with_wait(cfg.procs.wait)
    .with_gpu_procs(cfg.procs.gpu, cfg.gpu.enabled && cfg.gpu.nvidia_smi)
    .with_exits(cfg.procs.exits)
    .with_notes(Some(crabmon::notes::default_path()))
    .with_units(cfg.units.settings())
    .with_smart(cfg.smart.settings())
    .with_deleted(cfg.deleted.settings())
    .with_listeners(cfg.listen.settings())
    .with_timers(cfg.units.timers())
    .with_metrics(&cfg.metrics)
    .with_probes(&cfg.probes)
    .with_hardware())
}

/// The recording at `path`, and the part of it `--from` and `--to` ask for.
fn find_recording(path: &str, cfg: &Config, args: &Args) -> Result<Recording> {
    let path = std::path::Path::new(path);
    Recording::find(path, args.from, args.to, cfg.max_frame_bytes)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// `--test-rules`: exits 1 if any rule would have fired, 2 if there was
/// nothing to try them on.
fn test_rules(path: &str, cfg: &Config, args: &Args) -> Result<()> {
    let outcome = find_recording(path, cfg, args)
        .map_err(|e| e.to_string())
        .and_then(|rec| crabmon::backtest::run(rec, cfg.alerts.clone(), cfg.max_frame_bytes));
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(e) => {
            eprintln!("crabmon: {e}");
            std::process::exit(2);
        }
    };
    let text = match args.format {
        Some(export::ExportFormat::Json) => outcome.to_json(),
        _ => outcome.to_text(),
    };
    print!("{text}");
    io::stdout().flush()?;
    if outcome.fired() {
        std::process::exit(1);
    }
    Ok(())
}

/// Where snapshots come from: a recording, another host, or this one.
///
/// Everything but a replay is sampled on a worker thread. A replay is already
/// instant and needs `seek`/`peek` for the scrub keys, which only make sense
/// synchronously.
fn build_source(
    cfg: &Config,
    args: &Args,
    recording: Option<&mut Recording>,
) -> Result<Box<dyn MetricSource>> {
    if let Some(rec) = recording {
        let source = ReplaySource::open_recording(rec, cfg.max_frame_bytes)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        for notice in &rec.notices {
            eprintln!("crabmon: {notice}");
        }
        if source.skipped_oversized > 0 {
            eprintln!(
                "crabmon: skipped {} frames exceeding max_frame_bytes ({})",
                source.skipped_oversized, cfg.max_frame_bytes
            );
        }
        eprintln!("crabmon: replaying {} frames from {}", source.len(), rec.path.display());
        return Ok(Box::new(source));
    }
    if let Some(spec) = &args.remote {
        let targets = crabmon::fleet::expand_targets(spec, &cfg.fleet_groups)
            .map_err(|e| anyhow::anyhow!("--remote: {e}"))?;
        let ssh = ssh_options(cfg, args)?;
        let one = |target: &str| -> Box<dyn MetricSource> {
            let remote = match (&args.remote_command, cfg.remote.stream) {
                (Some(_), _) => RemoteSource::new(target, args.remote_command.clone(), ssh.clone()),
                (None, true) => RemoteSource::streaming(target, cfg.refresh_ms, ssh.clone()),
                (None, false) => RemoteSource::new(target, None, ssh.clone()),
            };
            Box::new(ThreadedSource::new(Box::new(remote.with_frame_limit(cfg.max_frame_bytes))))
        };
        return match targets.len() {
            0 => Err(anyhow::anyhow!("--remote names no hosts")),
            // One host behaves exactly as it always has: no fleet table, no
            // extra layout in the Tab cycle, no wrapper in the way.
            1 => Ok(one(&targets[0])),
            _ => {
                eprintln!("crabmon: watching {} hosts: {}", targets.len(), targets.join(", "));
                let sources = targets.iter().map(|t| (t.clone(), one(t))).collect();
                Ok(Box::new(crabmon::fleet::FleetSource::new(sources)))
            }
        };
    }
    // Threads are listed only while `H` shows them; the interface flips the
    // switch when it is pressed.
    Ok(Box::new(ThreadedSource::new(Box::new(live_source(cfg)?.with_threads(cfg.show_threads)))))
}

/// Open whatever `--record`, `--record-rotate` and `[record]` between them
/// ask for, and announce it on stderr.
///
/// stderr because `--stream`'s stdout is a frame per line that something else
/// is parsing, and the same call serves every headless mode.
/// `--ssh-option` then `[remote] ssh_options`, as `ssh` arguments: ssh keeps
/// the first value it gets, so the command line overrides the config. A config
/// entry that is not an option fails here, naming the setting, rather than
/// as an `ssh` usage message on every connection attempt.
fn ssh_options(cfg: &Config, args: &Args) -> Result<Vec<String>> {
    crabmon::remote::ssh_option_args(args.ssh_options.iter().chain(&cfg.remote.ssh_options))
        .map_err(|e| anyhow::anyhow!("[remote] ssh_options: {e}"))
}

fn open_recordings(cfg: &Config, args: &Args) -> Result<crabmon::record::Recordings> {
    let recordings = crabmon::record::Recordings::open(
        args.record.as_deref(),
        args.record_rotate.as_deref(),
        &cfg.record,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    for note in recordings.notices() {
        eprintln!("crabmon: {note}");
    }
    Ok(recordings)
}

/// `--stream`: one JSON snapshot per line, forever. This is what a streaming
/// `--remote` runs on the far end. Transport frames retain the complete
/// inventory: trimming would turn a quiet service into a false absence alert.
///
/// With `--alerts` the same rules the TUI evaluates run here too, so a host
/// streaming to a collector also pages and writes flight recordings. Hook
/// output and recording notices go to stderr, which keeps stdout a clean
/// stream of frames for whatever is reading it.
///
/// `--record` and `--record-rotate` write here too. The frame on stdout stays
/// untrimmed — a collector needs the full inventory — while the one going to
/// disk is trimmed by `[record]` like any other recording, so a long-running
/// stream does not fill the disk to say what it has already said.
fn stream_frames(cfg: &Config, args: &Args) -> Result<()> {
    let mut source = live_source(cfg)?;
    source.prime();
    // The interval the rates are divided by has to be the one that actually
    // passed, not the one that was asked for — see `Pacer`.
    let mut pacer = Pacer::new(Duration::from_millis(cfg.refresh_ms));
    let mut watch = args.alerts.then(|| Headless::new(cfg, args, "stream"));
    let mut sup = watch.as_ref().map(|w| w.supervisor(None));
    let mut recordings = open_recordings(cfg, args)?;
    let mut out = io::stdout().lock();
    loop {
        let dt = match &mut watch {
            None => pacer.wait(),
            Some(watch) => match watch.wait(&mut pacer) {
                Wake::Sample(dt) => dt,
                Wake::Reload => {
                    if watch.reload()
                        && let Some(sup) = sup.as_mut()
                    {
                        sup.reconfigure(&watch.cfg);
                    }
                    continue;
                }
                Wake::Stop => {
                    if let Some(note) = recordings.summary() {
                        eprintln!("crabmon: {note}");
                    }
                    return Ok(());
                }
            },
        };
        let mut snap = source.snapshot(dt);
        for note in recordings.write(&snap) {
            eprintln!("crabmon: {note}");
        }
        if let (Some(sup), Some(watch)) = (sup.as_mut(), watch.as_mut()) {
            let seen = sup.observe(&snap);
            watch.deliver(seen, sup);
        }
        export::redact_in_place(&mut snap, cfg.export.redact_commands);
        let line = serde_json::to_string(&snap)?;
        // A broken pipe means the reader went away; that is a normal exit here,
        // not a crash to report.
        if out.write_all(line.as_bytes()).is_err()
            || out.write_all(b"\n").is_err()
            || out.flush().is_err()
        {
            if let Some(note) = recordings.summary() {
                eprintln!("crabmon: {note}");
            }
            if let Some(watch) = &mut watch {
                watch.finish();
            }
            return Ok(());
        }
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `--events`: what the timeline has kept, for every host it has logged.
fn print_events(cfg: &Config, args: &Args) -> Result<()> {
    let path = crabmon::eventlog::path(&cfg.events);
    let mut events = crabmon::eventlog::read(&path);
    // "Nothing happened" and "nobody was writing it down" must not look the
    // same.
    if events.is_empty() && args.remote.is_none() {
        let why = if cfg.events.persist { "" } else { "; [events] persist is off" };
        eprintln!("crabmon: no events in {}{why}", path.display());
    }
    let mut unreachable = false;
    if args.remote.is_some() {
        let (hosts, road) = remote_hosts(cfg, args)?;
        // What each has kept of itself, and what was seen of it from here:
        // only this machine knows when it could not be reached.
        events.retain(|e| hosts.contains(&e.host));
        for (host, answer) in crabmon::ask::each(&hosts, |h| road.events(h, args.since)) {
            match answer {
                Ok(theirs) => events.extend(theirs),
                Err(e) => {
                    unreachable = true;
                    eprintln!("crabmon: {host}: {e}");
                }
            }
        }
        events = crabmon::eventlog::once_each(events);
    }
    if let Some(secs) = args.since {
        let from = unix_now().saturating_sub(secs);
        events.retain(|e| e.at_unix >= from);
    }
    let mut out = io::stdout().lock();
    match args.format {
        Some(export::ExportFormat::Json) => {
            for e in &events {
                writeln!(out, "{}", serde_json::to_string(e)?)?;
            }
        }
        _ => out.write_all(crabmon::eventlog::to_text(&events).as_bytes())?,
    }
    out.flush()?;
    if unreachable {
        std::process::exit(crabmon::ask::UNREACHABLE);
    }
    Ok(())
}

/// `--profile`: what a process is spending its CPU time on.
fn print_profile(pid: u32, args: &Args) -> Result<()> {
    eprintln!("crabmon: sampling {pid} for {} s", crabmon::profile::DURATION.as_secs());
    let run = match args.stacks {
        Some(_) => crabmon::profile::run_with_stacks,
        None => crabmon::profile::run,
    };
    let profile = match run(pid, crabmon::profile::DURATION) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("crabmon: {e}");
            std::process::exit(1);
        }
    };
    let text = match args.format {
        Some(export::ExportFormat::Json) => serde_json::to_string_pretty(&profile)? + "\n",
        _ => match args.stacks {
            Some(cli::Stacks::Tree) => profile.to_tree(),
            Some(cli::Stacks::Folded) => profile.to_folded(),
            None => profile.to_text(),
        },
    };
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

/// `--doctor`: what this host lets crabmon measure.
///
/// Exits non-zero when something the config actually asks for cannot work
/// here, so it is usable as a check before a deploy rather than only as
/// something to read. A missing GPU is not a failure; a `kind = "fd"` rule on
/// a host whose fd tables are unreadable is, because that rule will never
/// fire and a rule that never fires looks exactly like a quiet machine.
fn print_doctor(cfg: &Config, args: &Args) -> Result<()> {
    // The file this run actually loaded, which `--config` may have redirected:
    // a report naming a different file than the one in force is worse than one
    // that says nothing about config at all.
    let mut report = crabmon::doctor::run(cfg, &config_path(args));
    if let Some(path) = &args.replay {
        report.check_recording(std::path::Path::new(path), cfg.max_frame_bytes);
    }
    let text = match args.format {
        Some(export::ExportFormat::Json) => report.to_json(),
        _ => report.to_text(),
    };
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    if report.has_problems() {
        std::process::exit(1);
    }
    Ok(())
}

/// `--diff`: compare two snapshots, or the two ends of one recording.
fn print_diff(a: &str, b: Option<&str>, args: &Args, limit: usize) -> Result<()> {
    let load = |path: &str| -> Result<_> {
        let (first, last, skipped) =
            Recording::find(std::path::Path::new(path), args.from, args.to, limit)
                .and_then(|rec| crabmon::diff::load_ends_with_limit(rec, limit))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        if skipped > 0 {
            eprintln!(
                "crabmon: {path}: skipped {skipped} frames exceeding max_frame_bytes ({limit})"
            );
        }
        Ok((first, last))
    };
    let (before, after) = match b {
        Some(b) => (load(a)?.1, load(b)?.1),
        None => load(a)?,
    };
    let diff = crabmon::diff::compare(&before, &after);
    let text = match args.format {
        Some(export::ExportFormat::Json) => diff.to_json(),
        Some(export::ExportFormat::Csv) => diff.to_csv(),
        _ => diff.to_text(),
    };
    print!("{text}");
    io::stdout().flush()?;
    Ok(())
}

/// `--watch`: block until a condition holds, then say so and exit non-zero.
///
/// Both forms are alert rules — `--watch <query>` is "at least one process
/// matches", `--watch-rule` is every other kind — so a condition behaves the
/// same here, in `[[alert]]` and in `--serve --alerts`. The exit code is what
/// a shell is waiting on: 1 when it happened, 0 when it did not.
fn watch_for(rule: crabmon::alerts::AlertRule, cfg: &Config, args: &Args) -> Result<()> {
    if args.remote.is_some() {
        return watch_remote(rule, cfg, args);
    }
    // The rows to print on a match. A `proc` rule has a query to show them
    // from; the other kinds are about the machine as a whole and print no
    // process list at all.
    //
    // Not `filter::parse(&rule.query)` unconditionally: an empty query parses
    // into the empty filter, which matches *everything*, so `--watch-rule
    // 'cpu>=90'` printed the entire process table instead of nothing.
    let rows_of = match rule.query.is_empty() {
        true => None,
        false => crabmon::filter::parse(&rule.query).ok(),
    };
    let timeout = args.watch_timeout.unwrap_or(0);
    let interval = crabmon::watch::interval(cfg.refresh_ms);

    let mut source = live_source(cfg)?;
    let first = source.prime();
    // A rule about a filesystem crabmon does not measure measures nothing,
    // and a watch on nothing timed out with exit 0 — "it never filled" —
    // about a tmpfs nobody was reading. Found on a real host.
    if let Some(e) = crabmon::watch::unmeasured_mount(&rule, &first) {
        fail_watch(&e);
    }
    drop(first);
    let started = Instant::now();
    let mut pacer = Pacer::new(interval);
    let mut engine = crabmon::alerts::AlertEngine::new(vec![rule]);
    // A watch is the one headless mode that is *waiting* for something to go
    // wrong, so a recording of the run-up to it is the evidence the condition
    // exists to collect: `--watch 'state:D' --record-rotate /var/log/crabmon`
    // leaves the minutes before the stall on disk.
    let mut recordings = open_recordings(cfg, args)?;

    let (outcome, fired, last) = loop {
        let dt = pacer.wait();
        let mut snap = source.snapshot(dt);
        for note in recordings.write(&snap) {
            eprintln!("crabmon: {note}");
        }
        let now = Instant::now();
        // The engine's hold time is in seconds since the watch started, which
        // is the same clock `--watch-for` is quoted in.
        crabmon::watch::exclude_self(&mut snap, std::process::id());
        let active = engine.evaluate(&snap, now.duration_since(started).as_secs());
        if let Some(alert) = active.into_iter().next() {
            let rows = match &rows_of {
                Some(f) => {
                    std::mem::take(&mut snap.procs).into_iter().filter(|p| f.matches(p)).collect()
                }
                None => Vec::new(),
            };
            break (crabmon::watch::Outcome::Matched(rows), Some(alert), snap);
        }
        if crabmon::watch::timed_out(started, timeout, now) {
            break (crabmon::watch::Outcome::TimedOut, None, snap);
        }
    };

    let exit_code = outcome.exit_code();
    if let crabmon::watch::Outcome::Matched(rows) = outcome {
        print_match(rows, fired, last, None, cfg, args)?;
    }
    // Before `exit`, which runs no destructors: every frame is flushed as it
    // is written, so the recording is already complete, but the line saying
    // where it is would otherwise never be printed.
    if let Some(note) = recordings.summary() {
        eprintln!("crabmon: {note}");
    }
    std::process::exit(exit_code);
}

/// What a watch saw when its condition came true, and on which remote host.
fn print_match(
    rows: Vec<crabmon::metrics::ProcRow>,
    fired: Option<crabmon::alerts::ActiveAlert>,
    last: crabmon::Snapshot,
    target: Option<&str>,
    cfg: &Config,
    args: &Args,
) -> Result<()> {
    let format = output_format(cfg, args);
    // Processes when there are processes to show, which is what makes
    // `--watch nginx | jq` work. A rule about the machine — or a `below`
    // rule, which fires precisely because nothing matches — has no rows,
    // and an empty snapshot full of zeroes would be a worse answer than
    // the condition that actually fired.
    let text = match (rows.is_empty(), &fired) {
        (false, _) => {
            // The machine as it was when the rule fired, with only the
            // processes that matched: a default snapshot around the rows
            // printed `localhost up 00:00 … mem 0 B / 0 B` above them.
            let mut snap = crabmon::Snapshot { procs: rows, ..last };
            export::redact_in_place(&mut snap, cfg.export.redact_commands);
            match target {
                Some(target) => export::render_from(&snap, format, target),
                None => export::render(&snap, format),
            }
        }
        (true, Some(alert)) => match format {
            export::ExportFormat::Json => {
                let text = serde_json::to_string_pretty(&serde_json::json!({
                    "rule": alert.name,
                    "message": alert.message,
                    "value": alert.value,
                    "threshold": alert.threshold,
                }))? + "\n";
                target.map_or(text.clone(), |t| export::name_in_json(&text, t))
            }
            export::ExportFormat::Csv => {
                let (name, host) = match target {
                    Some(target) => (",remote", format!(",{target}")),
                    None => ("", String::new()),
                };
                format!(
                    "rule,value,threshold{name}\n{},{},{}{host}\n",
                    alert.name, alert.value, alert.threshold
                )
            }
            export::ExportFormat::Text => {
                format!(
                    "{}{}\n{} against a threshold of {}\n",
                    target.map(crabmon::ask::heading).unwrap_or_default(),
                    alert.message,
                    // Not `{}`: that printed `41.20071049646773`.
                    crabmon::alerts::hook_number(alert.value),
                    crabmon::alerts::hook_number(alert.threshold)
                )
            }
        },
        (true, None) => String::new(),
    };
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

fn output_format(cfg: &Config, args: &Args) -> export::ExportFormat {
    args.format
        .or_else(|| export::ExportFormat::parse(&cfg.export.format))
        .unwrap_or(export::ExportFormat::Json)
}

/// The hosts `--remote` names, and how to ask them something.
fn remote_hosts(cfg: &Config, args: &Args) -> Result<(Vec<String>, crabmon::ask::Road)> {
    let spec = args.remote.as_deref().unwrap_or_default();
    let targets = crabmon::fleet::expand_targets(spec, &cfg.fleet_groups)
        .map_err(|e| anyhow::anyhow!("--remote: {e}"))?;
    if targets.is_empty() {
        anyhow::bail!("--remote names no hosts");
    }
    let road = crabmon::ask::Road {
        ssh: ssh_options(cfg, args)?,
        command: args.remote_command.clone(),
        max_bytes: cfg.max_frame_bytes,
    };
    Ok((targets, road))
}

/// Print an answer per host, each naming its host, with a host that gave none
/// saying so in its place; exits 3 if there was one, else `status`.
fn print_answers(
    answers: Vec<(String, std::result::Result<String, String>)>,
    json: bool,
    status: i32,
) -> Result<()> {
    let mut out = io::stdout().lock();
    let mut unreachable = false;
    for (target, answer) in answers {
        match answer {
            Ok(text) => out.write_all(text.as_bytes())?,
            Err(e) => {
                unreachable = true;
                if json {
                    out.write_all(crabmon::ask::failure_json(&target, &e).as_bytes())?;
                }
                // In order with what the others printed, on one terminal.
                out.flush()?;
                eprintln!("crabmon: {target}: {e}");
            }
        }
    }
    out.flush()?;
    match if unreachable { crabmon::ask::UNREACHABLE } else { status } {
        0 => Ok(()),
        status => std::process::exit(status),
    }
}

/// `--once --remote`: a snapshot of each host.
fn print_remote_once(cfg: &Config, args: &Args) -> Result<()> {
    let (targets, road) = remote_hosts(cfg, args)?;
    let filter =
        crabmon::filter::parse(&cfg.filter).map_err(|e| anyhow::anyhow!("bad filter: {e}"))?;
    if filter.needs_ports() {
        anyhow::bail!("port: can only be asked about this machine");
    }
    let format = output_format(cfg, args);
    let mut headed = false;
    let answers = crabmon::ask::each(&targets, |target| {
        let mut snap = road.snapshot(target)?;
        snap.procs.retain(|p| filter.matches(p));
        present(&mut snap, format, cfg);
        Ok(match format {
            export::ExportFormat::Text => crabmon::ask::heading(target) + &once_text(&snap, cfg),
            other => export::render_from(&snap, other, target),
        })
    });
    // One table, not one per host: the header is said once.
    let answers = answers.into_iter().map(|(target, answer)| {
        let answer = answer.map(|text| match format {
            export::ExportFormat::Json => text + "\n",
            export::ExportFormat::Csv if std::mem::replace(&mut headed, true) => {
                text.split_once('\n').map_or(String::new(), |(_, rows)| rows.to_string())
            }
            export::ExportFormat::Csv => text,
            export::ExportFormat::Text => text + "\n",
        });
        (target, answer)
    });
    print_answers(answers.collect(), format == export::ExportFormat::Json, 0)
}

/// `--doctor --remote`: what each host lets its own crabmon see.
fn print_remote_doctor(cfg: &Config, args: &Args) -> Result<()> {
    let (targets, road) = remote_hosts(cfg, args)?;
    let json = args.format == Some(export::ExportFormat::Json);
    let mut problems = false;
    let answers = crabmon::ask::each(&targets, |target| road.doctor(target, json));
    let answers = answers.into_iter().map(|(target, answer)| {
        let answer = answer.and_then(|(text, found)| {
            problems |= found;
            if !json {
                return Ok(format!("{}{}\n\n", crabmon::ask::heading(&target), text.trim_end()));
            }
            let doctor: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("unparseable response: {e}"))?;
            let both = serde_json::json!({ "remote": target, "doctor": doctor });
            Ok(both.to_string() + "\n")
        });
        (target, answer)
    });
    let answers: Vec<_> = answers.collect();
    print_answers(answers, json, i32::from(problems))
}

/// How long a host that was answering may say nothing before a watch counts
/// it as lost; how long one that never has may keep failing; and how long it
/// may take with nothing wrong, which an old crabmon needs three sessions for.
const WATCH_LOST_AFTER: Duration = Duration::from_secs(30);
const WATCH_CONNECT_WITHIN: Duration = Duration::from_secs(8);
const WATCH_ANSWER_WITHIN: Duration = Duration::from_secs(20);
/// How often to look for frames, which come at the refresh interval.
const WATCH_POLL: Duration = Duration::from_millis(250);

/// `--watch` and `--watch-rule` on other hosts: the first on which the
/// condition holds ends it. Exits 3 once no host is left to watch, or at the
/// timeout if any was not watched to the end: "it never happened" may only be
/// said by somebody who looked.
fn watch_remote(rule: crabmon::alerts::AlertRule, cfg: &Config, args: &Args) -> Result<()> {
    struct Watched {
        target: String,
        source: ThreadedSource,
        engine: crabmon::alerts::AlertEngine,
        recordings: crabmon::record::Recordings,
        last_id: Option<u64>,
        heard: Option<Instant>,
        lost: bool,
    }
    let (targets, road) = remote_hosts(cfg, args)?;
    let rows_of = match rule.query.is_empty() {
        true => None,
        false => crabmon::filter::parse(&rule.query).ok(),
    };
    if rows_of.as_ref().is_some_and(|f| f.needs_ports()) {
        fail_watch("port: can only be asked about this machine");
    }
    let interval = crabmon::watch::interval(cfg.refresh_ms);
    let labels = crabmon::record::unique_labels(&targets);
    let mut hosts = Vec::new();
    for (target, label) in targets.iter().zip(&labels) {
        let remote = match (&args.remote_command, cfg.remote.stream) {
            (None, true) => {
                RemoteSource::streaming(target, interval.as_millis() as u64, road.ssh.clone())
            }
            (command, _) => RemoteSource::new(target, command.clone(), road.ssh.clone()),
        };
        let recordings = crabmon::record::Recordings::for_host(
            args.record.as_deref(),
            args.record_rotate.as_deref(),
            &cfg.record,
            label,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        for note in recordings.notices() {
            eprintln!("crabmon: {target}: {note}");
        }
        hosts.push(Watched {
            target: target.clone(),
            source: ThreadedSource::free_running(
                Box::new(remote.with_frame_limit(cfg.max_frame_bytes).asked_every(interval)),
                interval.min(WATCH_POLL),
            ),
            engine: crabmon::alerts::AlertEngine::new(vec![rule.clone()]),
            recordings,
            last_id: None,
            heard: None,
            lost: false,
        });
    }
    let started = Instant::now();
    let timeout = args.watch_timeout.unwrap_or(0);
    let status = 'watching: loop {
        for host in &mut hosts {
            let why = host.source.error();
            let view = host.source.poll_latest();
            let now = Instant::now();
            // Before a first frame there is an empty one, which has no id
            // that a host gave it.
            let new = view.reachable && view.snapshot.taken_at_unix > 0 && view.id != host.last_id;
            if !new {
                let silent = match host.heard {
                    Some(at) => now - at >= WATCH_LOST_AFTER,
                    None if why.is_some() => now - started >= WATCH_CONNECT_WITHIN,
                    None => now - started >= WATCH_ANSWER_WITHIN,
                };
                if silent && !host.lost {
                    host.lost = true;
                    host.engine.interrupt();
                    let why = why.unwrap_or_else(|| "no answer".into());
                    // The source names the host already.
                    let named = why.starts_with(&host.target);
                    let name = if named { String::new() } else { format!("{}: ", host.target) };
                    eprintln!("crabmon: {name}{why}");
                }
                continue;
            }
            host.last_id = view.id;
            let first = host.heard.replace(now).is_none();
            host.lost = false;
            let snap = view.snapshot;
            for note in host.recordings.write(snap) {
                eprintln!("crabmon: {}: {note}", host.target);
            }
            if first && let Some(e) = crabmon::watch::unmeasured_mount(&rule, snap) {
                fail_watch(&format!("{}: {e}", host.target));
            }
            let active = host.engine.evaluate(snap, now.duration_since(started).as_secs());
            if let Some(alert) = active.into_iter().next() {
                let rows = rows_of.as_ref().map_or_else(Vec::new, |f| {
                    snap.processes().filter(|p| f.matches(p)).cloned().collect()
                });
                print_match(rows, Some(alert), snap.clone(), Some(&host.target), cfg, args)?;
                break 'watching crabmon::watch::MATCHED;
            }
        }
        if hosts.iter().all(|h| h.lost) {
            break crabmon::ask::UNREACHABLE;
        }
        if crabmon::watch::timed_out(started, timeout, Instant::now()) {
            let unwatched: Vec<&str> = hosts
                .iter()
                .filter(|h| h.lost || h.heard.is_none())
                .map(|h| h.target.as_str())
                .collect();
            if unwatched.is_empty() {
                break 0;
            }
            eprintln!("crabmon: not watched to the end: {}", unwatched.join(", "));
            break crabmon::ask::UNREACHABLE;
        }
        std::thread::sleep(interval.min(Duration::from_millis(200)));
    };
    for host in &hosts {
        if let Some(note) = host.recordings.summary() {
            eprintln!("crabmon: {}: {note}", host.target);
        }
    }
    // Hang up on every host before `exit`, which runs no destructors.
    drop(hosts);
    std::thread::sleep(Duration::from_millis(50));
    std::process::exit(status);
}

/// Headless Prometheus exporter.
///
/// A scrape takes the sample it returns, so an exporter nobody asks costs
/// nothing. With `--alerts` it is the other way round, in `serve_alerting`.
fn serve_metrics(addr: &str, cfg: &Config, args: &Args) -> Result<()> {
    if let Some(spec) = &args.remote {
        return serve_fleet(addr, cfg, args, spec);
    }
    // The exporter's per-process series are processes; a thread row is never
    // exported, so none is sampled.
    let mut source = live_source(cfg)?.with_threads(false);
    let collector_metrics = cfg.serve.collector_metrics;
    if collector_metrics {
        source.enable_health();
    }
    if args.alerts {
        return serve_alerting(addr, cfg, args, source);
    }
    // Prime the counters so the first scrape carries real rates.
    source.prime();
    std::thread::sleep(Duration::from_millis(cfg.refresh_ms));
    let top = cfg.serve.top_procs;
    // Recording an exporter records what it *measured*, so the cadence is the
    // scrape's rather than `refresh_ms`. That is the honest timeline to keep:
    // a recording of samples nobody took would not line up with the series
    // the same process published.
    let mut recordings = open_recordings(cfg, args)?;
    if !recordings.is_empty() {
        eprintln!("crabmon: recording one frame per scrape");
    }
    // `serve` measures the gap between scrapes and hands it over; the rates are
    // deltas over that interval, not over the configured refresh.
    crabmon::serve::serve_rendered(addr, cfg.serve_token(), move |elapsed| {
        let snap = source.snapshot(elapsed);
        for note in recordings.write(&snap) {
            eprintln!("crabmon: {note}");
        }
        let mut body = crabmon::serve::render_with_alerts(&snap, top, &[]);
        if collector_metrics {
            body.push_str(&crabmon::serve::render_collectors(source.collectors()));
            body.push_str(&crabmon::serve::render_scan_ages(&snap));
        }
        body
    })?;
    Ok(())
}

/// `--serve --alerts` on this machine: sample and judge every `refresh_ms`,
/// and hand a scrape the latest of it.
///
/// The rules used to run on the scrape, so they stopped when the scraper did,
/// and a Prometheus that is down is a likely part of the incident they were
/// written for. It also made `for_secs` as coarse as the scrape interval.
fn serve_alerting(addr: &str, cfg: &Config, args: &Args, mut source: SysinfoSource) -> Result<()> {
    let server = crabmon::serve::Server::bind(addr, cfg.serve_token())?;
    let mut watch = Headless::new(cfg, args, "serve");
    watch.socket = server.socket();
    let mut sup = watch.supervisor(None);
    let mut recordings = open_recordings(cfg, args)?;
    let every = Duration::from_millis(cfg.refresh_ms);
    eprintln!("crabmon: evaluating {} alert rules every {every:?}", cfg.alerts.len());
    if !recordings.is_empty() {
        eprintln!("crabmon: recording one frame every {every:?}");
    }
    let top = cfg.serve.top_procs;
    let collector_metrics = cfg.serve.collector_metrics;
    source.prime();

    let latest: Arc<Mutex<Option<Latest>>> = Arc::default();
    let shared = Arc::clone(&latest);
    serve_aside(server, move |_| {
        let latest = shared.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Latest { snap, states, collectors, at }) = latest.as_ref() else {
            return crabmon::serve::render_never_sampled();
        };
        let mut body = crabmon::serve::render_with_alerts(snap, top, states);
        // A sampler that is stuck keeps serving its last figures, and this is
        // what says how old they are.
        body.push_str(&crabmon::serve::render_freshness(Some(at.elapsed().as_secs_f64()), true));
        body.push_str(collectors);
        body
    });

    let mut pacer = Pacer::new(every);
    loop {
        let dt = match watch.wait(&mut pacer) {
            Wake::Sample(dt) => dt,
            Wake::Reload => {
                if watch.reload() {
                    sup.reconfigure(&watch.cfg);
                }
                continue;
            }
            Wake::Stop => break,
        };
        let snap = source.snapshot(dt);
        for note in recordings.write(&snap) {
            eprintln!("crabmon: {note}");
        }
        let seen = sup.observe(&snap);
        watch.deliver(seen, &sup);
        let mut collectors = String::new();
        if collector_metrics {
            collectors.push_str(&crabmon::serve::render_collectors(source.collectors()));
            collectors.push_str(&crabmon::serve::render_scan_ages(&snap));
        }
        let states = sup.alerts.states(&snap);
        let next = Latest { snap, states, collectors, at: Instant::now() };
        *latest.lock().unwrap_or_else(|e| e.into_inner()) = Some(next);
    }
    if let Some(note) = recordings.summary() {
        eprintln!("crabmon: {note}");
    }
    Ok(())
}

/// What a scrape of `--serve --alerts` is rendered from.
struct Latest {
    snap: crabmon::Snapshot,
    states: Vec<crabmon::alerts::RuleState>,
    collectors: String,
    at: Instant,
}

/// Serve on a thread of its own. If that ever ends, so does the process: an
/// exporter that has quietly stopped listening is worse than one that exited.
fn serve_aside(
    server: crabmon::serve::Server,
    body: impl FnMut(Duration) -> String + Send + 'static,
) {
    std::thread::spawn(move || {
        if let Err(e) = server.run(body) {
            eprintln!("crabmon: {e}");
        }
        std::process::exit(1);
    });
}

/// What the headless loops wait for.
enum Wake {
    /// Take a sample; the time since the last one.
    Sample(Duration),
    Reload,
    Stop,
}

/// What every headless mode with `--alerts` shares: the config as last
/// loaded, delivering what the rules decide, and answering signals.
struct Headless {
    cfg: Config,
    args: Args,
    path: std::path::PathBuf,
    pager: crabmon::pager::Pager,
    stop: Arc<AtomicBool>,
    reload: Arc<AtomicBool>,
    /// Removed on the way out.
    socket: Option<String>,
}

impl Headless {
    fn new(cfg: &Config, args: &Args, role: &str) -> Headless {
        let (stop, reload) = headless_signals();
        Headless {
            cfg: cfg.clone(),
            args: args.clone(),
            path: config_path(args),
            pager: open_pager(cfg, args, role, true),
            stop,
            reload,
            socket: None,
        }
    }

    /// The rules for one host, or this machine, taking up what was announced
    /// before a restart.
    fn supervisor(&self, host: Option<&str>) -> supervisor::Supervisor {
        let sup = supervisor::Supervisor::new(&self.cfg);
        let mut sup = match host {
            Some(host) => sup.for_host(host),
            None => sup,
        }
        .with_event_log(&self.cfg);
        self.pager.restore(&state_host(host), &mut sup.alerts);
        sup
    }

    /// Print what an alert pass produced, run its hooks and post its
    /// notifications.
    ///
    /// stderr, not stdout: `--stream`'s stdout is a frame per line that
    /// something else is parsing, and a recording notice in the middle of it
    /// would break the reader on the far end of an SSH pipe.
    fn deliver(&mut self, obs: supervisor::Observation, sup: &supervisor::Supervisor) {
        // Only what changed: a rule starting to fire, its silence beginning or
        // ending (a silenced rule is said as silenced), and its recovery.
        for line in obs.notes.iter().chain(&obs.changes) {
            eprintln!("crabmon: {line}");
        }
        let host = Some(sup.host()).filter(|h| !h.is_empty());
        self.pager.note(&state_host(host), &sup.alerts);
        let now = Instant::now();
        for err in self.pager.send(&self.cfg.notify, &obs.commands, &obs.notices, now) {
            eprintln!("crabmon: {err}");
        }
    }

    /// Wait for the next sample to be due, or for a signal. In short sleeps,
    /// because a signal does not cut one short, and because a grouped or
    /// retried notification may come due before the sample does.
    fn wait(&mut self, pacer: &mut Pacer) -> Wake {
        use std::sync::atomic::Ordering;
        loop {
            if self.stop.load(Ordering::Relaxed) {
                self.finish();
                return Wake::Stop;
            }
            if self.reload.swap(false, Ordering::Relaxed) {
                return Wake::Reload;
            }
            for note in self.pager.tick(Instant::now()) {
                eprintln!("crabmon: {note}");
            }
            let left = pacer.remaining(Instant::now());
            if left.is_zero() {
                return Wake::Sample(pacer.mark(Instant::now()));
            }
            std::thread::sleep(left.min(Duration::from_millis(100)));
        }
    }

    /// Send what is still waiting, and leave nothing behind.
    fn finish(&mut self) {
        for note in self.pager.finish() {
            eprintln!("crabmon: {note}");
        }
        if let Some(socket) = self.socket.take() {
            let _ = std::fs::remove_file(socket);
        }
    }

    /// Re-read the config on SIGHUP. Rules, silences and notification targets
    /// are what changes; everything else belongs to sources and files that
    /// are already open. A file that a start would refuse changes nothing.
    fn reload(&mut self) -> bool {
        let refused = |why: String| {
            eprintln!("crabmon: config not reloaded, the old one stays in force: {why}");
            false
        };
        // Missing is a first run at a start, and a mistake here: it would drop
        // every rule there is.
        if !self.path.exists() {
            return refused(format!("{} is not there", self.path.display()));
        }
        let (loaded, error) = config::load_checked(&self.path);
        if let Some(e) = error {
            return refused(format!("{}: {e}", self.path.display()));
        }
        if let Err(e) = loaded.validate() {
            return refused(format!("{}: {e}", self.path.display()));
        }
        for key in config::unknown_keys_in(&self.path) {
            eprintln!("crabmon: {}: unknown setting ignored: {key}", self.path.display());
        }
        self.cfg = apply_args(loaded, &self.args);
        eprintln!(
            "crabmon: reloaded {}: {} alert rules, {} silences, {} notification targets",
            self.path.display(),
            self.cfg.alerts.len(),
            self.cfg.silences.len(),
            self.cfg.notify.len()
        );
        true
    }
}

/// The name a host's announced alerts are remembered under.
fn state_host(host: Option<&str>) -> String {
    host.map(str::to_string).unwrap_or_else(crabmon::eventlog::local_host)
}

/// Whatever `[events] remember_alerts` asks for. `first_run_too` also says
/// when there was nothing to take up, which only a log has room for.
fn open_pager(cfg: &Config, args: &Args, role: &str, first_run_too: bool) -> crabmon::pager::Pager {
    if !cfg.events.remember_alerts {
        return Default::default();
    }
    let identity = format!(
        "{}\n{}\n{}",
        config_path(args).display(),
        args.serve.as_deref().unwrap_or_default(),
        args.remote.as_deref().unwrap_or_default()
    );
    let path = crabmon::alertstate::path(&cfg.events, role, &identity);
    let first_run = !path.exists();
    let (store, note) = crabmon::alertstate::AlertStore::open(&path);
    if let Some(note) = note.filter(|_| first_run_too || !first_run) {
        eprintln!("crabmon: {note}");
    }
    crabmon::pager::Pager::with_store(store)
}

/// Flags for "stop" (SIGTERM, SIGINT) and "reload" (SIGHUP).
///
/// SIGHUP keeps its usual meaning when there is a terminal: there it says the
/// terminal is gone, and an exporter started by hand has to end with it.
#[cfg(unix)]
fn headless_signals() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    let (stop, reload) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    for signal in [SIGTERM, SIGINT] {
        // A second one ends it at once, for whoever will not wait.
        let _ = signal_hook::flag::register_conditional_shutdown(signal, 1, Arc::clone(&stop));
        let _ = signal_hook::flag::register(signal, Arc::clone(&stop));
    }
    let on_terminal = (0..=2).any(|fd| terminal_state(fd).is_some());
    let _ = signal_hook::flag::register(
        SIGHUP,
        if on_terminal { Arc::clone(&stop) } else { Arc::clone(&reload) },
    );
    // A sample stuck in the kernel must not make the process impossible to
    // stop: past the time the last messages may take, it just ends.
    let watched = Arc::clone(&stop);
    std::thread::spawn(move || {
        while !watched.load(std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(200));
        }
        std::thread::sleep(crabmon::pager::LAST_POSTS + Duration::from_secs(3));
        // SAFETY: `_exit` only ends the process; it touches no Rust state.
        unsafe { libc::_exit(0) };
    });
    (stop, reload)
}

#[cfg(not(unix))]
fn headless_signals() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    Default::default()
}

/// Headless exporter for a fleet.
///
/// crabmon could already watch several hosts over SSH, and could already
/// export what it measured; the two could not meet, so a fleet had a
/// dashboard and no metrics. Every series carries `host="..."`, and each
/// host gets its own alert engine — rules are about *a* machine, and one
/// engine fed three hosts' snapshots in turn would hold one `fired` flag
/// between them and page about whichever host sampled last.
fn serve_fleet(addr: &str, cfg: &Config, args: &Args, spec: &str) -> Result<()> {
    let alerts = args.alerts;
    let targets = crabmon::fleet::expand_targets(spec, &cfg.fleet_groups)
        .map_err(|e| anyhow::anyhow!("--remote: {e}"))?;
    if targets.is_empty() {
        return Err(anyhow::anyhow!("--remote names no hosts"));
    }
    let ssh = ssh_options(cfg, args)?;
    let top = cfg.serve.top_procs;
    eprintln!("crabmon: exporting {} hosts: {}", targets.len(), targets.join(", "));
    let every = Duration::from_millis(cfg.refresh_ms);
    if alerts {
        eprintln!("crabmon: evaluating {} alert rules per host every {every:?}", cfg.alerts.len());
    }
    let server = crabmon::serve::Server::bind(addr, cfg.serve_token())?;
    let mut watch = alerts.then(|| Headless::new(cfg, args, "serve"));
    if let Some(watch) = &mut watch {
        watch.socket = server.socket();
    }

    // One source and one supervisor per host. The sources are threaded, so a
    // host that is down costs a scrape nothing but its own missing series.
    // `Send`, because the sampling closure runs on whichever connection
    // thread is serving the scrape.
    // One source, one supervisor and one set of recordings per host. A fleet
    // has a timeline per machine, so a single file would interleave them into
    // a recording that replays as one machine behaving impossibly; each host
    // gets its own name instead.
    // Distinct filesystem names for the targets, decided over the whole list:
    // two that reduce to the same thing would otherwise share a recording and
    // truncate each other's, and one that reduces to nothing would write
    // among the flight dumps.
    let labels = crabmon::record::unique_labels(&targets);
    let mut hosts: Vec<Host> = Vec::with_capacity(targets.len());
    for (target, label) in targets.iter().zip(&labels) {
        let remote = match (&args.remote_command, cfg.remote.stream) {
            (Some(_), _) => RemoteSource::new(target, args.remote_command.clone(), ssh.clone()),
            (None, true) => RemoteSource::streaming(target, cfg.refresh_ms, ssh.clone()),
            (None, false) => RemoteSource::new(target, None, ssh.clone()),
        };
        let recordings = crabmon::record::Recordings::for_host(
            args.record.as_deref(),
            args.record_rotate.as_deref(),
            &cfg.record,
            label,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        for note in recordings.notices() {
            eprintln!("crabmon: {target}: {note}");
        }
        hosts.push(Host {
            name: target.clone(),
            source: ThreadedSource::free_running(
                Box::new(remote.with_frame_limit(cfg.max_frame_bytes)),
                Duration::from_millis(cfg.refresh_ms),
            ),
            sup: watch.as_ref().map(|w| w.supervisor(Some(target))),
            freshness: supervisor::RemoteFreshness::new(Duration::from_millis(cfg.refresh_ms)),
            recordings,
            reachable: false,
            health: Default::default(),
        });
    }

    let collector_metrics = cfg.serve.collector_metrics;
    let render = move |hosts: &[Host]| {
        let parts: Vec<(String, String)> =
            hosts.iter().map(|h| (h.name.clone(), h.render(top, collector_metrics))).collect();
        crabmon::serve::merge_hosts(&parts)
    };
    let Some(mut watch) = watch else {
        // Nothing is waiting on these frames but a scrape.
        server.run(move |_| {
            for host in &mut hosts {
                host.poll();
            }
            render(&hosts)
        })?;
        return Ok(());
    };

    // Judged on their own clock, for the same reasons as `serve_alerting`.
    let hosts = Arc::new(Mutex::new(hosts));
    let shared = Arc::clone(&hosts);
    serve_aside(server, move |_| render(&shared.lock().unwrap_or_else(|e| e.into_inner())));
    // Several looks per refresh, so a frame is judged soon after it arrives
    // and none is replaced by the next before it has been.
    let mut pacer = Pacer::new((every / 4).clamp(Duration::from_millis(50), MAX_POLL));
    loop {
        let reloaded = match watch.wait(&mut pacer) {
            Wake::Sample(_) => false,
            Wake::Reload => watch.reload(),
            Wake::Stop => return Ok(()),
        };
        for host in hosts.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            if reloaded && let Some(sup) = &mut host.sup {
                sup.reconfigure(&watch.cfg);
            }
            if let (Some(seen), Some(sup)) = (host.poll(), &host.sup) {
                watch.deliver(seen, sup);
            }
        }
    }
}

/// One machine of a fleet export: where its frames come from, what its rules
/// make of them, and where they are recorded.
struct Host {
    name: String,
    source: ThreadedSource,
    sup: Option<supervisor::Supervisor>,
    freshness: supervisor::RemoteFreshness,
    recordings: crabmon::record::Recordings,
    /// As of the last poll.
    reachable: bool,
    health: crabmon::health::Collector,
}

impl Host {
    /// Take the newest frame, record it and run the rules over it. Returns
    /// what they made of it, if it was one they had not seen.
    fn poll(&mut self) -> Option<supervisor::Observation> {
        let view = self.source.poll_latest();
        let snap = view.snapshot;
        let (fresh, reachable) = self.freshness.update_sampled(
            snap,
            view.id,
            view.reachable,
            Instant::now(),
            view.received,
            view.longest_gap,
            self.sup.as_mut().map(|s| &mut s.alerts),
        );
        self.reachable = reachable;
        self.health = view.health;
        // Only a frame that actually arrived: re-recording the last good one
        // every time would fill the file with an outage drawn as measurement.
        if fresh {
            for note in self.recordings.write(snap) {
                eprintln!("crabmon: {}: {note}", self.name);
            }
        }
        let sup = self.sup.as_mut()?;
        // Not before it has answered once: that is still connecting, which is
        // not news.
        if self.freshness.sample_age(Instant::now()).is_some() {
            sup.host_live(reachable, unix_now());
        }
        fresh.then(|| sup.observe(snap))
    }

    fn render(&self, top: usize, collector_metrics: bool) -> String {
        let snap = self.source.current();
        let states = match &self.sup {
            Some(sup) if self.reachable => sup.alerts.states(snap),
            _ => Vec::new(),
        };
        // A host that cannot be reached is not up, whatever its last good
        // frame still says; one that has never answered has no frame at all,
        // only zeros, and exports none of them.
        let age = self.freshness.sample_age(Instant::now());
        let mut rendered = match age {
            None => crabmon::serve::render_never_sampled(),
            Some(_) => crabmon::serve::render_host(snap, top, &states, self.reachable),
        };
        rendered.push_str(&crabmon::serve::render_freshness(age, self.reachable));
        if collector_metrics {
            rendered.push_str(&crabmon::serve::render_scan_ages(snap));
            let mut health = self.health;
            health.available &= self.reachable;
            rendered.push_str(&crabmon::serve::render_collectors([("remote", health)]));
        }
        rendered
    }
}

/// Report a watch that could not be run, and exit with a code no match uses.
fn fail_watch(message: &str) -> ! {
    eprintln!("crabmon: {message}");
    std::process::exit(crabmon::watch::FAILED)
}

fn config_path(args: &Args) -> std::path::PathBuf {
    match &args.config {
        Some(path) => std::path::PathBuf::from(path),
        None => config::config_path(),
    }
}

/// Command-line flags win over the config file for this run.
fn apply_args(mut cfg: Config, args: &Args) -> Config {
    if let Some(ms) = args.refresh_ms {
        cfg.refresh_ms = ms;
    }
    if let Some(s) = args.sort {
        cfg.sort_by = s;
    }
    if let Some(d) = args.sort_desc {
        cfg.sort_desc = d;
    }
    if let Some(f) = &args.filter {
        cfg.filter = f.clone();
    }
    if let Some(t) = &args.theme {
        cfg.theme = t.clone();
    }
    if let Some(c) = &args.columns {
        cfg.procs.columns = c.clone();
    }
    if let Some(l) = args.layout {
        cfg.layout = l;
    }
    if let Some(t) = args.tree {
        cfg.tree = t;
    }
    if let Some(n) = args.top {
        cfg.export.top_n = n;
    }
    if let Some(g) = args.group {
        cfg.group_by = g;
    }
    cfg.sanitize()
}

/// `--once`: sample twice so CPU percentages are real, then print and exit.
fn print_once(cfg: &Config, args: &Args, source: &mut SysinfoSource) -> Result<()> {
    let interval = Duration::from_millis(cfg.refresh_ms.max(crabmon::MIN_REFRESH_MS));
    // Each keeps its own time limit; this only has to outlast the longest.
    let limits = cfg.metrics.iter().map(|m| m.timeout_secs + 1);
    let limits = limits.chain(cfg.probes.iter().map(|p| 2 * p.timeout_secs + 5));
    source.wait_for_checks(Duration::from_secs(limits.max().unwrap_or(0)));
    source.prime();
    // Not `interval`: the priming sample costs real time, and the rates in the
    // printed snapshot are counter deltas over the gap between the two reads.
    let mut pacer = Pacer::new(interval);
    let dt = pacer.wait();
    let mut snap = source.snapshot(dt);

    // A filter from the config file reaches here unvalidated; silently
    // degrading to "match everything" is the failure a script cannot see.
    let filter =
        crabmon::filter::parse(&cfg.filter).map_err(|e| anyhow::anyhow!("bad filter: {e}"))?;
    // `port:` asks which processes listen where, which means reading every
    // process's fd table; only done when the query names a port.
    let ports = match filter.needs_ports() {
        true => {
            let pids: Vec<u32> = snap.procs.iter().map(|p| p.pid).collect();
            Some(crabmon::metrics::sockets::listening_ports(&pids))
        }
        false => None,
    };
    let cx = crabmon::filter::Context { ports: ports.as_ref(), ..Default::default() };
    snap.procs.retain(|p| filter.matches_in(p, cx));
    let format = output_format(cfg, args);
    present(&mut snap, format, cfg);
    let mut out = io::stdout().lock();
    let text = match format {
        export::ExportFormat::Text => once_text(&snap, cfg),
        other => export::render(&snap, other),
    };
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

/// Sort, trim and redact the processes of a snapshot about to be printed.
fn present(snap: &mut crabmon::Snapshot, format: export::ExportFormat, cfg: &Config) {
    // Linux reports every thread as a task, carrying its process's memory,
    // run time and IO. The text report is the TUI's table on paper, and the
    // TUI hides threads by default; a `--top` limit is a budget for
    // processes, and a busy daemon's threads used to fill it with copies of
    // one row. A whole JSON or CSV dump keeps every task, each thread marked
    // by an absent thread count — it is also what `--remote` reads, and what
    // lets `H` show a remote host's threads.
    if !cfg.show_threads && (format == export::ExportFormat::Text || cfg.export.top_n > 0) {
        crabmon::metrics::retain_processes(&mut snap.procs);
    }
    crabmon::sort::sort_rows(&mut snap.procs, cfg.sort_by, cfg.sort_desc);
    if cfg.export.top_n > 0 {
        snap.procs.truncate(cfg.export.top_n);
    }
    export::redact_in_place(snap, cfg.export.redact_commands);
}

/// The text table is laid out for whoever is reading it: the terminal's width
/// when there is a terminal, and a fixed width when the output is going into
/// a file or a pipe, so a dump is not reflowed by the window that happened to
/// produce it.
fn once_text(snap: &crabmon::Snapshot, cfg: &Config) -> String {
    let width = crossterm::terminal::size().map(|(w, _)| w.max(60)).unwrap_or(export::TEXT_WIDTH);
    export::to_text_with(snap, &cfg.procs.columns, width)
}

fn run_tui(
    cfg: Config,
    source: Box<dyn MetricSource>,
    recording: Option<Recording>,
    args: &Args,
    config_path: std::path::PathBuf,
    config_ok: bool,
    unknown: &[String],
) -> Result<()> {
    let mouse = !args.no_mouse;
    // What the file itself says about the filter, before `apply_args` folded a
    // one-off `--filter` over it. Restored before `persist()` below.
    let file_filter = crabmon::config::load_from(&config_path).filter;
    install_panic_hook(mouse);
    let stop = install_signal_handler();

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    if mouse {
        execute!(stdout, EnableMouseCapture)?;
    }
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;

    let mut app = App::new(cfg, source);
    // A fleet opens on the fleet table: the first question is which machine,
    // and the dashboard of whichever host happened to be listed first is not
    // an answer to it.
    if !app.fleet().is_empty() && args.layout.is_none() {
        app.cfg.layout = crabmon::ui::Layout::Fleet;
    }
    // A config file that could not be parsed is never written back over:
    // saving would replace the user's file — typo and all the settings
    // around it — with the defaults crabmon fell back to.
    app.config_path = config_ok.then_some(config_path);
    if !config_ok {
        app.set_status("config could not be parsed; defaults in use and not saving");
    }
    // Not saved either: writing the file back would delete the line the
    // warning is about, or a newer version's setting.
    app.note_unknown_settings(unknown);
    app.audit_path = audit_path(&app.cfg);
    app.open_event_log(args.remote.as_deref());
    let pager = open_pager(&app.cfg, args, "tui", false);
    app.open_alert_state(pager, &state_host(args.remote.as_deref()));
    if let Some(rec) = recording {
        app.scan_replay(rec);
    }

    // The same resolution every headless mode does, through the same type:
    // an explicit `--record` file, plus a rotating set from
    // `--record-rotate` or `[record] rotate_frames`.
    let mut recordings = match crabmon::record::Recordings::open(
        args.record.as_deref(),
        args.record_rotate.as_deref(),
        &app.cfg.record,
    ) {
        Ok(r) => r,
        Err(e) => {
            restore(mouse);
            return Err(anyhow::anyhow!("{e}"));
        }
    };
    for note in recordings.notices() {
        eprintln!("crabmon: {note}");
    }
    // The flight recorder writes into the working directory by default, the
    // same place `P` exports to, so a dump lands somewhere the user can find.
    let flight_dir = match app.cfg.record.flight_dir.is_empty() {
        true => std::path::PathBuf::from("."),
        false => std::path::PathBuf::from(&app.cfg.record.flight_dir),
    };
    let mut flight = FlightRecorder::new(
        &flight_dir,
        app.cfg.record.flight,
        app.cfg.record.flight_after,
        app.cfg.record.limits(),
    );

    let res = event_loop(&mut terminal, &mut app, &stop, &mut recordings, flight.as_mut());

    // Always restore the terminal, even if the loop failed.
    restore(mouse);
    // The filter is session state: it comes from `/` or from a one-off
    // `--filter`, and persisting it silently poisoned every later run — a
    // config left holding `filter = "..."` makes `crabmon --once` print an
    // empty process list with exit 0, and the TUI open on an empty table with
    // no visible cause. Everything else the user changed in the TUI still
    // persists; only what the file itself said about the filter is written.
    app.cfg.filter = file_filter;
    app.persist();
    for note in app.pager.finish() {
        eprintln!("crabmon: {note}");
    }
    if let Some(note) = recordings.summary() {
        eprintln!("crabmon: {note}");
    }
    res
}

/// Where the action log is written, or `None` when it is disabled.
fn audit_path(cfg: &Config) -> Option<std::path::PathBuf> {
    if !cfg.audit.enabled {
        return None;
    }
    Some(if cfg.audit.path.is_empty() {
        crabmon::audit::default_path()
    } else {
        std::path::PathBuf::from(&cfg.audit.path)
    })
}

/// Longest the event loop will block for input. Bounds how late a transient
/// status message can be to expire, and is what a paused UI waits out.
const MAX_POLL: Duration = Duration::from_millis(250);

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut App,
    stop: &StopFlag,
    recordings: &mut crabmon::record::Recordings,
    mut flight: Option<&mut FlightRecorder>,
) -> Result<()> {
    let mut last_tick = Instant::now();
    loop {
        if stop.triggered() {
            break;
        }
        terminal.draw(|f| crabmon::ui::draw(f, app))?;

        // Wake up in time for the next metric refresh, but at least often
        // enough that a transient status message can expire on screen.
        //
        // The "no tick is due and the deadline has passed" arm is what pausing
        // (`z`) and replay scrubbing land in — `App::scrub` pauses too — and
        // there `last_tick` stops advancing, so the countdown is expired
        // forever. Falling through to a zero timeout made `event::poll` return
        // instantly and turned the loop into a redraw spin: a pegged core and
        // several MB/s of escape sequences at the terminal, for a UI that is by
        // definition not changing. A paused screen has nothing to do until a
        // key arrives, so wait out the cap.
        let timeout = match app.refresh.checked_sub(last_tick.elapsed()) {
            Some(remaining) => remaining.min(MAX_POLL),
            None if app.due() => Duration::ZERO,
            None => MAX_POLL,
        };

        if event::poll(timeout)? {
            let action = match event::read()? {
                // Windows sends both press and release; only act on press.
                Event::Key(key) if key.kind != KeyEventKind::Release => app.on_key(key),
                Event::Mouse(m) => app.on_mouse(m),
                _ => Action::None,
            };
            match action {
                Action::Quit => break,
                Action::Export => app.export_now(),
                Action::None => {}
            }
        }

        if stop.triggered() {
            break;
        }
        if app.due() {
            app.tick();
            last_tick = Instant::now();
            // A threaded or remote source hands back the frame it already
            // gave while the next one is still being taken. `tick` skips it
            // for the charts and the rules; recording it too would write the
            // same measurement twice, and a replay would hold that moment on
            // screen for two refreshes as though nothing had changed. The
            // flight ring is a recording too, so it is skipped the same way.
            // A host just opened may still be showing its summary, which would
            // replay as a machine with no processes.
            let fresh = !app.is_stale() && app.snap.partial.is_none();
            if fresh {
                // On screen rather than on stderr: stderr is behind the
                // alternate screen and nobody would ever see it.
                for note in recordings.write(&app.snap) {
                    app.set_status(note);
                }
            }
            // Hooks and flight recordings. `App::tick` has already evaluated
            // the rules; this drains what that produced, through the same
            // code `--serve --alerts` runs, so an incident is handled
            // identically whether or not anyone is watching. It runs on a
            // stale tick as well: under a fleet the other hosts' rules were
            // evaluated regardless, and a selected host that has stopped
            // answering must not hold back every other host's pages.
            let flight = if fresh { flight.as_deref_mut() } else { None };
            for note in app.drain_alert_side_effects(flight) {
                app.set_status(note);
            }
        }
    }
    Ok(())
}

fn restore(mouse: bool) {
    let mut stdout = io::stdout();
    if mouse {
        let _ = execute!(stdout, DisableMouseCapture);
    }
    let _ = execute!(stdout, LeaveAlternateScreen);
    let _ = disable_raw_mode();
}

/// Without this, any panic leaves the user in raw mode on the alternate screen.
fn install_panic_hook(mouse: bool) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore(mouse);
        default(info);
    }));
}

#[derive(Clone)]
struct StopFlag(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl StopFlag {
    fn triggered(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// How long the watchdog gives the event loop to notice the stop flag before
/// killing the process outright.
#[cfg(unix)]
const SHUTDOWN_GRACE: Duration = Duration::from_millis(750);

/// SIGTERM exits through the normal path so the config is saved and the
/// terminal restored.
///
/// SIGHUP is deliberately *not* handled: it means the terminal is already gone,
/// and `crossterm::event::poll` never returns once its pty is hung up — it
/// spins internally, so the loop would never reach the flag check and the
/// process would burn a core forever. Leaving SIGHUP at its default action lets
/// the kernel end it immediately.
///
/// A watchdog covers the same wedge for SIGTERM: if the loop is stuck inside
/// crossterm, the process still dies instead of ignoring the signal.
///
/// SIGHUP does not always arrive, though. The kernel sends it to the
/// session leader and the terminal's foreground group; under `runuser`, `su`
/// and the like the session leader is the wrapper, which ignores it, and
/// crabmon was left spinning on a dead terminal at a third of a core, for
/// good. Found on a real host, where four of them had piled up. So the
/// watchdog also asks the terminal itself: once it has hung up, every
/// `ioctl` on it fails with `EIO`, and that is treated as SIGTERM.
#[cfg(unix)]
fn install_signal_handler() -> StopFlag {
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _ = signal_hook::flag::register(signal_hook::consts::SIGTERM, flag.clone());

    let watch = flag.clone();
    // Only a terminal that was there to begin with can be lost.
    let tty = (0..=2).find(|&fd| terminal_state(fd) == Some(true));
    std::thread::spawn(move || {
        let mut ticks = 0u32;
        while !watch.load(std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(50));
            ticks += 1;
            if ticks.is_multiple_of(10) && tty.is_some_and(|fd| terminal_state(fd) == Some(false)) {
                watch.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        std::thread::sleep(SHUTDOWN_GRACE);
        // Still here: the event loop is wedged, which means writing to the
        // terminal is exactly what is stuck. Restoring it would block on the
        // same fd, and `process::exit` would deadlock trying to flush a stdout
        // whose lock the main thread is holding mid-write. `_exit` skips all
        // cleanup, which is the only thing that can still make progress.
        //
        // SAFETY: `_exit` only ends the process; it touches no Rust state.
        unsafe { libc::_exit(0) };
    });

    StopFlag(flag)
}

/// `Some(true)` for a live terminal, `Some(false)` for one that has hung up,
/// `None` for a descriptor that is not a terminal at all.
#[cfg(unix)]
fn terminal_state(fd: i32) -> Option<bool> {
    // SAFETY: `termios` is plain data, and `tcgetattr` only writes into it.
    let mut t: libc::termios = unsafe { std::mem::zeroed() };
    if unsafe { libc::tcgetattr(fd, &mut t) } == 0 {
        return Some(true);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::EIO) => Some(false),
        _ => None,
    }
}

#[cfg(not(unix))]
fn install_signal_handler() -> StopFlag {
    StopFlag(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)))
}
