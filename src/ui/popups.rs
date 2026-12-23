//! Overlays: signal menu, kill confirmation, renice, affinity, process detail,
//! the key-binding help and the alert list.

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Clear, List, ListItem, ListState, Paragraph, Row, Table, Wrap,
};

use crate::app::{App, SIGNAL_NAMES};
use crate::format::{compact_bytes, human_bps, human_bytes, human_duration, truncate_fit};
use crate::ui::centered_rect;

/// Adds `n/total` to a popup title when it holds more than it can show. A
/// silently-truncated list looks like the whole list.
pub fn scroll_title(base: &str, app: &App, total: usize) -> String {
    let shown = app.popup_height.max(1);
    if total <= shown {
        return base.to_string();
    }
    let first = app.popup_scroll + 1;
    let last = (app.popup_scroll + shown).min(total);
    format!("{base}{first}-{last} of {total}  [j/k] scroll ")
}

fn popup_block<'a>(app: &App, title: String, danger: bool) -> Block<'a> {
    let color = if danger { app.theme.crit } else { app.theme.accent };
    Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(color))
        .title(Span::styled(title, Style::default().fg(color).add_modifier(Modifier::BOLD)))
}

/// Frame for a popup that scrolls: records the height it got so `App` can page
/// by exactly what is on screen, and titles it with the visible range.
pub(super) fn scroll_frame(
    f: &mut Frame<'_>,
    area: Rect,
    app: &mut App,
    base: &str,
    total: usize,
    pct: (u16, u16),
) -> Rect {
    let popup = centered_rect(pct.0, pct.1, area);
    let inner = Block::default().borders(Borders::ALL).inner(popup);
    app.popup_height = inner.height.saturating_sub(1).max(1) as usize;
    let title = scroll_title(base, app, total);
    frame(f, area, app, title, false, pct)
}

fn frame(
    f: &mut Frame<'_>,
    area: Rect,
    app: &App,
    title: String,
    danger: bool,
    pct: (u16, u16),
) -> Rect {
    let popup = centered_rect(pct.0, pct.1, area);
    f.render_widget(Clear, popup);
    let b = popup_block(app, title, danger);
    let inner = b.inner(popup);
    f.render_widget(b, popup);
    inner
}

pub fn signal_menu(f: &mut Frame<'_>, area: Rect, app: &App) {
    let who = app
        .target
        .as_ref()
        .map(|t| format!("{} ({})", truncate_fit(&t.name, 24), t.pid))
        .unwrap_or_else(|| "<none>".into());
    let inner = frame(f, area, app, format!(" Signal → {who} "), false, (36, 60));

    let items: Vec<ListItem> = SIGNAL_NAMES.iter().map(|n| ListItem::new(*n)).collect();
    let list = List::new(items).highlight_style(app.theme.selection()).highlight_symbol("▶ ");
    let mut state = ListState::default();
    state.select(Some(app.signal_index));
    f.render_stateful_widget(list, inner, &mut state);
}

pub fn confirm_kill(f: &mut Frame<'_>, area: Rect, app: &App) {
    let inner = frame(f, area, app, " Confirm ".into(), true, (46, 30));
    let targets = app.action_targets();
    let sig = SIGNAL_NAMES[app.signal_index];

    // A bulk signal must say how many processes it will hit, not just the first.
    let who = match targets.len() {
        0 => "<none>".to_string(),
        1 => format!("{} (pid {})?", truncate_fit(&targets[0].name, 30), targets[0].pid),
        n => format!("{n} tagged processes?"),
    };
    let text = vec![
        Line::from(""),
        Line::from(Span::styled(
            format!("Send {sig} to"),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(who, Style::default().fg(app.theme.warn))),
        Line::from(""),
        Line::from("[y] yes    [n] no"),
    ];
    f.render_widget(Paragraph::new(text).alignment(Alignment::Center), inner);
}

fn input_popup(f: &mut Frame<'_>, area: Rect, app: &App, title: String, prompt: &str, hint: &str) {
    let inner = frame(f, area, app, title, false, (46, 30));
    let mut lines = vec![
        Line::from(""),
        Line::from(Span::styled(prompt.to_string(), Style::default().fg(app.theme.text))),
        Line::from(Span::styled(
            format!("{}\u{2588}", app.input),
            Style::default().fg(app.theme.warn).add_modifier(Modifier::BOLD),
        )),
    ];
    if let Some(err) = &app.input_error {
        lines.push(Line::from(Span::styled(err.clone(), Style::default().fg(app.theme.crit))));
    }
    lines.push(Line::from(Span::styled(hint.to_string(), Style::default().fg(app.theme.dim))));
    f.render_widget(Paragraph::new(lines).alignment(Alignment::Center), inner);
}

pub fn renice(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        format!(" Renice {} ", app.prompt_subject()),
        "New nice value (-20 … 19):",
        "[Enter] apply   [Esc] cancel",
    );
}

pub fn silence(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        " Silence ".to_string(),
        "1h for every rule, 30m <rule> for one, off [<rule>] to lift:",
        "[Enter] apply   [Esc] cancel",
    );
}

pub fn note(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        " Note ".to_string(),
        "A line for the timeline and the recording, e.g. deployed v2.3:",
        "[Enter] note   [Esc] cancel",
    );
}

pub fn seek(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        " Go to ".to_string(),
        "#frame, 5m from the start, or +30s / -2m:",
        "[Enter] go   [Esc] cancel",
    );
}

pub fn affinity(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        format!(" CPU affinity {} ", app.prompt_subject()),
        "CPU list, e.g. 0-3,8:",
        "[Enter] apply   [Esc] cancel",
    );
}

pub fn ioprio(f: &mut Frame<'_>, area: Rect, app: &App) {
    input_popup(
        f,
        area,
        app,
        format!(" IO priority {} ", app.prompt_subject()),
        "class and level, e.g. be 4, idle, rt 0:",
        "[Enter] apply   [Esc] cancel",
    );
}

/// Fixed rows the detail pane draws before the socket list. `App` needs the
/// count to know how far the pane can scroll.
pub const DETAIL_FIELDS: usize = 33;

/// The "Open files" summary line: how many descriptors, and how many of them
/// are real paths rather than pipes and anonymous inodes.
///
/// `None` is not zero. A process whose fd table belongs to another user is not
/// a process holding nothing, and saying "0" there would be a lie the rest of
/// the pane does not tell.
/// The "Environment" line: how many variables, and how many were withheld.
fn env_summary(env: Option<&[crate::metrics::procdetail::EnvVar]>) -> String {
    match env {
        // Not zero: another user's process is not a process with no
        // environment, the same distinction the open-files line draws.
        None => "not readable".into(),
        Some([]) => "-".into(),
        Some(vars) => {
            let hidden = vars.iter().filter(|v| v.hidden).count();
            let capped = if vars.len() >= crate::metrics::procdetail::MAX_ENV { "+" } else { "" };
            match hidden {
                0 => format!("{}{capped} variables", vars.len()),
                n => format!("{}{capped} variables, {n} withheld", vars.len()),
            }
        }
    }
}

fn open_files_summary(files: Option<&[crate::metrics::fds::OpenFile]>) -> String {
    match files {
        None => "not readable".into(),
        Some([]) => "-".into(),
        Some(f) => {
            let paths = f.iter().filter(|x| x.is_path()).count();
            let capped = if f.len() >= crate::metrics::fds::MAX_FILES_LISTED { "+" } else { "" };
            format!("{}{capped} ({paths} files, sockets listed below)", f.len())
        }
    }
}

/// One history row: a sparkline and the peak it is scaled against, together
/// fitting exactly `width` columns.
///
/// The peak is not decoration. A sparkline normalises to its own maximum, so
/// without it a process idling between 0.1% and 0.3% draws exactly the same
/// shape as one swinging between 10% and 90%. It is also what sizes the bar:
/// "453.8 MiB peak" is five characters longer than "88.1% peak", and a fixed
/// bar width would push one of them off the edge of the popup.
fn trend_text(samples: &[f32], width: usize, peak_label: impl Fn(f32) -> String) -> String {
    if samples.is_empty() {
        return "no history yet".into();
    }
    let peak = samples.iter().copied().fold(0.0f32, f32::max);
    let label = peak_label(peak);
    let bar = width.saturating_sub(label.chars().count() + 1).min(MAX_TREND_WIDTH);
    if bar == 0 {
        // Too narrow for a shape; the number is the half worth keeping.
        return label;
    }
    format!("{} {label}", crate::ui::procs::sparkline(samples, bar))
}

/// Longer than this and the bar is more decoration than information; the
/// series itself is only `PROC_HIST_LEN` samples anyway.
const MAX_TREND_WIDTH: usize = 96;

/// Its share of the GPU and what it holds there, where `[procs] gpu`
/// measured it for anybody.
fn gpu_detail(p: &crate::metrics::ProcRow, measured: bool) -> String {
    match (p.gpu, p.gpu_mem) {
        (None, None) if measured => "not readable (another user's process)".into(),
        (None, None) => "off ([procs] gpu)".into(),
        (busy, mem) => {
            let busy = busy.map_or("-".into(), |b| format!("{b:.1}%"));
            format!("{busy} busy, {} held", mem.map_or("-".into(), human_bytes))
        }
    }
}

/// Proportional, unique and swapped memory, where `[procs] pss` measured it.
///
/// RSS says how much is resident; this says how much of that is the
/// process's own and how much has been pushed out, which is what separates
/// "will killing this help" from "this is mostly shared libraries".
///
/// `measured` is whether *any* process in the sample carries the figure, which
/// is what tells "the option is off" from "it is on and this process cannot be
/// read" — a kernel thread maps nothing and has no `smaps_rollup`, and saying
/// `off ([procs] pss)` about one on a machine where PSS is plainly on sends
/// the reader to fix a config that is fine.
pub fn memory_detail(p: &crate::metrics::ProcRow, measured: bool) -> String {
    let Some(pss) = p.pss else {
        return match measured {
            true => "not readable (kernel thread, or another user's)".into(),
            false => "off ([procs] pss)".into(),
        };
    };
    let mut parts = vec![format!("{} pss", human_bytes(pss))];
    if let Some(uss) = p.uss {
        parts.push(format!("{} unique", human_bytes(uss)));
    }
    if let Some(shared) = p.shared_ratio() {
        parts.push(format!("{:.0}% shared", shared * 100.0));
    }
    if let Some(swap) = p.swap.filter(|s| *s > 0) {
        parts.push(format!("{} swapped", human_bytes(swap)));
    }
    parts.join(" / ")
}

/// TCP rates, where `[procs] net` measured them.
pub fn network_detail(p: &crate::metrics::ProcRow, measured: bool) -> String {
    match (p.net_rx_bps, p.net_tx_bps) {
        (Some(rx), Some(tx)) => format!("rx {}  tx {}  (TCP)", human_bps(rx), human_bps(tx)),
        _ if measured => "not measured for this process".into(),
        _ => "off ([procs] net)".into(),
    }
}

pub fn detail(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let Some(p) = app.selected_row().cloned() else { return };
    let p = &p;
    let files = app.detail_files.clone();
    let total = DETAIL_FIELDS
        + app.detail_sockets.len()
        + files.as_ref().map_or(0, Vec::len)
        + app.detail_env.as_ref().map_or(0, Vec::len)
        + app.detail_kwait.as_ref().map_or(0, |k| k.stack.frames().len());
    let title = format!(" {} (pid {}) · p profile ", truncate_fit(&p.name, 32), p.pid);
    let inner = scroll_frame(f, area, app, &title, total, (72, 70));

    let field = |k: &str, v: String| -> Row<'static> {
        let k = k.to_string();
        Row::new(vec![
            Cell::from(Span::styled(k, Style::default().fg(app.theme.dim))),
            Cell::from(Span::styled(v, Style::default().fg(app.theme.text))),
        ])
    };

    // Sockets, open files and listening ports are read from the local /proc
    // by PID, which says nothing about a host at the other end of an SSH
    // connection or about a recording taken last Tuesday. Saying so beats a
    // `-` that reads as "this process has none".
    let off_host = !app.samples_this_host();
    let elsewhere = |value: String| -> String {
        match off_host {
            true => "not on this host".to_string(),
            false => value,
        }
    };

    let kwait = app.detail_kwait.as_ref();
    let linux_only = || "Linux only".to_string();

    let listening: Vec<String> = app
        .detail_sockets
        .iter()
        .filter(|s| s.state == "LISTEN")
        .filter_map(|s| crate::metrics::sockets::port_of(&s.local).map(|p| p.to_string()))
        .collect();

    let mut rows = vec![
        field("PID", p.pid.to_string()),
        field("Parent", p.ppid.map(|v| v.to_string()).unwrap_or_else(|| "-".into())),
        field(
            "User",
            format!(
                "{} ({})",
                p.user.clone().unwrap_or_else(|| "-".into()),
                p.uid.map(|u| u.to_string()).unwrap_or_else(|| "-".into())
            ),
        ),
        field("State", p.state.to_string()),
        field(
            "CPU",
            match app.cfg.procs.cpu_scale {
                crate::config::CpuScale::Core => format!("{:.1}%", p.cpu),
                crate::config::CpuScale::Machine => {
                    format!("{:.1}% of the machine ({:.1}% of one core)", app.proc_cpu(p), p.cpu)
                }
            },
        ),
        field("Memory", format!("{} rss / {} virt", human_bytes(p.mem), human_bytes(p.virt))),
        field("Mem detail", memory_detail(p, app.snap.procs.iter().any(|r| r.pss.is_some()))),
        field("Network", network_detail(p, app.snap.procs.iter().any(|r| r.net_rx_bps.is_some()))),
        field("Threads", p.threads.map(|t| t.to_string()).unwrap_or_else(|| "-".into())),
        field("Disk", format!("R {}  W {}", human_bps(p.read_bps), human_bps(p.write_bps))),
        field("Waiting", waiting_detail(p)),
        field("GPU", gpu_detail(p, app.snap.procs.iter().any(|r| r.gpu_mem.is_some()))),
        field("Running", human_duration(p.run_time)),
        // From the row the sampler produced, not from the local host: under
        // `--remote` or `--replay` a local PID lookup described whatever
        // program here happened to hold that number.
        field("Nice", p.nice.map(|n| n.to_string()).unwrap_or_else(|| "-".into())),
        field("FDs", fd_field(p)),
        // Why the kernel picked *that* process is the most common
        // postmortem question a monitor is asked, and until now nothing on
        // any panel could answer it.
        field("OOM score", elsewhere(app.detail_oom.describe())),
        field(
            "IO prio",
            elsewhere(app.detail_ioprio.map(|p| p.to_string()).unwrap_or_else(|| "-".into())),
        ),
        // The unit and container labels are derived from this and drop
        // whatever they did not recognise; "which slice is it actually in"
        // is the question when the answer is neither.
        field("Cgroup", elsewhere(app.detail_cgroup.clone().unwrap_or_else(|| "-".into()))),
        field("Env vars", elsewhere(env_summary(app.detail_env.as_deref()))),
        field("Service", p.service.clone().unwrap_or_else(|| "-".into())),
        field(
            "Container",
            match (&p.container_name, &p.container) {
                (Some(name), Some(id)) => format!("{name} ({id})"),
                (None, Some(id)) => id.clone(),
                _ => "-".into(),
            },
        ),
        field("Exe", if p.exe.is_empty() { "-".into() } else { p.exe.clone() }),
        field("Cwd", if p.cwd.is_empty() { "-".into() } else { p.cwd.clone() }),
        field(
            "Listening",
            elsewhere(if listening.is_empty() { "-".into() } else { listening.join(", ") }),
        ),
        field("Sockets", elsewhere(app.detail_sockets.len().to_string())),
        field("Open files", elsewhere(open_files_summary(files.as_deref()))),
    ];

    // What the process has been doing, not just what it is doing. "Is this
    // leaking or is it just big" is not answerable from one sample, and
    // leaving the program to find out loses the process.
    // The key column is 10 wide with one of ratatui's column gaps after it.
    let width = inner.width.saturating_sub(11) as usize;
    let series = app.proc_series(p.pid).cloned().unwrap_or_default();
    rows.push(field("CPU trend", trend_text(&series.cpu, width, |v| format!("{v:.1}% peak"))));
    rows.push(field(
        "RSS trend",
        trend_text(&series.mem.iter().map(|m| *m as f32).collect::<Vec<_>>(), width, |v| {
            format!("{} peak", human_bytes(v as u64))
        }),
    ));
    rows.push(field(
        "IO trend",
        trend_text(&series.io, width, |v| format!("{} peak", human_bps(v as f64))),
    ));
    // WAIT% says *that* it is blocked; these say on what. A `D`-state
    // process is the classic incident question, and the answer was in
    // `/proc` all along. Last among the fields so the ones above keep their
    // place on an ordinary terminal, and directly above the stack frames
    // they introduce.
    rows.extend([
        field("Wchan", elsewhere(kwait.map_or_else(linux_only, |k| k.wchan_text()))),
        field(
            "Syscall",
            elsewhere(kwait.map_or_else(linux_only, |k| {
                k.syscall_text(|fd| {
                    let fd = u32::try_from(fd).ok()?;
                    files.as_deref()?.iter().find(|f| f.fd == fd).map(|f| f.target.clone())
                })
            })),
        ),
        field(
            "Thr waits",
            elsewhere(kwait.map_or_else(linux_only, |k| {
                k.threads_text(inner.width.saturating_sub(11) as usize)
            })),
        ),
        field("Kstack", elsewhere(kwait.map_or_else(linux_only, |k| k.stack_text()))),
    ]);
    debug_assert_eq!(rows.len(), DETAIL_FIELDS, "DETAIL_FIELDS must match what is drawn");

    // The kernel stack first among the lists: when it is there, it is what
    // the pane was opened for.
    for frame in kwait.map_or(&[][..], |k| k.stack.frames()) {
        rows.push(field("stack", frame.clone()));
    }

    // The descriptors the process is holding, after the sockets, which are
    // listed with their addresses just below. Both scroll with the fields.
    //
    // "Which log is filling the disk" and "what is this wedged process still
    // holding open" are the questions a monitor is open for, and until now
    // the answer meant leaving it for `lsof`, which loses the process.
    for file in files.as_deref().unwrap_or(&[]) {
        rows.push(field(&format!("fd {}", file.fd), file.target.clone()));
    }

    // Then the environment it was started with. Values that look like
    // credentials are withheld: a monitor is a thing people screenshot into
    // tickets and project onto a wall during an incident, and knowing a
    // variable is *set* is usually the whole question anyway.
    for var in app.detail_env.as_deref().unwrap_or(&[]) {
        let value = match var.hidden {
            true => "<hidden>",
            false => var.value.as_str(),
        };
        // Name and value together in the wide cell: the key column is ten
        // characters, which truncates `AWS_SECRET_ACCESS_KEY` to
        // `AWS_SECRE` — and the name is the half worth reading here.
        rows.push(field("env", format!("{}={}", var.name, value)));
    }

    // Open sockets follow the fields, and scroll with them.
    for sock in &app.detail_sockets {
        rows.push(field(
            &sock.protocol,
            format!(
                "{} → {}{}",
                sock.local,
                sock.remote,
                if sock.state.is_empty() { String::new() } else { format!("  {}", sock.state) }
            ),
        ));
    }

    let visible = inner.height.saturating_sub(2) as usize;
    let start = app.popup_scroll.min(rows.len().saturating_sub(1));
    let shown: Vec<Row> = rows.into_iter().skip(start).take(visible).collect();
    let table_h = shown.len() as u16;
    let widths = [Constraint::Length(10), Constraint::Min(10)];
    let table_area = Rect { height: table_h.min(inner.height), ..inner };
    f.render_widget(Table::new(shown, widths), table_area);

    if inner.height > table_h + 1 {
        let cmd_area =
            Rect { y: inner.y + table_h + 1, height: inner.height - table_h - 1, ..inner };
        let cmd = if p.cmd.is_empty() { "-" } else { &p.cmd };
        f.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled("Command", Style::default().fg(app.theme.dim))),
                Line::from(cmd.to_string()),
            ])
            .wrap(Wrap { trim: true }),
            cmd_area,
        );
    }
}

/// `p` in the detail pane: the functions the process is spending its CPU
/// time in, or how far the sampling has got.
pub fn profile(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    use crate::app::ProfileState;
    app.poll_profile();
    let total = app.popup_lines();
    let Some(run) = &app.profile else { return };
    let title = format!(
        " CPU profile · {} (pid {}) · p again · t {} ",
        truncate_fit(&run.name, 32),
        run.pid,
        if app.profile_tree { "functions" } else { "call tree" }
    );
    let message = match &run.state {
        ProfileState::Running { started, .. } => {
            let left = crate::profile::DURATION.saturating_sub(started.elapsed());
            Some(format!("sampling… {} s left", left.as_secs() + 1))
        }
        ProfileState::Failed(why) => Some(why.clone()),
        ProfileState::Done(_) => None,
    };
    let summary = match &run.state {
        ProfileState::Done(p) => {
            p.summary().into_iter().chain(p.stack_note().filter(|_| app.profile_tree)).collect()
        }
        _ => Vec::new(),
    };
    let inner = scroll_frame(f, area, app, &title, total, (84, 70));
    if let Some(message) = message {
        f.render_widget(
            Paragraph::new(message).wrap(Wrap { trim: true }).alignment(Alignment::Center),
            inner,
        );
        return;
    }
    let lines: Vec<Line> = summary
        .into_iter()
        .map(|l| Line::from(Span::styled(l, Style::default().fg(app.theme.dim))))
        .collect();
    let used = (lines.len() as u16 + 1).min(inner.height);
    f.render_widget(Paragraph::new(lines), inner);
    let list = Rect { y: inner.y + used, height: inner.height - used, ..inner };
    // What paging moves by is what the list has, not the whole popup.
    app.popup_height = list.height.saturating_sub(1).max(1) as usize;
    let Some(ProfileState::Done(p)) = app.profile.as_ref().map(|r| &r.state) else { return };
    if let (Some(stacks), true) = (&p.stacks, app.profile_tree) {
        let colour = |v: f64| match v {
            v if v >= 20.0 => app.theme.crit,
            v if v >= 5.0 => app.theme.warn,
            _ => app.theme.text,
        };
        let lines = stacks.lines(p.samples);
        let rows = lines.iter().skip(app.popup_scroll).take(app.popup_height).map(|l| {
            let own = Style::default().fg(colour(l.own_percent));
            Row::new(vec![
                Cell::from(format!("{:>5.1}", l.percent)),
                Cell::from(Span::styled(format!("{:>5.1}", l.own_percent), own)),
                Cell::from(format!("{}{}", "  ".repeat(l.depth), l.text)),
            ])
        });
        let widths = [Constraint::Length(6), Constraint::Length(5), Constraint::Min(10)];
        let header = Row::new(["Total%", "Self%", "Calls, from where each thread starts"])
            .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
        f.render_widget(Table::new(rows, widths).header(header), list);
        return;
    }
    let rows = p.functions.iter().skip(app.popup_scroll).take(app.popup_height).map(|func| {
        let color = match (func.percent, func.kernel) {
            (v, _) if v >= 20.0 => app.theme.crit,
            (v, _) if v >= 5.0 => app.theme.warn,
            _ => app.theme.text,
        };
        Row::new(vec![
            Cell::from(Span::styled(format!("{:>5.1}", func.percent), Style::default().fg(color))),
            Cell::from(Span::styled(
                truncate_fit(&func.module, 20),
                Style::default().fg(app.theme.accent),
            )),
            Cell::from(func.name().to_string()),
        ])
    });
    let widths = [Constraint::Length(5), Constraint::Length(20), Constraint::Min(10)];
    let header = Row::new(["CPU%", "Module", "Function (time in itself)"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), list);
}

/// `1024 / 1024 max (100%)`, or just the count when the limit is unreadable.
fn fd_field(p: &crate::metrics::ProcRow) -> String {
    match (p.fds, p.fd_limit) {
        (Some(n), Some(limit)) => {
            let pct = p.fd_ratio().map(|r| format!(" ({:.0}%)", r * 100.0)).unwrap_or_default();
            format!("{n} / {limit} max{pct}")
        }
        // The limit is what says whether the count matters, so a count without
        // one is reported as exactly that rather than dressed up as a ratio.
        (Some(n), None) => format!("{n} (no readable limit)"),
        _ => "-".into(),
    }
}

/// Every binding, in one place, so the help and the README cannot drift.
pub const KEYS: [(&str, &str); 56] = [
    ("q / Ctrl-C", "quit"),
    ("↑ ↓ / k j", "move selection"),
    ("PgUp PgDn", "move a page"),
    ("Home / End", "first / last process"),
    ("Enter", "process detail, or open the selected group or host"),
    ("p in detail", "profile it: which functions use its CPU (Linux)"),
    ("/", "filter (user: cpu> port: a|b (…) !neg); every host, in the fleet"),
    ("Esc", "clear the filter"),
    ("c m p n d", "sort by cpu / mem / pid / name / disk"),
    ("< >", "previous / next sort column (hosts, in the fleet)"),
    ("s", "reverse sort order (hosts, in the fleet)"),
    ("click header", "sort by that column"),
    ("T", "toggle process tree"),
    ("H", "show or hide individual threads"),
    ("G", "group by service, container or user"),
    ("W", "fleet table, with several --remote hosts"),
    ("Space", "tag a process for a bulk action"),
    ("U", "untag everything"),
    ("f", "pin a process to the top of the table"),
    ("F", "unpin everything"),
    ("z", "pause and resume sampling"),
    ("[ ]", "step a recording back or forward"),
    ("{ }", "step a recording ten frames"),
    ("( )", "previous / next alert or kernel event in a recording"),
    (":", "go to a frame or time in a recording"),
    ("1-9", "apply a saved filter"),
    ("0", "clear the filter"),
    ("y", "copy the command line to the clipboard"),
    ("L", "action log"),
    ("w", "who is talking to whom: connections by process and peer (Linux)"),
    ("D", "what crabmon itself costs: time per part of a sample"),
    ("X", "processes that exited in the last minute, by command"),
    ("Tab / S-Tab", "next / previous layout"),
    ("M", "maximise one panel, then the next; back to the layout"),
    ("%", "CPU% of one core, or of the whole machine"),
    ("v", "count virtual interfaces in the total"),
    ("g", "group or expand sensors"),
    ("C", "compact layout: auto, on, off"),
    ("b / B", "screen brighter / dimmer"),
    ("+ / -", "refresh faster / slower"),
    ("t", "signal menu (Unix)"),
    ("r", "renice (Unix)"),
    ("A", "CPU affinity (Linux)"),
    ("I", "IO priority / ionice (Linux)"),
    ("P", "export a snapshot"),
    ("u", "a systemd unit: state, journal, restart, reset-failed"),
    ("!", "active alerts"),
    ("E", "events timeline: alerts, kernel, units, disks, hosts, actions"),
    ("N", "note: pin a line of text to this moment, for the record"),
    ("S", "silence alert rules for a while (also in the ! popup)"),
    ("o / O", "fold / unfold a subtree (tree view)"),
    ("Ctrl-R", "reload the config file"),
    ("?", "this help"),
    ("mouse wheel", "scroll the process list"),
    ("mouse click", "select a process"),
    ("j k in a popup", "scroll it; / searches, ⏎ goes to it"),
];

/// The help's lines: the built-in keys, then whatever `[keys]` changed, so
/// a remapped key is never one the help describes wrongly with nothing
/// saying so.
pub fn help_lines(app: &App) -> Vec<(String, String)> {
    // First, not after the fifty built-in keys: a remap changes what the
    // list below means, and on a real screen the end of the list is a
    // page or two of scrolling away. Found on a VPS, where `x` opened the
    // help and nothing on its first page said why.
    let mut out = Vec::new();
    let remaps = crate::keys::KeyMap::describe(&app.cfg.keys);
    if !remaps.is_empty() {
        out.push(("[keys]".to_string(), "remapped in the config".to_string()));
        out.extend(remaps);
        out.push((String::new(), String::new()));
    }
    out.extend(KEYS.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    out
}

pub fn help(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let lines = help_lines(app);
    let inner = scroll_frame(f, area, app, " Keys ", lines.len(), (64, 80));
    let rows =
        lines.into_iter().skip(app.popup_scroll).take(inner.height as usize).map(|(k, v)| {
            Row::new(vec![
                Cell::from(Span::styled(
                    k,
                    Style::default().fg(app.theme.accent).add_modifier(Modifier::BOLD),
                )),
                Cell::from(Span::styled(v, Style::default().fg(app.theme.text))),
            ])
        });
    let widths = [Constraint::Length(14), Constraint::Min(20)];
    f.render_widget(Table::new(rows, widths), inner);
}

pub fn alerts(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    use crate::app::AlertRow;
    let total = app.visible_alert_rows().len();
    let mut base = " Alerts · S to silence · / search · f firing · ⏎ processes ".to_string();
    base.push_str(&search_note(app));
    if app.alerts_firing_only {
        base.push_str("· firing only ");
    }
    let inner = scroll_frame(f, area, app, &base, total, (72, 60));
    if app.alerts.rules.is_empty() {
        f.render_widget(
            Paragraph::new("no alert rules configured\n\nAdd [[alert]] blocks to the config file.")
                .alignment(Alignment::Center),
            inner,
        );
        return;
    }
    let active: Vec<&str> = app.active_alerts.iter().map(|a| a.name.as_str()).collect();
    let visible = app.visible_alert_rows();
    if visible.is_empty() {
        f.render_widget(
            Paragraph::new(
                "nothing matches\n\n/ to search again, Esc to clear it, f for all rules",
            )
            .alignment(Alignment::Center),
            inner,
        );
        return;
    }
    let rows: Vec<Row> = visible
        .iter()
        .enumerate()
        .skip(app.popup_scroll)
        .take(inner.height.saturating_sub(1) as usize)
        .map(|(n, row)| {
            let row = match row {
                AlertRow::Rule(r) => {
                    let firing = active.contains(&r.name.as_str());
                    let muted = app.alerts.silence_note(&r.name, &app.snap).is_some();
                    let style = match (firing, muted) {
                        (true, false) => Style::default()
                            .fg(super::header::severity_colour(app, r.severity))
                            .add_modifier(Modifier::BOLD),
                        (true, true) => Style::default().fg(app.theme.dim),
                        _ => Style::default().fg(app.theme.dim),
                    };
                    Row::new(vec![
                        Cell::from(Span::styled(r.name.clone(), style)),
                        Cell::from(format!("{:?}", r.kind).to_lowercase()),
                        Cell::from(threshold_text(r.threshold)),
                        Cell::from(format!("{}s", r.for_secs)),
                        // Which ones, for a rule that keeps them apart.
                        Cell::from(if r.each && firing {
                            app.active_alerts
                                .iter()
                                .filter(|a| a.name == r.name)
                                .map(|a| a.subject.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        } else if r.each {
                            "each".to_string()
                        } else if r.target.is_empty() {
                            "any".to_string()
                        } else {
                            r.target.clone()
                        }),
                        Cell::from(match (firing, muted) {
                            (true, false) => "FIRING",
                            (true, true) => "MUTED",
                            (false, true) => "muted",
                            (false, false) => "ok",
                        }),
                    ])
                }
                // What happened, newest first. A rule list alone cannot tell
                // you an alert fired at 03:12 and cleared at 03:14 — which is
                // the question you have the morning after.
                AlertRow::History(e) => {
                    // Inside a silence nobody was paged for it, and the log
                    // says so.
                    let (label, style) = match (e.fired, e.silenced) {
                        (true, false) => ("FIRED", Style::default().fg(app.theme.crit)),
                        (true, true) => ("FIRED·m", Style::default().fg(app.theme.warn)),
                        (false, false) => ("cleared", Style::default().fg(app.theme.ok)),
                        (false, true) => ("clear·m", Style::default().fg(app.theme.dim)),
                    };
                    Row::new(vec![
                        Cell::from(Span::styled(
                            format!("{}{}", e.name, e.subject),
                            Style::default().fg(app.theme.text),
                        )),
                        Cell::from(Span::styled(label, style)),
                        Cell::from(format!("{:.1}", e.value)),
                        Cell::from(""),
                        Cell::from(relative_time(&e.at_unix.to_string())),
                        Cell::from(""),
                    ])
                }
                // What delivering them said, newest first: a notification
                // that did not arrive is the one thing about an alert you
                // most need to know, and it happens exactly while the alert
                // holds the status line.
                AlertRow::Note(at, note) => {
                    let failed = note.contains("failed") || note.contains("killed");
                    let style = if failed {
                        Style::default().fg(app.theme.warn)
                    } else {
                        Style::default().fg(app.theme.dim)
                    };
                    Row::new(vec![
                        Cell::from(Span::styled(note.to_string(), style)),
                        Cell::from("note"),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(relative_time(&at.to_string())),
                        Cell::from(""),
                    ])
                }
            };
            match n == app.popup_cursor {
                true => row.style(app.theme.selection()),
                false => row,
            }
        })
        .collect();

    let widths = [
        Constraint::Min(10),
        Constraint::Length(8),
        Constraint::Length(7),
        Constraint::Length(6),
        Constraint::Length(12),
        Constraint::Length(7),
    ];
    let header = Row::new(["Rule", "Kind", "Over", "For", "Target/When", "State"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), inner);
}

/// A rule's threshold as it was written: `90`, `0.25`, `2.5`. Rounded to a
/// whole number it said a `vm:majfault>0.5` rule fired over `0`.
pub fn threshold_text(v: f64) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.to_string() }
}

/// The search a navigable popup has, for its title: `· /oom▏ ` while it is
/// being typed, `· /oom ` once it is set.
fn search_note(app: &App) -> String {
    match (app.popup_typing, app.popup_query.is_empty()) {
        (true, _) => format!("· /{}▏ ", app.popup_query),
        (false, false) => format!("· /{} ", app.popup_query),
        (false, true) => String::new(),
    }
}

/// Rows above the journal in the unit popup: state, detail, restarts, and
/// the journal's heading with a blank line before it.
pub const UNIT_FIELDS: usize = 5;

/// A systemd unit: what systemd says about it, its last journal lines, and
/// what can be done — the half of a crash loop the grouped view cannot show,
/// which is *why*.
pub fn unit(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    use crate::metrics::units::{UnitState, UnitVerb};
    let total = UNIT_FIELDS + app.unit_log.len();
    let scope = if app.unit_user { " (user)" } else { "" };
    let title = format!(" {}{scope} ", app.unit_name);
    let inner = scroll_frame(f, area, app, &title, total, (84, 70));
    let health =
        app.snap.units.iter().find(|u| u.name == app.unit_name && u.user == app.unit_user).cloned();
    let label = |s: &str| Span::styled(format!("{s:<10}"), Style::default().fg(app.theme.dim));

    let mut lines: Vec<Line> = Vec::new();
    match &health {
        Some(u) => {
            let colour = match u.state {
                UnitState::Ok => app.theme.ok,
                UnitState::Restarting => app.theme.warn,
                UnitState::CrashLoop | UnitState::Failed => app.theme.crit,
            };
            lines.push(Line::from(vec![
                label("state"),
                Span::styled(u.summary(), Style::default().fg(colour).add_modifier(Modifier::BOLD)),
            ]));
            let exit = u.exit_status.map(|c| format!(" · exit status {c}")).unwrap_or_default();
            lines.push(Line::from(vec![
                label("systemd"),
                Span::raw(format!("{} ({}) · result {}{exit}", u.active, u.sub, u.result)),
            ]));
            let window = if u.window_secs == 0 { 600 } else { u.window_secs };
            lines.push(Line::from(vec![
                label("restarts"),
                Span::raw(format!(
                    "{} since it was last started by hand, {} in the last {}m",
                    u.restarts,
                    u.recent_restarts,
                    (window / 60).max(1)
                )),
            ]));
        }
        None => {
            // Healthy units are not carried in the snapshot, and units are
            // not read at all where systemd cannot be.
            let why = app
                .snap
                .units_unreadable
                .clone()
                .unwrap_or_else(|| "no failures or restarts to report".into());
            lines.push(Line::from(vec![label("state"), Span::raw(why)]));
            lines.push(Line::from(""));
            lines.push(Line::from(""));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        match app.unit_log.is_empty() {
            false => "Recent journal".to_string(),
            true if app.samples_this_host() => {
                "Recent journal: nothing readable (journalctl needs root or the systemd-journal group)"
                    .to_string()
            }
            true => "Recent journal: only carried for units in trouble on another machine".to_string(),
        },
        Style::default().fg(app.theme.title).add_modifier(Modifier::BOLD),
    )));
    for l in &app.unit_log {
        lines.push(Line::from(Span::styled(l.clone(), Style::default().fg(app.theme.text))));
    }

    let body_h = inner.height.saturating_sub(1) as usize;
    let shown: Vec<Line> = lines.into_iter().skip(app.popup_scroll).take(body_h).collect();
    let body = Rect { height: inner.height.saturating_sub(1), ..inner };
    f.render_widget(Paragraph::new(shown), body);

    let footer = Rect { y: inner.y + inner.height.saturating_sub(1), height: 1, ..inner };
    let hint = match app.unit_confirm {
        Some(verb) => Span::styled(
            format!(
                "systemctl {}{} {}?  [y] yes   [n] no",
                if app.unit_user { "--user " } else { "" },
                verb.name(),
                app.unit_name
            ),
            Style::default().fg(app.theme.sel_fg).bg(match verb {
                UnitVerb::Restart => app.theme.warn,
                UnitVerb::ResetFailed => app.theme.accent,
            }),
        ),
        None if app.samples_this_host() => Span::styled(
            "[r] restart   [x] reset-failed   [l] reload journal   [j/k] scroll   [Esc] close",
            Style::default().fg(app.theme.dim),
        ),
        None => Span::styled(
            "read-only: not this machine's unit   [j/k] scroll   [Esc] close",
            Style::default().fg(app.theme.dim),
        ),
    };
    f.render_widget(Paragraph::new(Line::from(hint)), footer);
}

/// The local record of every process change and unit restart crabmon made.
/// The events timeline, newest first.
pub fn events(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    use crate::events::{Level, ago, clock};
    let total = app.visible_events().len();
    let mut base =
        " Events · newest first · UTC · / search · s source · w level · ⏎ go to ".to_string();
    base.push_str(&search_note(app));
    if let Some(source) = app.event_source {
        base.push_str(&format!("· {} only ", source.label()));
    }
    match app.event_level {
        Level::Warn => base.push_str("· warn+ "),
        Level::Crit => base.push_str("· crit "),
        _ => {}
    }
    let inner = scroll_frame(f, area, app, &base, total, (84, 70));
    if app.events.is_empty() {
        f.render_widget(
            Paragraph::new(
                "nothing has happened yet\n\nAlerts, kernel events, unit and disk changes,\n\
                 hosts coming and going and actions taken are listed here.",
            )
            .alignment(Alignment::Center),
            inner,
        );
        return;
    }
    let now = app.snap.taken_at_unix;
    let fleet = !app.fleet().is_empty();
    let visible = app.visible_events();
    // The date too, once the list goes back further than a time of day says.
    let dated = visible.last().is_some_and(|e| now.saturating_sub(e.at_unix) >= 86_400);
    let when = |at: u64| match dated {
        true => crate::incident::stamp(at)[5..19].to_string(),
        false => clock(at),
    };
    if visible.is_empty() {
        f.render_widget(
            Paragraph::new("nothing matches\n\n/ to search again, Esc to clear it")
                .alignment(Alignment::Center),
            inner,
        );
        return;
    }
    let rows: Vec<Row> = visible
        .iter()
        .enumerate()
        .skip(app.popup_scroll)
        .take(inner.height.saturating_sub(1) as usize)
        .map(|(n, e)| {
            let color = match e.level {
                Level::Ok => app.theme.ok,
                Level::Info => app.theme.text,
                Level::Warn => app.theme.warn,
                Level::Crit => app.theme.crit,
            };
            let mut cells = vec![
                Cell::from(Span::styled(when(e.at_unix), Style::default().fg(app.theme.dim))),
                Cell::from(Span::styled(ago(e.at_unix, now), Style::default().fg(app.theme.dim))),
            ];
            if fleet {
                cells.push(Cell::from(truncate_fit(&e.host, 14)));
            }
            cells.push(Cell::from(Span::styled(
                e.source.label(),
                Style::default().fg(app.theme.accent),
            )));
            cells.push(Cell::from(Span::styled(e.text.clone(), Style::default().fg(color))));
            let row = Row::new(cells);
            match n == app.popup_cursor {
                true => row.style(app.theme.selection()),
                false => row,
            }
        })
        .collect();
    let mut widths = vec![Constraint::Length(if dated { 14 } else { 8 }), Constraint::Length(4)];
    let mut names = vec!["When", "Ago"];
    if fleet {
        widths.push(Constraint::Length(14));
        names.push("Host");
    }
    widths.extend([Constraint::Length(7), Constraint::Min(10)]);
    names.extend(["Source", "Event"]);
    let header =
        Row::new(names).style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), inner);
}

pub fn audit_log(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let total = app.audit_entries.len();
    let inner = scroll_frame(f, area, app, " Action log ", total, (76, 70));
    if app.audit_entries.is_empty() {
        let msg = match &app.audit_path {
            Some(p) => format!("no actions recorded yet\n\n{}", p.display()),
            None => "the action log is disabled in the config".to_string(),
        };
        f.render_widget(Paragraph::new(msg).alignment(Alignment::Center), inner);
        return;
    }
    let rows = app
        .audit_entries
        .iter()
        .skip(app.popup_scroll)
        .take(inner.height.saturating_sub(1) as usize)
        .map(|line| {
            let mut fields = line.split('\t');
            let when = fields.next().unwrap_or("");
            let action = fields.next().unwrap_or("");
            let pid = fields.next().unwrap_or("").trim_start_matches("pid=");
            let name = fields.next().unwrap_or("").trim_start_matches("name=");
            let outcome = fields.next().unwrap_or("");
            let style = if outcome.starts_with("failed") {
                Style::default().fg(app.theme.crit)
            } else {
                Style::default().fg(app.theme.text)
            };
            Row::new(vec![
                Cell::from(Span::styled(relative_time(when), Style::default().fg(app.theme.dim))),
                Cell::from(Span::styled(action.to_string(), Style::default().fg(app.theme.accent))),
                Cell::from(pid.to_string()),
                Cell::from(truncate_fit(name, 20)),
                Cell::from(Span::styled(outcome.to_string(), style)),
            ])
        });
    let widths = [
        Constraint::Length(10),
        Constraint::Length(18),
        Constraint::Length(8),
        Constraint::Length(20),
        Constraint::Min(6),
    ];
    let header = Row::new(["When", "Action", "PID", "Name", "Result"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), inner);
}

/// `/` in the fleet table: processes on every host.
pub fn fleet_search(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let found = app.fleet_found();
    let hits = found.as_ref().map_or(0, |found| found.hits.len());
    let mut base = " Processes on every host ".to_string();
    base.push_str(&search_note(app));
    base.push_str(if app.popup_typing { "· ⏎ ask " } else { "· / again · ⏎ go to " });
    let inner = scroll_frame(f, area, app, &base, hits, (90, 70));
    let message = |f: &mut Frame<'_>, text: String| {
        f.render_widget(Paragraph::new(text).alignment(Alignment::Center), inner)
    };
    let found = match found {
        Ok(found) => found,
        Err(why) => return message(f, why),
    };
    if app.popup_typing || app.popup_query.trim().is_empty() {
        let hint = "a filter, as / takes in the process table\n\nname:postgres mem>1G";
        return message(f, hint.into());
    }
    // Who has not answered is part of the answer: without it no matches would
    // read as no such process anywhere.
    let mut notes = Vec::new();
    if !found.silent.is_empty() {
        notes.push(format!("not answered: {}", found.silent.join(", ")));
    }
    if found.left_out > 0 {
        notes.push(format!("{} more matches not shown", found.left_out));
    }
    let foot = notes.len().min(inner.height as usize) as u16;
    let rows_area = Rect { height: inner.height - foot, ..inner };
    app.popup_height = app.popup_height.saturating_sub(foot as usize).max(1);
    for (i, note) in notes.iter().take(foot as usize).enumerate() {
        let at = Rect { y: rows_area.bottom() + i as u16, height: 1, ..inner };
        let warn = Style::default().fg(app.theme.warn);
        f.render_widget(Paragraph::new(note.as_str()).style(warn), at);
    }
    if found.hits.is_empty() {
        let text =
            if found.silent.is_empty() { "no matches on any host" } else { "no matches yet" };
        f.render_widget(Paragraph::new(text).alignment(Alignment::Center), rows_area);
        return;
    }
    let shown = found.hits.iter().enumerate().skip(app.popup_scroll).take(app.popup_height);
    let rows = shown.map(|(i, hit)| {
        let p = &hit.process;
        let row = Row::new(vec![
            Cell::from(Span::styled(
                truncate_fit(&hit.target, 20),
                Style::default().fg(app.theme.accent),
            )),
            Cell::from(format!("{:>7}", p.pid)),
            Cell::from(truncate_fit(p.user.as_deref().unwrap_or("-"), 10)),
            Cell::from(format!("{:>5.1}", p.cpu)),
            Cell::from(format!("{:>9}", crate::format::human_bytes(p.mem))),
            Cell::from(p.name.clone()),
            Cell::from(p.cmd.clone()),
        ]);
        match i == app.popup_cursor {
            true => row.style(app.theme.selection()),
            false => row,
        }
    });
    let widths = [
        Constraint::Length(20),
        Constraint::Length(7),
        Constraint::Length(10),
        Constraint::Length(5),
        Constraint::Length(9),
        Constraint::Length(18),
        Constraint::Min(10),
    ];
    let header = Row::new(["Host", "    PID", "User", " CPU%", "      RSS", "Name", "Command"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), rows_area);
}

/// `w`: the machine's connections, by process and peer.
pub fn connections(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let latest = app.connections.as_ref().and_then(|w| w.latest());
    let peers = app.visible_peers();
    let mut base = " Connections · / search · ⏎ go to process ".to_string();
    base.push_str(&search_note(app));
    if let Some(Ok(c)) = &latest {
        base.push_str(&format!("· {} sockets ", c.sockets));
        if c.unowned > 0 {
            base.push_str(&format!("· {} of other users ", c.unowned));
        }
    }
    let inner = scroll_frame(f, area, app, &base, peers.len(), (90, 70));
    let message = match &latest {
        None => Some("looking…".to_string()),
        Some(Err(why)) => Some(why.clone()),
        Some(Ok(_)) if peers.is_empty() => Some("no connections match".into()),
        Some(Ok(_)) => None,
    };
    if let Some(message) = message {
        f.render_widget(Paragraph::new(message).alignment(Alignment::Center), inner);
        return;
    }
    let rate = |v: Option<f64>| v.map_or_else(|| "-".into(), crate::format::human_bps);
    let rows =
        peers.iter().enumerate().skip(app.popup_scroll).take(app.popup_height).map(|(i, p)| {
            let ordinary = p.states.keys().all(|s| s == "established");
            let state = Style::default().fg(if ordinary { app.theme.dim } else { app.theme.warn });
            let row = Row::new(vec![
                Cell::from(Span::styled(
                    truncate_fit(p.process_name(), 18),
                    Style::default().fg(app.theme.accent),
                )),
                Cell::from(p.protocol),
                Cell::from(p.peer()),
                Cell::from(format!("{:>5}", p.count)),
                Cell::from(rate(p.rx_bps)),
                Cell::from(rate(p.tx_bps)),
                Cell::from(p.rtt_ms.map_or_else(|| "-".into(), |ms| format!("{ms:.1} ms"))),
                Cell::from(Span::styled(p.state_text(), state)),
            ]);
            match i == app.popup_cursor {
                true => row.style(app.theme.selection()),
                false => row,
            }
        });
    let widths = [
        Constraint::Length(18),
        Constraint::Length(4),
        Constraint::Min(24),
        Constraint::Length(5),
        Constraint::Length(12),
        Constraint::Length(12),
        Constraint::Length(10),
        Constraint::Length(28),
    ];
    let header = Row::new(["Process", "", "Peer", "Count", "↓", "↑", "Slowest", "State"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), inner);
}

/// `X`: what exited over the last minute, by command. The rows a sampled
/// table never has: a process that lived 30 ms between two samples.
pub fn exits(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let total = app.snap.exits.as_ref().map_or(0, |e| e.groups.len());
    let title = match &app.snap.exits {
        Some(e) => format!(" Exited processes, last {:.0}s ", e.window_secs),
        None => " Exited processes ".to_string(),
    };
    let inner = scroll_frame(f, area, app, &title, total, (90, 70));
    let Some(e) = app.snap.exits.clone() else {
        let why = app
            .snap
            .exits_unavailable
            .clone()
            .unwrap_or_else(|| "not reported by this source".to_string());
        let msg = format!(
            "exits are not being counted: {why}\n\nthe header's spawning rate, when shown, is the kernel's fork count"
        );
        f.render_widget(
            Paragraph::new(msg).alignment(Alignment::Center).wrap(Wrap { trim: true }),
            inner,
        );
        return;
    };
    let [summary, table] =
        ratatui::layout::Layout::vertical([Constraint::Length(2), Constraint::Min(1)]).areas(inner);
    let mut line = vec![
        Span::styled(format!("{} exited", e.exited), Style::default().fg(app.theme.text)),
        Span::styled(format!(" ({:.1}/s now)", e.exited_ps), Style::default().fg(app.theme.dim)),
        Span::styled(
            format!(", {} lived under 1s", e.short_lived),
            Style::default().fg(app.theme.text),
        ),
        Span::styled(
            format!(", {} failed", e.failed),
            Style::default().fg(if e.failed > 0 { app.theme.warn } else { app.theme.text }),
        ),
        Span::styled(
            format!(", {} CPU", cpu_text(e.cpu_secs)),
            Style::default().fg(app.theme.text),
        ),
    ];
    if e.overflows > 0 {
        line.push(Span::styled(
            format!("  undercounted: {} bursts too fast to read", e.overflows),
            Style::default().fg(app.theme.warn),
        ));
    }
    f.render_widget(Paragraph::new(Line::from(line)), summary);
    // The table area is one row shorter than the frame's, for the summary.
    app.popup_height = table.height.saturating_sub(1).max(1) as usize;
    if e.groups.is_empty() {
        f.render_widget(Paragraph::new("nothing has exited").alignment(Alignment::Center), table);
        return;
    }
    let rows = e.groups.iter().skip(app.popup_scroll).take(table.height as usize).map(|g| {
        let parent = match (g.parent_pid, g.parent_name.is_empty()) {
            (Some(pid), false) => format!("{} ({pid})", g.parent_name),
            (Some(pid), true) => format!("{pid}, gone"),
            (None, _) => String::new(),
        };
        let failed = match g.last_failure {
            Some(status) if g.failed > 0 => {
                format!("{} ({})", g.failed, crate::metrics::exits::status_text(status))
            }
            _ => "0".to_string(),
        };
        Row::new(vec![
            Cell::from(Span::styled(
                truncate_fit(&g.name, 18),
                Style::default().fg(app.theme.accent),
            )),
            Cell::from(g.exited.to_string()),
            Cell::from(g.short_lived.to_string()),
            Cell::from(Span::styled(
                failed,
                Style::default().fg(if g.failed > 0 { app.theme.warn } else { app.theme.text }),
            )),
            Cell::from(cpu_text(g.cpu_secs)),
            Cell::from(life_text(g.mean_life_secs)),
            Cell::from(Span::styled(truncate_fit(&parent, 28), Style::default().fg(app.theme.dim))),
        ])
    });
    let widths = [
        Constraint::Length(18),
        Constraint::Length(7),
        Constraint::Length(6),
        Constraint::Length(16),
        Constraint::Length(8),
        Constraint::Length(9),
        Constraint::Min(10),
    ];
    let header = Row::new(["Command", "Exits", "<1s", "Failed", "CPU", "Avg life", "Started by"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), table);
}

/// `41.2s`, `850ms`, `12m`: CPU time at a precision worth reading.
pub fn cpu_text(secs: f64) -> String {
    match secs {
        s if s < 1.0 => format!("{:.0}ms", s * 1000.0),
        s if s < 600.0 => format!("{s:.1}s"),
        s => human_duration(s as u64),
    }
}

/// `12ms`, `3.4s`, `2h 5m`: how long a process lived.
pub fn life_text(secs: f64) -> String {
    match secs {
        s if s < 1.0 => format!("{:.0}ms", s * 1000.0),
        s if s < 60.0 => format!("{s:.1}s"),
        s => human_duration(s as u64),
    }
}

/// "3m ago" from a unix timestamp string; the raw value if it will not parse.
pub fn relative_time(unix: &str) -> String {
    let Ok(then) = unix.parse::<u64>() else { return unix.to_string() };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let ago = now.saturating_sub(then);
    match ago {
        0..=59 => format!("{ago}s ago"),
        60..=3599 => format!("{}m ago", ago / 60),
        3600..=86_399 => format!("{}h ago", ago / 3600),
        _ => format!("{}d ago", ago / 86_400),
    }
}

/// Time queued for a CPU and blocked on disk, each where it was measured,
/// and what to switch on where it was not.
fn waiting_detail(p: &crate::metrics::ProcRow) -> String {
    let cpu = match p.cpu_wait {
        Some(v) => format!("{v:.1}% for a CPU"),
        None => "CPU queue not measured ([procs] wait)".into(),
    };
    let io = match p.io_wait {
        Some(v) => format!("{v:.1}% on disk"),
        None => "disk not measured (kernel.task_delayacct)".into(),
    };
    format!("{cpu} · {io}")
}

/// Used by the detail popup's memory line and by tests.
pub fn short_mem(bytes: u64) -> String {
    compact_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_help_lists_every_interactive_key() {
        // Guards against a binding being added to `app.rs` and never documented.
        for needle in ["quit", "filter", "signal", "renice", "affinity", "tree", "layout", "export"]
        {
            assert!(
                KEYS.iter().any(|(_, v)| v.contains(needle)),
                "no help entry mentions {needle}"
            );
        }
    }

    #[test]
    fn help_entries_are_short_enough_for_the_popup() {
        for (k, _) in KEYS {
            assert!(k.len() <= 14, "key column overflows: {k}");
        }
    }

    #[test]
    fn short_mem_is_compact() {
        assert_eq!(short_mem(475_815_936), "454M");
    }

    fn app_with_popup(height: usize, scroll: usize) -> App {
        let mut app = App::new(
            crate::Config::default(),
            Box::new(crate::record::ReplaySource::from_frames(
                vec![crate::metrics::Snapshot::default()],
                "t",
            )),
        );
        app.popup_height = height;
        app.popup_scroll = scroll;
        app
    }

    /// A popup that fits says nothing; one that does not tells you where in it
    /// you are, because the border is the only place there is room to say so.
    #[test]
    fn a_popup_title_only_advertises_scrolling_when_there_is_something_to_scroll() {
        let app = app_with_popup(20, 0);
        assert_eq!(scroll_title(" Help ", &app, 20), " Help ", "exactly fits");
        assert_eq!(scroll_title(" Help ", &app, 3), " Help ", "shorter than the popup");

        let app = app_with_popup(10, 0);
        assert_eq!(scroll_title(" Help ", &app, 42), " Help 1-10 of 42  [j/k] scroll ");
    }

    #[test]
    fn the_visible_range_follows_the_scroll_and_stops_at_the_last_row() {
        let app = app_with_popup(10, 5);
        assert!(scroll_title(" Help ", &app, 42).contains("6-15 of 42"));

        // Scrolled to the end: the window would run past the last row, and a
        // title reading "38-47 of 42" is how that used to look.
        let app = app_with_popup(10, 37);
        assert!(scroll_title(" Help ", &app, 42).contains("38-42 of 42"));

        // A popup drawn before it has ever been given a height must not divide
        // the list into zero-row pages.
        let app = app_with_popup(0, 0);
        assert!(scroll_title(" Help ", &app, 42).contains("1-1 of 42"));
    }

    /// The audit log stores unix seconds; the viewer shows an age, because
    /// "3m ago" answers "did I do that just now?" and a timestamp does not.
    #[test]
    fn audit_timestamps_are_shown_as_an_age() {
        let now =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let ago = |secs: u64| relative_time(&(now - secs).to_string());

        assert_eq!(ago(0), "0s ago");
        assert_eq!(ago(45), "45s ago");
        assert_eq!(ago(60), "1m ago");
        assert_eq!(ago(59 * 60), "59m ago");
        assert_eq!(ago(3600), "1h ago");
        assert_eq!(ago(25 * 3600), "1d ago");
        assert_eq!(ago(400 * 86_400), "400d ago");
    }

    #[test]
    fn an_unparsable_timestamp_is_shown_as_written_rather_than_as_the_epoch() {
        // Old logs, a hand-edited file, or a line from some other tool.
        assert_eq!(relative_time("not-a-time"), "not-a-time");
        assert_eq!(relative_time(""), "");
        // A clock that has gone backwards must not underflow into 584 billion years.
        assert_eq!(relative_time("99999999999"), "0s ago");
    }

    #[test]
    fn the_detail_says_off_only_when_nothing_was_measured_anywhere() {
        let unread = crate::metrics::ProcRow::default();
        // Nothing in the sample has the figure: the option is off.
        assert!(memory_detail(&unread, false).contains("[procs] pss"));
        assert!(network_detail(&unread, false).contains("[procs] net"));
        // Others have it: this one cannot be read, and the config is fine. A
        // kernel thread has no smaps_rollup, and "off" would send the reader
        // to fix an option that is on.
        assert!(!memory_detail(&unread, true).contains("[procs]"));
        assert!(!network_detail(&unread, true).contains("[procs]"));

        let read = crate::metrics::ProcRow {
            pss: Some(10 << 20),
            uss: Some(4 << 20),
            mem: 16 << 20,
            swap: Some(2 << 20),
            net_rx_bps: Some(2048.0),
            net_tx_bps: Some(0.0),
            ..Default::default()
        };
        let m = memory_detail(&read, true);
        assert!(
            m.contains("pss")
                && m.contains("unique")
                && m.contains("shared")
                && m.contains("swapped"),
            "{m}"
        );
        assert!(
            network_detail(&read, true).contains("rx 2.0 KiB/s"),
            "{}",
            network_detail(&read, true)
        );
    }
}
