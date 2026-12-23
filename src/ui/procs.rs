//! The process table: adaptive columns, tree view, and click-to-sort headers.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Row, Table, TableState};

use crate::app::{App, Mode};
use crate::format::{compact_bytes, compact_duration, truncate_fit};
use crate::metrics::ProcRow;
use crate::sort::SortBy;
use crate::ui::block;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Col {
    /// Stable name, used both by `[procs] columns` and to decide what the cell
    /// renders. Dispatching on the sort key instead meant TREND and PORTS — which
    /// have no sort key of their own — had to be recognised by their title.
    pub id: &'static str,
    pub key: SortBy,
    pub title: &'static str,
    /// Fixed width; the name column flexes and is stored as 0.
    pub width: u16,
    /// Whether clicking the header re-sorts. PORTS has no ordering worth having.
    pub sortable: bool,
}

const fn col(id: &'static str, key: SortBy, title: &'static str, width: u16) -> Col {
    Col { id, key, title, width, sortable: true }
}

/// Pin and tag markers, so a marked row is recognisable without colour.
const MARK: Col = Col { id: "mark", key: SortBy::Pid, title: " ", width: 1, sortable: false };
const PID: Col = col("pid", SortBy::Pid, "PID", 7);
const USER: Col = col("user", SortBy::User, "USER", 9);
const STATE: Col = col("state", SortBy::State, "S", 1);
const CPU: Col = col("cpu", SortBy::Cpu, "CPU%", 6);
const MEM: Col = col("mem", SortBy::Mem, "MEM", 7);
const VIRT: Col = col("virt", SortBy::Virt, "VIRT", 7);
const THR: Col = col("thr", SortBy::Threads, "THR", 4);
const NI: Col = col("ni", SortBy::Nice, "NI", 3);
/// Descriptors against the process's own limit. Like PORTS it is off the
/// automatic list, because without `[procs] fds` every row would read `-`.
const FD: Col = col("fd", SortBy::Fds, "FD", 6);
/// Not sortable in its own right; it visualises the CPU column.
const SPARK: Col = col("trend", SortBy::Cpu, "TREND", 8);
const DISK: Col = col("disk", SortBy::Disk, "DISK", 9);
const TIME: Col = col("time", SortBy::Time, "TIME", 9);
/// Listening ports, looked up only for the rows on screen. Off the automatic
/// list because it walks an fd table per row; add it via `[procs] columns`.
const PORTS: Col =
    Col { id: "ports", key: SortBy::Pid, title: "PORTS", width: 11, sortable: false };
/// Proportional set size. Off the automatic list like FD: without
/// `[procs] pss` every row would read `-`.
const PSS: Col = col("pss", SortBy::Pss, "PSS", 7);
/// Resident-memory growth over the window the detail pane charts. Off the
/// automatic list because it is blank until a process has been watched long
/// enough to have a history.
const GROWTH: Col = col("growth", SortBy::Growth, "GROWTH", 8);
/// Major page faults per second. Free — it comes out of a read the sampler
/// makes anyway — but off the automatic list because it is blank on most
/// machines most of the time; name it in `[procs] columns` or sort by it.
const MAJFLT: Col = col("majflt", SortBy::MajFlt, "MAJFLT", 6);
/// Memory pushed to swap. Off the automatic list like PSS, whose read it
/// shares: it joins the table when `[procs] pss` has measured it.
const SWAP: Col = col("swap", SortBy::Swap, "SWAP", 6);
/// TCP bytes per second, both directions. Off the automatic list until
/// `[procs] net` has measured it.
const NET: Col = col("net", SortBy::Net, "NET/s", 7);
/// Time queued for a CPU. Joins the table when `[procs] wait` measured it.
const WAIT: Col = col("wait", SortBy::Wait, "WAIT%", 6);
/// Time blocked on disk. Joins the table when delay accounting measured it.
const IOWAIT: Col = col("iowait", SortBy::IoWait, "IOW%", 6);
/// Share of a GPU and GPU memory. They join the table when `[procs] gpu`
/// measured them.
const GPU: Col = col("gpu", SortBy::Gpu, "GPU%", 6);
const GPUMEM: Col = col("gpumem", SortBy::GpuMem, "GPUMEM", 6);
const NAME: Col = col("name", SortBy::Name, "COMMAND", 0);

/// Every column `[procs] columns` can name.
pub const ALL_COLUMNS: [Col; 24] = [
    MARK, PID, USER, STATE, CPU, SPARK, WAIT, IOWAIT, GPU, GPUMEM, MEM, PSS, SWAP, GROWTH, MAJFLT,
    NET, VIRT, THR, NI, FD, DISK, TIME, PORTS, NAME,
];

/// Add the columns whose data has been measured, when the layout is
/// automatic: SWAP beside PSS, NET before COMMAND. An explicit `[procs]
/// columns` list is honoured as written, so this leaves it alone.
///
/// Done after planning rather than inside it so the planner's signature —
/// and every caller of it — stays as it was; a column that only exists
/// where it has data is the same rule the planner applies to PSS and FD.
pub fn with_measured(
    cols: Vec<Col>,
    automatic: bool,
    swap: bool,
    net: bool,
    width: u16,
) -> Vec<Col> {
    add_measured(cols, automatic, &[(swap, SWAP, PSS.id), (net, NET, "")], width)
}

/// As `with_measured`, for WAIT% and IOW%, which go beside CPU% (after its
/// TREND, where there is one).
pub fn with_waits(
    cols: Vec<Col>,
    automatic: bool,
    wait: bool,
    iowait: bool,
    width: u16,
) -> Vec<Col> {
    let after = if cols.contains(&SPARK) { SPARK.id } else { CPU.id };
    // IOW% first, so that WAIT% inserted after the same column lands ahead
    // of it: CPU% WAIT% IOW%.
    add_measured(cols, automatic, &[(iowait, IOWAIT, after), (wait, WAIT, after)], width)
}

/// As `with_measured`, for GPU% and GPUMEM, before COMMAND.
pub fn with_gpu(cols: Vec<Col>, automatic: bool, gpu: bool, width: u16) -> Vec<Col> {
    add_measured(cols, automatic, &[(gpu, GPU, ""), (gpu, GPUMEM, "")], width)
}

fn add_measured(
    mut cols: Vec<Col>,
    automatic: bool,
    wanted: &[(bool, Col, &str)],
    width: u16,
) -> Vec<Col> {
    if !automatic {
        return cols;
    }
    let fits = |cols: &[Col]| fixed_width(cols) + MIN_NAME <= width;
    for &(wanted, col, after) in wanted {
        if !wanted || cols.contains(&col) {
            continue;
        }
        let mut trial = cols.clone();
        // Beside PSS where there is one, else just before COMMAND.
        let at = trial
            .iter()
            .position(|c| c.id == after)
            .map(|i| i + 1)
            .unwrap_or(trial.len().saturating_sub(1));
        trial.insert(at, col);
        // A column somebody switched a measurement on for outranks the ones
        // that cost nothing and nobody asked for: on an 88-column handheld the
        // planner had already spent the width on THR and NI, and NET/s was
        // silently missing from a table whose config said `net = true`. Drop
        // the free optionals, least valuable first, until it fits.
        for dropped in OPTIONAL.iter().rev() {
            if fits(&trial) {
                break;
            }
            trial.retain(|c| c != dropped);
        }
        if fits(&trial) {
            cols = trial;
        }
    }
    cols
}

pub fn column_by_name(name: &str) -> Option<Col> {
    let name = name.trim().to_ascii_lowercase();
    ALL_COLUMNS.into_iter().find(|c| c.id == name)
}

/// Columns in display order, widest-first priority for what gets dropped.
const OPTIONAL: [Col; 8] = [STATE, USER, DISK, TIME, NI, SPARK, VIRT, THR];
/// Canonical left-to-right order, whichever subset is chosen.
const ORDER: [Col; 19] = [
    MARK, PID, USER, STATE, CPU, SPARK, WAIT, IOWAIT, MEM, PSS, GROWTH, MAJFLT, VIRT, THR, NI, FD,
    DISK, TIME, PORTS,
];
const MIN_NAME: u16 = 10;

/// Choose the columns that fit in `width`, always keeping the marker, PID,
/// CPU%, MEM and COMMAND.
pub fn plan_columns(width: u16, with_ports: bool) -> Vec<Col> {
    plan(width, with_ports, false, false)
}

/// As `plan_columns`, but also told whether descriptors are being counted and
/// whether proportional memory is being read.
pub fn plan(width: u16, with_ports: bool, with_fds: bool, with_pss: bool) -> Vec<Col> {
    let mut chosen = vec![MARK, PID, CPU, MEM];
    let cost = |cols: &[Col]| -> u16 {
        // One space of ratatui column spacing between every pair, plus the
        // flexible name column and its own spacing.
        cols.iter().map(|c| c.width + 1).sum::<u16>() + MIN_NAME
    };
    // PORTS is not in OPTIONAL: it costs an fd-table walk per visible row, so
    // it never joins the automatic set on its own. `[procs] ports` is how you
    // ask for it, and having asked, it outranks the other optional columns for
    // the width that is going.
    // PORTS and FD are both paid for elsewhere — an fd-table walk per visible
    // row, and a directory sweep per process — so neither joins the automatic
    // set unasked. Having been asked for, they outrank the columns that are
    // free, because a column that costs syscalls nobody looks at is worse than
    // one missing thread count.
    let mut optional: Vec<Col> = Vec::new();
    if with_ports {
        optional.push(PORTS);
    }
    if with_fds {
        optional.push(FD);
    }
    if with_pss {
        optional.push(PSS);
    }
    optional.extend(OPTIONAL);
    for col in optional {
        let mut trial = chosen.clone();
        trial.push(col);
        if cost(&trial) <= width {
            chosen = trial;
        }
    }
    let mut out: Vec<Col> = ORDER.into_iter().filter(|c| chosen.contains(c)).collect();
    out.push(NAME);
    out
}

/// The columns to draw: an explicit `[procs] columns` list when there is one,
/// otherwise whatever fits.
///
/// An explicit list is honoured as written — someone who asked for a column has
/// a reason — except that COMMAND is always appended if it was left out, since
/// a table of numbers with no process names is not a process table.
pub fn columns_for(
    width: u16,
    configured: &[String],
    ports: bool,
    fds: bool,
    pss: bool,
) -> Vec<Col> {
    if configured.is_empty() {
        return plan(width, ports, fds, pss);
    }
    let mut out: Vec<Col> = Vec::new();
    for name in configured {
        if let Some(c) = column_by_name(name)
            && !out.contains(&c)
        {
            out.push(c);
        }
    }
    if out.is_empty() {
        return plan(width, ports, fds, pss);
    }
    // COMMAND flexes, so it has to be last wherever it was asked for.
    out.retain(|c| c.id != NAME.id);
    out.push(NAME);
    fit_to_width(out, width)
}

/// Drop configured columns, rightmost first, until COMMAND still has
/// `MIN_NAME` to render in.
///
/// The automatic planner reserves `MIN_NAME` as it adds columns; an explicit
/// `[procs] columns` list did not, so on a narrow terminal — a split pane, a
/// phone-sized SSH window — `name_width` reached zero and *every process name
/// rendered blank*, which reads as a rendering bug rather than as a terminal
/// that is too narrow for the list the config asks for.
///
/// Rightmost first because the list is written in display order, so what goes
/// is the far end of the table rather than something out of the middle of it.
/// COMMAND itself is never dropped: a process table with no process names is
/// not one.
fn fit_to_width(mut cols: Vec<Col>, width: u16) -> Vec<Col> {
    while cols.len() > 1 && fixed_width(&cols) + MIN_NAME > width {
        // The last entry is COMMAND; the one before it is the rightmost
        // fixed column.
        cols.remove(cols.len() - 2);
    }
    cols
}

/// Lay the process table out as plain text, for `--format text`.
///
/// Reuses the column planner, so a text dump and the interface agree about
/// which columns are worth showing at a given width and in what order. The
/// columns that need the running app — the sparkline, listening ports,
/// growth — are dropped rather than drawn blank: a dump has no history and
/// no fd tables to walk.
pub fn text_table(procs: &[ProcRow], width: u16) -> String {
    text_table_with(procs, &[], width)
}

/// As `text_table`, honouring a configured `[procs] columns` list.
pub fn text_table_with(procs: &[ProcRow], configured: &[String], width: u16) -> String {
    let drawable = |c: &Col| !matches!(c.id, "mark" | "trend" | "ports" | "growth");
    let with_pss = procs.iter().any(|p| p.pss.is_some());
    let with_fds = procs.iter().any(|p| p.fds.is_some());
    let with_swap = procs.iter().any(|p| p.swap.is_some());
    let with_net = procs.iter().any(|p| p.net_bps().is_some());
    let with_wait = procs.iter().any(|p| p.cpu_wait.is_some());
    let with_iowait = procs.iter().any(|p| p.io_wait.is_some());
    let cols: Vec<Col> = with_measured(
        columns_for(width, configured, false, with_fds, with_pss),
        configured.is_empty(),
        with_swap,
        with_net,
        width,
    );
    let cols = with_waits(cols, configured.is_empty(), with_wait, with_iowait, width);
    let with_gpu_use = procs.iter().any(|p| p.gpu.is_some() || p.gpu_mem.is_some());
    let cols: Vec<Col> = with_gpu(cols, configured.is_empty(), with_gpu_use, width)
        .into_iter()
        .filter(drawable)
        .collect();
    let name_width = width.saturating_sub(fixed_width(&cols)).max(MIN_NAME) as usize;

    let mut out = String::new();
    for (i, c) in cols.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        // COMMAND flexes and is last, so it is left-aligned; everything else
        // is laid out to its own width.
        match c.width {
            0 => out.push_str(c.title),
            w => out.push_str(&pad_left(c.title, w as usize)),
        }
    }
    out.push('\n');

    for p in procs {
        for (i, c) in cols.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let text = field_text(c.key, p, &p.name, name_width);
            match c.width {
                0 => out.push_str(text.trim_end()),
                w => out.push_str(&pad_left(text.trim(), w as usize)),
            }
        }
        out.push('\n');
    }
    out
}

/// Right-align `text` in `width`, truncating anything that will not fit.
fn pad_left(text: &str, width: usize) -> String {
    let text = truncate_fit(text, width);
    let pad = width.saturating_sub(text.chars().count());
    format!("{}{text}", " ".repeat(pad))
}

/// Screen x-ranges of each header cell, so a click can be mapped to a sort key.
pub fn column_ranges(inner: Rect, cols: &[Col]) -> Vec<(u16, u16, SortBy)> {
    let mut out = Vec::new();
    let mut x = inner.x;
    let name_w = inner.width.saturating_sub(fixed_width(cols));
    for col in cols {
        let w = if col.width == 0 { name_w } else { col.width };
        if col.sortable {
            out.push((x, x + w, col.key));
        }
        x += w + 1;
    }
    out
}

/// Everything the flexible COMMAND column does not get.
fn fixed_width(cols: &[Col]) -> u16 {
    cols.iter().map(|c| c.width).sum::<u16>() + cols.len().saturating_sub(1) as u16
}

/// Braille sparkline of a short CPU history, scaled to the busiest sample so a
/// quiet process still shows its shape.
pub fn sparkline(samples: &[f32], width: usize) -> String {
    const RAMP: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if width == 0 || samples.is_empty() {
        return " ".repeat(width);
    }
    let peak = samples.iter().copied().fold(1.0f32, f32::max);
    let start = samples.len().saturating_sub(width);
    let mut out: String = samples[start..]
        .iter()
        .map(|v| {
            let idx = ((v / peak) * (RAMP.len() - 1) as f32).round() as usize;
            RAMP[idx.min(RAMP.len() - 1)]
        })
        .collect();
    while out.chars().count() < width {
        out.insert(0, ' ');
    }
    out
}

/// What a marked row shows in the leading column.
pub fn mark_char(pinned: bool, tagged: bool) -> char {
    match (pinned, tagged) {
        (true, _) => '\u{25b8}', // ▸ pinned to the top
        (_, true) => '\u{2022}', // • tagged for a bulk action
        _ => ' ',
    }
}

fn cell_text(col: Col, p: &ProcRow, name: &str, name_width: usize) -> String {
    match col.id {
        "mark" => String::new(),
        "trend" | "ports" | "growth" => String::new(),
        _ => field_text(col.key, p, name, name_width),
    }
}

fn field_text(key: SortBy, p: &ProcRow, name: &str, name_width: usize) -> String {
    match key {
        SortBy::Pid => p.pid.to_string(),
        SortBy::User => truncate_fit(p.user.as_deref().unwrap_or("-"), 9),
        SortBy::State => p.state.to_string(),
        SortBy::Cpu => format!("{:>5.1}", p.cpu),
        SortBy::Mem => format!("{:>6}", compact_bytes(p.mem)),
        SortBy::Virt => format!("{:>6}", compact_bytes(p.virt)),
        SortBy::Threads => p.threads.map(|t| t.to_string()).unwrap_or_else(|| "-".into()),
        SortBy::Disk => {
            if p.io_bps() < 1.0 {
                "        -".into()
            } else {
                format!("{:>8}", compact_bytes(p.io_bps() as u64))
            }
        }
        SortBy::Time => compact_duration(p.run_time),
        SortBy::Nice => p.nice.map(|n| n.to_string()).unwrap_or_else(|| "-".into()),
        SortBy::Fds => fd_text(p),
        SortBy::Pss => pss_text(p),
        SortBy::Swap => match p.swap {
            None => "     -".into(),
            // Nothing swapped is the common case; a column of `0B` would
            // bury the rows that matter.
            Some(0) => "     ·".into(),
            Some(b) => format!("{:>6}", compact_bytes(b)),
        },
        SortBy::Net => match p.net_bps() {
            None => "      -".into(),
            Some(v) if v < 1.0 => "      ·".into(),
            Some(v) => format!("{:>7}", compact_bytes(v as u64)),
        },
        // Drawn from the app's own history, which this does not have; the
        // draw loop fills it in, as it does for TREND and PORTS.
        SortBy::Growth => String::new(),
        SortBy::Wait => percent_text(p.cpu_wait),
        SortBy::IoWait => percent_text(p.io_wait),
        SortBy::Gpu => percent_text(p.gpu),
        SortBy::GpuMem => match p.gpu_mem {
            None => "     -".into(),
            Some(0) => "     ·".into(),
            Some(b) => format!("{:>6}", compact_bytes(b)),
        },
        SortBy::MajFlt => match p.major_faults_ps {
            None => "-".into(),
            Some(v) if v < 0.5 => "·".into(),
            Some(v) => format!("{v:>5.0}"),
        },
        SortBy::Name => truncate_fit(name, name_width),
    }
}

/// A waiting share: `-` unmeasured, `·` for next to none, which is most
/// processes most of the time and would otherwise bury the ones that wait.
fn percent_text(v: Option<f32>) -> String {
    match v {
        None => "     -".into(),
        Some(v) if v < 0.05 => "     ·".into(),
        Some(v) => format!("{v:>6.1}"),
    }
}

/// Proportional memory, with the share that is *not* unique to this process
/// implied by how far it sits below RSS.
///
/// `-` when it was not measured, which is not zero: a process whose maps
/// cannot be read is not a process using no memory.
fn pss_text(p: &ProcRow) -> String {
    match p.pss {
        Some(pss) => format!("{:>6}", compact_bytes(pss)),
        None => "     -".into(),
    }
}

/// Resident growth over the window, as a signed quantity.
///
/// Blank rather than `+0 B` for a process with no history yet: a row that
/// has been watched for two samples has not been flat, it has not been
/// measured.
pub fn growth_text(delta: Option<i64>) -> String {
    match delta {
        None => "       -".to_string(),
        Some(0) => "       ·".to_string(),
        Some(d) if d < 0 => format!("{:>8}", format!("-{}", compact_bytes(d.unsigned_abs()))),
        Some(d) => format!("{:>8}", format!("+{}", compact_bytes(d as u64))),
    }
}

/// The descriptor count, or the percentage of the limit once the process is
/// close enough for that to be the more useful number.
///
/// Both figures do not fit in six columns, and the count alone cannot say
/// whether it matters: 4000 is nothing against a limit of a million and fatal
/// against the default 1024.
pub fn fd_text(p: &ProcRow) -> String {
    let Some(n) = p.fds else { return "     -".into() };
    match p.fd_ratio() {
        Some(r) if r >= 0.8 => format!("{:>5.0}%", r * 100.0),
        _ => format!("{n:>6}"),
    }
}

/// `22,443,8080` clipped to the column, or `-` when the process listens on
/// nothing. An empty map means the lookup is switched off, not that nothing
/// listens, so that case shows nothing at all rather than a misleading dash.
pub fn ports_text(ports: Option<&Vec<u16>>, width: usize) -> String {
    match ports {
        Some(p) if !p.is_empty() => {
            truncate_fit(&p.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(","), width)
        }
        _ => "-".into(),
    }
}

fn title(app: &App) -> Line<'static> {
    if app.mode == Mode::Filter {
        let style = match app.filter_error {
            Some(_) => Style::default().fg(app.theme.crit),
            None => Style::default().fg(app.theme.warn),
        };
        let mut spans = vec![
            Span::styled(" Filter: ", style.add_modifier(Modifier::BOLD)),
            Span::styled(format!("{}\u{2588}", app.filter_text), style),
        ];
        if let Some(err) = &app.filter_error {
            spans.push(Span::styled(format!("  {err}"), Style::default().fg(app.theme.crit)));
        }
        return Line::from(spans);
    }

    let label = match (app.cfg.tree, app.cfg.group_by) {
        (_, g) if g != crate::metrics::GroupBy::None => format!(" By {} ", g.label()),
        (true, _) => " Processes (tree) ".to_string(),
        _ => " Processes ".to_string(),
    };
    let mut spans = vec![Span::styled(label, Style::default().fg(app.theme.title))];
    // CPU% means something else in this mode, and a 12% that is 96% of one
    // core on an eight-core host must not be read as the familiar figure.
    if app.cfg.procs.cpu_scale == crate::config::CpuScale::Machine {
        spans.push(Span::styled("CPU% of machine ", Style::default().fg(app.theme.accent)));
    }
    // An opened host was sending a summary until now.
    if app.snap.partial.is_some() {
        spans.push(Span::styled("asking for all of them… ", Style::default().fg(app.theme.warn)));
    }
    if !app.filter_text.is_empty() {
        spans.push(Span::styled(
            format!("/{} ", app.filter_text),
            Style::default().fg(app.theme.warn),
        ));
    }
    if !app.tagged.is_empty() {
        spans.push(Span::styled(
            format!("[{} tagged] ", app.tagged.len()),
            Style::default().fg(app.theme.warn).add_modifier(Modifier::BOLD),
        ));
    }
    if app.paused {
        spans.push(Span::styled(
            "[PAUSED] ",
            Style::default().fg(app.theme.crit).add_modifier(Modifier::BOLD),
        ));
    }
    Line::from(spans)
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let b = block(app, "").title(title(app));
    let inner = b.inner(area);
    f.render_widget(b, area);
    if inner.height < 2 || inner.width < 20 {
        return;
    }
    if app.cfg.group_by != crate::metrics::GroupBy::None {
        draw_groups(f, area, inner, app);
        return;
    }

    let cols = with_measured(
        columns_for(
            inner.width,
            &app.cfg.procs.columns,
            app.cfg.procs.ports,
            // The config *or* the data: a remote host or a recording carries
            // figures this machine was never asked to measure, and showing
            // SWAP and NET from the data while PSS waited on the local config
            // drew half of one read.
            app.cfg.procs.fds || app.snap.procs.iter().any(|p| p.fds.is_some()),
            app.cfg.procs.pss || app.snap.procs.iter().any(|p| p.pss.is_some()),
        ),
        app.cfg.procs.columns.is_empty(),
        // From the data rather than the config: a remote host or a recording
        // may carry figures this machine was never asked to measure.
        app.snap.procs.iter().any(|p| p.swap.is_some()),
        app.snap.procs.iter().any(|p| p.net_bps().is_some()),
        inner.width,
    );
    let cols = with_waits(
        cols,
        app.cfg.procs.columns.is_empty(),
        app.snap.procs.iter().any(|p| p.cpu_wait.is_some()),
        app.snap.procs.iter().any(|p| p.io_wait.is_some()),
        inner.width,
    );
    let cols = with_gpu(
        cols,
        app.cfg.procs.columns.is_empty(),
        app.snap.procs.iter().any(|p| p.gpu.is_some() || p.gpu_mem.is_some()),
        inner.width,
    );
    app.proc_area = area;
    app.header_cols = column_ranges(inner, &cols);

    // One line of the inner area is the header row.
    let page = inner.height.saturating_sub(1) as usize;
    app.set_page(page);

    let name_width = inner.width.saturating_sub(fixed_width(&cols)) as usize;

    let header = Row::new(cols.iter().map(|c| {
        let mut style = Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title);
        if c.key == app.cfg.sort_by {
            style = style.fg(app.theme.accent);
        }
        let marker = if c.key == app.cfg.sort_by {
            if app.cfg.sort_desc { "↓" } else { "↑" }
        } else {
            ""
        };
        Cell::from(Span::styled(format!("{}{marker}", c.title), style))
    }));

    let start = app.scroll.min(app.rows().len());
    let end = (start + page).min(app.rows().len());
    let tree_rows = app.tree_rows.clone();
    // Collected up front: `app` is borrowed immutably for the row iterator.
    let spark: std::collections::HashMap<u32, Vec<f32>> = if cols.iter().any(|c| c.id == SPARK.id) {
        app.rows()
            .range(start..end)
            .iter()
            .map(|p| (p.pid, app.cpu_spark(p.pid).to_vec()))
            .collect()
    } else {
        std::collections::HashMap::new()
    };
    // The PORTS column is the one thing here that costs syscalls, so it is only
    // ever resolved for rows that are actually on screen, and only when asked for.
    let show_ports = cols.iter().any(|c| c.id == PORTS.id);
    if show_ports {
        let visible: Vec<u32> = app.rows().range(start..end).iter().map(|p| p.pid).collect();
        app.refresh_ports(&visible);
    }
    let ports = app.ports.clone();
    // Growth comes from the per-process history the app already keeps for
    // the TREND column and the detail pane, so the column costs a
    // subtraction rather than any new sampling.
    let growth: std::collections::HashMap<u32, Option<i64>> =
        if cols.iter().any(|c| c.id == GROWTH.id) {
            app.rows().range(start..end).iter().map(|p| (p.pid, app.mem_growth(p.pid))).collect()
        } else {
            std::collections::HashMap::new()
        };

    let rows: Vec<Row> = app
        .rows()
        .range(start..end)
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let display_name = if app.cfg.tree {
                match tree_rows.get(start + i) {
                    Some(t) => format!(
                        "{}{}{}",
                        crate::tree::indent(t.depth, t.last_sibling),
                        crate::tree::fold_marker(t),
                        p.name
                    ),
                    None => p.name.clone(),
                }
            } else {
                p.name.clone()
            };
            let cpu_color = app.theme.usage(
                (app.proc_cpu(p) / 100.0) as f64,
                app.cfg.thresholds.warn,
                app.cfg.thresholds.crit,
            );
            let tagged = app.tagged.contains(&p.pid);
            let pinned = app.pinned.contains(&p.pid);
            Row::new(cols.iter().map(|c| {
                let text = match c.id {
                    "trend" => sparkline(spark.get(&p.pid).map(|v| v.as_slice()).unwrap_or(&[]), 8),
                    "cpu" => format!("{:>5.1}", app.proc_cpu(p)),
                    "ports" => ports_text(ports.get(&p.pid), PORTS.width as usize),
                    "growth" => growth_text(growth.get(&p.pid).copied().flatten()),
                    "mark" => {
                        if app.cfg.procs.pin_marker {
                            mark_char(pinned, tagged).to_string()
                        } else {
                            " ".into()
                        }
                    }
                    _ => cell_text(*c, p, &display_name, name_width),
                };
                let style = match c.id {
                    "mark" if pinned => Style::default().fg(app.theme.accent),
                    _ if tagged => Style::default().fg(app.theme.warn).add_modifier(Modifier::BOLD),
                    _ if pinned => Style::default().fg(app.theme.accent),
                    "cpu" => Style::default().fg(cpu_color),
                    "state" if p.state == 'Z' || p.state == 'D' => {
                        Style::default().fg(app.theme.warn)
                    }
                    // Descriptors are only worth colouring against the limit,
                    // which is the one thing that says a big number is a
                    // problem rather than a busy proxy doing its job.
                    "fd" => Style::default().fg(match p.fd_ratio() {
                        Some(r) => {
                            app.theme.usage(r, app.cfg.thresholds.warn, app.cfg.thresholds.crit)
                        }
                        None => app.theme.text,
                    }),
                    "pid" => Style::default().fg(app.theme.dim),
                    _ => Style::default().fg(app.theme.text),
                };
                Cell::from(Span::styled(text, style))
            }))
        })
        .collect();

    let widths: Vec<Constraint> = cols
        .iter()
        .map(|c| if c.width == 0 { Constraint::Min(MIN_NAME) } else { Constraint::Length(c.width) })
        .collect();

    let table = Table::new(rows, widths).header(header).row_highlight_style(app.theme.selection());

    let mut state = TableState::default();
    if !app.rows().is_empty() {
        state.select(Some(app.selected.saturating_sub(start)));
    }
    f.render_stateful_widget(table, inner, &mut state);
}

/// A unit's state, coloured by how bad it is. A unit that has restarted at
/// some point but is fine now says how often, quietly; one that is not fine
/// says why, loudly.
fn unit_cell<'a>(
    app: &App,
    unit: Option<&crate::metrics::units::UnitHealth>,
    width: u16,
) -> Cell<'a> {
    use crate::metrics::units::UnitState;
    let Some(u) = unit else { return Cell::from("") };
    let (text, style) = match u.state {
        UnitState::Ok => (format!("{} restarts", u.restarts), Style::default().fg(app.theme.dim)),
        UnitState::Restarting => (u.summary(), Style::default().fg(app.theme.warn)),
        UnitState::CrashLoop | UnitState::Failed => {
            (u.summary(), Style::default().fg(app.theme.crit).add_modifier(Modifier::BOLD))
        }
    };
    // Narrow, the reason is kept and the word the colour already says is
    // dropped: `oom-kill` rather than `failed (oom`.
    let text = match text.chars().count() > width as usize {
        true => u.short(),
        false => text,
    };
    Cell::from(Span::styled(text, style))
}

/// The aggregate view: one row per systemd unit, container or user.
///
/// It gets the same selection and scrolling as the process table, because
/// without them the rows past the panel height were simply unreachable and the
/// process actions kept targeting a row nobody could see.
fn draw_groups(f: &mut Frame<'_>, area: Rect, inner: Rect, app: &mut App) {
    let groups = app.groups();
    app.proc_area = area;
    // Group headers sort by CPU only, so no header is clickable.
    app.header_cols = Vec::new();
    let page = inner.height.saturating_sub(1) as usize;
    app.set_group_page(page, groups.len());

    // NET is per *namespace*, which is per container — the honest version of
    // the per-process byte count the kernel does not keep. It only earns a
    // column when something in view actually has one, so a machine running no
    // containers is not given a column of dashes.
    let mut with_net = groups.iter().any(|g| g.net_bps.is_some());
    // LIMIT earns its column the same way: only when something in view is
    // actually limited. A machine with no quotas anywhere is not given a
    // column of dashes.
    let mut with_limit = groups.iter().any(|g| g.cgroup_mem_ratio.is_some());
    // THROTL is the share of quota periods the group ran out in — the latency
    // that average CPU against a quota hides — and only where some group has
    // a quota that elapsed periods. OOM is kills inside the group, and only
    // where one has happened: a column of zeros is a column nobody reads.
    let mut with_throttle =
        groups.iter().any(|g| g.cgroup_throttled.is_some() || g.cgroup_mem_high);
    // PIDS only from half full: systemd gives every unit a limit in the
    // thousands, and none of them is ever near it.
    let with_pids = groups.iter().any(|g| g.cgroup_pids_ratio.is_some_and(|r| r >= 0.5));
    let mut with_oom = groups.iter().any(|g| g.cgroup_oom_kills.is_some_and(|n| n > 0));
    // UNIT is what systemd says about the unit — failed, crash-looping,
    // restarting — and appears once any unit in view has something to say.
    let with_unit = groups.iter().any(|g| g.unit.is_some());
    // On a narrow terminal the extras cannot all fit, and squeezing every
    // one of them left a UNIT cell reading `fail` beside empty LIMIT and NET
    // columns. They give way in order, least urgent first; a service that has
    // failed is the last thing to lose.
    let mut with_disk = true;
    let mut unit_w: u16 = 22;
    {
        // GROUP's floor, the three columns that always stay and their
        // gaps, then each optional column with the gap before it.
        let pids = with_pids;
        let need = |disk: bool, net: bool, lim: bool, thr: bool, oom: bool, unit: u16| -> u16 {
            10 + 3 * 7
                + 9
                + if disk { 9 } else { 0 }
                + if net { 10 } else { 0 }
                + if lim { 8 } else { 0 }
                + if thr { 8 } else { 0 }
                + if oom { 6 } else { 0 }
                + if pids { 6 } else { 0 }
                + if unit > 0 { unit + 1 } else { 0 }
        };
        let width = inner.width;
        let unit_floor = if with_unit { 12 } else { 0 };
        for drop in 0..5 {
            if need(with_disk, with_net, with_limit, with_throttle, with_oom, unit_floor) <= width {
                break;
            }
            match drop {
                0 => with_net = false,
                1 => with_limit = false,
                2 => with_throttle = false,
                3 => with_oom = false,
                _ => with_disk = false,
            }
        }
        if with_unit {
            let rest = need(with_disk, with_net, with_limit, with_throttle, with_oom, 0);
            unit_w = width.saturating_sub(rest + 1).clamp(8, 22);
        }
    }

    let mut titles = vec!["GROUP", "PROCS", "CPU%", "MEM"];
    let mut widths = vec![
        Constraint::Min(8),
        Constraint::Length(6),
        Constraint::Length(6),
        Constraint::Length(8),
    ];
    if with_disk {
        titles.push("DISK");
        widths.push(Constraint::Length(8));
    }
    for (on, title, w) in [
        (with_net, "NET", 9),
        (with_limit, "LIMIT", 7),
        (with_throttle, "THROTL", 7),
        (with_pids, "PIDS", 5),
        (with_oom, "OOM", 5),
        (with_unit, "UNIT", unit_w),
    ] {
        if on {
            titles.push(title);
            widths.push(Constraint::Length(w));
        }
    }
    let header =
        Row::new(titles).style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    // GROUP takes exactly what the other columns leave — as a `Min` it was
    // handed more than its share and the last column paid, cutting UNIT's
    // `oom-kill` to `oom-k` on an 80-column terminal. Each column after the
    // first costs its width plus one cell of spacing.
    let fixed: u16 = widths
        .iter()
        .skip(1)
        .map(|c| match c {
            Constraint::Length(w) => w + 1,
            _ => 1,
        })
        .sum();
    let name_w = inner.width.saturating_sub(fixed).max(8);
    widths[0] = Constraint::Length(name_w);
    let name_w = name_w as usize;
    let ratio_cell = |r: Option<f64>| match r {
        None => Cell::from("     -".to_string()),
        Some(r) => Cell::from(Span::styled(
            format!("{:>5.0}%", r * 100.0),
            Style::default().fg(app.theme.usage(
                r,
                app.cfg.thresholds.warn,
                app.cfg.thresholds.crit,
            )),
        )),
    };

    let start = app.group_scroll.min(groups.len());
    let end = (start + page.max(1)).min(groups.len());
    let scale = app.cpu_scale();
    let rows = groups[start..end].iter().map(|g| {
        let color = app.theme.usage(
            (g.cpu * scale / 100.0) as f64,
            app.cfg.thresholds.warn,
            app.cfg.thresholds.crit,
        );
        let mut cells = vec![
            Cell::from(truncate_fit(g.display_name(), name_w.max(8))),
            Cell::from(format!("{:>5}", g.procs)),
            Cell::from(Span::styled(format!("{:>5.1}", g.cpu * scale), Style::default().fg(color))),
            Cell::from(format!("{:>7}", compact_bytes(g.mem))),
        ];
        if with_disk {
            cells.push(Cell::from(if g.io_bps < 1.0 {
                "      -".to_string()
            } else {
                format!("{:>7}", compact_bytes(g.io_bps as u64))
            }));
        }
        if with_net {
            // `None` is a group whose processes report no namespace at all,
            // which is not the same as a container that moved no bytes.
            cells.push(Cell::from(match g.net_bps {
                None => "       -".to_string(),
                Some((rx, tx)) if rx + tx < 1.0 => "       -".to_string(),
                Some((rx, tx)) => format!("{:>8}", compact_bytes((rx + tx) as u64)),
            }));
        }
        if with_limit {
            // The group's memory against its own limit. `-` is a group with
            // no limit, which is not the same as one with room to spare.
            // Coloured by what could not be freed: full of file cache is what
            // a limit is for, and is marked `c`.
            cells.push(match (g.cgroup_mem_ratio, g.cgroup_pinned_ratio) {
                (Some(r), Some(pinned)) if r >= app.cfg.thresholds.warn && pinned < r / 2.0 => {
                    let text = format!("{:>5.0}%c", r * 100.0);
                    Cell::from(Span::styled(text, Style::default().fg(app.theme.ok)))
                }
                (r, _) => ratio_cell(r),
            });
        }
        if with_throttle {
            cells.push(match g.cgroup_mem_high {
                // Held back for its memory rather than its CPU.
                true => Cell::from(Span::styled("   mem", Style::default().fg(app.theme.warn))),
                false => ratio_cell(g.cgroup_throttled),
            });
        }
        if with_pids {
            cells.push(match g.cgroup_pids_ratio {
                None => Cell::from("   -"),
                Some(r) => Cell::from(Span::styled(
                    format!("{:>3.0}%", r * 100.0),
                    Style::default().fg(app.theme.usage(
                        r,
                        app.cfg.thresholds.warn,
                        app.cfg.thresholds.crit,
                    )),
                )),
            });
        }
        if with_oom {
            cells.push(match g.cgroup_oom_kills {
                Some(n) if n > 0 => {
                    Cell::from(Span::styled(format!("{n:>4}"), Style::default().fg(app.theme.crit)))
                }
                _ => Cell::from("   -".to_string()),
            });
        }
        if with_unit {
            cells.push(unit_cell(app, g.unit.as_ref(), unit_w));
        }
        Row::new(cells)
    });
    let table = Table::new(rows, widths).header(header).row_highlight_style(app.theme.selection());
    let mut state = TableState::default();
    if !groups.is_empty() {
        state.select(Some(app.group_selected.saturating_sub(start)));
    }
    f.render_stateful_widget(table, inner, &mut state);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RSS double-counts shared pages; the column exists to say so, and it
    /// has to be asked for because it costs a read per process.
    #[test]
    fn the_pss_column_appears_only_when_proportional_memory_is_read() {
        assert!(!plan(200, false, false, false).iter().any(|c| c.id == "pss"));
        assert!(plan(200, false, false, true).iter().any(|c| c.id == "pss"));
    }

    /// A process watched for two samples has not been flat, it has not been
    /// measured, and a column full of noise is one people learn to ignore.
    #[test]
    fn growth_reads_as_a_signed_quantity_and_admits_when_it_knows_nothing() {
        assert_eq!(growth_text(None).trim(), "-");
        assert_eq!(growth_text(Some(0)).trim(), "·");
        assert!(growth_text(Some(4 << 20)).trim().starts_with('+'));
        assert!(growth_text(Some(-(4 << 20))).trim().starts_with('-'));
        // Every rendering fits the column it is drawn in.
        for d in [None, Some(0), Some(1 << 40), Some(-(1 << 40))] {
            assert!(growth_text(d).chars().count() <= GROWTH.width as usize, "{d:?}");
        }
    }

    /// The text dump and the interface should agree about what is worth
    /// showing, which is what reusing the planner buys.
    #[test]
    fn the_text_table_lays_out_the_columns_the_planner_chose() {
        let procs = vec![ProcRow {
            pid: 42,
            name: "postgres".into(),
            cpu: 12.5,
            mem: 4 << 20,
            threads: Some(3),
            ..Default::default()
        }];
        let table = text_table(&procs, 100);
        let header = table.lines().next().unwrap();
        assert!(header.contains("PID"), "{header}");
        assert!(header.contains("COMMAND"), "{header}");
        // The columns that need a running app have nothing to draw here.
        assert!(!header.contains("TREND"), "{header}");
        assert!(!header.contains("PORTS"), "{header}");
        assert!(!header.contains("GROWTH"), "{header}");

        let row = table.lines().nth(1).unwrap();
        assert!(row.contains("42"), "{row}");
        assert!(row.contains("postgres"), "{row}");
        assert!(row.ends_with("postgres"), "COMMAND must be last and unpadded: {row:?}");
    }

    /// A `[procs] columns` list is a statement about which columns are
    /// worth having; it would be odd for that to apply to the interface and
    /// not to a dump of the same table.
    #[test]
    fn the_text_table_honours_a_configured_column_list() {
        let procs = vec![ProcRow {
            pid: 42,
            name: "postgres".into(),
            mem: 4 << 20,
            threads: Some(1),
            ..Default::default()
        }];
        let configured: Vec<String> =
            ["pid", "mem", "name"].iter().map(|s| s.to_string()).collect();
        let header = text_table_with(&procs, &configured, 100).lines().next().unwrap().to_string();
        assert!(header.contains("PID") && header.contains("MEM"), "{header}");
        assert!(!header.contains("CPU"), "an unlisted column was drawn: {header}");
    }

    /// GROWTH needs a running app's history, which a dump does not have.
    #[test]
    fn a_dump_drops_the_columns_it_cannot_fill() {
        let procs =
            vec![ProcRow { pid: 1, name: "init".into(), threads: Some(1), ..Default::default() }];
        let configured: Vec<String> =
            ["pid", "growth", "trend", "ports", "name"].iter().map(|s| s.to_string()).collect();
        let header = text_table_with(&procs, &configured, 100).lines().next().unwrap().to_string();
        assert!(!header.contains("GROWTH"), "{header}");
        assert!(!header.contains("TREND"), "{header}");
        assert!(!header.contains("PORTS"), "{header}");
        assert!(header.contains("COMMAND"), "{header}");
    }

    #[test]
    fn the_text_table_never_overflows_its_width() {
        let procs = vec![ProcRow {
            pid: 999_999,
            name: "a-very-long-process-name-indeed-that-goes-on".into(),
            user: Some("averylongusername".into()),
            mem: 1 << 40,
            threads: Some(1),
            ..Default::default()
        }];
        for w in [40u16, 80, 100, 200] {
            for line in text_table(&procs, w).lines() {
                assert!(
                    line.chars().count() <= w as usize + MIN_NAME as usize,
                    "width {w}: {line}"
                );
            }
        }
    }

    /// An explicit list was honoured as written at any width, so a narrow
    /// terminal left `name_width` at zero and every process name blank.
    #[test]
    fn a_configured_column_list_still_leaves_room_for_the_command() {
        let configured: Vec<String> =
            ["pid", "user", "state", "cpu", "mem", "virt", "thr", "ni", "disk", "time"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        for w in 1..=200u16 {
            let cols = columns_for(w, &configured, false, false, false);
            assert_eq!(cols.last().map(|c| c.id), Some(NAME.id), "COMMAND was dropped at {w}");
            if w >= MIN_NAME {
                assert!(
                    fixed_width(&cols) + MIN_NAME <= w,
                    "names render blank at width {w}: {:?}",
                    cols.iter().map(|c| c.id).collect::<Vec<_>>()
                );
            }
        }
    }

    /// ...and a list that does fit is still honoured as written.
    #[test]
    fn a_configured_list_that_fits_is_left_alone() {
        let configured: Vec<String> = ["pid", "cpu", "mem"].iter().map(|s| s.to_string()).collect();
        let cols = columns_for(200, &configured, false, false, false);
        let ids: Vec<&str> = cols.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec!["pid", "cpu", "mem", NAME.id]);
    }

    #[test]
    fn essential_columns_survive_a_narrow_terminal() {
        let cols = plan_columns(30, false);
        let keys: Vec<SortBy> = cols.iter().map(|c| c.key).collect();
        assert!(keys.contains(&SortBy::Pid));
        assert!(keys.contains(&SortBy::Cpu));
        assert!(keys.contains(&SortBy::Mem));
        assert_eq!(*keys.last().unwrap(), SortBy::Name, "COMMAND is always last");
    }

    #[test]
    fn a_wide_terminal_shows_every_column_once() {
        let cols = plan_columns(200, false);
        assert_eq!(
            cols.len(),
            OPTIONAL.len() + 5,
            "the marker, PID, CPU, MEM and COMMAND plus the optionals"
        );
        let mut titles: Vec<&str> = cols.iter().map(|c| c.title).collect();
        let before = titles.len();
        titles.sort_unstable();
        titles.dedup();
        assert_eq!(titles.len(), before, "no column may appear twice");
    }

    #[test]
    fn the_trend_column_sorts_by_cpu_since_that_is_what_it_draws() {
        let cols = plan_columns(200, false);
        let spark = cols.iter().find(|c| c.title == "TREND").expect("TREND column");
        assert_eq!(spark.key, SortBy::Cpu);
    }

    #[test]
    fn sparklines_are_padded_to_the_requested_width() {
        assert_eq!(sparkline(&[], 8).chars().count(), 8);
        assert_eq!(sparkline(&[1.0, 2.0], 8).chars().count(), 8);
        assert_eq!(sparkline(&[1.0; 40], 8).chars().count(), 8);
        assert_eq!(sparkline(&[5.0], 0), "");
    }

    #[test]
    fn a_sparkline_scales_to_its_own_peak_so_quiet_processes_still_show_shape() {
        // Two samples an order of magnitude apart must not both render flat.
        let s = sparkline(&[1.0, 10.0], 2);
        let chars: Vec<char> = s.chars().collect();
        assert_ne!(chars[0], chars[1], "{s}");
        // An idle process stays at the floor rather than being scaled up.
        assert_eq!(sparkline(&[0.0, 0.0], 2), "▁▁");
    }

    #[test]
    fn columns_are_added_by_priority_as_width_grows() {
        let narrow = plan_columns(40, false).len();
        let medium = plan_columns(80, false).len();
        let wide = plan_columns(160, false).len();
        assert!(narrow <= medium && medium <= wide, "{narrow} {medium} {wide}");
    }

    #[test]
    fn planned_columns_always_fit_the_available_width() {
        for w in 20u16..200 {
            let cols = plan_columns(w, false);
            let fixed: u16 = cols.iter().map(|c| c.width + 1).sum::<u16>();
            assert!(fixed <= w + MIN_NAME, "columns overflow at width {w}");
        }
    }

    #[test]
    fn header_ranges_are_contiguous_and_inside_the_panel() {
        let inner = Rect { x: 1, y: 1, width: 100, height: 20 };
        let cols = plan_columns(inner.width, false);
        let ranges = column_ranges(inner, &cols);
        assert_eq!(
            ranges.len(),
            cols.iter().filter(|c| c.sortable).count(),
            "only sortable headers get a clickable range"
        );
        // The marker column is first and is not clickable, so the first range
        // starts one cell in.
        assert_eq!(ranges[0].0, inner.x + MARK.width + 1);
        for w in ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "columns must not overlap");
        }
        let last = ranges.last().unwrap();
        assert!(last.1 <= inner.x + inner.width, "last column overflows the panel");
    }

    #[test]
    fn cells_render_the_right_field_for_each_column() {
        let p = ProcRow {
            pid: 4242,
            name: "firefox".into(),
            cpu: 12.34,
            mem: 475_815_936,
            virt: 2_000_000_000,
            state: 'R',
            user: Some("vlad".into()),
            run_time: 3_661,
            threads: Some(42),
            read_bps: 1024.0,
            write_bps: 1024.0,
            ..Default::default()
        };
        assert_eq!(cell_text(PID, &p, "firefox", 20), "4242");
        assert_eq!(cell_text(CPU, &p, "firefox", 20).trim(), "12.3");
        assert_eq!(cell_text(MEM, &p, "firefox", 20).trim(), "454M");
        assert_eq!(cell_text(STATE, &p, "firefox", 20), "R");
        assert_eq!(cell_text(USER, &p, "firefox", 20), "vlad");
        assert_eq!(cell_text(TIME, &p, "firefox", 20), "01:01:01");
        assert_eq!(cell_text(THR, &p, "firefox", 20), "42");
        assert_eq!(cell_text(DISK, &p, "firefox", 20).trim(), "2.0K");
    }

    #[test]
    fn an_explicit_column_list_is_honoured_and_typos_are_dropped() {
        let cols = columns_for(
            200,
            &["pid".into(), "ports".into(), "nonsense".into()],
            false,
            false,
            false,
        );
        let ids: Vec<&str> = cols.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec!["pid", "ports", "name"], "COMMAND is appended, typos are not");

        // Asking for COMMAND in the middle still puts it last: it is the column
        // that flexes, so anything after it would have no width left.
        let cols = columns_for(200, &["name".into(), "cpu".into()], false, false, false);
        assert_eq!(cols.iter().map(|c| c.id).collect::<Vec<_>>(), vec!["cpu", "name"]);

        // An all-typo list falls back rather than drawing an empty table.
        assert_eq!(
            columns_for(200, &["nope".into()], false, false, false).len(),
            plan_columns(200, false).len()
        );
        assert_eq!(
            columns_for(200, &[], false, false, false).len(),
            plan_columns(200, false).len()
        );
    }

    #[test]
    fn every_column_is_reachable_by_the_name_the_config_uses() {
        for c in ALL_COLUMNS {
            assert_eq!(column_by_name(c.id).map(|f| f.id), Some(c.id));
            assert_eq!(column_by_name(&c.id.to_uppercase()).map(|f| f.id), Some(c.id));
        }
        assert!(column_by_name("nonsense").is_none());
    }

    #[test]
    fn unsortable_headers_are_not_clickable() {
        // Clicking PORTS has no ordering to apply; the old code would have
        // silently re-sorted by whatever key the column borrowed.
        let inner = Rect { x: 0, y: 0, width: 120, height: 20 };
        let cols =
            columns_for(120, &["pid".into(), "ports".into(), "cpu".into()], false, false, false);
        let ranges = column_ranges(inner, &cols);
        assert_eq!(ranges.len(), 3, "mark and ports contribute no clickable range");
    }

    #[test]
    fn marks_distinguish_pinned_from_tagged_without_colour() {
        assert_eq!(mark_char(true, false), '▸');
        assert_eq!(mark_char(false, true), '•');
        assert_eq!(mark_char(true, true), '▸', "pinning is the stronger statement");
        assert_eq!(mark_char(false, false), ' ');
    }

    #[test]
    fn ports_render_as_a_list_or_a_dash() {
        assert_eq!(ports_text(Some(&vec![22, 443]), 11), "22,443");
        assert_eq!(ports_text(None, 11), "-");
        assert_eq!(ports_text(Some(&vec![]), 11), "-");
        assert_eq!(ports_text(Some(&vec![10000, 10001, 10002]), 11).chars().count(), 11);
    }

    #[test]
    fn idle_processes_show_a_dash_rather_than_zero_io() {
        let p = ProcRow { pid: 1, ..Default::default() };
        assert_eq!(cell_text(DISK, &p, "x", 10).trim(), "-");
        assert_eq!(cell_text(USER, &p, "x", 10), "-");
        assert_eq!(cell_text(THR, &p, "x", 10), "-");
    }

    /// `[procs] ports` is documented as the switch that turns the lookup on.
    /// It had no reader anywhere in the crate: the column was gated solely on
    /// `[procs] columns`, so setting it did nothing at all.
    #[test]
    fn the_ports_option_adds_the_column_the_automatic_set_leaves_out() {
        let off = plan_columns(200, false);
        assert!(!off.iter().any(|c| c.id == PORTS.id), "ports must stay off by default");

        let on = plan_columns(200, true);
        assert!(on.iter().any(|c| c.id == PORTS.id), "[procs] ports did not add the column");

        // An explicit column list still wins over the switch either way.
        let explicit = columns_for(200, &["pid".into(), "name".into()], true, false, false);
        assert!(!explicit.iter().any(|c| c.id == PORTS.id), "an explicit list was overridden");
    }

    /// Having asked for ports, the column must survive the width competition
    /// rather than being the first thing dropped.
    #[test]
    fn the_ports_column_outranks_the_other_optional_columns() {
        for width in [60u16, 80, 100, 200] {
            let cols = plan_columns(width, true);
            assert!(cols.iter().any(|c| c.id == PORTS.id), "width {width} dropped ports");
            let fixed: u16 = cols.iter().map(|c| c.width + 1).sum();
            assert!(fixed <= width, "width {width}: columns do not fit");
        }
    }

    #[test]
    fn measured_columns_join_an_automatic_layout_and_not_an_explicit_one() {
        let base = plan(200, false, false, true);
        let cols = with_measured(base.clone(), true, true, true, 200);
        let ids: Vec<&str> = cols.iter().map(|c| c.id).collect();
        // SWAP sits beside PSS, NET before COMMAND, which stays last.
        let pss = ids.iter().position(|i| *i == "pss").unwrap();
        assert_eq!(ids[pss + 1], "swap", "{ids:?}");
        assert_eq!(ids[ids.len() - 2], "net", "{ids:?}");
        assert_eq!(ids[ids.len() - 1], "name");

        // Nothing measured, nothing added.
        assert_eq!(with_measured(base.clone(), true, false, false, 200), base);
        // A configured list is honoured as written.
        assert_eq!(with_measured(base.clone(), false, true, true, 200), base);
        // And never at the cost of COMMAND's room.
        let narrow = plan(60, false, false, true);
        let widened = with_measured(narrow.clone(), true, true, true, 60);
        assert!(fixed_width(&widened) + MIN_NAME <= 60, "{widened:?}");
    }

    /// 88 columns is a handheld's terminal. The automatic plan had spent that
    /// on free columns, and a measured one asked for in the config was left
    /// out without a word.
    #[test]
    fn a_measured_column_displaces_free_ones_rather_than_vanishing() {
        let base = plan(88, false, false, true);
        let ids = |cols: &[Col]| cols.iter().map(|c| c.id).collect::<Vec<_>>();
        assert!(!ids(&base).contains(&"net"), "premise: {:?}", ids(&base));

        let cols = with_measured(base.clone(), true, true, true, 88);
        let got = ids(&cols);
        assert!(got.contains(&"swap") && got.contains(&"net"), "{got:?}");
        // What was asked for is kept, COMMAND still has its room, and what
        // went was a free column.
        assert!(got.contains(&"pss") && got.contains(&"cpu") && got.contains(&"mem"), "{got:?}");
        assert!(fixed_width(&cols) + MIN_NAME <= 88, "{got:?}");
        assert_eq!(got.last(), Some(&"name"));
    }

    /// ...but never below the columns every layout keeps.
    #[test]
    fn displacing_stops_at_the_columns_every_layout_keeps() {
        // Too narrow for anything beyond the essentials: nothing is added and
        // nothing essential is taken away.
        let base = plan(30, false, false, false);
        let cols = with_measured(base.clone(), true, true, true, 30);
        assert_eq!(cols, base);
        let got: Vec<&str> = cols.iter().map(|c| c.id).collect();
        for kept in ["pid", "cpu", "mem", "name"] {
            assert!(got.contains(&kept), "{kept} dropped: {got:?}");
        }
    }
}
