//! Rendering. Panels draw from `App` and nothing else, so the whole dashboard
//! can be rendered onto a `TestBackend` and asserted on. The process table is
//! the one panel that takes `&mut App`: it records the geometry it drew so a
//! later mouse click can be mapped back to a row or a column header.

pub mod checks;
pub mod cost;
pub mod cpu;
pub mod disks;
pub mod fleet;
pub mod gpu;
pub mod header;
pub mod irq;
pub mod kernel;
pub mod mem;
pub mod net;
pub mod numa;
pub mod popups;
pub mod power;
pub mod procs;
pub mod psi;
pub mod sensors;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout as RLayout, Rect};
use ratatui::style::Style;
use ratatui::widgets::{Block, Borders};
use serde::{Deserialize, Serialize};

use crate::app::{App, Mode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    /// Everything at once: CPU, memory, processes, and the right-hand column.
    Dashboard,
    /// Process table using the full width.
    Processes,
    /// Per-core detail.
    Cpu,
    /// Network, disks and GPU.
    Io,
    /// One row per host, when crabmon is watching several at once.
    Fleet,
}

/// Whether the dashboard collapses to its small-screen form.
///
/// A handheld such as the uConsole shows about 100 columns by 30 rows at a
/// readable size, and the full dashboard — CPU history, two bars, a side
/// column of eight panels — leaves the process table a sliver of that.
/// Compact keeps the vitals to a few lines and gives the rest to processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compact {
    /// Compact when the terminal is smaller than `COMPACT_BELOW`.
    #[default]
    Auto,
    On,
    Off,
}

/// Narrower or shorter than this, `auto` picks the compact dashboard.
pub const COMPACT_BELOW: (u16, u16) = (100, 30);

impl Compact {
    pub fn name(self) -> &'static str {
        match self {
            Compact::Auto => "auto",
            Compact::On => "on",
            Compact::Off => "off",
        }
    }

    /// `auto` → `on` → `off` → `auto`, which is what the `C` key walks.
    pub fn next(self) -> Compact {
        match self {
            Compact::Auto => Compact::On,
            Compact::On => Compact::Off,
            Compact::Off => Compact::Auto,
        }
    }

    pub fn parse(s: &str) -> Option<Compact> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Compact::Auto),
            "on" | "true" | "yes" => Some(Compact::On),
            "off" | "false" | "no" => Some(Compact::Off),
            _ => None,
        }
    }

    /// Whether a terminal of this size gets the compact dashboard.
    pub fn applies(self, width: u16, height: u16) -> bool {
        match self {
            Compact::On => true,
            Compact::Off => false,
            Compact::Auto => width < COMPACT_BELOW.0 || height < COMPACT_BELOW.1,
        }
    }
}

/// Every layout, in the order `Tab` cycles them.
///
/// A list rather than a hand-maintained one in the docs tests, for the reason
/// `ALL_SORTS` and `ALL_ALERT_KINDS` exist: the test that checks the README
/// names every layout was checking a copy, so `fleet` was added to the code
/// and to the prose without anything verifying the two agreed.
pub const ALL_LAYOUTS: [Layout; 5] =
    [Layout::Dashboard, Layout::Processes, Layout::Cpu, Layout::Io, Layout::Fleet];

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Layout::Dashboard => "dashboard",
            Layout::Processes => "processes",
            Layout::Cpu => "cpu",
            Layout::Io => "io",
            Layout::Fleet => "fleet",
        }
    }

    pub fn parse(s: &str) -> Option<Layout> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dashboard" | "dash" => Some(Layout::Dashboard),
            "processes" | "procs" => Some(Layout::Processes),
            "cpu" => Some(Layout::Cpu),
            "io" => Some(Layout::Io),
            "fleet" | "hosts" => Some(Layout::Fleet),
            _ => None,
        }
    }
}

/// Every panel `panel_order` can name, in the default order.
///
/// A list rather than seven string literals buried in a `match`, for the same
/// reason `ALL_SORTS` and `ALL_ALERT_KINDS` exist: the config validator and
/// the docs tests both need to know what the real set is, and a name that only
/// appears inside the draw code is a name nothing can check.
pub const SIDE_PANELS: [&str; 9] =
    ["net", "checks", "psi", "kernel", "sensors", "disks", "power", "gpu", "cgroup"];

pub fn is_side_panel(name: &str) -> bool {
    SIDE_PANELS.contains(&name)
}

pub fn block<'a>(app: &App, title: impl Into<String>) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(app.theme.border))
        .title(ratatui::text::Span::styled(title.into(), Style::default().fg(app.theme.title)))
}

/// Split a rect into vertical slices, dropping any that would be zero-height.
fn rows(area: Rect, constraints: Vec<Constraint>) -> Vec<Rect> {
    RLayout::default().direction(Direction::Vertical).constraints(constraints).split(area).to_vec()
}

pub fn draw(f: &mut Frame<'_>, app: &mut App) {
    let size = f.area();
    if size.width < 20 || size.height < 6 {
        // Too small for any panel; say so rather than panicking on a layout.
        f.render_widget(ratatui::widgets::Paragraph::new("terminal too small"), size);
        return;
    }

    let header_h = if app.cfg.panels.header { 3 } else { 0 };
    let status_h = 1;
    let chunks = rows(
        size,
        vec![Constraint::Length(header_h), Constraint::Min(3), Constraint::Length(status_h)],
    );
    if app.cfg.panels.header {
        header::draw(f, chunks[0], app);
    }
    // A maximised panel replaces the layout, whichever it is. One that has
    // gone — the GPU unplugged, a replay frame without pressure — gives the
    // layout back rather than an empty screen.
    let maximized = app.maximized.filter(|m| maximizable(app).contains(m));
    match (maximized, app.cfg.layout) {
        (Some(name), _) => draw_panel(f, chunks[1], app, name),
        (None, layout) => draw_layout(f, chunks[1], app, layout, size),
    }
    header::draw_status(f, chunks[2], app);
    draw_popup(f, size, app);
}

fn draw_layout(f: &mut Frame<'_>, area: Rect, app: &mut App, layout: Layout, size: Rect) {
    match layout {
        Layout::Dashboard if app.cfg.compact.applies(size.width, size.height) => {
            draw_compact(f, area, app)
        }
        Layout::Dashboard => draw_dashboard(f, area, app),
        Layout::Processes => procs::draw(f, area, app),
        Layout::Cpu => cpu::draw_detail(f, area, app),
        Layout::Io => draw_io(f, area, app),
        Layout::Fleet => fleet::draw(f, area, app),
    }
}

fn draw_popup(f: &mut Frame<'_>, size: Rect, app: &mut App) {
    match app.mode {
        Mode::SignalMenu => popups::signal_menu(f, size, app),
        Mode::ConfirmKill => popups::confirm_kill(f, size, app),
        Mode::Renice => popups::renice(f, size, app),
        Mode::Affinity => popups::affinity(f, size, app),
        Mode::IoPriority => popups::ioprio(f, size, app),
        Mode::Detail => popups::detail(f, size, app),
        Mode::Help => popups::help(f, size, app),
        Mode::Alerts => popups::alerts(f, size, app),
        Mode::AuditLog => popups::audit_log(f, size, app),
        Mode::FleetSearch => popups::fleet_search(f, size, app),
        Mode::Connections => popups::connections(f, size, app),
        Mode::Exits => popups::exits(f, size, app),
        Mode::Cost => cost::draw(f, size, app),
        Mode::Profile => popups::profile(f, size, app),
        Mode::Events => popups::events(f, size, app),
        Mode::Seek => popups::seek(f, size, app),
        Mode::Unit => popups::unit(f, size, app),
        Mode::Silence => popups::silence(f, size, app),
        Mode::Note => popups::note(f, size, app),
        Mode::Normal | Mode::Filter => {}
    }
}

/// The vitals the compact dashboard shows, one string per line.
///
/// Pure so it can be asserted on without a terminal. Each line is built from
/// segments that drop out when the machine has nothing to say — no battery,
/// no sensors — instead of reading `n/a`, and is cut to `width` rather than
/// left to wrap into the table below it.
pub fn compact_lines(app: &App, width: usize) -> Vec<String> {
    use crate::format::{compact_bytes, human_duration, truncate_fit};
    let snap = &app.snap;

    let mut vitals = vec![
        format!("CPU {:>3.0}%", snap.cpu.avg()),
        format!(
            "MEM {:>3.0}% {}/{}",
            snap.mem.ratio() * 100.0,
            compact_bytes(snap.mem.used),
            compact_bytes(snap.mem.total)
        ),
    ];
    if snap.mem.swap_total > 0 {
        vitals.push(format!("SWP {:>3.0}%", snap.mem.swap_ratio() * 100.0));
    }
    vitals.push(format!("LOAD {:.2}", snap.host.load[0]));

    let (rx, tx) = snap.net_totals(app.cfg.show_virtual_ifaces);
    let mut io = vec![format!("NET ↓{} ↑{}", compact_bytes(rx as u64), compact_bytes(tx as u64))];
    if let Some(util) = snap.disk_util_max() {
        io.push(format!("DISK {util:.0}%"));
    }
    if let Some(hot) = snap
        .sensors
        .iter()
        .map(|s| s.temp)
        .fold(None, |a: Option<f32>, t| Some(a.map_or(t, |x| x.max(t))))
    {
        io.push(format!("TEMP {hot:.0}°C"));
    }
    for b in &snap.power.batteries {
        let arrow = if b.is_charging() {
            "↑"
        } else if b.is_discharging() {
            "↓"
        } else {
            ""
        };
        let mut text = format!("BAT {:.0}%{arrow}", b.percent);
        if let Some(secs) = b.time_remaining_secs {
            text.push(' ');
            text.push_str(&human_duration(secs));
        }
        if let Some(w) = b.power_w {
            text.push_str(&format!(" {}", power::watts_text(Some(w)).trim()));
        }
        io.push(text);
    }

    // The backlight is the biggest draw a handheld has, and the one a person
    // can change; it earns a place beside the battery it is draining.
    for b in &snap.power.backlights {
        io.push(format!("BRT {:.0}%", b.percent()));
    }

    let mut lines = vec![vitals.join("  "), io.join("  ")];

    // Trouble last and loud: the board's own warning, then alerts. These are
    // the lines worth a row of a screen this small.
    if let Some((text, Some(true))) = power::throttle_text(&snap.power.soc) {
        lines.push(format!("! {text}"));
    }
    lines.iter().map(|l| truncate_fit(l, width)).collect()
}

/// The small-screen dashboard: a few lines of vitals, then the process table
/// over the full width.
fn draw_compact(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let width = area.width.saturating_sub(2) as usize;
    let lines = compact_lines(app, width);
    let h = (lines.len() as u16 + 2).min(area.height.saturating_sub(3));
    let slots = rows(area, vec![Constraint::Length(h), Constraint::Min(3)]);

    let b = block(app, " crabmon ");
    let inner = b.inner(slots[0]);
    f.render_widget(b, slots[0]);
    let text: Vec<ratatui::text::Line> = lines
        .into_iter()
        .map(|l| {
            // The warning line is the only one starting with `!`.
            let style = if l.starts_with('!') {
                Style::default().fg(app.theme.crit)
            } else {
                Style::default().fg(app.theme.text)
            };
            ratatui::text::Line::from(ratatui::text::Span::styled(l, style))
        })
        .collect();
    f.render_widget(ratatui::widgets::Paragraph::new(text), inner);

    if app.cfg.panels.procs {
        procs::draw(f, slots[1], app);
    }
}

fn draw_dashboard(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let cols = RLayout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(area);

    let mut left = Vec::new();
    if app.cfg.panels.cpu {
        left.push(Constraint::Length(8));
    }
    if app.cfg.panels.mem {
        left.push(Constraint::Length(3));
        left.push(Constraint::Length(3));
    }
    left.push(Constraint::Min(5));
    let slots = rows(cols[0], left);

    let mut i = 0;
    if app.cfg.panels.cpu {
        cpu::draw(f, slots[i], app);
        i += 1;
    }
    if app.cfg.panels.mem {
        mem::draw_memory(f, slots[i], app);
        mem::draw_swap(f, slots[i + 1], app);
        i += 2;
    }
    if app.cfg.panels.procs {
        procs::draw(f, slots[i], app);
    }

    draw_side_column(f, cols[1], app);
}

/// A side panel's place in the column, or `None` when it is switched off or
/// has nothing to show here.
fn side_panel(app: &App, name: &str) -> Option<(&'static str, Constraint)> {
    Some(match name {
        "net" if app.cfg.panels.net => ("net", Constraint::Length(7)),
        "checks" if app.cfg.panels.checks && checks::has_content(app) => {
            ("checks", Constraint::Length(checks::height(app)))
        }
        "sensors" if app.cfg.panels.sensors => ("sensors", Constraint::Length(7)),
        "disks" if app.cfg.panels.disks => ("disks", Constraint::Min(4)),
        "gpu" if app.cfg.panels.gpu && !app.snap.gpus.is_empty() => {
            ("gpu", Constraint::Length(app.snap.gpus.len() as u16 + 3))
        }
        "cgroup" if app.cfg.panels.cgroup && app.snap.cgroup.is_some() => {
            ("cgroup", Constraint::Length(4))
        }
        "psi" if app.cfg.panels.psi && app.snap.psi.is_available() => {
            ("psi", Constraint::Length(6))
        }
        // Only when there is something to say, or a reason there is
        // not: a panel that reads "nothing reported" on every healthy
        // machine for ever is a panel nobody looks at.
        "kernel" if app.cfg.panels.kernel && kernel::has_content(app) => {
            ("kernel", Constraint::Length(kernel::height(app)))
        }
        "power" if app.cfg.panels.power && app.snap.power.is_available() => {
            ("power", Constraint::Length(power::height(app)))
        }
        _ => return None,
    })
}

/// The panels `M` can draw over the whole layout, in the order it visits
/// them: CPU, memory and processes, then the side column in `panel_order`.
/// Network and disks get their detailed forms.
pub fn maximizable(app: &App) -> Vec<&'static str> {
    let mut out = Vec::new();
    if app.cfg.panels.cpu {
        out.push("cpu");
    }
    if app.cfg.panels.mem {
        out.push("mem");
    }
    if app.cfg.panels.procs {
        out.push("procs");
    }
    for name in &app.cfg.panel_order {
        if let Some((name, _)) = side_panel(app, name)
            && !out.contains(&name)
        {
            out.push(name);
        }
    }
    out
}

/// One panel by name, in `area`.
fn draw_panel(f: &mut Frame<'_>, area: Rect, app: &mut App, name: &str) {
    match name {
        // The per-core detail: a whole screen of CPU is the one with a bar
        // for every core and their clocks.
        "cpu" => cpu::draw_detail(f, area, app),
        "mem" => {
            let mut slots = vec![Constraint::Length(3), Constraint::Length(3)];
            if app.snap.cgroup.is_some() {
                slots.push(Constraint::Length(4));
            }
            slots.push(Constraint::Min(0));
            let mut slots = rows(area, slots).to_vec();
            // Below the breakdown where there is room for both; the CPU
            // layout has the nodes too.
            if let Some(last) = slots.last_mut()
                && !app.snap.numa.is_empty()
                && last.height >= mem::BREAKDOWN_HEIGHT + numa::height(app)
            {
                let split = rows(
                    *last,
                    vec![
                        Constraint::Length(mem::BREAKDOWN_HEIGHT),
                        Constraint::Length(numa::height(app)),
                    ],
                );
                *last = split[0];
                numa::draw(f, split[1], app);
            }
            mem::draw_memory(f, slots[0], app);
            mem::draw_swap(f, slots[1], app);
            if app.snap.cgroup.is_some() {
                mem::draw_cgroup(f, slots[2], app);
            }
            mem::draw_breakdown(f, slots[slots.len() - 1], app);
        }
        "procs" => procs::draw(f, area, app),
        "net" => net::draw_detail(f, area, app),
        "checks" => checks::draw(f, area, app),
        "sensors" => sensors::draw(f, area, app),
        "disks" => disks::draw(f, area, app),
        "gpu" => gpu::draw(f, area, app),
        "cgroup" => mem::draw_cgroup(f, area, app),
        "psi" => psi::draw(f, area, app),
        "kernel" => kernel::draw(f, area, app),
        "power" => power::draw(f, area, app),
        _ => {}
    }
}

/// The right-hand column, ordered by `panel_order` in the config.
fn draw_side_column(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let panels: Vec<(&str, Constraint)> =
        app.cfg.panel_order.iter().filter_map(|name| side_panel(app, name)).collect();
    if panels.is_empty() {
        return;
    }
    let slots = rows(area, panels.iter().map(|(_, c)| *c).collect());
    for ((name, _), slot) in panels.iter().zip(slots) {
        match *name {
            // The column's network panel is the short one; `draw_panel`
            // gives a maximised one the per-interface detail.
            "net" => net::draw(f, slot, app),
            name => draw_panel(f, slot, app, name),
        }
    }
}

fn draw_io(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let gpu_h = if app.cfg.panels.gpu && !app.snap.gpus.is_empty() {
        app.snap.gpus.len() as u16 + 3
    } else {
        0
    };
    let slots =
        rows(area, vec![Constraint::Percentage(50), Constraint::Min(4), Constraint::Length(gpu_h)]);
    net::draw_detail(f, slots[0], app);
    disks::draw(f, slots[1], app);
    if gpu_h > 0 {
        gpu::draw(f, slots[2], app);
    }
}

/// Centred popup rect, clamped so it always fits on screen.
pub fn centered_rect(pct_x: u16, pct_y: u16, area: Rect) -> Rect {
    // Widen before multiplying: `area.width * pct_x` overflows u16 from about
    // 860 columns up, so on an ultrawide or a large tmux pane the popup wrapped
    // to a sliver instead of growing. The clamp floors are themselves capped by
    // the area, because `clamp` asserts `min <= max`.
    let w = ((area.width as u32 * pct_x as u32 / 100) as u16).clamp(10.min(area.width), area.width);
    let h =
        ((area.height as u32 * pct_y as u32 / 100) as u16).clamp(3.min(area.height), area.height);
    Rect {
        x: area.x + (area.width - w) / 2,
        y: area.y + (area.height - h) / 2,
        width: w,
        height: h,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layout_is_in_the_list_and_parses_from_its_own_name() {
        for l in ALL_LAYOUTS {
            assert_eq!(Layout::parse(l.name()), Some(l), "{}", l.name());
        }
        // ...and cycling visits all of them, which is what makes the list the
        // real set rather than a convenient subset.
        let mut seen = vec![ALL_LAYOUTS[0]];
        while seen.len() < ALL_LAYOUTS.len() {
            let next = seen[seen.len() - 1].next();
            assert!(!seen.contains(&next), "the cycle is shorter than the list");
            seen.push(next);
        }
        assert_eq!(seen[seen.len() - 1].next(), ALL_LAYOUTS[0], "the cycle must close");
    }

    #[test]
    fn layout_names_round_trip() {
        assert_eq!(Layout::parse("nope"), None);
        // The aliases, which the round trip above cannot reach.
        assert_eq!(Layout::parse("dash"), Some(Layout::Dashboard));
        assert_eq!(Layout::parse("procs"), Some(Layout::Processes));
        assert_eq!(Layout::parse("hosts"), Some(Layout::Fleet));
    }

    #[test]
    fn cycling_layouts_forward_then_back_returns_to_the_start() {
        for l in ALL_LAYOUTS {
            assert_eq!(l.next().prev(), l);
        }
    }

    #[test]
    fn popups_stay_inside_tiny_terminals() {
        let area = Rect { x: 0, y: 0, width: 12, height: 5 };
        let p = centered_rect(80, 60, area);
        assert!(p.x + p.width <= area.width);
        assert!(p.y + p.height <= area.height);
        assert!(p.width >= 10 && p.height >= 3);
    }

    /// `area.width * pct` is u16 arithmetic, so it overflowed from about 860
    /// columns up and the popup collapsed to a sliver on a wide terminal.
    #[test]
    fn popups_scale_on_terminals_wide_enough_to_overflow_the_arithmetic() {
        for width in [80u16, 862, 863, 1024, 2000, u16::MAX] {
            let area = Rect { x: 0, y: 0, width, height: 60 };
            let r = centered_rect(72, 60, area);
            assert!(r.width <= width, "{width}: popup is wider than the screen");
            assert!(
                r.width as u32 >= (width as u32 * 72 / 100).min(width as u32) - 1,
                "{width}: popup collapsed to {} columns",
                r.width
            );
            assert!(r.x + r.width <= width, "{width}: popup runs off the right edge");
        }
    }

    /// `clamp` asserts `min <= max`, so the floors must themselves be capped.
    #[test]
    fn a_popup_on_a_terminal_smaller_than_its_floor_does_not_panic() {
        for (w, h) in [(1u16, 1u16), (5, 2), (9, 3), (0, 0)] {
            let r = centered_rect(72, 60, Rect { x: 0, y: 0, width: w, height: h });
            assert!(r.width <= w && r.height <= h);
        }
    }
}
