//! Memory and CPU per NUMA node, on machines with more than one.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::widgets::{Cell, Row, Table};

use crate::app::App;
use crate::format::{human_bps, human_bytes, truncate_fit};
use crate::ui::block;

/// Nodes drawn. A machine partitioned into more shows the first of them.
const MAX_ROWS: usize = 16;

pub fn height(app: &App) -> u16 {
    app.snap.numa.len().min(MAX_ROWS) as u16 + 3
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let b = block(app, " NUMA nodes ");
    let inner = b.inner(area);
    f.render_widget(b, area);
    let t = &app.cfg.thresholds;
    let share =
        |percent: Option<f64>| match percent {
            Some(p) => Cell::from(format!("{p:>5.1}%"))
                .style(Style::default().fg(app.theme.usage(p / 100.0, t.warn, t.crit))),
            None => Cell::from("     -").style(Style::default().fg(app.theme.dim)),
        };
    let rows = app.snap.numa.iter().take(MAX_ROWS).map(|n| {
        let spill = n.spill_bps.unwrap_or(0.0);
        let cpus = if n.cpus.is_empty() { "none" } else { &n.cpus };
        Row::new([
            Cell::from(format!("{:>4}", n.id)),
            share(n.cpu_percent),
            share(n.mem_percent()),
            Cell::from(format!("{} / {}", human_bytes(n.mem_used), human_bytes(n.mem_total))),
            Cell::from(human_bps(spill)).style(Style::default().fg(match spill {
                s if s >= 1.0 => app.theme.warn,
                _ => app.theme.dim,
            })),
            Cell::from(truncate_fit(cpus, 40)),
        ])
        .style(Style::default().fg(app.theme.text))
    });
    let widths = [
        Constraint::Length(4),
        Constraint::Length(6),
        Constraint::Length(6),
        Constraint::Length(23),
        Constraint::Length(12),
        Constraint::Min(4),
    ];
    let header = Row::new(["Node", "CPU", "Memory", "Used / total", "Spilled", "CPUs"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(rows, widths).header(header), inner);
}
