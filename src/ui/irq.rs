//! Where interrupts land, under the per-core list in the CPU layout.
//!
//! Two strips — hardware and soft interrupts, one character per CPU, scaled
//! to the busiest — show at a glance whether the load is spread or all on
//! one core. Below them, the busiest sources and the CPU that takes each:
//! `NET_RX 30.1k/s cpu3 94%` in the warning colour is a NIC queue that wants
//! `irqbalance` or RPS.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table};

use crate::app::App;
use crate::metrics::irq::IrqSample;
use crate::ui::block;
use crate::ui::cpu::ramp_char;

/// Rows the panel wants for this sample: border, two strips, a header and
/// one per source.
pub fn wanted_height(s: &IrqSample) -> u16 {
    2 + 2 + 1 + s.sources.len() as u16
}

/// `850`, `12.3k`, `4.1M`: interrupt rates span six orders of magnitude.
pub fn rate_text(v: f64) -> String {
    match v {
        v if v >= 1e6 => format!("{:.1}M", v / 1e6),
        v if v >= 1e4 => format!("{:.0}k", v / 1e3),
        v if v >= 1e3 => format!("{:.1}k", v / 1e3),
        v => format!("{v:.0}"),
    }
}

/// One character per CPU, scaled to the busiest, cut to `width` with an
/// ellipsis rather than wrapping onto the table.
pub fn strip(values: &[f64], width: usize) -> String {
    let peak = values.iter().copied().fold(0.0, f64::max);
    let mut out: String = values
        .iter()
        .map(|v| if peak > 0.0 { ramp_char((v / peak * 100.0) as f32) } else { ' ' })
        .collect();
    if values.len() > width && width > 0 {
        out = out.chars().take(width - 1).collect();
        out.push('…');
    }
    out
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &App, s: &IrqSample) {
    let title = format!(
        " Interrupts  hard {}/s  soft {}/s ",
        rate_text(s.hard_total()),
        rate_text(s.soft_total())
    );
    let b = block(app, title);
    let inner = b.inner(area);
    f.render_widget(b, area);
    if inner.height < 2 {
        return;
    }
    let dim = Style::default().fg(app.theme.dim);
    let strip_w = inner.width.saturating_sub(5) as usize;
    let strips = vec![
        Line::from(vec![
            Span::styled("hard ", dim),
            Span::styled(strip(&s.hard_ps, strip_w), Style::default().fg(app.theme.accent)),
        ]),
        Line::from(vec![
            Span::styled("soft ", dim),
            Span::styled(strip(&s.soft_ps, strip_w), Style::default().fg(app.theme.ok)),
        ]),
    ];
    f.render_widget(Paragraph::new(strips), Rect { height: 2, ..inner });
    if inner.height < 4 {
        return;
    }

    let header = Row::new(["SOURCE", "RATE/s", "MOSTLY ON"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    let rows = s.sources.iter().map(|src| {
        let lopsided = src.is_lopsided(s.cpus.len());
        let on_style = if lopsided { Style::default().fg(app.theme.warn) } else { dim };
        let name = if src.soft { format!("{} (soft)", src.name) } else { src.name.clone() };
        Row::new(vec![
            Cell::from(Span::styled(name, Style::default().fg(app.theme.text))),
            Cell::from(Span::styled(rate_text(src.rate), Style::default().fg(app.theme.text))),
            Cell::from(Span::styled(
                format!("cpu{} {:.0}%", src.busiest_cpu, src.busiest_share * 100.0),
                on_style,
            )),
        ])
    });
    let widths = [Constraint::Min(16), Constraint::Length(7), Constraint::Length(12)];
    let table_area = Rect { y: inner.y + 2, height: inner.height - 2, ..inner };
    f.render_widget(Table::new(rows, widths).header(header), table_area);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_are_short_at_every_magnitude() {
        assert_eq!(rate_text(850.0), "850");
        assert_eq!(rate_text(1234.0), "1.2k");
        assert_eq!(rate_text(30_100.0), "30k");
        assert_eq!(rate_text(4_100_000.0), "4.1M");
    }

    #[test]
    fn a_strip_has_one_cell_per_cpu_and_says_when_it_was_cut() {
        assert_eq!(strip(&[0.0, 0.0, 100.0, 0.0], 10).chars().count(), 4);
        assert_eq!(strip(&[0.0; 4], 10), "    ", "nothing to scale against");
        let cut = strip(&[1.0; 64], 10);
        assert_eq!(cut.chars().count(), 10);
        assert!(cut.ends_with('…'));
    }
}
