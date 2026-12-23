//! Network panels. The compact form lists interfaces with live rates; the
//! detail form adds RX/TX history charts.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Cell, Chart, Dataset, GraphType, Paragraph, Row, Table};

use crate::app::App;
use crate::format::{human_bps, human_bytes};
use crate::ui::block;

fn title(app: &App) -> String {
    let (rx, tx) = app.snap.net_totals(app.cfg.show_virtual_ifaces);
    let scope = if app.cfg.show_virtual_ifaces { "all" } else { "phys" };
    format!(" Network [{scope}]  ↓ {}  ↑ {} ", human_bps(rx), human_bps(tx))
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let b = block(app, title(app));
    let inner = b.inner(area);
    f.render_widget(b, area);
    if inner.height == 0 {
        return;
    }

    let header = Row::new(["Iface", "↓ rate", "↑ rate", "total"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));

    // TCP health takes the last line once there is room for it and a row.
    let tcp_line = app.snap.tcp.as_ref().filter(|_| inner.height >= 3).map(|t| {
        let mut spans = Vec::new();
        for (i, (text, alarming)) in summary(&app.snap, t).into_iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled(" · ", Style::default().fg(app.theme.dim)));
            }
            let fg = if alarming { app.theme.warn } else { app.theme.dim };
            spans.push(Span::styled(text, Style::default().fg(fg)));
        }
        Line::from(spans)
    });
    let table_area = Rect { height: inner.height - u16::from(tcp_line.is_some()), ..inner };

    let visible: Vec<_> = app
        .snap
        .nets
        .iter()
        .filter(|n| app.cfg.show_virtual_ifaces || !n.virtual_iface)
        .take(table_area.height.saturating_sub(1) as usize)
        .collect();

    let rows = visible.iter().map(|n| {
        let style = if n.virtual_iface {
            Style::default().fg(app.theme.dim)
        } else {
            Style::default().fg(app.theme.text)
        };
        Row::new(vec![
            Cell::from(Span::styled(n.name.clone(), style)),
            Cell::from(Span::styled(with_share(n.rx_bps, n), Style::default().fg(app.theme.ok))),
            Cell::from(Span::styled(
                with_share(n.tx_bps, n),
                Style::default().fg(app.theme.accent),
            )),
            Cell::from(Span::styled(human_bytes(n.rx_total + n.tx_total), style)),
        ])
    });

    let widths = [
        Constraint::Percentage(28),
        Constraint::Percentage(24),
        Constraint::Percentage(24),
        Constraint::Percentage(24),
    ];
    f.render_widget(Table::new(rows, widths).header(header), table_area);
    if let Some(line) = tcp_line {
        let footer = Rect { y: inner.y + inner.height - 1, height: 1, ..inner };
        f.render_widget(Paragraph::new(line), footer);
    }
}

/// The TCP line with what is lost elsewhere, and with the listener that is
/// not keeping up. Those come right after the counts: they are only there
/// when something is wrong, and the end of the line is what gets cut.
pub fn summary(
    snap: &crate::metrics::Snapshot,
    t: &crate::metrics::TcpHealth,
) -> Vec<(String, bool)> {
    use crate::metrics::listen::{LISTEN_SHOW_PERCENT, LISTEN_WARN_PERCENT};
    let mut parts = tcp_summary(t);
    let mut extra = Vec::new();
    let fullest =
        snap.listeners.iter().flatten().max_by(|a, b| a.percent().total_cmp(&b.percent()));
    if let Some(l) = fullest.filter(|l| l.percent() >= LISTEN_SHOW_PERCENT) {
        extra.push((l.label(), l.percent() >= LISTEN_WARN_PERCENT));
    }
    if let Some(loss) = &snap.loss {
        for (name, rate) in [("udp lost", loss.udp_ps), ("cpu drop", loss.softnet_ps)] {
            if rate > 0.0 {
                extra.push((format!("{name} {}/s", rate_text(rate)), true));
            }
        }
    }
    parts.splice(1..1, extra);
    parts
}

/// `450.2 KiB/s 94%`: a rate, and the link's share where that is a lot.
/// Below half it says nothing, or it would be on every row.
fn with_share(rate: f64, n: &crate::metrics::NetIface) -> String {
    match n.link_share() {
        Some(share) if share >= 0.5 && rate >= n.rx_bps.max(n.tx_bps) => {
            format!("{} {:.0}%", human_bps(rate), share * 100.0)
        }
        _ => human_bps(rate),
    }
}

/// `1G`, `100M`, `2.5G`; `-` where the driver does not know.
pub fn speed_text(mbps: Option<u32>) -> String {
    match mbps {
        None => "-".into(),
        Some(m) if m >= 1000 && m % 1000 == 0 => format!("{}G", m / 1000),
        Some(m) if m >= 1000 => format!("{:.1}G", f64::from(m) / 1000.0),
        Some(m) => format!("{m}M"),
    }
}

/// `tcp 87 est 40 tw 3 cw · retr 2.5% · drop 4/s · rst 0.5/s`.
///
/// Connection counts always, so the line has a stable shape; the rates only
/// once they are non-zero, because a listener dropping connections is the
/// thing to see and a row of `0/s` is the thing that hides it.
pub fn tcp_summary(t: &crate::metrics::TcpHealth) -> Vec<(String, bool)> {
    let mut counts = format!("tcp {} est", t.established);
    if let Some(tw) = t.time_wait {
        counts.push_str(&format!(" {tw} tw"));
    }
    if let Some(cw) = t.close_wait.filter(|n| *n > 0) {
        counts.push_str(&format!(" {cw} cw"));
    }
    let mut parts = vec![(counts, false)];
    if let Some(r) = t.retrans_percent.filter(|r| *r >= 0.05) {
        parts.push((format!("retr {r:.1}%"), r >= 1.0));
    }
    if let Some(d) = t.listen_drops_ps.filter(|d| *d > 0.0) {
        parts.push((format!("drop {}/s", rate_text(d)), true));
    }
    if t.resets_ps >= 0.05 {
        parts.push((format!("rst {}/s", rate_text(t.resets_ps)), false));
    }
    // Always shown where the table exists, so a creeping fill is seen before
    // it is a page; coloured from the point a burst can finish it off, and
    // then moved up beside the counts, because the end of this line is the
    // part a narrow panel cuts.
    if let Some(pct) = t.conntrack_percent() {
        let warn = pct >= crate::metrics::netstat::CONNTRACK_WARN_PERCENT;
        let at = if warn { 1 } else { parts.len() };
        parts.insert(at, (format!("ct {pct:.0}%"), warn));
    }
    parts
}

fn rate_text(v: f64) -> String {
    if v >= 10.0 { format!("{v:.0}") } else { format!("{v:.1}") }
}

/// `Layout::Io` variant: RX/TX history chart above the interface table.
pub fn draw_detail(f: &mut Frame<'_>, area: Rect, app: &App) {
    let b = block(app, title(app));
    let inner = b.inner(area);
    f.render_widget(b, area);
    if inner.height < 3 {
        return;
    }

    let slots = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(60), Constraint::Min(2)])
        .split(inner);

    let rx = app.net_rx_hist.points();
    let tx = app.net_tx_hist.points();
    if !rx.is_empty() {
        let peak = app.net_rx_hist.max().max(app.net_tx_hist.max()).max(1024.0);
        // Named once each, or every stretch would be in the legend.
        let mut datasets = Vec::new();
        for (name, data, colour) in [("rx", &rx, app.theme.ok), ("tx", &tx, app.theme.accent)] {
            for (i, line) in crate::history::History::stretches(data).enumerate() {
                let set = Dataset::default()
                    .marker(symbols::Marker::Braille)
                    .graph_type(GraphType::Line)
                    .style(Style::default().fg(colour))
                    .data(line);
                datasets.push(if i == 0 { set.name(name) } else { set });
            }
        }
        let chart = Chart::new(datasets)
            .x_axis(Axis::default().bounds([0.0, (rx.len().saturating_sub(1)).max(1) as f64]))
            .y_axis(Axis::default().bounds([0.0, peak]).labels(vec![
                Span::styled("0", Style::default().fg(app.theme.dim)),
                Span::styled(human_bps(peak), Style::default().fg(app.theme.dim)),
            ]));
        f.render_widget(chart, slots[0]);
    }

    let header = Row::new([
        "Iface",
        "↓ rate",
        "↑ rate",
        "↓ total",
        "↑ total",
        "err",
        "drop",
        "link",
        "use",
        "mac",
    ])
    .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    let rows =
        app.snap.nets.iter().filter(|n| app.cfg.show_virtual_ifaces || !n.virtual_iface).map(|n| {
            Row::new(vec![
                Cell::from(n.name.clone()),
                Cell::from(human_bps(n.rx_bps)),
                Cell::from(human_bps(n.tx_bps)),
                Cell::from(human_bytes(n.rx_total)),
                Cell::from(human_bytes(n.tx_total)),
                Cell::from((n.errors_rx + n.errors_tx).to_string()),
                Cell::from((n.drops_rx + n.drops_tx).to_string()),
                Cell::from(speed_text(n.speed_mbps)),
                Cell::from(
                    n.link_share().map_or_else(|| "-".into(), |s| format!("{:.0}%", s * 100.0)),
                ),
                Cell::from(n.mac.clone()),
            ])
        });
    let widths = [
        Constraint::Length(16),
        Constraint::Length(11),
        Constraint::Length(11),
        Constraint::Length(11),
        Constraint::Length(11),
        Constraint::Length(6),
        Constraint::Length(8),
        Constraint::Length(5),
        Constraint::Length(4),
        Constraint::Min(17),
    ];
    f.render_widget(Table::new(rows, widths).header(header), slots[1]);
}
