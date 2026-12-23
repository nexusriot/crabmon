//! The checks panel: the services of `[[probe]]` and the numbers of
//! `[[metric]]`. There only when one is configured.

use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use ratatui::widgets::{Cell, Row, Table};

use crate::app::App;
use crate::format::truncate_fit;
use crate::metrics::Snapshot;
use crate::metrics::command::printable;
use crate::metrics::probe::{Outcome, Probe};
use crate::ui::block;

/// Rows shown in the side column. Maximised (`M`) it shows all that fit.
const MAX_ROWS: usize = 8;

/// Days left at which a certificate is worth a warning.
const CERT_SOON_DAYS: f64 = 14.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Trouble,
    Unavailable,
    Soon,
    Fine,
    Waiting,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: String,
    pub text: String,
    pub state: State,
}

fn probe_row(p: &Probe, now: u64) -> Check {
    let days = p.cert_days(now);
    let cert = days.map(|d| match d {
        d if d < 0.0 => ", certificate expired".to_string(),
        d => format!(", certificate {d:.0}d"),
    });
    let (text, state) = match (p.outcome, p.trouble()) {
        (_, Some(why)) => (why, State::Trouble),
        (Outcome::Unknown, _) => match &p.error {
            Some(why) => (format!("not checked: {}", printable(why, 120)), State::Unavailable),
            None => ("not checked yet".into(), State::Waiting),
        },
        _ => {
            let took = p.latency_ms.map(|ms| format!(" {} ms", latency_text(ms)));
            let soon = days.is_some_and(|d| d < CERT_SOON_DAYS);
            let state = if soon { State::Soon } else { State::Fine };
            (format!("up{}{}", took.unwrap_or_default(), cert.unwrap_or_default()), state)
        }
    };
    Check { name: printable(&p.name, 64), text, state }
}

fn latency_text(ms: f64) -> String {
    if ms < 10.0 { format!("{ms:.1}") } else { format!("{ms:.0}") }
}

/// Everything there is to show: probes and then numbers, in the order of the
/// config, with what is wrong before what is not.
///
/// What is in `snap` may be another host's or a file's word, so all of it is
/// made printable here.
pub fn rows(snap: &Snapshot) -> Vec<Check> {
    let mut out: Vec<Check> =
        snap.probes.iter().map(|p| probe_row(p, snap.taken_at_unix)).collect();
    for m in &snap.custom {
        let row =
            |name: &str, text: String, state| Check { name: printable(name, 80), text, state };
        if let Some(why) = &m.error {
            out.push(row(
                &m.name,
                format!("unavailable: {}", printable(why, 160)),
                State::Unavailable,
            ));
        } else if m.values.is_empty() {
            out.push(row(&m.name, "not run yet".into(), State::Waiting));
        }
        for v in &m.values {
            out.push(row(&m.subject(&v.name), m.text(v.value), State::Fine));
        }
        if m.dropped > 0 {
            let more = format!("{} more values not kept", m.dropped);
            out.push(row(&m.name, more, State::Unavailable));
        }
    }
    // Stable, so the rest stays put from one sample to the next.
    out.sort_by_key(|c| if c.state <= State::Unavailable { c.state } else { State::Fine });
    out
}

/// The same for the text report, a line for each kind.
pub fn lines(snap: &Snapshot) -> Vec<String> {
    let list = |snap: &Snapshot| {
        let all = rows(snap);
        all.iter().map(|c| format!("{} {}", c.name, c.text)).collect::<Vec<_>>().join("   ")
    };
    let only = |probes, custom| Snapshot {
        probes,
        custom,
        taken_at_unix: snap.taken_at_unix,
        ..Default::default()
    };
    let mut out = Vec::new();
    if !snap.probes.is_empty() {
        out.push(format!("probes  {}", list(&only(snap.probes.clone(), Vec::new()))));
    }
    if !snap.custom.is_empty() {
        out.push(format!("metrics  {}", list(&only(Vec::new(), snap.custom.clone()))));
    }
    out
}

pub fn has_content(app: &App) -> bool {
    !app.snap.probes.is_empty() || !app.snap.custom.is_empty()
}

pub fn height(app: &App) -> u16 {
    rows(&app.snap).len().clamp(1, MAX_ROWS) as u16 + 2
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let b = block(app, " Checks ");
    let inner = b.inner(area);
    f.render_widget(b, area);
    let room = inner.height as usize;
    if room == 0 {
        return;
    }
    let mut all = rows(&app.snap);
    if all.len() > room {
        let hidden = all.len() - (room - 1);
        all.truncate(room - 1);
        let text = format!("+{hidden} more");
        all.push(Check { name: String::new(), text, state: State::Waiting });
    }
    let longest = all.iter().map(|c| c.name.chars().count()).max().unwrap_or(0);
    let name_w = longest.min(inner.width as usize / 2).max(4);
    let text_w = (inner.width as usize).saturating_sub(name_w + 1);
    let table = all.iter().map(|c| {
        let style = match c.state {
            State::Trouble => Style::default().fg(app.theme.crit).add_modifier(Modifier::BOLD),
            State::Unavailable | State::Soon => Style::default().fg(app.theme.warn),
            State::Fine => Style::default().fg(app.theme.text),
            State::Waiting => Style::default().fg(app.theme.dim),
        };
        Row::new(vec![
            Cell::from(Span::styled(
                truncate_fit(&c.name, name_w),
                Style::default().fg(app.theme.text),
            )),
            Cell::from(Span::styled(truncate_fit(&c.text, text_w), style)),
        ])
    });
    let widths = [Constraint::Length(name_w as u16), Constraint::Min(4)];
    f.render_widget(Table::new(table, widths), inner);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::custom::{CustomMetric, Value};

    fn snap() -> Snapshot {
        let probe = |name: &str, outcome, ms| Probe {
            name: name.into(),
            outcome,
            latency_ms: ms,
            at_unix: Some(1),
            ..Default::default()
        };
        Snapshot {
            taken_at_unix: 1_000_000,
            probes: vec![
                Probe {
                    cert_expires_unix: Some(1_000_000 + 9 * 86_400),
                    ..probe("api", Outcome::Up, Some(12.3))
                },
                probe("db", Outcome::Refused, None),
                Probe { name: "new".into(), ..Default::default() },
            ],
            custom: vec![
                CustomMetric {
                    name: "queue".into(),
                    values: vec![Value { name: "high".into(), value: 1204.0 }],
                    ..Default::default()
                },
                CustomMetric {
                    name: "lag\x1b[2J".into(),
                    error: Some("exit 1: \x1b]0;pwned\x07no".into()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn what_is_wrong_comes_first_and_what_is_unknown_is_not_called_down() {
        let rows = rows(&snap());
        let texts: Vec<String> = rows.iter().map(|c| format!("{} {}", c.name, c.text)).collect();
        assert_eq!(texts[0], "db connection refused");
        assert!(texts[1].starts_with("lag[2J unavailable: exit 1"), "{texts:?}");
        assert_eq!(texts[2], "api up 12 ms, certificate 9d");
        assert_eq!(texts[3], "new not checked yet");
        assert_eq!(texts[4], "queue/high 1204");
        assert_eq!(rows[2].state, State::Soon);
    }

    #[test]
    fn nothing_from_a_frame_can_drive_the_terminal() {
        let s = snap();
        let all = lines(&s).join("\n");
        assert!(!all.contains('\x1b') && !all.contains('\x07'), "{all:?}");
        assert!(all.starts_with("probes  db connection refused"), "{all}");
        assert!(lines(&Snapshot::default()).is_empty());
    }
}
