//! The `D` popup: where a sample's time goes, and what sampling less often
//! would save.
//!
//! It reads the timings `[serve] collector_metrics` exports, for as long as
//! it is open. It changes nothing: what to do about a costly part is said
//! beside it, by the setting's name.

use std::time::Duration;

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};

use crate::app::App;
use crate::config::Config;
use crate::format::truncate_fit;
use crate::health::Spent;

/// One part of the average sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: &'static str,
    pub took: Duration,
    /// Of the whole sample, percent.
    pub share: f64,
    /// Percent of one thread's time given back by sampling half as often.
    pub saved: f64,
    /// What it covers, and the setting that makes it cheaper if there is one.
    pub about: String,
}

/// Percent of one thread's time that `took` is, once every `every`.
fn percent_of(took: Duration, every: Duration) -> f64 {
    took.as_secs_f64() * 100.0 / every.as_secs_f64().max(0.001)
}

/// What a part covers, and what turns it down.
fn about(part: &str, cfg: &Config) -> String {
    let base = match part {
        "refresh" => "the process list, CPU and memory, by sysinfo",
        "processes" => "each process's own files",
        "groups" => "containers, units and network namespaces",
        "cpu_memory" => "/proc/stat, meminfo and vmstat",
        "tcp" => "TCP, packet loss and kernel limits",
        "irq" => "interrupts",
        "exits" => "processes that ended",
        "units_storage" => "units, RAID, pools and SMART",
        "clock" => "the clock's state",
        "numa" => "memory nodes",
        "interfaces" => "network interfaces",
        "disks" => "filesystems and their throughput",
        "sensors" => "temperatures",
        "gpu" => "graphics cards",
        "pressure" => "pressure stall and this cgroup",
        "power" => "batteries and package power",
        "deleted" | "workers" => "picking up what other threads read",
        "between" => "putting the sample together",
        _ => "",
    };
    // Only what is on can be turned down.
    let mut knobs: Vec<&str> = Vec::new();
    match part {
        "processes" => {
            let p = &cfg.procs;
            let each = [
                (p.fds, "fds_interval_ms"),
                (p.pss, "pss_interval_ms"),
                (p.net, "net = false"),
                (p.wait, "wait = false"),
            ];
            knobs.extend(each.iter().filter(|(on, _)| *on).map(|(_, knob)| *knob));
        }
        "exits" if cfg.procs.exits => knobs.push("exits = false"),
        "refresh" if cfg.show_threads => knobs.push("show_threads = false, or H"),
        _ => {}
    }
    match (knobs.is_empty(), part) {
        (true, _) => base.to_string(),
        (false, "refresh") => format!("{base}: {}", knobs.join(", ")),
        (false, _) => format!("{base}: [procs] {}", knobs.join(", ")),
    }
}

/// The parts, longest first, and last whatever lies between them.
pub fn rows(spent: &Spent, cfg: &Config, refresh: Duration) -> Vec<Part> {
    let total = spent.total();
    if spent.samples == 0 || total.is_zero() {
        return Vec::new();
    }
    let part = |name, took: Duration| Part {
        name,
        took,
        share: took.as_secs_f64() * 100.0 / total.as_secs_f64(),
        saved: percent_of(took, refresh) / 2.0,
        about: about(name, cfg),
    };
    let mut out: Vec<Part> = spent.parts().into_iter().map(|(n, took)| part(n, took)).collect();
    let listed: Duration = out.iter().map(|p| p.took).sum();
    out.push(part("between", total.saturating_sub(listed)));
    out
}

fn took_text(took: Duration) -> String {
    let ms = took.as_secs_f64() * 1000.0;
    if ms < 9.995 { format!("{ms:.2} ms") } else { format!("{ms:.1} ms") }
}

/// What the sample costs now, and at two and four times the interval.
pub fn summary(spent: &Spent, refresh: Duration) -> String {
    let total = spent.total();
    let at = |times: u32| {
        let every = refresh * times;
        format!("{:.1}% every {:.1}s", percent_of(total, every), every.as_secs_f64())
    };
    let samples = if spent.samples == 1 { "sample" } else { "samples" };
    format!(
        "{} a sample, over {} {samples}: {} of one thread's time\nIt would be {}, or {} (refresh_ms, or -)",
        took_text(total),
        spent.samples,
        at(1),
        at(2),
        at(4)
    )
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &mut App) {
    let spent = app.timings.as_ref().map(|t| t.spent()).unwrap_or_default();
    let all = rows(&spent, &app.cfg, app.refresh);
    let title = " What crabmon costs ";
    let inner = super::popups::scroll_frame(f, area, app, title, all.len(), (90, 80));
    if all.is_empty() {
        let text = "timing the next sample…";
        f.render_widget(Paragraph::new(text).alignment(Alignment::Center), inner);
        return;
    }
    let areas = [Constraint::Length(3), Constraint::Min(1), Constraint::Length(2)];
    let [head, table, foot] = Layout::vertical(areas).areas(inner);
    let text = Style::default().fg(app.theme.text);
    f.render_widget(Paragraph::new(summary(&spent, app.refresh)).style(text), head);
    let note = "Elapsed time on the sampling thread, not CPU time. Drawing, and what threads of \
                their own read, are not in it.";
    f.render_widget(
        Paragraph::new(Line::from(note))
            .style(Style::default().fg(app.theme.dim))
            .wrap(Wrap { trim: true }),
        foot,
    );
    app.popup_height = table.height.saturating_sub(1).max(1) as usize;
    let about_w = (table.width as usize).saturating_sub(46);
    let body = all.iter().skip(app.popup_scroll).take(table.height as usize).map(|p| {
        Row::new(vec![
            Cell::from(Span::styled(p.name, Style::default().fg(app.theme.accent))),
            Cell::from(format!("{:>9}", took_text(p.took))),
            Cell::from(format!("{:>5.1}%", p.share)),
            Cell::from(format!("{:>7.2}%", p.saved)),
            Cell::from(Span::styled(
                truncate_fit(&p.about, about_w),
                Style::default().fg(app.theme.dim),
            )),
        ])
    });
    let widths = [
        Constraint::Length(14),
        Constraint::Length(9),
        Constraint::Length(6),
        Constraint::Length(12),
        Constraint::Min(8),
    ];
    let header = Row::new(["Part", "  Time", " Share", "Saved at 2x", "What it is"])
        .style(Style::default().add_modifier(Modifier::BOLD).fg(app.theme.title));
    f.render_widget(Table::new(body, widths).header(header), table);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::health::{TOTAL, Timings};

    fn spent() -> Spent {
        let t = Timings::default();
        let ms = Duration::from_millis;
        t.watch(true);
        t.add([("processes", ms(12)), ("disks", ms(6)), (TOTAL, ms(20))]);
        t.spent()
    }

    #[test]
    fn the_parts_add_up_and_half_as_often_saves_half() {
        let rows = rows(&spent(), &Config::default(), Duration::from_secs(1));
        let names: Vec<_> = rows.iter().map(|p| p.name).collect();
        assert_eq!(names, ["processes", "disks", "between"]);
        let shares: f64 = rows.iter().map(|p| p.share).sum();
        assert!((shares - 100.0).abs() < 1e-6);
        // 12 ms a second is 1.2%; every other second is 0.6% of it saved.
        assert!((rows[0].saved - 0.6).abs() < 1e-9, "{rows:?}");
        let text = summary(&spent(), Duration::from_secs(1));
        assert!(text.contains("2.0% every 1.0s") && text.contains("1.0% every 2.0s"), "{text}");
        assert!(text.contains("0.5% every 4.0s"), "{text}");
    }

    #[test]
    fn only_a_setting_that_is_on_is_offered_as_one_to_turn_down() {
        let mut cfg = Config::default();
        assert!(!about("processes", &cfg).contains("[procs]"));
        cfg.procs.fds = true;
        assert!(about("processes", &cfg).ends_with("[procs] fds_interval_ms"));
    }

    #[test]
    fn nothing_timed_yet_is_no_rows() {
        assert!(rows(&Spent::default(), &Config::default(), Duration::from_secs(1)).is_empty());
    }

    /// The acceptance test of the whole view: that nothing worth a tenth of
    /// a sample goes unnamed.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_parts_of_a_real_sample_are_within_a_tenth_of_it() {
        use crate::metrics::MetricSource;
        let mut source =
            crate::metrics::sysinfo_source::SysinfoSource::new(Vec::new(), false).unwrap();
        let timings = source.timings().unwrap();
        source.snapshot(Duration::from_millis(200));
        assert_eq!(timings.spent().samples, 0, "timed with nobody looking");
        timings.watch(true);
        for _ in 0..5 {
            source.snapshot(Duration::from_millis(200));
        }
        let spent = timings.spent();
        let listed: Duration = spent.parts().iter().map(|(_, took)| *took).sum();
        let share = listed.as_secs_f64() / spent.total().as_secs_f64();
        assert!((0.9..=1.0).contains(&share), "{share}: {spent:?}");
        for (name, _) in spent.parts() {
            assert!(!about(name, &Config::default()).is_empty(), "{name} is not explained");
        }
        timings.watch(false);
        source.snapshot(Duration::from_millis(200));
        assert_eq!(timings.spent().samples, 0);
    }
}
