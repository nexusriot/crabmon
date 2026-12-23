//! Per-mount usage gauges with live read/write throughput.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::Span;
use ratatui::widgets::{Cell, Gauge, Paragraph, Row, Table};

use crate::app::App;
use crate::format::{human_bps, human_bytes, human_duration, truncate_fit};
use crate::metrics::DiskRow;
use crate::ui::block;

/// Utilisation below this is ordinary background noise on any machine that is
/// doing anything at all, and annotating every row with it would crowd out the
/// figures the panel is actually for.
const BUSY_FROM: f64 = 0.5;

/// Longest ETA worth drawing. Past a week "it is filling" is not news, and
/// a label that always carries a number is one nobody reads.
pub const FILL_HORIZON: u64 = 7 * 24 * 3600;

/// `full in 3h 20m`, or nothing.
///
/// A percentage cannot ask this question: 95% of a 4 TB array is days of
/// warning and 95% of a 20 GB root is twenty minutes, and the same alert
/// fires far too late on one and far too early on the other.
pub fn fill_text(eta_secs: Option<u64>) -> String {
    match eta_secs {
        Some(eta) if eta <= FILL_HORIZON => format!("  full in {}", human_duration(eta)),
        _ => String::new(),
    }
}

pub fn disk_label(d: &DiskRow, mount_width: usize) -> String {
    disk_label_with(d, mount_width, None, None)
}

/// As `disk_label`, with the fill prediction the app has been measuring, and
/// what deleted files are holding where that is worth saying.
pub fn disk_label_with(
    d: &DiskRow,
    mount_width: usize,
    eta_secs: Option<u64>,
    deleted: Option<u64>,
) -> String {
    let io = if d.read_bps + d.write_bps < 1.0 {
        String::new()
    } else {
        format!("  R {}  W {}", human_bps(d.read_bps), human_bps(d.write_bps))
    };
    // Throughput alone cannot say a device is saturated: an NVMe serving small
    // random reads is pinned at a few MB/s, and the rates above draw that as
    // very nearly idle. Shown only once it is high enough to be the answer to
    // a question, so an idle panel stays readable.
    let busy = match d.util {
        Some(u) if u >= BUSY_FROM => match d.await_ms {
            Some(ms) => format!("  {:.0}% busy {:.1}ms", u * 100.0, ms),
            None => format!("  {:.0}% busy", u * 100.0),
        },
        _ => String::new(),
    };
    // A filesystem can run out of inodes with terabytes free, and then nothing
    // in a bytes-only gauge explains why writes are failing.
    let inodes = if d.inodes_are_the_problem() {
        format!("  {:.0}% inodes", d.inode_ratio() * 100.0)
    } else {
        String::new()
    };
    // How full it is does not matter while it does not work.
    if let Some(trouble) = d.trouble() {
        let sizes = match d.total {
            0 => String::new(),
            _ => format!("  {} / {}", human_bytes(d.used), human_bytes(d.total)),
        };
        return format!("{}  {trouble}{sizes}", truncate_fit(&d.mount, mount_width));
    }
    let held = match deleted {
        Some(bytes) => format!("  {} deleted but open", human_bytes(bytes)),
        None => String::new(),
    };
    format!(
        "{}  {} / {}{held}{inodes}{}{busy}{io}",
        truncate_fit(&d.mount, mount_width),
        human_bytes(d.used),
        human_bytes(d.total),
        fill_text(eta_secs)
    )
}

/// `md0 raid1 rebuilding [2/1] [U_] recovery 12.6%`.
pub fn array_label(a: &crate::metrics::storage::StorageArray) -> String {
    let mut parts = vec![a.name.clone()];
    // The level says more than the kind where there is one.
    parts.push(if a.level.is_empty() { a.kind.clone() } else { a.level.clone() });
    parts.push(a.state.label().to_string());
    if !a.detail.is_empty() {
        parts.push(a.detail.clone());
    }
    if let (Some(what), Some(pct)) = (&a.activity, a.progress) {
        parts.push(format!("{what} {pct:.1}%"));
    }
    parts.join(" ")
}

/// Rows the deleted files want below the mounts: a heading and up to ten.
fn deleted_height(app: &App) -> u16 {
    match &app.snap.deleted {
        Some(s) if !s.files.is_empty() => s.files.len().min(10) as u16 + 2,
        _ => 0,
    }
}

/// The deleted files taking up space, and who has to let go of each.
fn draw_deleted(f: &mut Frame<'_>, area: Rect, app: &App) {
    let Some(sample) = &app.snap.deleted else { return };
    let missed = match sample.unreadable {
        0 => String::new(),
        n => format!("; {n} processes not readable"),
    };
    let heading = format!(
        "Deleted but still open: {}{missed}. Freed when the process closes it or restarts.",
        human_bytes(sample.total())
    );
    let heading = Row::new([Cell::from(""), Cell::from(""), Cell::from(heading)])
        .style(Style::default().fg(app.theme.dim));
    let rows = sample.files.iter().map(|file| {
        let more = match file.holders {
            0 | 1 => String::new(),
            n => format!(" +{}", n - 1),
        };
        let clean = |s: &str| s.replace(|c: char| c.is_control(), "?");
        Row::new([
            Cell::from(format!("{:>10}", human_bytes(file.bytes))),
            Cell::from(format!("{} ({}){more}", clean(&file.process), file.pid)),
            Cell::from(clean(&file.path)),
        ])
        .style(Style::default().fg(app.theme.text))
    });
    let widths = [Constraint::Length(10), Constraint::Length(28), Constraint::Min(10)];
    f.render_widget(Table::new(std::iter::once(heading).chain(rows), widths), area);
}

pub fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let (r, w) = app.snap.disk_io_totals();
    let title = if r + w < 1.0 {
        " Disks ".to_string()
    } else {
        // The busiest device, not an average: two disks at 100% and 0% are not
        // a machine at 50%, and the pinned one is still what everything is
        // waiting on.
        let busy = match app.snap.disk_util_max() {
            Some(u) if u >= BUSY_FROM => format!("  {:.0}% busy", u * 100.0),
            _ => String::new(),
        };
        format!(" Disks  R {}  W {}{busy} ", human_bps(r), human_bps(w))
    };
    // A lost mirror changes nothing else on screen, so it goes in the title,
    // where it cannot be scrolled past or cut off by a short panel.
    let short = |d: &DiskRow| match d.stale_secs {
        Some(_) => format!("{} not responding", d.mount),
        None => format!("{} read-only", d.mount),
    };
    let mounts = app.snap.disks.iter().filter(|d| d.trouble().is_some()).map(short);
    let unhealthy: Vec<String> = app
        .snap
        .storage
        .iter()
        .filter(|a| a.state.is_unhealthy())
        .map(|a| format!("{} {}", a.name, a.state.label()))
        .chain(mounts)
        .collect();
    let title = match unhealthy.is_empty() {
        true => title,
        false => format!("{}! {} ", title, unhealthy.join(", ")),
    };
    let b = block(app, title);
    let inner = b.inner(area);
    f.render_widget(b, area);
    if inner.height == 0 {
        return;
    }

    if app.snap.disks.is_empty() && app.snap.storage.is_empty() {
        f.render_widget(
            Paragraph::new(Span::styled("no disks", Style::default().fg(app.theme.dim))),
            inner,
        );
        return;
    }

    // Arrays first, worst first: they are few, and the one that has lost a
    // disk is the row that matters most on the panel. A healthy SMART disk
    // is not news, so it waits until the mounts have had their lines; a
    // disk that has started to fail is, and goes up with the arrays.
    let is_quiet_disk =
        |a: &&crate::metrics::storage::StorageArray| a.kind == "smart" && !a.state.is_unhealthy();
    let (quiet, loud): (Vec<_>, Vec<_>) = app.snap.storage.iter().partition(is_quiet_disk);
    // Where the panel has a screen to itself, or most of one.
    let roomy = app.maximized == Some("disks") || app.cfg.layout == crate::ui::Layout::Io;
    let below = (inner.height as usize).saturating_sub(loud.len() + app.snap.disks.len()) as u16;
    let deleted = if roomy && below >= 3 { deleted_height(app).min(below) } else { 0 };
    if deleted > 0 {
        let top = inner.y + inner.height - deleted;
        draw_deleted(f, Rect { y: top + 1, height: deleted - 1, ..inner }, app);
    }
    let height = (inner.height - deleted) as usize;
    let arrays = loud.len().min(height);
    let shown = (height - arrays).min(app.snap.disks.len());
    let spare = (height - arrays - shown).min(quiet.len());
    let slots = Layout::default()
        .direction(Direction::Vertical)
        .constraints(vec![Constraint::Length(1); arrays + shown + spare])
        .split(inner);
    let draw_array = |f: &mut Frame<'_>, a: &crate::metrics::storage::StorageArray, slot: Rect| {
        let color = match a.state {
            crate::metrics::storage::ArrayState::Healthy => app.theme.ok,
            crate::metrics::storage::ArrayState::Rebuilding => app.theme.warn,
            _ => app.theme.crit,
        };
        f.render_widget(
            Paragraph::new(Span::styled(array_label(a), Style::default().fg(color))),
            slot,
        );
    };
    for (a, slot) in loud.iter().take(arrays).zip(slots.iter()) {
        draw_array(f, a, *slot);
    }
    for (a, slot) in quiet.iter().take(spare).zip(slots[arrays + shown..].iter()) {
        draw_array(f, a, *slot);
    }
    let slots = &slots[arrays..arrays + shown];

    let mount_width = (inner.width as usize / 3).clamp(6, 24);
    for (d, slot) in app.snap.disks.iter().take(shown).zip(slots.iter()) {
        // Full and red, whatever the last figures were: a nearly empty disk
        // that takes no writes would otherwise be a sliver of colour.
        let (ratio, colour) = match d.trouble() {
            Some(_) => (1.0, app.theme.crit),
            None => {
                let (warn, crit) = (app.cfg.thresholds.warn, app.cfg.thresholds.crit);
                (d.ratio(), app.theme.usage(d.ratio(), warn, crit))
            }
        };
        let gauge = Gauge::default().gauge_style(Style::default().fg(colour)).ratio(ratio).label(
            Span::styled(
                disk_label_with(
                    d,
                    mount_width,
                    app.fill_eta(&d.mount, d.total, d.used),
                    app.snap.deleted.as_ref().and_then(|s| s.notable(&d.mount, d.total)),
                ),
                Style::default().fg(app.theme.title),
            ),
        );
        f.render_widget(gauge, *slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "95% full" fires far too late on a 4 TB array and far too early on a
    /// 20 GB root. Time to full is the same number on both.
    #[test]
    fn a_filling_disk_says_when_it_will_be_full() {
        let d = DiskRow {
            mount: "/var".into(),
            total: 10_000_000_000,
            used: 9_000_000_000,
            ..Default::default()
        };
        let label = disk_label_with(&d, 18, Some(3600), None);
        assert!(label.contains("full in"), "{label}");
        assert!(label.contains("01:00:00") || label.contains("1h"), "{label}");
    }

    /// A disk that is not filling, or that will take a year, says nothing:
    /// a label that always carries a number is one nobody reads.
    #[test]
    fn a_disk_that_is_not_filling_soon_says_nothing_about_it() {
        let d = DiskRow { mount: "/".into(), total: 100, used: 1, ..Default::default() };
        assert!(!disk_label_with(&d, 18, None, None).contains("full in"));
        assert!(!disk_label_with(&d, 18, Some(FILL_HORIZON + 1), None).contains("full in"));
        assert!(disk_label_with(&d, 18, Some(FILL_HORIZON), None).contains("full in"));
    }

    #[test]
    fn a_mount_that_does_not_work_says_so_before_anything_else() {
        let d = DiskRow {
            mount: "/srv".into(),
            total: 1 << 40,
            used: 1 << 39,
            stale_secs: Some(90),
            ..Default::default()
        };
        assert_eq!(
            disk_label(&d, 18),
            "/srv  not responding, figures 01:30 old  512.0 GiB / 1.0 TiB"
        );
        let never = DiskRow { total: 0, used: 0, ..d.clone() };
        assert_eq!(disk_label(&never, 18), "/srv  not responding for 01:30");
        let ro = DiskRow { stale_secs: None, read_only: true, ..d };
        assert!(!disk_label(&ro, 18).contains("read-only"), "an image is meant to be");
        let turned = DiskRow { turned_read_only: true, ..ro };
        assert!(disk_label(&turned, 18).starts_with("/srv  turned read-only"));
    }

    #[test]
    fn idle_disks_omit_the_io_suffix() {
        let d = DiskRow {
            mount: "/".into(),
            total: 500_000_000_000,
            used: 250_000_000_000,
            ..Default::default()
        };
        let label = disk_label(&d, 18);
        assert!(!label.contains(" R "), "{label}");
        assert!(label.contains("232.8 GiB / 465.7 GiB"), "{label}");
    }

    #[test]
    fn inode_pressure_is_surfaced_only_when_it_is_worse_than_the_bytes() {
        // Plenty of space, almost no inodes: the failure mode a bytes gauge hides.
        let starved = DiskRow {
            mount: "/var".into(),
            total: 1_000_000_000,
            used: 100_000_000,
            inodes_total: 65_536,
            inodes_used: 64_800,
            ..Default::default()
        };
        assert!(disk_label(&starved, 18).contains("99% inodes"), "{}", disk_label(&starved, 18));

        // A filesystem where bytes are the binding constraint says nothing.
        let normal = DiskRow {
            mount: "/".into(),
            total: 100,
            used: 90,
            inodes_total: 1000,
            inodes_used: 100,
            ..Default::default()
        };
        assert!(!disk_label(&normal, 18).contains("inodes"));

        // Neither does one with no inode data at all.
        let unknown = DiskRow { mount: "/".into(), total: 100, used: 90, ..Default::default() };
        assert!(!disk_label(&unknown, 18).contains("inodes"));
    }

    #[test]
    fn a_saturated_device_says_so_even_when_its_throughput_looks_idle() {
        // 4 MB/s of small random reads, and the queue never empties. The rates
        // alone draw this as a disk doing almost nothing.
        let pinned = DiskRow {
            mount: "/".into(),
            total: 1_000_000_000_000,
            used: 100_000_000_000,
            read_bps: 4_000_000.0,
            util: Some(0.98),
            await_ms: Some(9.4),
            ..Default::default()
        };
        let label = disk_label(&pinned, 18);
        assert!(label.contains("98% busy"), "{label}");
        assert!(label.contains("9.4ms"), "{label}");
    }

    #[test]
    fn an_ordinary_disk_is_not_annotated_with_its_utilisation() {
        // Every machine doing anything has some non-zero utilisation, and a
        // percentage on every row crowds out what the panel is for.
        let ordinary = DiskRow {
            mount: "/".into(),
            total: 100,
            used: 50,
            read_bps: 2048.0,
            util: Some(0.04),
            await_ms: Some(0.3),
            ..Default::default()
        };
        assert!(!disk_label(&ordinary, 18).contains("busy"));

        // ...and a platform that publishes no utilisation says nothing at all,
        // rather than "0% busy", which would claim a measurement.
        let unknown = DiskRow { util: None, ..ordinary };
        assert!(!disk_label(&unknown, 18).contains("busy"));
    }

    #[test]
    fn a_busy_device_with_no_completed_requests_omits_the_latency() {
        // One enormous write in flight: the queue is full and nothing has
        // finished, so there is no average service time to report.
        let d = DiskRow {
            mount: "/".into(),
            total: 100,
            used: 50,
            write_bps: 500_000_000.0,
            util: Some(1.0),
            await_ms: None,
            ..Default::default()
        };
        let label = disk_label(&d, 18);
        assert!(label.contains("100% busy"), "{label}");
        assert!(!label.contains("ms"), "{label}");
    }

    #[test]
    fn busy_disks_show_read_and_write_rates() {
        let d = DiskRow {
            mount: "/var/lib/docker/overlay2".into(),
            total: 100,
            used: 50,
            read_bps: 2048.0,
            write_bps: 1_048_576.0,
            ..Default::default()
        };
        let label = disk_label(&d, 10);
        assert!(label.contains("R 2.0 KiB/s"), "{label}");
        assert!(label.contains("W 1.0 MiB/s"), "{label}");
        assert!(label.starts_with("/var/lib/…"), "{label}");
    }
}
