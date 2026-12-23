//! `--report`: a recording as one self-contained HTML page.
//!
//! A recording is the best evidence an incident leaves, and the worst thing
//! to attach to a ticket: it needs crabmon to read, a terminal to read it in,
//! and someone willing to scrub through it. The report is what they would
//! have found — the charts over the whole capture with every alert, kernel
//! event and note marked on them, the processes that peaked, and the units
//! that failed — as a file that opens in any browser, offline, years later.
//!
//! The page has no scripts and loads nothing: charts are inline SVG and the
//! style is inline CSS. Everything taken from the recording is escaped,
//! because process names and notes are whatever somebody typed. Command
//! lines and environments are left out entirely — the page is made to be
//! passed around, and those are where credentials live.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use crate::format::{human_bps, human_bytes, human_duration};
use crate::metrics::command::printable;
use crate::metrics::{HostInfo, Snapshot};
use crate::record::MarkerKind;

/// Points drawn per chart line. A day of 1-second frames is 86 400 points,
/// which no chart is wide enough for; buckets keep their maximum, because
/// the spike is what the report is for.
pub const MAX_POINTS: usize = 720;

/// Lines one chart has colours for.
const LINES_PER_CHART: usize = 3;

/// Charts drawn for probes and metrics of the user's own.
const MAX_NAMED_CHARTS: usize = 100;

/// Processes listed in each "peaked" table.
pub const TOP_PROCESSES: usize = 10;

/// How a chart's values are written on its axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Percent,
    BytesPerSec,
    PerSec,
    Bytes,
    Millis,
    Plain,
}

impl Unit {
    fn text(self, v: f64) -> String {
        match self {
            Unit::Percent => format!("{v:.0}%"),
            Unit::BytesPerSec => human_bps(v),
            Unit::PerSec => format!("{}/s", crate::ui::irq::rate_text(v)),
            Unit::Bytes => crate::format::human_bytes(v.max(0.0) as u64),
            Unit::Millis => format!("{} ms", crate::metrics::custom::number_text(v)),
            Unit::Plain => {
                if v.abs() >= 10.0 {
                    format!("{v:.0}")
                } else {
                    format!("{v:.1}")
                }
            }
        }
    }
}

/// One chart: a title, a unit, and up to a few lines over the frames.
#[derive(Debug, Clone)]
struct Chart {
    title: Cow<'static, str>,
    unit: Unit,
    lines: Vec<(Cow<'static, str>, Vec<Option<f64>>)>,
}

/// Something to mark on every chart.
#[derive(Debug, Clone, PartialEq)]
struct Mark {
    position: usize,
    kind: &'static str,
    label: String,
}

#[derive(Debug, Clone, Default)]
struct Peak {
    cpu: f32,
    cpu_at: u64,
    mem: u64,
    mem_at: u64,
}

#[derive(Debug, Clone, Default)]
struct UnitTrouble {
    failed: bool,
    restarts: u64,
    last_seen: u64,
}

/// What a pass over a recording collects. Built a frame at a time, so a
/// recording of any length costs one frame of memory plus a few numbers per
/// frame.
pub struct ReportBuilder {
    scan: crate::record::TimelineScan,
    host: Option<HostInfo>,
    times: Vec<u64>,
    charts: Vec<Chart>,
    /// The charts of `[[probe]]` and `[[metric]]`, made as they turn up.
    named: Vec<Chart>,
    notes: Vec<Mark>,
    kernel: Vec<(u64, String)>,
    kernel_seen: HashSet<u64>,
    peaks: HashMap<String, Peak>,
    units: BTreeMap<String, UnitTrouble>,
    unreadable: usize,
}

impl ReportBuilder {
    pub fn new(rules: Vec<crate::alerts::AlertRule>) -> Self {
        let chart = |title: &'static str, unit, names: &[&'static str]| Chart {
            title: title.into(),
            unit,
            lines: names.iter().map(|n| (Cow::from(*n), Vec::new())).collect(),
        };
        ReportBuilder {
            scan: crate::record::TimelineScan::new(rules),
            host: None,
            times: Vec::new(),
            charts: vec![
                chart("CPU", Unit::Percent, &["busy", "iowait", "steal"]),
                chart("Memory", Unit::Percent, &["used", "swap used"]),
                chart("Load average", Unit::Plain, &["1 min"]),
                chart("Pressure stall (some, 10 s)", Unit::Percent, &["cpu", "memory", "io"]),
                chart("Network (physical)", Unit::BytesPerSec, &["receive", "transmit"]),
                chart("Disk IO", Unit::BytesPerSec, &["read", "write"]),
                chart("TCP and conntrack", Unit::Percent, &["retransmits", "conntrack fill"]),
                chart("Interrupts", Unit::PerSec, &["hard", "soft"]),
                chart("Process exits", Unit::PerSec, &["all", "failed"]),
            ],
            named: Vec::new(),
            notes: Vec::new(),
            kernel: Vec::new(),
            kernel_seen: HashSet::new(),
            peaks: HashMap::new(),
            units: BTreeMap::new(),
            unreadable: 0,
        }
    }

    pub fn push(&mut self, snap: Option<&Snapshot>) {
        let position = self.times.len();
        self.scan.push(snap);
        let Some(s) = snap else {
            self.unreadable += 1;
            self.times.push(self.times.last().copied().unwrap_or(0));
            for c in &mut self.charts {
                for (_, v) in &mut c.lines {
                    v.push(None);
                }
            }
            return;
        };
        self.times.push(s.taken_at_unix);
        if self.host.is_none() {
            self.host = Some(s.host.clone());
        }

        let pct = |part: u64, whole: u64| (whole > 0).then(|| part as f64 * 100.0 / whole as f64);
        let psi = |p: Option<crate::metrics::psi::Pressure>| p.map(|p| p.some.avg10);
        let (rx, tx) = s.net_totals(false);
        // One row per mount, and a device mounted twice is one device.
        let mut devices = HashSet::new();
        let (mut read, mut write) = (0.0, 0.0);
        for d in &s.disks {
            if devices.insert(d.device.as_str()) {
                read += d.read_bps;
                write += d.write_bps;
            }
        }
        let modes = s.cpu_time;
        let values: [Vec<Option<f64>>; 9] = [
            vec![
                (!s.cpu.per_core.is_empty()).then(|| s.cpu.avg()),
                modes.map(|m| m.iowait),
                modes.map(|m| m.steal),
            ],
            vec![pct(s.mem.used, s.mem.total), pct(s.mem.swap_used, s.mem.swap_total)],
            vec![Some(s.host.load[0])],
            vec![psi(s.psi.cpu), psi(s.psi.memory), psi(s.psi.io)],
            vec![Some(rx), Some(tx)],
            vec![(!s.disks.is_empty()).then_some(read), (!s.disks.is_empty()).then_some(write)],
            vec![s.tcp.and_then(|t| t.retrans_percent), s.tcp.and_then(|t| t.conntrack_percent())],
            vec![s.irq.as_ref().map(|i| i.hard_total()), s.irq.as_ref().map(|i| i.soft_total())],
            vec![s.exits.as_ref().map(|e| e.exited_ps), s.exits.as_ref().map(|e| e.failed_ps)],
        ];
        for (chart, vals) in self.charts.iter_mut().zip(values) {
            for ((_, line), v) in chart.lines.iter_mut().zip(vals) {
                line.push(v);
            }
        }

        for p in &s.probes {
            if let Some(ms) = p.latency_ms {
                self.track("Probe latency", Unit::Millis, &p.name, ms);
            }
        }
        for m in &s.custom {
            let unit = match m.unit.as_str() {
                "%" => Unit::Percent,
                "B" | "bytes" => Unit::Bytes,
                _ => Unit::Plain,
            };
            let title = match (unit, m.unit.as_str()) {
                (Unit::Plain, u) if !u.is_empty() => format!("{} ({u})", m.name),
                _ => m.name.clone(),
            };
            for v in &m.values {
                let line = if v.name.is_empty() { &m.name } else { &v.name };
                self.track(&title, unit, line, v.value);
            }
        }

        for note in &s.notes {
            self.notes.push(Mark { position, kind: "note", label: note.text.clone() });
        }
        for e in &s.kernel {
            if self.kernel_seen.insert(e.seq) {
                // When it happened by the kernel's own clock, which also
                // places the events from before the recording started.
                let at = s.host.boot_time_unix + e.monotonic_us / 1_000_000;
                let who = match (&e.process, e.pid) {
                    (Some(p), Some(pid)) => format!(" {p} ({pid})"),
                    (Some(p), None) => format!(" {p}"),
                    _ => String::new(),
                };
                self.kernel.push((at, format!("{}{who}: {}", e.kind.label(), e.text)));
            }
        }
        for p in &s.procs {
            let peak = self.peaks.entry(p.name.clone()).or_default();
            if p.cpu > peak.cpu {
                (peak.cpu, peak.cpu_at) = (p.cpu, s.taken_at_unix);
            }
            if p.mem > peak.mem {
                (peak.mem, peak.mem_at) = (p.mem, s.taken_at_unix);
            }
        }
        for u in &s.units {
            let failed = u.active == "failed";
            if !failed && u.recent_restarts == 0 {
                continue;
            }
            let t = self.units.entry(u.name.clone()).or_default();
            t.failed |= failed;
            t.restarts = t.restarts.max(u.recent_restarts);
            t.last_seen = s.taken_at_unix;
        }
    }

    /// Add a point for the frame being read to a line named by the recording.
    /// How many there can be is capped here too: a recording is only a file,
    /// and need not have been written by a crabmon that kept to its limits.
    fn track(&mut self, title: &str, unit: Unit, line: &str, value: f64) {
        let position = self.times.len() - 1;
        let (title, line) = (printable(title, 80), printable(line, 64));
        let has_line = |c: &Chart| c.lines.iter().any(|(n, _)| *n == line);
        let same = |c: &Chart| c.title == title && c.unit == unit;
        let at = match self.named.iter().position(|c| same(c) && has_line(c)) {
            Some(at) => at,
            None => {
                let room = |c: &Chart| same(c) && c.lines.len() < LINES_PER_CHART;
                let at = match self.named.iter().position(room) {
                    Some(at) => at,
                    None if self.named.len() < MAX_NAMED_CHARTS => {
                        let title = title.clone().into();
                        self.named.push(Chart { title, unit, lines: Vec::new() });
                        self.named.len() - 1
                    }
                    None => return,
                };
                self.named[at].lines.push((line.clone().into(), Vec::new()));
                at
            }
        };
        let Some((_, points)) = self.named[at].lines.iter_mut().find(|(n, _)| *n == line) else {
            return;
        };
        if points.len() <= position {
            points.resize(position, None);
            points.push(Some(value).filter(|v| v.is_finite()));
        }
    }

    /// The finished page. `source` is how the recording is named in it.
    pub fn finish(mut self, source: &str) -> String {
        for (_, points) in self.named.iter_mut().flat_map(|c| &mut c.lines) {
            points.resize(self.times.len(), None);
        }
        self.charts.append(&mut self.named);
        let timeline = self.scan.finish();
        let mut marks: Vec<Mark> = timeline
            .markers
            .iter()
            .map(|m| Mark {
                position: m.position,
                kind: match m.kind {
                    MarkerKind::Alert => "alert",
                    MarkerKind::Kernel => "kernel",
                },
                label: m.label.clone(),
            })
            .collect();
        marks.extend(self.notes);
        marks.sort_by_key(|m| m.position);
        render(&Page {
            source,
            host: self.host.unwrap_or_default(),
            times: &self.times,
            charts: &self.charts,
            marks: &marks,
            kernel: &self.kernel,
            peaks: &self.peaks,
            units: &self.units,
            unreadable: self.unreadable,
        })
    }
}

/// Build the report for a recording file.
pub fn from_file(
    recording: impl Into<crate::segments::Recording>,
    rules: Vec<crate::alerts::AlertRule>,
    limit: usize,
) -> Result<String, String> {
    let rec = recording.into();
    let (name, nothing) = (rec.path.display().to_string(), rec.nothing_there());
    let mut b = ReportBuilder::new(rules);
    crate::record::for_each_frame(rec, limit, |s| b.push(s))?;
    if b.host.is_none() {
        return Err(nothing);
    }
    Ok(b.finish(&name))
}

struct Page<'a> {
    source: &'a str,
    host: HostInfo,
    times: &'a [u64],
    charts: &'a [Chart],
    marks: &'a [Mark],
    kernel: &'a [(u64, String)],
    peaks: &'a HashMap<String, Peak>,
    units: &'a BTreeMap<String, UnitTrouble>,
    unreadable: usize,
}

/// Escape for HTML text and attribute values alike.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c if c.is_control() && c != '\n' => {}
            c => out.push(c),
        }
    }
    out
}

/// Reduce a line to at most `max` points, each bucket keeping its largest
/// value. Returns (first frame index of the bucket, value).
pub fn downsample(values: &[Option<f64>], max: usize) -> Vec<(usize, Option<f64>)> {
    if values.len() <= max || max == 0 {
        return values.iter().copied().enumerate().collect();
    }
    let per = values.len().div_ceil(max);
    values
        .chunks(per)
        .enumerate()
        .map(|(i, chunk)| {
            let peak = chunk
                .iter()
                .flatten()
                .copied()
                .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))));
            (i * per, peak)
        })
        .collect()
}

/// A round number at or above `v` for the top of an axis: 1, 2 or 5 times a
/// power of ten. Percentages stop at 100 unless something went past it.
fn nice_ceiling(v: f64, unit: Unit) -> f64 {
    if unit == Unit::Percent && v <= 100.0 {
        return if v <= 10.0 {
            10.0
        } else if v <= 50.0 {
            50.0
        } else {
            100.0
        };
    }
    if v <= 0.0 {
        return 1.0;
    }
    // Byte rates are labelled in KiB and MiB, so their axis rounds to a power
    // of two: 1.0 MiB/s and 512.0 KiB/s, not 976.6 KiB/s and 488.3 KiB/s.
    if matches!(unit, Unit::BytesPerSec | Unit::Bytes) {
        return 2f64.powf(v.log2().ceil());
    }
    let mag = 10f64.powf(v.log10().floor());
    [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|c| *c >= v).unwrap_or(10.0 * mag)
}

const W: f64 = 960.0;
const H: f64 = 170.0;
const LEFT: f64 = 70.0;
const RIGHT: f64 = 10.0;
const TOP: f64 = 10.0;
const BOTTOM: f64 = 24.0;

fn chart_svg(chart: &Chart, times: &[u64], marks: &[Mark]) -> Option<String> {
    let lines: Vec<_> = chart
        .lines
        .iter()
        .filter(|(_, v)| v.iter().any(Option::is_some))
        .map(|(name, v)| (name.as_ref(), downsample(v, MAX_POINTS)))
        .collect();
    if lines.is_empty() {
        return None;
    }
    let n = times.len().max(2);
    let peak =
        lines.iter().flat_map(|(_, pts)| pts.iter().filter_map(|p| p.1)).fold(0.0f64, f64::max);
    let top = nice_ceiling(peak, chart.unit);
    // Below zero only where something was: a metric of the user's own.
    let low =
        lines.iter().flat_map(|(_, pts)| pts.iter().filter_map(|p| p.1)).fold(0.0f64, f64::min);
    let bottom = if low < 0.0 { -nice_ceiling(-low, chart.unit) } else { 0.0 };
    let x = |i: usize| LEFT + (W - LEFT - RIGHT) * i as f64 / (n - 1) as f64;
    let y =
        |v: f64| TOP + (H - TOP - BOTTOM) * (1.0 - ((v - bottom) / (top - bottom)).clamp(0.0, 1.0));

    // Frames are evenly spaced whatever time is between them, so a stretch
    // that was not recorded has no width of its own and is ruled off instead.
    let mut gaps = crate::segments::Gaps::default();
    let gaps: Vec<(usize, u64)> =
        times.iter().enumerate().filter_map(|(i, t)| Some((i, gaps.next(*t)?))).collect();

    let mut svg = String::new();
    let _ = write!(
        svg,
        r#"<svg viewBox="0 0 {W} {H}" role="img" aria-label="{}">"#,
        escape(&chart.title)
    );
    // Gridlines and the axis labels on them.
    for frac in [0.0, 0.5, 1.0] {
        let v = bottom + (top - bottom) * frac;
        let _ = write!(
            svg,
            r#"<line class="grid" x1="{LEFT}" x2="{}" y1="{y:.1}" y2="{y:.1}"/><text class="axis" x="{}" y="{:.1}" text-anchor="end">{}</text>"#,
            W - RIGHT,
            LEFT - 6.0,
            y(v) + 4.0,
            escape(&chart.unit.text(v)),
            y = y(v),
        );
    }
    for (i, anchor) in [(0, "start"), (n / 2, "middle"), (n - 1, "end")] {
        if let Some(t) = times.get(i) {
            let _ = write!(
                svg,
                r#"<text class="axis" x="{:.1}" y="{}" text-anchor="{anchor}">{}</text>"#,
                x(i),
                H - 6.0,
                crate::events::clock(*t)
            );
        }
    }
    for (i, secs) in &gaps {
        let _ = write!(
            svg,
            r#"<rect class="gap" x="{:.1}" width="4" y="{TOP}" height="{}"><title>not recorded for {}</title></rect>"#,
            x(*i) - 4.0,
            H - TOP - BOTTOM,
            human_duration(*secs),
        );
    }
    for m in marks {
        let _ = write!(
            svg,
            r#"<line class="mark {kind}" x1="{x:.1}" x2="{x:.1}" y1="{TOP}" y2="{}"><title>{}</title></line>"#,
            H - BOTTOM,
            escape(&format!(
                "{} {}: {}",
                crate::events::clock(times[m.position.min(times.len() - 1)]),
                m.kind,
                m.label
            )),
            kind = m.kind,
            x = x(m.position),
        );
    }
    for (series, (name, pts)) in lines.iter().enumerate() {
        // A gap in the data is a gap in the line, not a slope across it.
        let mut segments: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut gaps = gaps.iter().map(|(at, _)| *at).peekable();
        for (i, v) in pts {
            // Or a stretch that was not recorded, with a frame either side.
            if gaps.next_if(|at| at <= i).is_some() {
                while gaps.next_if(|at| at <= i).is_some() {}
                if !current.is_empty() {
                    segments.push(std::mem::take(&mut current));
                }
            }
            match v {
                Some(v) => {
                    let _ = write!(current, "{:.1},{:.1} ", x(*i), y(*v));
                }
                None if !current.is_empty() => segments.push(std::mem::take(&mut current)),
                None => {}
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }
        for seg in segments {
            let _ = write!(
                svg,
                r#"<polyline class="s{series}" points="{}"><title>{}</title></polyline>"#,
                seg.trim_end(),
                escape(name)
            );
        }
    }
    svg.push_str("</svg>");

    let mut legend = String::new();
    for (series, (name, pts)) in lines.iter().enumerate() {
        let max = pts.iter().filter_map(|p| p.1).fold(0.0f64, f64::max);
        let _ = write!(
            legend,
            r#"<span class="key s{series}">{}</span> <span class="dim">peak {}</span> "#,
            escape(name),
            escape(&chart.unit.text(max))
        );
    }
    Some(format!(
        "<section class=\"chart\"><h3>{}</h3><div class=\"legend\">{legend}</div>{svg}</section>\n",
        escape(&chart.title)
    ))
}

const STYLE: &str = r#"
:root { --bg:#fff; --fg:#1d1d1f; --dim:#6e6e73; --grid:#e5e5ea; --card:#f7f7f9;
  --s0:#2b6cb0; --s1:#d9480f; --s2:#2f9e44; --alert:#e03131; --kernel:#7048e8; --note:#f08c00; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#141416; --fg:#e6e6e9; --dim:#9a9aa1; --grid:#2c2c30; --card:#1c1c1f;
    --s0:#63a4ff; --s1:#ff8a4c; --s2:#5fd17a; --alert:#ff6b6b; --kernel:#a48bff; --note:#ffc046; } }
body { background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif;
  max-width:1000px; margin:2rem auto; padding:0 1rem; }
h1 { font-size:1.5rem; margin-bottom:.2rem; } h2 { margin-top:2rem; font-size:1.15rem; }
h3 { margin:.2rem 0; font-size:1rem; }
.dim, .axis { color:var(--dim); fill:var(--dim); } .axis { font-size:11px; }
.chart { background:var(--card); border-radius:8px; padding:.6rem .8rem; margin:.8rem 0; }
.chart svg { width:100%; height:auto; display:block; }
.grid { stroke:var(--grid); stroke-width:1; }
polyline { fill:none; stroke-width:1.5; vector-effect:non-scaling-stroke; }
polyline.s0 { stroke:var(--s0); } polyline.s1 { stroke:var(--s1); } polyline.s2 { stroke:var(--s2); }
.key::before { content:""; display:inline-block; width:.8em; height:.25em; margin-right:.3em;
  vertical-align:middle; background:currentColor; }
.key.s0 { color:var(--s0); } .key.s1 { color:var(--s1); } .key.s2 { color:var(--s2); }
.gap { fill:var(--grid); }
.mark { stroke-width:1; stroke-dasharray:3 3; vector-effect:non-scaling-stroke; }
.mark.alert { stroke:var(--alert); } .mark.kernel { stroke:var(--kernel); } .mark.note { stroke:var(--note); }
table { border-collapse:collapse; width:100%; margin:.4rem 0; }
th, td { text-align:left; padding:.25rem .6rem .25rem 0; border-bottom:1px solid var(--grid);
  vertical-align:top; } th { color:var(--dim); font-weight:600; }
th.num, td.num { text-align:right; font-variant-numeric:tabular-nums; }
.tag { font-size:.8em; font-weight:600; padding:0 .4em; border-radius:4px; color:var(--bg); }
.tag.alert { background:var(--alert); } .tag.kernel { background:var(--kernel); } .tag.note { background:var(--note); }
"#;

fn render(p: &Page<'_>) -> String {
    let first = p.times.first().copied().unwrap_or(0);
    let last = p.times.last().copied().unwrap_or(first);
    let h = &p.host;
    let mut out = String::new();
    let title = format!("crabmon report — {} — {}", h.hostname, crate::incident::stamp(first));
    let _ = write!(
        out,
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>{}</title><style>{STYLE}</style></head><body>\n",
        escape(&title)
    );
    let _ = writeln!(out, "<h1>{}</h1>", escape(&h.hostname));
    let _ = writeln!(
        out,
        "<p class=\"dim\">{} → {} ({}, {} frames{}) · {} {} · {} · {} cores · from <code>{}</code></p>",
        crate::incident::stamp(first),
        crate::incident::stamp(last),
        human_duration(last.saturating_sub(first)),
        p.times.len(),
        if p.unreadable > 0 { format!(", {} unreadable", p.unreadable) } else { String::new() },
        escape(&h.os),
        escape(&h.kernel),
        escape(&h.cpu_brand),
        h.logical_cores,
        escape(p.source),
    );

    // What happened, first: the list someone opening this wants to read.
    out.push_str("<h2>Timeline</h2>\n");
    if p.marks.is_empty() {
        out.push_str("<p class=\"dim\">No alerts fired, no kernel events and no notes during the recording.</p>\n");
    } else {
        out.push_str("<table><tr><th>Time (UTC)</th><th></th><th>What</th></tr>\n");
        for m in p.marks {
            let at = p.times.get(m.position).copied().unwrap_or(last);
            let _ = writeln!(
                out,
                "<tr><td>{}</td><td><span class=\"tag {kind}\">{kind}</span></td><td>{}</td></tr>",
                crate::events::clock(at),
                escape(&m.label),
                kind = m.kind
            );
        }
        out.push_str("</table>\n");
    }

    out.push_str("<h2>Charts</h2>\n");
    out.push_str(
        "<p class=\"dim\">Dashed lines mark <span class=\"tag alert\">alert</span> \
         <span class=\"tag kernel\">kernel</span> <span class=\"tag note\">note</span>; \
         hover one for what it was. Long recordings keep each stretch's peak.</p>\n",
    );
    for c in p.charts {
        if let Some(svg) = chart_svg(c, p.times, p.marks) {
            out.push_str(&svg);
        }
    }

    let mut by_cpu: Vec<_> = p.peaks.iter().filter(|(_, v)| v.cpu > 0.0).collect();
    by_cpu.sort_by(|a, b| b.1.cpu.total_cmp(&a.1.cpu).then_with(|| a.0.cmp(b.0)));
    let mut by_mem: Vec<_> = p.peaks.iter().filter(|(_, v)| v.mem > 0).collect();
    by_mem.sort_by(|a, b| b.1.mem.cmp(&a.1.mem).then_with(|| a.0.cmp(b.0)));
    if !by_cpu.is_empty() || !by_mem.is_empty() {
        out.push_str("<h2>Processes that peaked</h2>\n<p class=\"dim\">The highest any single process of each name reached; CPU is percent of one core.</p>\n");
        out.push_str("<table><tr><th>Process</th><th class=\"num\">CPU</th><th>at</th><th>Process</th><th class=\"num\">RSS</th><th>at</th></tr>\n");
        for i in 0..TOP_PROCESSES.min(by_cpu.len().max(by_mem.len())) {
            out.push_str("<tr>");
            match by_cpu.get(i) {
                Some((name, v)) => {
                    let _ = write!(
                        out,
                        "<td>{}</td><td class=\"num\">{:.1}%</td><td>{}</td>",
                        escape(name),
                        v.cpu,
                        crate::events::clock(v.cpu_at)
                    );
                }
                None => out.push_str("<td></td><td></td><td></td>"),
            }
            match by_mem.get(i) {
                Some((name, v)) => {
                    let _ = write!(
                        out,
                        "<td>{}</td><td class=\"num\">{}</td><td>{}</td>",
                        escape(name),
                        human_bytes(v.mem),
                        crate::events::clock(v.mem_at)
                    );
                }
                None => out.push_str("<td></td><td></td><td></td>"),
            }
            out.push_str("</tr>\n");
        }
        out.push_str("</table>\n");
    }

    if !p.units.is_empty() {
        out.push_str("<h2>Services in trouble</h2>\n<table><tr><th>Unit</th><th>State</th><th class=\"num\">Restarts</th><th>Last seen</th></tr>\n");
        for (name, t) in p.units {
            let _ = writeln!(
                out,
                "<tr><td>{}</td><td>{}</td><td class=\"num\">{}</td><td>{}</td></tr>",
                escape(name),
                if t.failed { "failed" } else { "restarting" },
                t.restarts,
                crate::events::clock(t.last_seen)
            );
        }
        out.push_str("</table>\n");
    }

    if !p.kernel.is_empty() {
        out.push_str("<h2>Kernel events</h2>\n<p class=\"dim\">Including those already in the kernel ring when the recording began, at the kernel's own time.</p>\n<table><tr><th>Time (UTC)</th><th>Event</th></tr>\n");
        let mut events: Vec<_> = p.kernel.iter().collect();
        events.sort_by_key(|(at, _)| *at);
        for (at, text) in events {
            let _ = writeln!(
                out,
                "<tr><td>{}</td><td>{}</td></tr>",
                crate::incident::stamp(*at),
                escape(text)
            );
        }
        out.push_str("</table>\n");
    }

    let _ = write!(
        out,
        "<p class=\"dim\">Generated by crabmon {} from a recording. Command lines and environments are not included.</p>\n</body></html>\n",
        env!("CARGO_PKG_VERSION")
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::ProcRow;

    fn frame(at: u64, cpu: f32, name: &str) -> Snapshot {
        Snapshot {
            taken_at_unix: at,
            host: HostInfo { hostname: "web-1".into(), ..Default::default() },
            cpu: crate::metrics::CpuSample { per_core: vec![cpu, cpu], freq_mhz: Vec::new() },
            procs: vec![ProcRow {
                pid: 7,
                name: name.into(),
                cpu,
                mem: (cpu as u64) << 20,
                cmd: "secret --token=hunter2".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn numbers_and_services_of_ones_own_get_charts_with_gaps_where_unknown() {
        use crate::metrics::{custom::*, probe::*};
        let frame = |at: u64, queue: Option<f64>, ms: Option<f64>| Snapshot {
            taken_at_unix: at,
            custom: vec![CustomMetric {
                name: "queue<b>".into(),
                unit: "jobs".into(),
                values: queue
                    .map(|value| Value { name: "high".into(), value })
                    .into_iter()
                    .collect(),
                ..Default::default()
            }],
            probes: vec![Probe { name: "api".into(), latency_ms: ms, ..Default::default() }],
            ..Default::default()
        };
        let mut b = ReportBuilder::new(Vec::new());
        b.push(Some(&frame(1, None, Some(12.0))));
        b.push(None);
        b.push(Some(&frame(3, Some(-5.0), None)));
        b.push(Some(&frame(4, Some(7.0), None)));
        let points = |b: &ReportBuilder, title: &str| {
            b.named.iter().find(|c| c.title == title).unwrap().lines[0].1.clone()
        };
        assert_eq!(points(&b, "queue<b> (jobs)"), [None, None, Some(-5.0), Some(7.0)]);
        let html = b.finish("x");
        assert!(html.contains("queue&lt;b&gt; (jobs)") && !html.contains("queue<b>"));
        assert!(html.contains("Probe latency") && html.contains("12 ms"));
        assert!(html.contains(">-5.0<"), "the axis reaches below zero");
    }

    #[test]
    fn a_recording_cannot_ask_for_charts_without_end() {
        use crate::metrics::custom::*;
        let mut b = ReportBuilder::new(Vec::new());
        let many = |n: usize| -> Vec<CustomMetric> {
            let value = |i: usize| Value { name: format!("v{i}"), value: 1e308 * i as f64 };
            let values: Vec<Value> = (0..20).map(value).collect();
            let named = |i: usize| CustomMetric {
                name: format!("m{i}"),
                values: values.clone(),
                ..Default::default()
            };
            (0..n).map(named).collect()
        };
        b.push(Some(&Snapshot { custom: many(500), ..Default::default() }));
        assert_eq!(b.named.len(), MAX_NAMED_CHARTS);
        assert!(b.named.iter().all(|c| c.lines.len() <= LINES_PER_CHART));
        assert!(b.finish("x").len() < 2_000_000);
    }

    #[test]
    fn downsampling_keeps_each_buckets_peak() {
        let v: Vec<Option<f64>> = (0..10).map(|i| Some(i as f64)).collect();
        let d = downsample(&v, 5);
        assert_eq!(d.len(), 5);
        assert_eq!(d[0], (0, Some(1.0)));
        assert_eq!(d[4], (8, Some(9.0)));
        let gaps = downsample(&[None, None, Some(3.0), None], 2);
        assert_eq!(gaps, vec![(0, None), (2, Some(3.0))], "an empty bucket stays a gap");
        assert_eq!(downsample(&v, 100).len(), 10, "short lines are left alone");
    }

    #[test]
    fn axis_tops_are_round() {
        assert_eq!(nice_ceiling(37.0, Unit::Percent), 50.0);
        assert_eq!(nice_ceiling(130.0, Unit::Percent), 200.0);
        assert_eq!(nice_ceiling(3_400.0, Unit::PerSec), 5_000.0);
        assert_eq!(nice_ceiling(0.0, Unit::Plain), 1.0);
        assert_eq!(nice_ceiling(674.3 * 1024.0, Unit::BytesPerSec), 1024.0 * 1024.0);
    }

    #[test]
    fn whatever_was_typed_into_a_recording_is_escaped() {
        assert_eq!(escape("<script>&\"'"), "&lt;script&gt;&amp;&quot;&#39;");
        let mut b = ReportBuilder::new(Vec::new());
        let mut f = frame(100, 50.0, "<img src=x onerror=alert(1)>");
        f.notes = vec![crate::notes::Note { at_unix: 100, text: "</table><script>".into() }];
        b.push(Some(&f));
        b.push(Some(&frame(101, 10.0, "ok")));
        let html = b.finish("rec.jsonl");
        assert!(!html.contains("<img src=x"), "a process name became markup");
        assert!(!html.contains("</table><script>"), "a note became markup");
        assert!(html.contains("&lt;img src=x"));
        assert!(!html.contains("<script"), "the page carries no script at all");
    }

    #[test]
    fn the_report_names_the_host_the_peak_and_the_note_but_not_the_command_line() {
        let mut b = ReportBuilder::new(Vec::new());
        b.push(Some(&frame(1_700_000_000, 20.0, "worker")));
        let mut spike = frame(1_700_000_010, 95.0, "worker");
        spike.notes = vec![crate::notes::Note { at_unix: 1_700_000_010, text: "deploy v2".into() }];
        b.push(Some(&spike));
        b.push(None);
        b.push(Some(&frame(1_700_000_030, 30.0, "worker")));
        let html = b.finish("rec.jsonl");
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("<h1>web-1</h1>"));
        assert!(html.contains("4 frames, 1 unreadable"), "{html}");
        assert!(html.contains("deploy v2"));
        assert!(html.contains("<td>worker</td><td class=\"num\">95.0%</td>"), "{html}");
        assert!(html.contains("<svg"), "a CPU chart was drawn");
        assert!(!html.contains("hunter2"), "a command line reached the report");
        assert!(!html.contains("Interrupts</h3>"), "a chart with no data is left out");
    }

    #[test]
    fn exits_are_charted_when_they_were_counted() {
        let mut b = ReportBuilder::new(Vec::new());
        for at in 0..3 {
            let mut f = frame(100 + at, 10.0, "x");
            f.exits = Some(crate::metrics::exits::ExitSample {
                exited_ps: 250.0,
                failed_ps: 4.0,
                ..Default::default()
            });
            b.push(Some(&f));
        }
        let html = b.finish("rec.jsonl");
        assert!(html.contains("Process exits</h3>"), "{html}");
    }

    #[test]
    fn a_recording_file_becomes_a_page_and_an_empty_one_is_refused() {
        let dir = std::env::temp_dir().join(format!("crabmon-report-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rec.jsonl");
        let lines: Vec<String> = (0..3)
            .map(|i| {
                serde_json::to_string(&frame(1_700_000_000 + i, 10.0 * i as f32, "a")).unwrap()
            })
            .collect();
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        let html = from_file(&path, Vec::new(), crate::frame::DEFAULT_MAX_FRAME_BYTES).unwrap();
        assert!(html.contains("3 frames"));
        std::fs::write(&path, "").unwrap();
        assert!(from_file(&path, Vec::new(), crate::frame::DEFAULT_MAX_FRAME_BYTES).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
