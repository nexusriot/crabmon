//! `--test-rules`: the config's alert rules, run over a recording.
//!
//! It answers "would we have been told?" before the next time rather than
//! after it. The rules go through the same engine, on the recording's own
//! clock, that draws the marks on a replay, so the two cannot disagree. No
//! hook is run and nothing is posted: the engine only ever queues those, and
//! nobody takes them from the queue here.
//!
//! A rule that stayed quiet says how near it came, because "quiet at 41%" and
//! "quiet, 2% short for an hour" call for different things. One the recording
//! has no figures for says that instead: it is not known whether it would have
//! fired.

use std::fmt::Write as _;

use serde::Serialize;

use crate::alerts::{AlertRule, quantity};
use crate::format::human_duration;
use crate::metrics::Snapshot;
use crate::record::TimelineScan;
use crate::segments::Recording;

/// Firings of one rule that are listed one by one in the text output.
const LISTED: usize = 10;

/// One time a rule fired.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Firing {
    /// What it was about, for an `each` rule.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub subject: String,
    pub from_unix: u64,
    /// The first frame it was over in; `None` if it still held at the end.
    pub until_unix: Option<u64>,
    pub secs: u64,
    /// The line somebody would have been sent.
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    Fired,
    Quiet,
    NotMeasured,
}

/// How near a rule came to firing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Closest {
    pub value: f64,
    pub at_unix: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub subject: String,
    /// The longest it was past its threshold without a break.
    pub held_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RuleOutcome {
    pub rule: String,
    pub kind: &'static str,
    pub target: String,
    pub severity: &'static str,
    pub threshold: f64,
    pub below: bool,
    pub for_secs: u64,
    pub result: Verdict,
    /// Frames that had a figure for it.
    pub measured_frames: usize,
    pub firings: Vec<Firing>,
    pub closest: Option<Closest>,
    /// Why it was not measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip)]
    unit: &'static str,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outcome {
    pub recording: String,
    pub from_unix: u64,
    pub to_unix: u64,
    pub frames: usize,
    /// Seconds in the middle that were not recorded.
    pub unrecorded_secs: u64,
    pub rules: Vec<RuleOutcome>,
}

/// Work through a recording. Fails if it has no frames.
pub fn run(rec: Recording, rules: Vec<AlertRule>, limit: usize) -> Result<Outcome, String> {
    let name = rec.path.display().to_string();
    let nothing = rec.nothing_there();
    let mut test = Test::new(rules);
    crate::record::for_each_frame(rec, limit, |snap| test.push(snap))?;
    test.finish(name).ok_or(nothing)
}

/// How long each subject has been past its threshold, for one rule.
type Holds = std::collections::HashMap<String, u64>;

struct Test {
    scan: TimelineScan,
    out: Vec<RuleOutcome>,
    holds: Vec<Holds>,
    marks: usize,
    gaps: usize,
    last: Option<Snapshot>,
}

impl Test {
    fn new(rules: Vec<AlertRule>) -> Test {
        let out: Vec<RuleOutcome> = rules
            .iter()
            .map(|r| RuleOutcome {
                rule: r.name.clone(),
                kind: r.kind.key_name(),
                target: r.target.clone(),
                severity: r.severity.key_name(),
                threshold: r.threshold,
                below: r.below,
                for_secs: r.for_secs,
                result: Verdict::NotMeasured,
                measured_frames: 0,
                firings: Vec::new(),
                closest: None,
                reason: None,
                unit: "",
            })
            .collect();
        Test {
            holds: vec![Holds::new(); out.len()],
            out,
            scan: TimelineScan::new(rules),
            marks: 0,
            gaps: 0,
            last: None,
        }
    }

    fn push(&mut self, snap: Option<&Snapshot>) {
        let active = self.scan.push(snap);
        let Some(snap) = snap else { return };
        let at = snap.taken_at_unix;
        if self.scan.timeline.gaps.len() > self.gaps {
            self.gaps = self.scan.timeline.gaps.len();
            self.holds.iter_mut().for_each(Holds::clear);
        }

        let firing = self.scan.engine.firing();
        for (i, out) in self.out.iter_mut().enumerate() {
            for f in out.firings.iter_mut().filter(|f| f.until_unix.is_none()) {
                f.secs = at.saturating_sub(f.from_unix);
                if !firing.iter().any(|(rule, subject)| *rule == i && *subject == f.subject) {
                    f.until_unix = Some(at);
                }
            }
        }
        for (i, subject) in firing {
            let out = &mut self.out[i];
            if out.firings.iter().any(|f| f.until_unix.is_none() && f.subject == subject) {
                continue;
            }
            let said = active.iter().find(|a| a.name == out.rule && a.subject == subject);
            out.firings.push(Firing {
                message: said.map(|a| a.message.clone()).unwrap_or_default(),
                subject,
                from_unix: at,
                until_unix: None,
                secs: 0,
            });
        }

        for (i, out) in self.out.iter_mut().enumerate() {
            let Some((readings, unit)) = self.scan.engine.readings(i, snap) else { continue };
            out.unit = unit;
            let mut measured = false;
            for r in readings {
                let Some(value) = r.value.filter(|v| !v.is_nan()) else { continue };
                measured = true;
                let past = if out.below { value < out.threshold } else { value >= out.threshold };
                let held = match past {
                    true => {
                        at.saturating_sub(*self.holds[i].entry(r.subject.clone()).or_insert(at))
                    }
                    false => {
                        self.holds[i].remove(&r.subject);
                        0
                    }
                };
                let near = out.closest.get_or_insert_with(|| Closest {
                    value,
                    at_unix: at,
                    subject: r.subject.clone(),
                    held_secs: 0,
                });
                near.held_secs = near.held_secs.max(held);
                if if out.below { value < near.value } else { value > near.value } {
                    (near.value, near.at_unix, near.subject) = (value, at, r.subject);
                }
            }
            // An `each` rule with nothing in its list was read and found none.
            out.measured_frames += usize::from(measured || lists_only_trouble(out.kind));
        }
        self.marks += 1;
        self.last = Some(snap.clone());
    }

    fn finish(mut self, recording: String) -> Option<Outcome> {
        let last = self.last?;
        let rules = self.scan.engine.rules.clone();
        for (out, rule) in self.out.iter_mut().zip(&rules) {
            out.result = match (out.firings.is_empty(), out.measured_frames) {
                (false, _) => Verdict::Fired,
                (true, 0) => Verdict::NotMeasured,
                (true, _) => Verdict::Quiet,
            };
            if out.result == Verdict::NotMeasured {
                let why = crate::watch::unmeasured_mount(rule, &last);
                out.reason =
                    Some(why.unwrap_or_else(|| "the recording has no figures for it".into()));
            }
        }
        let timeline = self.scan.finish();
        Some(Outcome {
            recording,
            from_unix: timeline.at_unix.iter().copied().find(|t| *t > 0).unwrap_or(0),
            to_unix: last.taken_at_unix,
            frames: self.marks,
            unrecorded_secs: timeline.gaps.iter().map(|(_, secs)| secs).sum(),
            rules: self.out,
        })
    }
}

/// Kinds whose subjects are only there while something is wrong with them, so
/// that an empty list is a reading.
fn lists_only_trouble(kind: &str) -> bool {
    matches!(kind, "unit" | "timer")
}

impl Outcome {
    pub fn fired(&self) -> bool {
        self.rules.iter().any(|r| r.result == Verdict::Fired)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default() + "\n"
    }

    pub fn to_text(&self) -> String {
        let when = crate::incident::stamp;
        let mut out = String::new();
        let _ = write!(
            out,
            "{}: {} frames, {} to {}",
            self.recording,
            self.frames,
            when(self.from_unix),
            when(self.to_unix)
        );
        if self.unrecorded_secs > 0 {
            let _ = write!(out, ", {} of it not recorded", human_duration(self.unrecorded_secs));
        }
        out.push('\n');
        if self.rules.is_empty() {
            out.push_str("\nno rules: the config has no [[alert]]\n");
        }
        for r in &self.rules {
            let sign = if r.below { "<" } else { "≥" };
            let target = if r.target.is_empty() { String::new() } else { format!(":{}", r.target) };
            let _ = write!(
                out,
                "\n{}  ({}{target} {sign} {}",
                r.rule,
                r.kind,
                quantity(r.threshold, r.unit)
            );
            if r.for_secs > 0 {
                let _ = write!(out, " for {}", human_duration(r.for_secs));
            }
            out.push_str(")\n");
            match r.result {
                Verdict::NotMeasured => {
                    let _ = writeln!(out, "  not measured: {}", r.reason.as_deref().unwrap_or(""));
                }
                Verdict::Quiet => out.push_str(&r.quiet()),
                Verdict::Fired => {
                    let n = r.firings.len();
                    let total: u64 = r.firings.iter().map(|f| f.secs).sum();
                    let _ = writeln!(
                        out,
                        "  FIRED {n} time{}, {} in all",
                        if n == 1 { "" } else { "s" },
                        human_duration(total)
                    );
                    for f in r.firings.iter().take(LISTED) {
                        let still = if f.until_unix.is_none() { ", to the end" } else { "" };
                        let _ = writeln!(
                            out,
                            "  {}  for {}{still}  {}",
                            when(f.from_unix),
                            human_duration(f.secs),
                            f.message
                        );
                    }
                    if n > LISTED {
                        let _ = writeln!(out, "  ... and {} more", n - LISTED);
                    }
                }
            }
        }
        out
    }
}

impl RuleOutcome {
    fn quiet(&self) -> String {
        let Some(c) = &self.closest else { return "  quiet: there was nothing to count\n".into() };
        let whose = if c.subject.is_empty() { String::new() } else { format!("{} ", c.subject) };
        let end = if self.below { "least" } else { "most" };
        let mut out = format!(
            "  quiet: at {end} {whose}{} at {}",
            quantity(c.value, self.unit),
            crate::incident::stamp(c.at_unix)
        );
        let past = match self.below {
            true => c.value < self.threshold,
            false => c.value >= self.threshold,
        };
        if past {
            let _ = write!(
                out,
                ", past the threshold for {} of the {} it needs",
                human_duration(c.held_secs),
                human_duration(self.for_secs)
            );
        }
        out + "\n"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{CpuSample, DiskRow, MemSample};

    fn frame(at: u64, cpu: f32) -> Snapshot {
        Snapshot {
            taken_at_unix: at,
            cpu: CpuSample { per_core: vec![cpu], freq_mhz: Vec::new() },
            mem: MemSample { total: 100, used: 40, ..Default::default() },
            disks: vec![DiskRow {
                mount: "/var".into(),
                total: 100,
                used: at.min(100),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn rule(expr: &str, hold: u64) -> AlertRule {
        crate::watch::parse_rule(expr, hold).unwrap()
    }

    fn test(rules: Vec<AlertRule>, frames: &[Snapshot]) -> Outcome {
        let mut t = Test::new(rules);
        frames.iter().for_each(|f| t.push(Some(f)));
        t.finish("rec".into()).unwrap()
    }

    #[test]
    fn a_rule_that_fired_says_when_and_for_how_long() {
        let frames: Vec<_> = (0..100u64)
            .map(|t| frame(1000 + t, if (20..40).contains(&t) || t >= 90 { 95.0 } else { 5.0 }))
            .collect();
        let out = test(vec![rule("cpu>90", 5)], &frames);
        let r = &out.rules[0];
        assert_eq!(r.result, Verdict::Fired);
        let when: Vec<_> = r.firings.iter().map(|f| (f.from_unix, f.until_unix, f.secs)).collect();
        assert_eq!(when, [(1025, Some(1040), 15), (1095, None, 4)]);
        assert!(r.firings[0].message.contains("95.0%"), "{}", r.firings[0].message);
        assert!(out.fired());
        assert!(out.to_text().contains("FIRED 2 times"), "{}", out.to_text());
    }

    #[test]
    fn a_quiet_rule_says_how_near_it_came() {
        let frames: Vec<_> =
            (0..60u64).map(|t| frame(1000 + t, if t < 8 { 97.0 } else { 50.0 })).collect();
        let out = test(vec![rule("cpu>90", 10), rule("mem>90", 0), rule("mem<10", 0)], &frames);
        assert!(!out.fired());
        let near = out.rules[0].closest.as_ref().unwrap();
        assert_eq!((near.value, near.at_unix, near.held_secs), (97.0, 1000, 7));
        let text = out.to_text();
        assert!(text.contains("at most 97.0%") && text.contains("of the"), "{text}");
        assert!(text.contains("at most 40.0%") && text.contains("at least 40.0%"), "{text}");
    }

    #[test]
    fn what_the_recording_does_not_hold_is_not_called_quiet() {
        let rules = vec![
            rule("fd>90", 0),
            rule("disk:/srv>90", 0),
            rule("limits>80", 0),
            rule("gpu>90", 0),
            rule("tcp:retrans>5", 0),
        ];
        let out = test(rules, &[frame(1, 1.0), frame(2, 1.0)]);
        for r in &out.rules {
            assert_eq!(r.result, Verdict::NotMeasured, "{}", r.rule);
            assert!(r.reason.as_ref().is_some_and(|w| !w.is_empty()), "{}", r.rule);
        }
        let json: serde_json::Value = serde_json::from_str(&out.to_json()).unwrap();
        assert_eq!(json["rules"][0]["result"], "not-measured");
    }

    #[test]
    fn each_subject_has_its_own_firing() {
        let mut each = rule("disk>90", 0);
        each.each = true;
        let mut frames: Vec<_> = (85..100u64).map(|t| frame(t, 1.0)).collect();
        for f in &mut frames {
            f.disks.push(DiskRow { mount: "/".into(), total: 100, used: 95, ..Default::default() });
        }
        let out = test(vec![each], &frames);
        let said: Vec<_> =
            out.rules[0].firings.iter().map(|f| (f.subject.as_str(), f.from_unix)).collect();
        assert_eq!(said, [("/", 85), ("/var", 90)]);
    }

    #[test]
    fn its_firings_are_the_marks_a_replay_shows() {
        let frames: Vec<_> = (0..300u64)
            .map(|t| frame(5000 + t + if t > 150 { 9000 } else { 0 }, (t * 37 % 100) as f32))
            .collect();
        let rules = vec![rule("cpu>60", 0), rule("cpu>20", 2), rule("cpu<30", 1)];
        let mut scan = TimelineScan::new(rules.clone());
        frames.iter().for_each(|f| {
            scan.push(Some(f));
        });
        let timeline = scan.finish();
        let mut marks: Vec<_> = timeline
            .markers
            .iter()
            .map(|m| (timeline.at_unix[m.position], m.label.clone()))
            .collect();
        let out = test(rules, &frames);
        let mut fired: Vec<_> = out
            .rules
            .iter()
            .flat_map(|r| r.firings.iter().map(|f| (f.from_unix, r.rule.clone())))
            .collect();
        marks.sort();
        fired.sort();
        assert!(marks.len() > 10);
        assert_eq!(marks, fired);
    }
}
