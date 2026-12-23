//! What an `each = true` rule watches one by one: the mounts of a `disk`
//! rule, the containers of a `cgroup` rule, the processes of an `fd` rule.
//!
//! An ordinary rule folds everything it covers into one figure, the worst.
//! That is one page for one kind of trouble, and it is also silence about the
//! second disk to fill while the first is still full. These are the same
//! measurements before they are folded.

use crate::alerts::{AlertKind, AlertRule, TrendTracker};
use crate::filter;
use crate::metrics::Snapshot;

/// Subjects one rule keeps apart at once. Enough for every mount or container
/// of a large host, and a bound on what a rule about processes can cost.
pub const MAX_SUBJECTS: usize = 100;

/// One subject's measurement, in the rule's own unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub subject: String,
    /// `None` when it is there but could not be measured, which neither
    /// fires nor resolves anything.
    pub value: Option<f64>,
}

/// Why `rule` cannot be split by subject, or `None` when it can.
pub fn refused(rule: &AlertRule) -> Option<String> {
    let ok = match rule.kind {
        AlertKind::Disk
        | AlertKind::FillIn
        | AlertKind::Deleted
        | AlertKind::Temp
        | AlertKind::Gpu
        | AlertKind::Io
        | AlertKind::Net
        | AlertKind::Fd
        | AlertKind::Cgroup
        | AlertKind::Throttle
        | AlertKind::OomKill
        | AlertKind::Storage
        | AlertKind::Unit
        | AlertKind::Battery
        | AlertKind::Numa
        | AlertKind::Mount
        | AlertKind::Limits
        | AlertKind::Listen
        | AlertKind::PidLimit
        | AlertKind::Hardware
        | AlertKind::Timer
        | AlertKind::Custom
        | AlertKind::Probe
        | AlertKind::Latency
        | AlertKind::Cert => true,
        AlertKind::Trend => !rule.query.trim().is_empty(),
        _ => false,
    };
    (!ok).then(|| match rule.kind {
        AlertKind::Trend => "a trend rule needs a query for each to apply to".to_string(),
        kind => format!("a {} rule has only one thing to measure", kind.key_name()),
    })
}

/// Refuse the rules that ask for `each` where there is nothing to split.
pub fn validate(rules: &[AlertRule]) -> Result<(), String> {
    for rule in rules.iter().filter(|r| r.each) {
        if let Some(why) = refused(rule) {
            return Err(format!("[[alert]] {:?}: each = true: {why}", rule.name));
        }
    }
    Ok(())
}

/// A subject whose disappearance from the snapshot is good news. Only units
/// in trouble are listed, and only timers that are late, so one that has gone
/// has recovered.
pub fn absence_is_recovery(kind: AlertKind) -> bool {
    matches!(kind, AlertKind::Unit | AlertKind::Timer)
}

/// The kinds whose one figure is made from the same list an `each` rule
/// reads, so that both are measured, and named, in one place.
pub fn is_listed(kind: AlertKind) -> bool {
    matches!(
        kind,
        AlertKind::Mount
            | AlertKind::Limits
            | AlertKind::Listen
            | AlertKind::Loss
            | AlertKind::PidLimit
            | AlertKind::Hardware
            | AlertKind::Timer
            | AlertKind::Custom
            | AlertKind::Probe
            | AlertKind::Latency
            | AlertKind::Cert
    )
}

/// The readings of an `is_listed` kind. `None` where the source was not read.
pub fn listed(rule: &AlertRule, snap: &Snapshot) -> Option<(Vec<Reading>, &'static str)> {
    use crate::metrics::{limits::LIMIT_SERIES, loss::LOSS_SERIES};
    let target = rule.target.trim();
    let wanted = |name: &str| target.is_empty() || name == target;
    let mut out: Vec<Reading> = Vec::new();
    let mut add = |subject: String, value: Option<f64>| {
        // One port listened on for IPv4 and IPv6 is one subject.
        match out.iter_mut().find(|r| r.subject == subject) {
            Some(r) => r.value = r.value.into_iter().chain(value).reduce(f64::max),
            None => out.push(Reading { subject, value }),
        }
    };
    let unit = match rule.kind {
        AlertKind::Mount => {
            if snap.disks.is_empty() {
                return None;
            }
            for d in snap.disks.iter().filter(|d| wanted(&d.mount)) {
                add(d.mount.clone(), Some(f64::from(u8::from(d.trouble().is_some()))));
            }
            ""
        }
        AlertKind::Limits => {
            let limits = snap.limits?;
            for name in LIMIT_SERIES.into_iter().filter(|n| wanted(n)) {
                add(name.to_string(), limits.percent(name));
            }
            "%"
        }
        AlertKind::Listen => {
            for l in snap.listeners.as_ref()?.iter().filter(|l| l.is_named(target)) {
                add(format!(":{}", l.port), Some(l.percent()));
            }
            "%"
        }
        AlertKind::Loss => {
            let loss = snap.loss?;
            for name in LOSS_SERIES.into_iter().filter(|n| wanted(n)) {
                add(name.to_string(), loss.get(name));
            }
            "/s"
        }
        AlertKind::PidLimit => {
            for c in snap.cgroups.iter().filter(|c| target.is_empty() || c.is_named(target)) {
                if let Some(ratio) = c.pids_ratio() {
                    add(c.label().to_string(), Some(ratio * 100.0));
                }
            }
            "%"
        }
        AlertKind::Hardware => {
            for (name, n) in snap.hardware.as_ref()?.readings(target)? {
                add(name, Some(n as f64));
            }
            ""
        }
        AlertKind::Timer => {
            for t in snap.late_timers.as_ref()? {
                if wanted(&t.name) || t.name.strip_suffix(".timer") == Some(target) {
                    add(t.label(), Some(1.0));
                }
            }
            ""
        }
        AlertKind::Custom => {
            for m in &snap.custom {
                // Not measured, which is neither high nor low nor gone.
                let missing = m.missing.iter().map(|name| (name, None));
                let found = m.values.iter().map(|v| (&v.name, Some(v.value)));
                for (name, value) in found.chain(missing) {
                    let subject = m.subject(name);
                    if wanted(&m.name) || subject == target {
                        add(subject, value);
                    }
                }
            }
            ""
        }
        AlertKind::Probe => {
            for p in snap.probes.iter().filter(|p| wanted(&p.name)) {
                add(p.name.clone(), p.outcome.is_up().map(|up| f64::from(u8::from(up))));
            }
            ""
        }
        AlertKind::Latency => {
            for p in snap.probes.iter().filter(|p| wanted(&p.name)) {
                add(p.name.clone(), p.latency_ms);
            }
            " ms"
        }
        AlertKind::Cert => {
            for p in snap.probes.iter().filter(|p| wanted(&p.name)) {
                // Not every probe has a certificate to run out.
                if p.cert_expires_unix.is_some() || !target.is_empty() {
                    add(p.name.clone(), p.cert_days(snap.taken_at_unix));
                }
            }
            " days"
        }
        _ => return None,
    };
    Some((out, unit))
}

/// One figure out of them: how many there are where they are counted, and
/// the worst where they are shares of a limit.
pub fn fold(rule: &AlertRule, readings: &[Reading]) -> Option<f64> {
    let values = readings.iter().filter_map(|r| r.value);
    match rule.kind {
        AlertKind::Limits
        | AlertKind::Listen
        | AlertKind::PidLimit
        | AlertKind::Custom
        | AlertKind::Probe
        | AlertKind::Latency
        | AlertKind::Cert => values.reduce(if rule.below { f64::min } else { f64::max }),
        _ => Some(values.sum()),
    }
}

/// What a message adds about an `is_listed` rule: which ones it means, where
/// the rule does not say, and what is the matter with each.
pub fn about(rule: &AlertRule, snap: &Snapshot, key: &str) -> String {
    let story = |subject: &str| -> String {
        let said = match rule.kind {
            AlertKind::Mount => {
                snap.disks.iter().find(|d| d.mount == subject).and_then(|d| d.trouble())
            }
            AlertKind::Listen => snap
                .listeners
                .iter()
                .flatten()
                .find(|l| format!(":{}", l.port) == subject)
                .map(|l| l.label()),
            AlertKind::Probe => {
                snap.probes.iter().find(|p| p.name == subject).and_then(|p| p.trouble())
            }
            AlertKind::Timer => {
                snap.late_timers.iter().flatten().find(|t| t.label() == subject).map(|t| t.story())
            }
            _ => None,
        };
        match (key.is_empty(), said) {
            // The label of a listener has its port in it.
            (true, Some(said)) if rule.kind == AlertKind::Listen => said,
            (true, Some(said)) => format!("{subject} {said}"),
            (true, None) => subject.to_string(),
            (false, said) => said.unwrap_or_default(),
        }
    };
    if !key.is_empty() {
        let said = story(key);
        return if said.is_empty() { said } else { format!(" ({said})") };
    }
    let Some((mut readings, _)) = listed(rule, snap) else { return String::new() };
    match rule.kind {
        // Down is the news, and it is a zero.
        AlertKind::Probe if rule.below => readings.retain(|r| r.value == Some(0.0)),
        AlertKind::Custom | AlertKind::Cert => readings.retain(|r| r.value.is_some()),
        _ => readings.retain(|r| r.value.is_some_and(|v| v > 0.0)),
    }
    let sign = if rule.below { 1.0 } else { -1.0 };
    readings.sort_by(|a, b| {
        (sign * a.value.unwrap_or(0.0)).total_cmp(&(sign * b.value.unwrap_or(0.0)))
    });
    let shown = match rule.kind {
        AlertKind::Limits
        | AlertKind::Listen
        | AlertKind::PidLimit
        | AlertKind::Custom
        | AlertKind::Latency
        | AlertKind::Cert => 1,
        _ => 3,
    };
    let names: Vec<String> = readings.iter().take(shown).map(|r| story(&r.subject)).collect();
    let more = match (readings.len() > shown, shown) {
        (true, 3) => format!(", +{} more", readings.len() - shown),
        _ => String::new(),
    };
    if names.is_empty() { String::new() } else { format!(" ({}{more})", names.join(", ")) }
}

/// Every subject `rule` covers in `snap`, and the unit they are measured in.
/// `None` where the source itself was not read, so nothing can be concluded
/// about any of them.
pub fn measure(
    rule: &AlertRule,
    snap: &Snapshot,
    query: Option<&filter::Filter>,
    trends: &TrendTracker,
) -> Option<(Vec<Reading>, &'static str)> {
    let target = rule.target.trim();
    let window = rule.window();
    let mut out: Vec<Reading> = Vec::new();
    let mut add = |subject: String, value: Option<f64>| {
        // Two rows of one name, such as partitions of one device, are one
        // subject and the worse of the two.
        match out.iter_mut().find(|r| r.subject == subject) {
            Some(r) => {
                r.value = match (r.value, value) {
                    (Some(a), Some(b)) => Some(if rule.below { a.min(b) } else { a.max(b) }),
                    (a, b) => a.or(b),
                }
            }
            None => out.push(Reading { subject, value }),
        }
    };
    if is_listed(rule.kind) {
        return listed(rule, snap);
    }
    let on_disk = |mount: &str| target.is_empty() || mount == target;
    let named = |c: &crate::metrics::cgroup::CgroupStat| target.is_empty() || c.is_named(target);
    let unit = match rule.kind {
        // No filesystem at all is a list that could not be read.
        AlertKind::Disk | AlertKind::FillIn if snap.disks.is_empty() => return None,
        AlertKind::Disk => {
            for d in snap.disks.iter().filter(|d| on_disk(&d.mount)) {
                add(d.mount.clone(), d.stale_secs.is_none().then(|| d.ratio() * 100.0));
            }
            "%"
        }
        AlertKind::FillIn => {
            for d in snap.disks.iter().filter(|d| on_disk(&d.mount)) {
                let eta = trends.fill_eta(&d.mount, d.total, d.used, window);
                // Watched and not filling is an answer, "never"; not watched
                // for long enough is not.
                let never = trends.disk_is_measured(&d.mount, window).then_some(f64::INFINITY);
                let known = eta.map(|s| s as f64).or(never);
                add(d.mount.clone(), known.filter(|_| d.stale_secs.is_none()));
            }
            "s"
        }
        AlertKind::Deleted => {
            let sample = snap.deleted.as_ref()?;
            for d in snap.disks.iter().filter(|d| on_disk(&d.mount)) {
                add(d.mount.clone(), Some(sample.on(&d.mount) as f64));
            }
            "B"
        }
        AlertKind::Temp => {
            for s in snap.sensors.iter().filter(|s| s.label.starts_with(target)) {
                add(s.label.clone(), Some(s.temp as f64));
            }
            "°C"
        }
        AlertKind::Gpu => {
            for (i, g) in snap.gpus.iter().enumerate().filter(|(_, g)| g.name.contains(target)) {
                // Two cards of one model are two cards.
                let twin = snap.gpus.iter().filter(|o| o.name == g.name).count() > 1;
                let name = if twin { format!("{} #{i}", g.name) } else { g.name.clone() };
                add(name, g.busy_percent.map(|b| b as f64));
            }
            "%"
        }
        AlertKind::Io => {
            for d in snap.disks.iter().filter(|d| on_disk(&d.mount) || d.kernel_name == target) {
                let name = if d.kernel_name.is_empty() { &d.mount } else { &d.kernel_name };
                add(name.clone(), d.util.map(|u| u * 100.0));
            }
            "%"
        }
        AlertKind::Net => {
            let wanted = |n: &str| if target.is_empty() { n != "lo" } else { n == target };
            for n in snap.nets.iter().filter(|n| wanted(&n.name)) {
                add(n.name.clone(), Some(n.rx_bps + n.tx_bps));
            }
            " B/s"
        }
        AlertKind::Fd => {
            for p in snap.procs.iter().filter(|p| p.name.contains(target)) {
                add(format!("{} ({})", p.name, p.pid), p.fd_ratio().map(|r| r * 100.0));
            }
            "%"
        }
        AlertKind::Trend => {
            let axis = crate::alerts::TrendSeries::parse(&rule.target)?;
            for (name, pid, delta) in trends.proc_growths(query?, snap, window, axis) {
                add(format!("{name} ({pid})"), delta);
            }
            axis.unit()
        }
        AlertKind::Cgroup => {
            for c in snap.cgroups.iter().filter(|c| named(c)) {
                if let Some(ratio) = c.mem_ratio() {
                    add(c.label().to_string(), Some(ratio * 100.0));
                }
            }
            "%"
        }
        AlertKind::Throttle => {
            for c in snap.cgroups.iter().filter(|c| named(c)) {
                // None as well when no quota period has passed, which says
                // nothing about whether the throttling is over.
                add(c.label().to_string(), c.throttled_ratio.map(|r| r * 100.0));
            }
            "%"
        }
        AlertKind::OomKill => {
            for c in snap.cgroups.iter().filter(|c| named(c)) {
                if let Some(n) = trends.cgroup_oom_kills(&c.name, window) {
                    add(c.label().to_string(), Some(n as f64));
                }
            }
            ""
        }
        AlertKind::Storage => {
            for a in snap.storage.iter().filter(|a| target.is_empty() || a.name == target) {
                let bad = crate::metrics::storage::unhealthy_count(std::slice::from_ref(a), "");
                add(a.name.clone(), Some(bad as f64));
            }
            ""
        }
        AlertKind::Unit => {
            if snap.units_unreadable.is_some() {
                return None;
            }
            for u in snap.units.iter().filter(|u| crate::metrics::units::names(u, &rule.query)) {
                let one = std::slice::from_ref(u);
                add(u.label(), Some(crate::metrics::units::measure(one, target, "")?));
            }
            ""
        }
        AlertKind::Battery => {
            let mut unit = "%";
            for b in &snap.power.batteries {
                let alone = std::slice::from_ref(b);
                let value = crate::alerts::battery_figure(alone, target);
                unit = value.map_or(unit, |(_, u)| u);
                add(b.name.clone(), value.map(|(v, _)| v));
            }
            unit
        }
        AlertKind::Numa => {
            let mut unit = "%";
            let (_, only) = crate::metrics::numa::split_target(target)?;
            for n in snap.numa.iter().filter(|n| only.is_none_or(|id| n.id == id)) {
                let value = crate::metrics::numa::measure(std::slice::from_ref(n), target);
                unit = value.map_or(unit, |(_, u)| u);
                add(format!("node {}", n.id), value.map(|(v, _)| v));
            }
            unit
        }
        _ => return None,
    };
    Some((out, unit))
}

/// One machine with a dead mount, a full queue, a late timer and the rest.
#[cfg(test)]
pub(crate) fn broken_host() -> Snapshot {
    use crate::metrics::{cgroup, hardware, limits, listen, loss, timers};
    let mut snap = Snapshot {
        taken_at_unix: 1000,
        disks: [("/", 10), ("/srv", 20), ("/data", 30)]
            .into_iter()
            .map(|(mount, used)| crate::metrics::DiskRow {
                mount: mount.into(),
                total: 100,
                used,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    snap.disks[1].stale_secs = Some(60);
    snap.disks[2].turned_read_only = true;
    snap.limits = Some(limits::SystemLimits {
        files: 10,
        files_max: 100,
        tasks: 85,
        pid_max: 100,
        threads_max: 1000,
    });
    let listener = |address: &str, port, waiting, process: &str| listen::Listener {
        address: address.into(),
        port,
        waiting,
        limit: 128,
        process: process.into(),
        pid: None,
    };
    snap.listeners = Some(vec![
        listener("0.0.0.0:5432", 5432, 128, "postgres"),
        listener("[::]:5432", 5432, 0, "postgres"),
        listener("0.0.0.0:22", 22, 0, ""),
    ]);
    snap.loss = Some(loss::PacketLoss { udp_ps: 3.0, softnet_ps: 1.0 });
    snap.cgroups = vec![cgroup::CgroupStat {
        name: "3f9a1c2b4d5e".into(),
        container_name: Some("web".into()),
        pids: Some(95),
        pids_max: Some(100),
        ..Default::default()
    }];
    snap.hardware = Some(hardware::Hardware {
        ecc: true,
        memory: vec![hardware::MemoryErrors {
            dimm: "DIMM_A1".into(),
            corrected: 4,
            uncorrected: 0,
        }],
        throttled: Some(0),
        fans: Vec::new(),
    });
    snap.late_timers = Some(vec![timers::LateTimer {
        name: "backup.timer".into(),
        user: false,
        due_unix: 1000,
        last_unix: None,
        late_secs: 7200,
    }]);
    snap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alerts::{AlertEngine, HookCall};
    use crate::metrics::{DiskRow, Sensor};

    fn each(kind: AlertKind, threshold: f64) -> AlertRule {
        AlertRule { name: "r".into(), kind, threshold, each: true, ..Default::default() }
    }

    fn disks(at: u64, used: &[(&str, u64)]) -> Snapshot {
        Snapshot {
            taken_at_unix: at,
            disks: used
                .iter()
                .map(|(m, used)| DiskRow {
                    mount: m.to_string(),
                    total: 100,
                    used: *used,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    fn said(engine: &mut AlertEngine) -> Vec<String> {
        engine.take_notices().iter().map(|c: &HookCall| c.message.clone()).collect()
    }

    /// The case that started this: `/` filled and paged, `/home` filled and
    /// nobody was told, and `/` recovered without a word.
    #[test]
    fn two_disks_fire_and_recover_as_two_alerts() {
        let mut e = AlertEngine::new(vec![each(AlertKind::Disk, 90.0)]);
        e.evaluate(&disks(1, &[("/", 95), ("/home", 50)]), 1);
        assert_eq!(said(&mut e), ["r: / 95.0% ≥ 90.0%"]);
        let active = e.evaluate(&disks(2, &[("/", 95), ("/home", 97)]), 2);
        assert_eq!(said(&mut e), ["r: /home 97.0% ≥ 90.0%"]);
        assert_eq!(active.len(), 2);
        e.evaluate(&disks(3, &[("/", 40), ("/home", 97)]), 3);
        assert_eq!(said(&mut e), ["r: / recovered: 40.0% < 90.0%"]);
        assert!(e.evaluate(&disks(4, &[("/", 40), ("/home", 40)]), 4).is_empty());
        assert_eq!(said(&mut e), ["r: /home recovered: 40.0% < 90.0%"]);
    }

    #[test]
    fn a_subject_that_disappears_is_gone_and_one_that_was_fine_says_nothing() {
        let mut e = AlertEngine::new(vec![each(AlertKind::Disk, 90.0)]);
        e.evaluate(&disks(1, &[("/", 10), ("/usb", 95), ("/cd", 10)]), 1);
        said(&mut e);
        e.evaluate(&disks(2, &[("/", 10)]), 2);
        assert_eq!(said(&mut e), ["r: /usb is gone"]);
        // A disk list that could not be read says nothing about any of them.
        e.evaluate(&disks(3, &[("/", 99)]), 3);
        said(&mut e);
        e.evaluate(&disks(4, &[]), 4);
        assert_eq!(said(&mut e), [] as [String; 0]);
    }

    #[test]
    fn hold_hysteresis_and_silence_are_kept_per_subject() {
        let rule = AlertRule { for_secs: 10, hysteresis: 5.0, ..each(AlertKind::Disk, 90.0) };
        let mut e = AlertEngine::new(vec![rule]);
        e.evaluate(&disks(1, &[("/a", 95), ("/b", 10)]), 1);
        e.evaluate(&disks(6, &[("/a", 95), ("/b", 95)]), 6);
        e.evaluate(&disks(11, &[("/a", 95), ("/b", 95)]), 11);
        assert_eq!(said(&mut e), ["r: /a 95.0% ≥ 90.0%"], "/b has held for five seconds");
        e.evaluate(&disks(16, &[("/a", 87), ("/b", 95)]), 16);
        assert_eq!(said(&mut e), ["r: /b 95.0% ≥ 90.0%"], "/a is inside its margin");

        let mut e = AlertEngine::new(vec![each(AlertKind::Disk, 90.0)]);
        e.muted = vec![crate::silence::Muted { rule: Some("r:/a".into()), until_unix: 100 }];
        e.evaluate(&disks(1, &[("/a", 95), ("/b", 95)]), 1);
        assert_eq!(said(&mut e), ["r: /b 95.0% ≥ 90.0%"]);
        // A disk unmounted inside its silence was never announced.
        e.evaluate(&disks(2, &[("/b", 95)]), 2);
        assert_eq!(said(&mut e), [] as [String; 0]);
    }

    #[test]
    fn the_cap_holds_and_is_said_once() {
        let mounts: Vec<String> = (0..MAX_SUBJECTS + 7).map(|i| format!("/m{i}")).collect();
        let full: Vec<(&str, u64)> = mounts.iter().map(|m| (m.as_str(), 95)).collect();
        let mut e = AlertEngine::new(vec![each(AlertKind::Disk, 90.0)]);
        assert_eq!(e.evaluate(&disks(1, &full), 1).len(), MAX_SUBJECTS);
        let notes = e.take_notes();
        assert!(notes.len() == 1 && notes[0].contains("7 more"), "{notes:?}");
        e.evaluate(&disks(2, &full), 2);
        assert_eq!(e.take_notes(), [] as [String; 0]);
    }

    #[test]
    fn each_is_refused_where_there_is_one_thing_to_measure() {
        for kind in [AlertKind::Load, AlertKind::Cpu, AlertKind::Proc, AlertKind::Trend] {
            assert!(validate(&[each(kind, 1.0)]).is_err(), "{kind:?}");
        }
        assert!(validate(&[each(AlertKind::Disk, 1.0)]).is_ok());
        let trend = AlertRule { query: "nginx".into(), ..each(AlertKind::Trend, 1.0) };
        assert!(validate(&[trend]).is_ok());
    }

    #[test]
    fn two_sensors_of_one_name_are_one_subject_and_the_hotter() {
        let sensor = |temp| Sensor { label: "cpu".into(), temp, ..Default::default() };
        let snap = Snapshot { sensors: vec![sensor(40.0), sensor(90.0)], ..Default::default() };
        let rule = each(AlertKind::Temp, 80.0);
        let (got, unit) = measure(&rule, &snap, None, &TrendTracker::default()).unwrap();
        assert_eq!(got, [Reading { subject: "cpu".into(), value: Some(90.0) }]);
        assert_eq!(unit, "°C");
    }

    #[test]
    fn a_unit_that_left_the_list_has_recovered() {
        use crate::metrics::units::{UnitHealth, UnitState};
        let mut snap = Snapshot { taken_at_unix: 1, ..Default::default() };
        snap.units = vec![UnitHealth {
            name: "api.service".into(),
            state: UnitState::Failed,
            log_tail: vec!["bind: in use".into()],
            ..Default::default()
        }];
        let rule = AlertRule { target: "failed".into(), ..each(AlertKind::Unit, 1.0) };
        let mut e = AlertEngine::new(vec![rule]);
        e.evaluate(&snap, 1);
        let sent = e.take_notices();
        assert_eq!(sent[0].subject, "api.service");
        assert!(sent[0].detail.contains("in use"), "{:?}", sent[0]);
        snap.units.clear();
        e.evaluate(&snap, 2);
        assert_eq!(said(&mut e), ["r: api.service recovered: 0.0 < 1.0"]);
    }

    /// A trend has no answer until its window has filled again, and that is
    /// not the process having gone away.
    #[test]
    fn a_restart_does_not_call_a_leaking_process_gone() {
        let rule = AlertRule { query: "leaky".into(), ..each(AlertKind::Trend, 100.0) };
        let snap = |at, mem| Snapshot {
            taken_at_unix: at,
            procs: vec![crate::metrics::ProcRow {
                pid: 7,
                name: "leaky".into(),
                mem,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut e = AlertEngine::new(vec![rule.clone()]);
        e.evaluate(&snap(1000, 0), 0);
        e.evaluate(&snap(1300, 500), 300);
        assert_eq!(e.take_notices().len(), 1);
        let mut again = AlertEngine::new(vec![rule]);
        again.restore(&e.saved());
        again.evaluate(&snap(1310, 500), 0);
        assert_eq!(said(&mut again), [] as [String; 0]);
        assert_eq!(again.saved().len(), 1);
    }

    #[test]
    fn a_reminder_comes_at_its_interval_and_never_in_a_silence() {
        let rule = AlertRule { repeat_secs: 60, ..each(AlertKind::Disk, 90.0) };
        let mut e = AlertEngine::new(vec![rule]);
        let mut told = Vec::new();
        for at in (1000..1200).step_by(10) {
            if at == 1050 {
                let until_unix = 1130;
                e.muted = vec![crate::silence::Muted { rule: None, until_unix }];
            }
            e.evaluate(&disks(at, &[("/", 95)]), at);
            told.extend(e.take_notices().iter().map(|c| (at, c.reminder)));
        }
        assert_eq!(told, [(1000, None), (1130, Some(130)), (1190, Some(190))]);
    }

    #[test]
    fn a_reload_keeps_the_state_of_the_rules_that_did_not_change() {
        let mut cfg = crate::config::Config {
            alerts: vec![each(AlertKind::Disk, 90.0), each(AlertKind::Disk, 80.0)],
            ..Default::default()
        };
        let mut e = AlertEngine::configured(&cfg);
        e.evaluate(&disks(1, &[("/", 95)]), 1);
        assert_eq!(e.take_notices().len(), 2);
        cfg.alerts.reverse();
        cfg.alerts[0].threshold = 85.0;
        e.reconfigure(&cfg);
        e.evaluate(&disks(2, &[("/", 95)]), 2);
        assert_eq!(said(&mut e), ["r: / 95.0% ≥ 85.0%"], "only the edited one speaks again");
        assert_eq!(e.history_len(), 3, "the history outlives a reload");
    }

    fn checked(high: Option<f64>, api: crate::metrics::probe::Outcome) -> Snapshot {
        use crate::metrics::{custom::*, probe::Probe};
        let values: Vec<Value> =
            high.map(|value| Value { name: "high".into(), value }).into_iter().collect();
        let missing = if high.is_none() { vec!["high".into()] } else { Vec::new() };
        Snapshot {
            taken_at_unix: 1_000_000,
            custom: vec![CustomMetric {
                name: "queue".into(),
                values,
                missing,
                ..Default::default()
            }],
            probes: vec![
                Probe {
                    name: "api".into(),
                    outcome: api,
                    latency_ms: Some(700.0),
                    cert_expires_unix: Some(1_000_000 + 5 * 86_400),
                    ..Default::default()
                },
                Probe { name: "db".into(), outcome: Outcome::Up, ..Default::default() },
            ],
            ..Default::default()
        }
    }
    use crate::metrics::probe::Outcome;

    #[test]
    fn rules_on_numbers_and_services_of_ones_own_fire_and_name_them() {
        let snap = checked(Some(1500.0), Outcome::NoAnswer);
        for (rule, says) in [
            ("custom:queue>1000", "queue/high"),
            ("custom:queue/high>1000", "1500"),
            ("probe:api<1", "no answer"),
            ("probe<1", "api no answer"),
            ("latency:api>500", "700"),
            ("latency>500", "api"),
            ("cert:api<14", "5.0 days"),
            ("cert<14", "api"),
        ] {
            let mut e = AlertEngine::new(vec![crate::watch::parse_rule(rule, 0).unwrap()]);
            e.evaluate(&snap, 1);
            let said = said(&mut e);
            assert!(said.len() == 1 && said[0].contains(says), "{rule}: {said:?}");
        }
        for rule in ["custom:queue>2000", "custom:queue/low>0", "probe:db<1", "cert:db<14"] {
            let mut e = AlertEngine::new(vec![crate::watch::parse_rule(rule, 0).unwrap()]);
            e.evaluate(&snap, 1);
            assert!(said(&mut e).is_empty(), "{rule}");
        }
    }

    #[test]
    fn a_number_or_a_service_that_cannot_be_read_neither_fires_nor_recovers() {
        let rules = || {
            let mut custom = each(AlertKind::Custom, 1000.0);
            custom.name = "c".into();
            let probe = AlertRule { below: true, ..each(AlertKind::Probe, 1.0) };
            vec![custom, probe]
        };
        let mut e = AlertEngine::new(rules());
        e.evaluate(&checked(None, Outcome::Unknown), 1);
        assert!(said(&mut e).is_empty(), "unknown is not down");
        e.evaluate(&checked(Some(1500.0), Outcome::Refused), 2);
        assert_eq!(said(&mut e).len(), 2);
        for at in 3..2000 {
            e.evaluate(&checked(None, Outcome::Unknown), at);
        }
        assert_eq!(said(&mut e), [] as [String; 0], "unknown is not recovered");
        e.evaluate(&checked(Some(5.0), Outcome::Up), 2001);
        assert_eq!(said(&mut e).len(), 2);
    }

    #[test]
    fn a_rule_about_each_new_kind_of_trouble_fires_and_says_what_it_is() {
        let snap = broken_host();
        for (rule, says) in [
            ("mount>0", "/srv not responding"),
            ("mount>0", "/data turned read-only"),
            ("mount:/data>0", "turned read-only"),
            ("limits>80", "pids"),
            ("limits:pids>80", "85.0%"),
            ("listen>80", ":5432 postgres 128/128"),
            ("listen:postgres>80", ":5432 postgres"),
            ("loss:udp>2", "3.0/s"),
            ("loss>3", "4.0/s"),
            ("pidlimit>90", "web"),
            ("pidlimit:web>90", "95.0%"),
            ("hardware:ecc>0", "DIMM_A1"),
            ("timer>0", "backup.timer 02:00:00 late, never ran"),
            ("timer:backup>0", "backup.timer"),
        ] {
            let mut engine = AlertEngine::new(vec![crate::watch::parse_rule(rule, 0).unwrap()]);
            let active = engine.evaluate(&snap, 1000);
            assert_eq!(active.len(), 1, "{rule}");
            assert!(active[0].message.contains(says), "{rule}: {}", active[0].message);
        }
        for quiet in ["limits:files>80", "listen:22>1", "hardware:uncorrected>1", "mount:/>0.5"] {
            let mut engine = AlertEngine::new(vec![crate::watch::parse_rule(quiet, 0).unwrap()]);
            assert!(engine.evaluate(&snap, 1000).is_empty(), "{quiet}");
        }
        for bad in ["limits:sockets>80", "loss:tcp>1", "hardware:gpu>0"] {
            assert!(crate::watch::parse_rule(bad, 0).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_source_that_was_not_read_fires_nothing_even_for_a_rule_about_less() {
        let snap = disks(1000, &[("/", 10)]);
        for kind in [
            AlertKind::Limits,
            AlertKind::Listen,
            AlertKind::Loss,
            AlertKind::PidLimit,
            AlertKind::Hardware,
            AlertKind::Timer,
        ] {
            let rule = AlertRule { each: false, below: true, ..each(kind, 50.0) };
            assert!(AlertEngine::new(vec![rule]).evaluate(&snap, 1).is_empty(), "{kind:?}");
        }
    }

    #[test]
    fn each_broken_mount_and_late_timer_recovers_for_itself() {
        let rules = vec![each(AlertKind::Mount, 1.0), each(AlertKind::Timer, 1.0)];
        let mut engine = AlertEngine::new(rules);
        let mut snap = broken_host();
        engine.evaluate(&snap, 1000);
        assert_eq!(said(&mut engine).len(), 3);
        snap.disks[1].stale_secs = None;
        snap.late_timers = Some(Vec::new());
        engine.evaluate(&snap, 1001);
        let over = said(&mut engine);
        assert_eq!(over.len(), 2, "{over:?}");
        assert!(over[0].contains("/srv") && over[1].contains("backup.timer"), "{over:?}");
    }

    /// Old figures say nothing about how full a dead mount is now.
    #[test]
    fn a_mount_that_does_not_answer_neither_fires_nor_clears_a_disk_rule() {
        let mut engine = AlertEngine::new(vec![each(AlertKind::Disk, 90.0)]);
        let mut snap = disks(1000, &[("/srv", 95)]);
        assert_eq!(engine.evaluate(&snap, 1000).len(), 1);
        said(&mut engine);
        snap.disks[0].stale_secs = Some(30);
        snap.disks[0].used = 10;
        engine.evaluate(&snap, 1010);
        assert_eq!(said(&mut engine), Vec::<String>::new());
        let plain = AlertRule { each: false, ..each(AlertKind::Disk, 5.0) };
        assert!(AlertEngine::new(vec![plain]).evaluate(&snap, 1).is_empty());
    }
}
