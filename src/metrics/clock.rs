//! Whether the machine's clock can be believed.
//!
//! A clock that has drifted breaks things that never mention clocks: TLS
//! certificates that are "not yet valid", tokens that have "expired", builds
//! that skip changed files, and two machines' logs that cannot be put in
//! order. The kernel knows — a time daemon tells it how good the clock is
//! each time it corrects it, and it lets that estimate decay when nobody does.
//!
//! `synchronized` is what `timedatectl` means by the word: the kernel's
//! worst-case error is under its 16-second ceiling. The kernel's "unsynced"
//! flag is not used, because chrony sets it on a clock it is keeping
//! perfectly well, to stop the kernel writing to the hardware clock.

use serde::{Deserialize, Serialize};

/// The jump in the wall clock from which it counts as set rather than steered.
const STEP_FROM: f64 = 0.5;

/// The figures a `clock` rule can name.
pub const CLOCK_SERIES: [&str; 3] = ["unsynced", "error", "offset"];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClockSample {
    pub synchronized: bool,
    /// How wrong the clock could be, in seconds, by the kernel's reckoning:
    /// what the daemon last claimed, plus the drift there could have been
    /// since. Stops at 16.
    pub max_error_secs: f64,
    /// The correction still being worked in, in seconds; positive where the
    /// clock is behind. chrony steers without telling the kernel, so under it
    /// this is zero.
    pub offset_secs: f64,
    /// The time daemon that is running, if one was seen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daemon: Option<String>,
    /// The last time the clock was set while crabmon was watching.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<Step>,
}

/// The wall clock moving by more than the time that passed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Step {
    pub secs: f64,
    /// By the clock as it was set to.
    pub at_unix: u64,
}

impl ClockSample {
    pub fn get(&self, series: &str) -> Option<(f64, &'static str)> {
        match series {
            "" | "unsynced" => Some((f64::from(u8::from(!self.synchronized)), "")),
            "error" => Some((self.max_error_secs, "s")),
            "offset" => Some((self.offset_secs.abs(), "s")),
            _ => None,
        }
    }

    /// `clock not synchronized (no time daemon running)`, or nothing.
    pub fn trouble(&self) -> Option<String> {
        let why = match &self.daemon {
            Some(d) => format!("{d} has not set it"),
            None => "no time daemon seen".into(),
        };
        (!self.synchronized).then(|| format!("clock not synchronized ({why})"))
    }
}

/// `+1h 2m`, `-3.2s`: how far a step went, and which way.
pub fn step_text(secs: f64) -> String {
    let sign = if secs < 0.0 { '-' } else { '+' };
    match secs.abs() {
        s if s < 60.0 => format!("{sign}{s:.1}s"),
        s => format!("{sign}{}", crate::format::human_duration(s as u64)),
    }
}

/// The names time daemons run under, cut to the kernel's fifteen characters.
const DAEMONS: [&str; 7] =
    ["systemd-timesyn", "chronyd", "ntpd", "ntp-daemon", "openntpd", "ptp4l", "phc2sys"];

/// The full name of a time daemon, if that is what `process` is.
pub fn daemon_named(process: &str) -> Option<&'static str> {
    let cut: String = process.chars().take(15).collect();
    match DAEMONS.into_iter().find(|d| *d == cut)? {
        "systemd-timesyn" => Some("systemd-timesyncd"),
        "ntp-daemon" => Some("ntpd-rs"),
        name => Some(name),
    }
}

/// Watches the wall clock against one that nobody sets.
#[derive(Debug, Default)]
pub struct ClockReader {
    /// Wall clock and time since boot, in seconds.
    last: Option<(f64, f64)>,
    step: Option<Step>,
}

impl ClockReader {
    fn observe(&mut self, wall: f64, since_boot: f64) -> Option<Step> {
        if let Some((was_wall, was_boot)) = self.last.replace((wall, since_boot)) {
            let passed = since_boot - was_boot;
            let moved = wall - was_wall - passed;
            // A daemon catching up without a jump may run the clock up to a
            // tenth fast or slow, which over a long gap adds up.
            if moved.abs() >= STEP_FROM + passed.max(0.0) / 10.0 {
                self.step = Some(Step { secs: moved, at_unix: wall.max(0.0) as u64 });
            }
        }
        self.step
    }

    /// `None` where the kernel will not say.
    #[cfg(target_os = "linux")]
    pub fn sample(&mut self, daemon: Option<&str>) -> Option<ClockSample> {
        let read = |id| {
            // SAFETY: fills in a `timespec` of ours.
            let mut t: libc::timespec = unsafe { std::mem::zeroed() };
            // SAFETY: as above; a clock the kernel lacks is an error return.
            let rc = unsafe { libc::clock_gettime(id, &mut t) };
            (rc == 0).then_some(t.tv_sec as f64 + t.tv_nsec as f64 / 1e9)
        };
        // Time since boot counts suspends, so waking up is not a step.
        let step = match (read(libc::CLOCK_REALTIME), read(libc::CLOCK_BOOTTIME)) {
            (Some(wall), Some(boot)) => self.observe(wall, boot),
            _ => None,
        };
        // SAFETY: `modes` is zero, so this reads and sets nothing, and needs
        // no privilege; the struct is ours.
        let mut t: libc::timex = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        if unsafe { libc::adjtimex(&mut t) } < 0 {
            return None;
        }
        // Microseconds, or nanoseconds where the daemon asked for them.
        let unit = if t.status & libc::STA_NANO != 0 { 1e9 } else { 1e6 };
        Some(ClockSample {
            synchronized: t.maxerror < 16_000_000,
            max_error_secs: t.maxerror as f64 / 1e6,
            offset_secs: t.offset as f64 / unit,
            daemon: daemon.map(str::to_string),
            step,
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn sample(&mut self, _daemon: Option<&str>) -> Option<ClockSample> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_being_set_is_told_from_one_being_steered() {
        let mut c = ClockReader::default();
        assert_eq!(c.observe(1000.0, 10.0), None);
        assert_eq!(c.observe(1001.1, 11.0), None, "a tenth of a second fast");
        // Five minutes between scrapes, steered a twentieth fast throughout.
        assert_eq!(c.observe(1316.1, 311.0), None);
        let step = c.observe(4917.1, 312.0).unwrap();
        assert_eq!((step.secs.round(), step.at_unix), (3600.0, 4917));
        assert_eq!(c.observe(4918.1, 313.0), Some(step), "still the last one");
        let back = c.observe(4908.1, 314.0).unwrap();
        assert_eq!(back.secs.round(), -11.0);
    }

    #[test]
    fn steps_read_as_what_they_were() {
        assert_eq!(step_text(-3.21), "-3.2s");
        assert!(step_text(3600.0).starts_with("+1h") || step_text(3600.0).starts_with("+01:00"));
    }

    #[test]
    fn a_daemon_is_known_by_its_cut_off_name() {
        assert_eq!(daemon_named("systemd-timesyn"), Some("systemd-timesyncd"));
        assert_eq!(daemon_named("systemd-timesyncd"), Some("systemd-timesyncd"));
        assert_eq!(daemon_named("ntpd"), Some("ntpd"));
        assert_eq!(daemon_named("chronyc"), None);
    }

    #[test]
    fn an_unsynchronized_clock_says_why_and_a_good_one_nothing() {
        let bad = ClockSample { max_error_secs: 16.0, ..Default::default() };
        assert_eq!(bad.get(""), Some((1.0, "")));
        assert_eq!(bad.get("error"), Some((16.0, "s")));
        assert!(bad.trouble().unwrap().contains("no time daemon"));
        let good = ClockSample { synchronized: true, offset_secs: -0.25, ..Default::default() };
        assert_eq!(good.trouble(), None);
        assert_eq!(good.get("offset"), Some((0.25, "s")), "either way is wrong");
        assert_eq!(good.get("nonsense"), None);
    }
}
