//! What a busy process is spending its CPU time on.
//!
//! The detail pane could already say where a *blocked* process is stuck. This
//! is the other half: for a few seconds the kernel notes, several hundred
//! times a second, which instruction each of the process's threads is at —
//! `perf_event_open`, as `perf record` does — and the addresses are turned
//! into function names. Nothing is attached to the process and it is never
//! stopped, so it is safe to point at the thing that is on fire.
//!
//! The CPU clock rather than the cycle counter: a virtual machine often has
//! no counter, and on a CPU with two kinds of core the generic one counts
//! only the fast kind.
//!
//! Each figure is time in the function itself, not in what it called.

use std::time::Duration;

use serde::Serialize;

/// Long enough for a couple of thousand samples of a busy thread.
pub const DURATION: Duration = Duration::from_secs(5);

/// Functions kept. The tail of a profile is noise.
#[cfg(target_os = "linux")]
const MAX_FUNCTIONS: usize = 100;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Function {
    /// `None` where the module carries no symbols.
    pub symbol: Option<String>,
    pub module: String,
    pub kernel: bool,
    pub percent: f64,
    pub samples: u64,
}

impl Function {
    pub fn name(&self) -> &str {
        match (&self.symbol, self.kernel) {
            (Some(s), _) => s,
            (None, true) => "(kernel; names need root)",
            (None, false) => "(no symbols)",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Profile {
    pub pid: u32,
    pub name: String,
    pub seconds: f64,
    pub samples: u64,
    /// Samples the kernel dropped because they were not read in time.
    pub lost: u64,
    /// CPU used while sampling, in percent of one core, by the kernel's own
    /// accounting — not worked out from the samples.
    pub cpu_percent: f64,
    /// The part of it spent in the kernel.
    pub kernel_percent: f64,
    /// Whether kernel time could be sampled, or only seen in the total.
    pub kernel_sampled: bool,
    pub threads: usize,
    /// Threads that were not sampled: only the busiest are.
    pub threads_skipped: usize,
    pub functions: Vec<Function>,
    /// Share of samples by thread name, most first.
    pub by_thread: Vec<(String, f64)>,
}

impl Profile {
    /// What to know before reading the list, one line each.
    pub fn summary(&self) -> Vec<String> {
        let mut out = vec![format!(
            "{:.0}% of a core over {:.0} s: {:.0}% in its own code, {:.0}% in the kernel; {} samples",
            self.cpu_percent,
            self.seconds,
            (self.cpu_percent - self.kernel_percent).max(0.0),
            self.kernel_percent,
            self.samples
        )];
        if self.by_thread.len() > 1 {
            let shares: Vec<String> =
                self.by_thread.iter().take(5).map(|(n, p)| format!("{n} {p:.0}%")).collect();
            out.push(format!("threads: {}", shares.join(" · ")));
        }
        if !self.kernel_sampled && self.kernel_percent >= 1.0 {
            out.push("time in the kernel is not in the list: sampling it needs root".into());
        }
        if self.threads_skipped > 0 {
            out.push(format!(
                "the busiest {} of {} threads were sampled",
                self.threads - self.threads_skipped,
                self.threads
            ));
        }
        if self.lost > 0 {
            out.push(format!("{} samples were lost", self.lost));
        }
        if self.functions.is_empty() {
            out.push("it was idle: no sample caught it running".into());
        }
        out
    }

    pub fn to_text(&self) -> String {
        let mut out = format!("{} ({})\n", self.name, self.pid);
        for line in self.summary() {
            out.push_str(&line);
            out.push('\n');
        }
        if !self.functions.is_empty() {
            out.push_str("\n  CPU%  MODULE                FUNCTION\n");
        }
        for f in &self.functions {
            let module = crate::format::truncate_fit(&f.module, 20);
            out.push_str(&format!("{:>6.1}  {module:<20}  {}\n", f.percent, f.name()));
        }
        out
    }
}

/// Sample `pid` for `duration`. Blocks for as long.
#[cfg(target_os = "linux")]
pub fn run(pid: u32, duration: Duration) -> Result<Profile, String> {
    linux::run(pid, duration)
}

#[cfg(not(target_os = "linux"))]
pub fn run(_pid: u32, _duration: Duration) -> Result<Profile, String> {
    Err("profiling needs Linux".into())
}

/// Whether a process of our own can be sampled, and its kernel time with it.
/// For `--doctor`.
#[cfg(target_os = "linux")]
pub fn probe() -> Result<bool, String> {
    linux::Sampler::open(0, true)
        .map(|_| true)
        .or_else(|_| linux::Sampler::open(0, false).map(|_| false))
        .map_err(|e| linux::explain(&e))
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::symbols::{Place, Resolver};
    use std::collections::HashMap;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::atomic::{AtomicU64, Ordering, fence};
    use std::time::Instant;

    /// Samples a second. Not a round number, so as not to march in step with
    /// something the process does a hundred times a second.
    const HZ: u64 = 499;

    /// Threads sampled at once: each costs a descriptor and a locked buffer.
    const MAX_THREADS: usize = 64;

    /// Data pages in each buffer; a power of two. 32 KiB holds over two
    /// seconds of samples, and it is read ten times a second.
    const PAGES: usize = 8;

    const POLL: Duration = Duration::from_millis(100);

    /// The first published version of `struct perf_event_attr`, which every
    /// kernel still accepts and which has all that is needed.
    #[repr(C)]
    #[derive(Default)]
    struct Attr {
        kind: u32,
        size: u32,
        config: u64,
        freq: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        config1: u64,
    }

    const TYPE_SOFTWARE: u32 = 1;
    const CONFIG_CPU_CLOCK: u64 = 0;
    const SAMPLE_IP: u64 = 1;
    const FLAG_EXCLUDE_KERNEL: u64 = 1 << 5;
    const FLAG_EXCLUDE_HV: u64 = 1 << 6;
    const FLAG_FREQ: u64 = 1 << 10;
    const OPEN_CLOEXEC: libc::c_ulong = 1 << 3;

    /// Offsets of the ring's positions in its control page.
    const DATA_HEAD: usize = 1024;
    const DATA_TAIL: usize = 1032;

    const RECORD_LOST: u32 = 2;
    const RECORD_SAMPLE: u32 = 9;

    #[derive(Debug, PartialEq)]
    pub(super) enum Record {
        Sample { ip: u64, kernel: bool, guest: bool },
        Lost(u64),
    }

    /// One thread being sampled, and the buffer the kernel writes into.
    pub(super) struct Sampler {
        /// Closing it stops the sampling.
        _fd: OwnedFd,
        base: *mut u8,
        page: usize,
    }

    impl Sampler {
        pub(super) fn open(tid: u32, kernel: bool) -> io::Result<Sampler> {
            if cfg!(target_endian = "big") {
                return Err(io::ErrorKind::Unsupported.into());
            }
            let cap = std::fs::read_to_string("/proc/sys/kernel/perf_event_max_sample_rate")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(HZ);
            let attr = Attr {
                kind: TYPE_SOFTWARE,
                size: size_of::<Attr>() as u32,
                config: CONFIG_CPU_CLOCK,
                freq: HZ.min(cap).max(1),
                sample_type: SAMPLE_IP,
                flags: FLAG_FREQ | FLAG_EXCLUDE_HV | if kernel { 0 } else { FLAG_EXCLUDE_KERNEL },
                ..Default::default()
            };
            // SAFETY: `attr` is a complete `perf_event_attr` of the size it
            // states, and outlives the call. The rest are plain numbers: any
            // CPU, no group.
            let fd = unsafe {
                libc::syscall(
                    libc::SYS_perf_event_open,
                    &attr as *const Attr,
                    tid as libc::pid_t,
                    -1 as libc::c_int,
                    -1 as libc::c_int,
                    OPEN_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: a descriptor the kernel just gave us, owned by no one.
            let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
            // SAFETY: asks for a constant.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            // SAFETY: a fresh shared mapping of the event's buffer, one
            // control page and a power of two of data, at no fixed address.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    page * (PAGES + 1),
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Sampler { _fd: fd, base: base.cast(), page })
        }

        /// Take everything written since the last call.
        fn drain(&mut self, each: impl FnMut(Record)) {
            let size = self.page * PAGES;
            // SAFETY: both offsets are inside the control page, aligned, and
            // written by the kernel as whole 64-bit values.
            let (head, tail) = unsafe {
                (
                    &*self.base.add(DATA_HEAD).cast::<AtomicU64>(),
                    &*self.base.add(DATA_TAIL).cast::<AtomicU64>(),
                )
            };
            let from = tail.load(Ordering::Relaxed);
            let to = head.load(Ordering::Acquire);
            let len = (to.wrapping_sub(from) as usize).min(size);
            let start = from as usize % size;
            let first = len.min(size - start);
            let mut bytes = vec![0u8; len];
            // SAFETY: the two halves of the ring between tail and head, both
            // within its `size` data bytes. The kernel does not write there
            // until the tail moves past them, which is below.
            unsafe {
                let data = self.base.add(self.page);
                std::ptr::copy_nonoverlapping(data.add(start), bytes.as_mut_ptr(), first);
                std::ptr::copy_nonoverlapping(data, bytes.as_mut_ptr().add(first), len - first);
            }
            fence(Ordering::SeqCst);
            tail.store(to, Ordering::Release);
            parse(&bytes, each);
        }
    }

    impl Drop for Sampler {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `open`, whole, and used nowhere
            // else.
            unsafe { libc::munmap(self.base.cast(), self.page * (PAGES + 1)) };
        }
    }

    /// Records are a header — type, flags, length — and then what it says.
    pub(super) fn parse(mut bytes: &[u8], mut each: impl FnMut(Record)) {
        let u16_at = |b: &[u8], at: usize| u16::from_ne_bytes([b[at], b[at + 1]]);
        let u64_at = |b: &[u8], at: usize| {
            b.get(at..at + 8).map(|b| u64::from_ne_bytes(b.try_into().unwrap()))
        };
        while bytes.len() >= 8 {
            let kind = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            let (mode, len) = (u16_at(bytes, 4) & 7, u16_at(bytes, 6) as usize);
            let Some(record) = bytes.get(..len).filter(|r| r.len() >= 8) else { return };
            match kind {
                RECORD_SAMPLE => {
                    if let Some(ip) = u64_at(record, 8) {
                        // 1 is the kernel; 4 and 5 are inside a virtual
                        // machine this process is running.
                        each(Record::Sample { ip, kernel: mode == 1, guest: mode >= 4 });
                    }
                }
                RECORD_LOST => {
                    if let Some(n) = u64_at(record, 16) {
                        each(Record::Lost(n));
                    }
                }
                _ => {}
            }
            bytes = &bytes[len..];
        }
    }

    pub(super) fn explain(e: &io::Error) -> String {
        match e.raw_os_error() {
            Some(libc::EACCES | libc::EPERM) => {
                let level = std::fs::read_to_string("/proc/sys/kernel/perf_event_paranoid")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_else(|_| "unknown".into());
                format!(
                    "not permitted: needs root, or kernel.perf_event_paranoid at 2 or less \
                     (here {level}) for your own processes"
                )
            }
            Some(libc::ESRCH) => "no such process".into(),
            Some(libc::ENOSYS | libc::ENOENT | libc::EOPNOTSUPP) => {
                "this kernel has no perf events".into()
            }
            _ => format!("cannot sample: {e}"),
        }
    }

    /// User and system time in clock ticks, from a `stat` line.
    fn ticks(path: &str) -> Option<(u64, u64)> {
        let stat = std::fs::read_to_string(path).ok()?;
        let mut fields = stat.get(stat.rfind(')')? + 1..)?.split_whitespace().skip(11);
        Some((fields.next()?.parse().ok()?, fields.next()?.parse().ok()?))
    }

    fn threads(pid: u32) -> Vec<(u32, u64)> {
        let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/task")) else { return Vec::new() };
        dir.flatten()
            .filter_map(|e| e.file_name().to_str()?.parse().ok())
            .map(|tid: u32| {
                let used = ticks(&format!("/proc/{pid}/task/{tid}/stat")).unwrap_or((0, 0));
                (tid, used.0 + used.1)
            })
            .collect()
    }

    /// The threads doing the work now, busiest first: a server's oldest
    /// thread has the most time behind it and may have been idle for days.
    fn busiest(pid: u32) -> Vec<u32> {
        let before: HashMap<u32, u64> = threads(pid).into_iter().collect();
        if before.len() > MAX_THREADS {
            std::thread::sleep(Duration::from_millis(300));
        }
        let mut now = threads(pid);
        now.sort_by_key(|(tid, used)| {
            let recent = used.saturating_sub(before.get(tid).copied().unwrap_or(0));
            std::cmp::Reverse((recent, *used))
        });
        now.into_iter().map(|(tid, _)| tid).collect()
    }

    pub(super) fn run(pid: u32, duration: Duration) -> Result<Profile, String> {
        let clean = |s: String| s.trim_end().replace(|c: char| c.is_control(), "?");
        let name = std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .map(clean)
            .map_err(|_| "no such process".to_string())?;
        let mut resolver = Resolver::new(pid);

        let mut kernel = true;
        let mut samplers: HashMap<u32, (Sampler, String, u64)> = HashMap::new();
        let mut refused = None;
        let mut open = |samplers: &mut HashMap<_, _>, kernel: &mut bool, tid: u32| {
            if samplers.len() >= MAX_THREADS || samplers.contains_key(&tid) {
                return;
            }
            let denied = |e: &io::Error| e.kind() == io::ErrorKind::PermissionDenied;
            let sampler = match Sampler::open(tid, *kernel) {
                // Without privilege the kernel's own addresses are off
                // limits; the process's may not be.
                Err(e) if *kernel && samplers.is_empty() && denied(&e) => {
                    *kernel = false;
                    Sampler::open(tid, false)
                }
                other => other,
            };
            match sampler {
                Ok(s) => {
                    let comm = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm"))
                        .map(clean)
                        .unwrap_or_default();
                    samplers.insert(tid, (s, comm, 0));
                }
                // A thread that exited meanwhile, or no more locked memory:
                // go on with the ones there are.
                Err(e) => refused = Some(e),
            }
        };
        for tid in busiest(pid) {
            open(&mut samplers, &mut kernel, tid);
        }

        let stat = format!("/proc/{pid}/stat");
        let before = ticks(&stat);
        let started = Instant::now();
        let mut hits: HashMap<(u64, u8), u64> = HashMap::new();
        let (mut samples, mut lost, mut round) = (0u64, 0u64, 0u32);
        let mut after = before;
        let mut elapsed = Duration::ZERO;
        while !samplers.is_empty() && elapsed < duration {
            std::thread::sleep(POLL.min(duration - elapsed));
            for (sampler, _, own) in samplers.values_mut() {
                sampler.drain(|record| match record {
                    Record::Sample { ip, kernel, guest } => {
                        *own += 1;
                        samples += 1;
                        let mode = if guest { 2 } else { u8::from(kernel) };
                        *hits.entry((ip, mode)).or_default() += 1;
                    }
                    Record::Lost(n) => lost += n,
                });
            }
            // Read last while it is still there, so an exit mid-way leaves
            // the figures for as long as it ran.
            let Some(now) = ticks(&stat) else { break };
            after = Some(now);
            elapsed = started.elapsed();
            round += 1;
            // Threads started since: a server may have one per request.
            if round.is_multiple_of(5) {
                for (tid, _) in threads(pid) {
                    open(&mut samplers, &mut kernel, tid);
                }
                resolver.reread_maps();
            }
        }
        if samplers.is_empty() {
            return Err(refused.map_or_else(|| "no such process".into(), |e| explain(&e)));
        }

        let mut places: HashMap<(Place, bool), u64> = HashMap::new();
        for ((ip, mode), n) in hits {
            let place = match mode {
                0 => resolver.user(ip),
                1 => resolver.kernel(ip),
                _ => Place {
                    symbol: Some("(inside the virtual machine)".into()),
                    module: "[guest]".into(),
                },
            };
            *places.entry((place, mode == 1)).or_default() += n;
        }
        let share = |n: u64| n as f64 * 100.0 / samples.max(1) as f64;
        let mut functions: Vec<Function> = places
            .into_iter()
            .map(|((place, kernel), n)| Function {
                symbol: place.symbol,
                module: place.module,
                kernel,
                percent: share(n),
                samples: n,
            })
            .collect();
        functions.sort_by(|a, b| {
            b.samples
                .cmp(&a.samples)
                .then_with(|| (&a.module, &a.symbol).cmp(&(&b.module, &b.symbol)))
        });
        functions.truncate(MAX_FUNCTIONS);

        let mut names: HashMap<String, u64> = HashMap::new();
        for (_, comm, n) in samplers.values() {
            *names.entry(comm.clone()).or_default() += n;
        }
        let mut by_thread: Vec<(String, f64)> =
            names.into_iter().filter(|(_, n)| *n > 0).map(|(c, n)| (c, share(n))).collect();
        by_thread.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let seconds = elapsed.as_secs_f64();
        // SAFETY: asks for a constant.
        let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        let used = |pick: fn((u64, u64)) -> u64| match (before, after) {
            (Some(b), Some(a)) if seconds > 0.0 => {
                pick(a).saturating_sub(pick(b)) as f64 / hz / seconds * 100.0
            }
            _ => 0.0,
        };
        let total = threads(pid).len().max(samplers.len());
        Ok(Profile {
            pid,
            name,
            seconds,
            samples,
            lost,
            cpu_percent: used(|(u, s)| u + s),
            kernel_percent: used(|(_, s)| s),
            kernel_sampled: kernel,
            threads: total,
            threads_skipped: total - samplers.len(),
            functions,
            by_thread,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn record(kind: u32, misc: u16, body: &[u64]) -> Vec<u8> {
            let mut out = kind.to_ne_bytes().to_vec();
            out.extend(misc.to_ne_bytes());
            out.extend((8 + body.len() as u16 * 8).to_ne_bytes());
            body.iter().for_each(|v| out.extend(v.to_ne_bytes()));
            out
        }

        #[test]
        fn records_are_told_apart_and_a_bad_length_ends_the_walk() {
            let mut ring = record(RECORD_SAMPLE, 2, &[0x1000]);
            ring.extend(record(5, 0, &[1, 2]));
            ring.extend(record(RECORD_LOST, 0, &[7, 33]));
            ring.extend(record(RECORD_SAMPLE, 1, &[0xffff]));
            ring.extend(record(RECORD_SAMPLE, 5, &[0x2000]));
            ring.extend([9, 0, 0, 0, 2, 0, 0, 0]);
            let mut got = Vec::new();
            parse(&ring, |r| got.push(r));
            assert_eq!(
                got,
                [
                    Record::Sample { ip: 0x1000, kernel: false, guest: false },
                    Record::Lost(33),
                    Record::Sample { ip: 0xffff, kernel: true, guest: false },
                    Record::Sample { ip: 0x2000, kernel: false, guest: true },
                ]
            );
            assert_eq!(size_of::<Attr>(), 64);
        }

        #[inline(never)]
        fn burn_for_the_profiler(until: Instant) -> u64 {
            let mut x = 1u64;
            while Instant::now() < until {
                for i in 0..200_000u64 {
                    x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(i));
                }
            }
            x
        }

        /// Runs wherever the kernel allows it; elsewhere the refusal has to
        /// say what would.
        #[test]
        fn a_busy_loop_is_named_or_the_refusal_explains_itself() {
            let until = Instant::now() + Duration::from_millis(1500);
            let busy = std::thread::Builder::new()
                .name("burner".into())
                .spawn(move || burn_for_the_profiler(until))
                .unwrap();
            let got = run(std::process::id(), Duration::from_millis(1000));
            busy.join().unwrap();
            match got {
                Err(e) => assert!(e.contains("perf"), "{e}"),
                Ok(p) => {
                    let hot = p.functions.iter().find(|f| f.name().contains("burn_for_the"));
                    assert!(hot.is_some_and(|f| f.samples > 50), "{}", p.to_text());
                    assert!(p.by_thread.iter().any(|(n, _)| n == "burner"));
                }
            }
        }

        /// Found on a real host: a process that ended while being sampled
        /// had its samples and none of their names.
        #[test]
        fn a_process_that_exits_part_way_keeps_its_names() {
            let mut child = std::process::Command::new("sh")
                .args(["-c", "i=0; while [ $i -lt 100000000 ]; do i=$((i+1)); done"])
                .spawn()
                .unwrap();
            let pid = child.id();
            let killer = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(800));
                child.kill().unwrap();
                child.wait().unwrap();
            });
            let start = Instant::now();
            let got = run(pid, Duration::from_secs(20));
            killer.join().unwrap();
            // Where sampling is not allowed there is nothing to keep.
            if let Ok(p) = got {
                assert!(start.elapsed() < Duration::from_secs(10), "it waited for a dead process");
                assert!(p.samples == 0 || p.functions.iter().any(|f| f.symbol.is_some()));
            }
        }

        #[test]
        fn a_process_that_is_not_there_is_said_to_be_gone() {
            assert_eq!(run(i32::MAX as u32, DURATION).unwrap_err(), "no such process");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_says_what_it_could_not_see() {
        let p = Profile {
            pid: 7,
            name: "api".into(),
            seconds: 5.0,
            samples: 100,
            cpu_percent: 97.0,
            kernel_percent: 20.0,
            threads: 80,
            threads_skipped: 16,
            functions: vec![Function {
                symbol: None,
                module: "libfoo.so".into(),
                kernel: false,
                percent: 100.0,
                samples: 100,
            }],
            ..Default::default()
        };
        let text = p.to_text();
        for part in ["97% of a core", "needs root", "64 of 80", "(no symbols)", "libfoo.so"] {
            assert!(text.contains(part), "{part} missing:\n{text}");
        }
        assert!(Profile::default().to_text().contains("idle"));
    }
}
