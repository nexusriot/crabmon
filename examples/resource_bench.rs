//! Run with cargo run --locked --release --example resource_bench
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This benchmark needs Linux process accounting and /proc/self/status");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
fn main() {
    linux::run();
}

#[cfg(target_os = "linux")]
mod linux {
    use crabmon::{
        MetricSource, Snapshot, export, metrics::ProcRow, record::Recorder,
        sampler::ThreadedSource, serve,
    };
    use std::{
        hint::black_box,
        process::Command,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    fn fixture(tasks: usize) -> Snapshot {
        let mut procs = Vec::with_capacity(tasks);
        let mut group = 0;
        let mut remaining = 0;
        let mut leader = 0;
        for i in 0..tasks {
            let threads = if remaining == 0 {
                leader = i;
                let count = [1, 2, 4, 9][group % 4].min(tasks - i);
                remaining = count;
                group += 1;
                Some(count)
            } else {
                None
            };
            remaining -= 1;
            procs.push(ProcRow {
                pid: i as u32 + 1,
                ppid: (i != leader).then_some(leader as u32 + 1),
                name: format!("worker-{leader}"),
                threads,
                cmd: format!(
                    "worker --job {leader} --path /{}",
                    "segment/".repeat(if i % 4 == 0 { 256 } else { 32 })
                ),
                mem: (i as u64 + 1) * 4096,
                cpu: (i * 7919 % 10000) as f32 / 100.,
                ..Default::default()
            });
        }
        Snapshot { procs, ..Default::default() }
    }

    fn cpu_ms() -> f64 {
        let mut ts = std::mem::MaybeUninit::uninit();
        // SAFETY: the kernel writes the timespec on success, checked before use.
        let t = unsafe {
            assert_eq!(libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, ts.as_mut_ptr()), 0);
            ts.assume_init()
        };
        t.tv_sec as f64 * 1000. + t.tv_nsec as f64 / 1e6
    }

    fn kib(field: &str) -> usize {
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix(field))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }

    struct Feed {
        snap: Snapshot,
        count: Arc<AtomicUsize>,
    }
    impl MetricSource for Feed {
        fn snapshot(&mut self, _: Duration) -> Snapshot {
            let mut snap = self.snap.clone();
            snap.taken_at_unix = self.count.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            snap
        }
    }

    fn measure(case: &str, tasks: usize) {
        let hosts = if case == "fleet20" { 20 } else { 1 };
        let snapshots: Vec<_> = (0..hosts).map(|_| fixture(tasks)).collect();
        let snap = &snapshots[0];
        let count = Arc::new(AtomicUsize::new(0));
        let mut recorder = Recorder::create(std::path::Path::new("/dev/null")).unwrap();
        let mut worker = None;
        let mut last = 0;
        if case == "stalled" {
            worker = Some(ThreadedSource::free_running(
                Box::new(Feed { snap: snap.clone(), count: count.clone() }),
                Duration::from_millis(2),
            ));
        }
        let shared =
            (case == "shared").then(|| crabmon::metrics::SharedSnapshot::from(snap.clone()));
        let mut sample = || match case {
            "shared" => {
                let good = black_box(shared.as_ref().unwrap().clone());
                let worker = black_box(good.clone());
                black_box(worker.clone());
            }
            "handoff" => {
                // Remote last_good and interactive worker each retain a copy.
                let good = black_box(snap.clone());
                let worker = black_box(good.clone());
                black_box(worker.clone());
            }
            "export" => {
                black_box(export::to_json(&export::redact_commands(snap, true)));
            }
            "record100" => recorder.write(snap).unwrap(),
            "fleet20" => {
                let parts: Vec<_> = snapshots
                    .iter()
                    .enumerate()
                    .map(|(i, frame)| (format!("host-{i}"), serve::render(frame, 20)))
                    .collect();
                black_box(serve::merge_hosts(&parts));
            }
            "stalled" => {
                let start = Instant::now();
                while count.load(Ordering::SeqCst) == last {
                    assert!(start.elapsed() < Duration::from_secs(10), "worker stalled");
                    std::thread::sleep(Duration::from_micros(100));
                }
                last = count.load(Ordering::SeqCst);
            }
            _ => unreachable!(),
        };
        let stalled = worker.is_some();
        for _ in 0..if stalled { 24 } else { 3 } {
            sample();
        }
        let mut rss = Vec::new();
        let mut times = Vec::new();
        let cpu = cpu_ms();
        let n: usize = match case {
            "shared" => 100_000,
            "stalled" => 100,
            _ => 30,
        };
        for i in 0..n {
            let start = Instant::now();
            sample();
            times.push(start.elapsed());
            if stalled && i % 5 == 4 {
                rss.push(kib("VmRSS:"));
            }
        }
        let cpu = (cpu_ms() - cpu) / n as f64;
        times.sort_unstable();
        let p95 = times[(n * 95).div_ceil(100) - 1].as_secs_f64() * 1000.;
        let mut growth = 0;
        if let Some(mut worker) = worker {
            let median = |slice: &mut [usize]| {
                slice.sort_unstable();
                slice[slice.len() / 2]
            };
            growth = median(&mut rss[10..]) as i64 - median(&mut rss[..10]) as i64;
            assert!(worker.poll_latest().snapshot.taken_at_unix >= 100);
            assert!(growth <= 4096, "stalled scraper grew by {growth} KiB after warm-up");
        }
        println!("{case},{tasks},{n},{cpu:.6},{p95:.6},{},{growth}", kib("VmHWM:"));
    }

    pub fn run() {
        let args: Vec<_> = std::env::args().collect();
        if args.len() == 3 {
            measure(&args[1], args[2].parse().unwrap());
            return;
        }
        println!("case,tasks,samples,cpu_ms_per_sample,p95_ms,peak_rss_kib,stalled_growth_kib");
        for tasks in [100, 1000, 10000] {
            for case in ["export", "record100", "fleet20", "stalled", "handoff", "shared"] {
                assert!(
                    Command::new(std::env::current_exe().unwrap())
                        .arg(case)
                        .arg(tasks.to_string())
                        .status()
                        .unwrap()
                        .success()
                );
            }
        }
    }
}
