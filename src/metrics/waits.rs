//! Who is *waiting*, as opposed to who is busy, and who is being started.
//!
//! CPU% says which processes are using the processors. On a machine whose
//! CPU pressure is high it does not say which ones are being made to wait
//! for one — the latency-sensitive service sitting at 3% CPU because it
//! spends most of its time runnable and queued behind a build. The scheduler
//! keeps exactly that figure per task in `/proc/<tid>/schedstat`: time spent
//! on a run queue, waiting for a CPU. That is WAIT%.
//!
//! The same is true of disks. The machine-wide iowait says the CPUs are idle
//! because something is waiting for a disk, never what. With delay
//! accounting on (`kernel.task_delayacct = 1`, off by default since 5.14),
//! field 42 of `/proc/<tid>/stat` is the time each task spent blocked on
//! block IO. That is IOWAIT, and it costs nothing: the sampler reads that
//! file for every task already.
//!
//! Both are per *task*. `/proc/<pid>/stat` and `/proc/<pid>/schedstat` for a
//! process are its main thread's figures alone, so a database whose worker
//! threads do all the waiting would read as idle. A process's figure is the
//! sum over its threads, which the sampler lists as rows of their own.
//!
//! Both are percentages of one CPU's time, like CPU%: a process with eight
//! threads all queued reads 800%.
//!
//! Churn is the other blind spot of a sampled table: a process that starts
//! and exits between two samples never appears in either. The kernel's own
//! count of tasks created (`processes` in `/proc/stat`) sees every one of
//! them, and the parents of the new processes a sample does catch say who
//! is doing the starting.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::ProcRow;

/// One task's counters as read now: when it started (to tell a reused id
/// from the same task), its block-IO delay in clock ticks, and its run-queue
/// wait in nanoseconds where that was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskCounters {
    pub start_ticks: u64,
    pub blkio_ticks: Option<u64>,
    pub wait_ns: Option<u64>,
}

/// The run-queue wait out of `/proc/<tid>/schedstat`: `on-cpu-ns wait-ns
/// timeslices`.
pub fn parse_schedstat(text: &str) -> Option<u64> {
    text.split_whitespace().nth(1)?.parse().ok()
}

#[cfg(target_os = "linux")]
pub fn read_schedstat(tid: u32) -> Option<u64> {
    parse_schedstat(&std::fs::read_to_string(format!("/proc/{tid}/schedstat")).ok()?)
}

#[cfg(not(target_os = "linux"))]
pub fn read_schedstat(_tid: u32) -> Option<u64> {
    None
}

/// Whether the kernel is counting block-IO delay. Kernels from 5.14 have a
/// switch, off by default, and report zero for every task while it is off —
/// which must read as "not measured", not as a machine where nothing waits.
/// Older kernels have no switch and count unless booted with `nodelayacct`.
pub fn delayacct_on() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    match std::fs::read_to_string("/proc/sys/kernel/task_delayacct") {
        Ok(v) => v.trim() == "1",
        Err(_) => std::path::Path::new("/proc/self/stat").exists(),
    }
}

/// Clock ticks per second, which `delayacct_blkio_ticks` is counted in.
pub fn clock_ticks() -> f64 {
    #[cfg(unix)]
    {
        // SAFETY: sysconf takes no pointers and has no preconditions.
        let v = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if v > 0 {
            return v as f64;
        }
    }
    100.0
}

/// Turns per-task counters into per-process percentages, sample to sample.
#[derive(Debug, Default)]
pub struct WaitTracker {
    prev: HashMap<u32, TaskCounters>,
}

/// One process's share of the interval spent waiting: `(cpu_wait, io_wait)`.
pub type Waits = (Option<f32>, Option<f32>);

impl WaitTracker {
    /// Percentages for every row of `rows`, given the counters read for each
    /// task this sample and the threads each process has.
    ///
    /// A process seen for the first time has no figure — there is nothing
    /// to subtract — and neither does a counter that was not read. A thread
    /// born within the interval counts in full, since all of its waiting
    /// happened inside it; one that exited takes its waiting with it, which
    /// is the one way this undercounts.
    pub fn update(
        &mut self,
        rows: &[ProcRow],
        now: HashMap<u32, TaskCounters>,
        tasks_of: &HashMap<u32, Vec<u32>>,
        secs: f64,
        ticks_per_sec: f64,
    ) -> Vec<Waits> {
        // Per task: the change since the last sample, or `None` for a task
        // not seen before (or an id now naming a different task).
        let delta = |tid: u32, pick: fn(&TaskCounters) -> Option<u64>| -> Option<Option<u64>> {
            let cur = now.get(&tid)?;
            let v = pick(cur)?;
            Some(match self.prev.get(&tid) {
                Some(p) if p.start_ticks == cur.start_ticks => {
                    pick(p).map(|was| v.saturating_sub(was))
                }
                _ => None,
            })
        };
        let blkio = |c: &TaskCounters| c.blkio_ticks;
        let wait = |c: &TaskCounters| c.wait_ns;

        let pct = |d: Option<u64>, per_sec: f64| -> Option<f32> {
            (secs > 0.0).then_some(())?;
            Some((d? as f64 / per_sec / secs * 100.0) as f32)
        };

        let total = |pid: u32, pick: fn(&TaskCounters) -> Option<u64>| -> Option<u64> {
            // The main thread decides whether the process is new.
            let lead = delta(pid, pick)??;
            let mut sum = lead;
            for tid in tasks_of.get(&pid).into_iter().flatten() {
                match delta(*tid, pick) {
                    Some(Some(d)) => sum += d,
                    // A thread that was not there last time: all of it.
                    Some(None) => sum += now.get(tid).and_then(pick).unwrap_or(0),
                    None => {}
                }
            }
            Some(sum)
        };

        let out = rows
            .iter()
            .map(|r| match tasks_of.contains_key(&r.pid) {
                true => (pct(total(r.pid, wait), 1e9), pct(total(r.pid, blkio), ticks_per_sec)),
                // A thread row: its own figures.
                false => (
                    pct(delta(r.pid, wait).flatten(), 1e9),
                    pct(delta(r.pid, blkio).flatten(), ticks_per_sec),
                ),
            })
            .collect();
        self.prev = now;
        out
    }
}

/// Processes started and gone over the last interval, and who started them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Churn {
    /// Processes in this sample that were not in the last one.
    pub started: u32,
    /// Processes in the last sample that are not in this one.
    pub exited: u32,
    /// The parents of the new processes, most prolific first.
    pub spawners: Vec<Spawner>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Spawner {
    pub pid: u32,
    pub name: String,
    /// New children of this process caught in this sample.
    pub started: u32,
}

/// Spawners kept per sample.
pub const SPAWNERS: usize = 5;

/// Compares a sample's processes with the last one's.
#[derive(Debug, Default)]
pub struct ChurnTracker {
    /// PID → start time, for the processes of the last sample. `None` until
    /// there has been one.
    prev: Option<HashMap<u32, u64>>,
}

impl ChurnTracker {
    /// `rows` is the whole table; threads are left out where the platform
    /// tells them apart, as `Snapshot::processes` does.
    pub fn update(&mut self, rows: &[ProcRow]) -> Option<Churn> {
        let counted = rows.iter().any(|r| r.threads.is_some());
        let mut now = HashMap::with_capacity(self.prev.as_ref().map_or(0, HashMap::len));
        let mut started = 0;
        let mut by_parent = HashMap::<u32, u32>::new();
        for row in rows.iter().filter(|r| !counted || r.threads.is_some()) {
            now.insert(row.pid, row.start_time_unix);
            if let Some(prev) = &self.prev
                && prev.get(&row.pid) != Some(&row.start_time_unix)
            {
                started += 1;
                if let Some(pid) = row.ppid {
                    *by_parent.entry(pid).or_default() += 1;
                }
            }
        }
        // Each continuing process has exactly one previous row. A reused
        // PID contributes one exit and one start.
        let continuing = now.len().saturating_sub(started as usize);
        let prev = self.prev.replace(now)?;
        let exited = prev.len().saturating_sub(continuing) as u32;
        let mut spawners: Vec<_> = by_parent
            .into_iter()
            .map(|(pid, started)| Spawner { pid, started, name: String::new() })
            .collect();
        spawners.sort_by(|a, b| b.started.cmp(&a.started).then(a.pid.cmp(&b.pid)));
        spawners.truncate(SPAWNERS);
        // At most five names are needed, usually none.
        for spawner in &mut spawners {
            if let Some(parent) = rows.iter().find(|r| r.pid == spawner.pid) {
                spawner.name.clone_from(&parent.name);
            }
        }
        Some(Churn { started, exited, spawners })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(pid: u32, ppid: Option<u32>, name: &str, threads: Option<usize>) -> ProcRow {
        ProcRow {
            pid,
            ppid,
            name: name.into(),
            threads,
            start_time_unix: 100,
            ..Default::default()
        }
    }

    fn counters(start: u64, blkio: u64, wait: u64) -> TaskCounters {
        TaskCounters { start_ticks: start, blkio_ticks: Some(blkio), wait_ns: Some(wait) }
    }

    #[test]
    fn schedstat_is_read_for_its_wait_column() {
        assert_eq!(parse_schedstat("123456 7890 12\n"), Some(7890));
        assert_eq!(parse_schedstat("123456"), None);
    }

    #[test]
    fn a_process_waits_for_the_sum_of_its_threads() {
        let rows = vec![row(10, None, "db", Some(2)), row(11, Some(10), "worker", None)];
        let tasks: HashMap<u32, Vec<u32>> = [(10, vec![11])].into();
        let mut t = WaitTracker::default();
        let first = [(10, counters(5, 0, 0)), (11, counters(6, 0, 0))].into();
        assert_eq!(t.update(&rows, first, &tasks, 1.0, 100.0), vec![(None, None); 2]);

        // Over one second: the main thread queued 0.1 s, the worker 0.5 s and
        // blocked on disk for 30 ticks of 100 a second.
        let second = [(10, counters(5, 0, 100_000_000)), (11, counters(6, 30, 500_000_000))].into();
        let w = t.update(&rows, second, &tasks, 1.0, 100.0);
        assert_eq!(w[0], (Some(60.0), Some(30.0)), "the process is the sum");
        assert_eq!(w[1], (Some(50.0), Some(30.0)), "the thread row is its own");
    }

    #[test]
    fn a_reused_pid_is_not_subtracted_from_the_old_one() {
        let rows = vec![row(10, None, "new", Some(1))];
        let tasks: HashMap<u32, Vec<u32>> = [(10, vec![])].into();
        let mut t = WaitTracker::default();
        t.update(&rows, [(10, counters(5, 50, 9_000_000_000))].into(), &tasks, 1.0, 100.0);
        let w = t.update(&rows, [(10, counters(77, 1, 1))].into(), &tasks, 1.0, 100.0);
        assert_eq!(w[0], (None, None));
    }

    #[test]
    fn an_unread_counter_is_not_a_zero() {
        let rows = vec![row(10, None, "p", Some(1))];
        let tasks: HashMap<u32, Vec<u32>> = [(10, vec![])].into();
        let none = TaskCounters { start_ticks: 5, blkio_ticks: None, wait_ns: Some(0) };
        let mut t = WaitTracker::default();
        t.update(&rows, [(10, none)].into(), &tasks, 1.0, 100.0);
        let w = t.update(&rows, [(10, none)].into(), &tasks, 1.0, 100.0);
        assert_eq!(w[0], (Some(0.0), None));
    }

    #[test]
    fn churn_counts_new_and_gone_processes_and_names_their_parents() {
        let mut c = ChurnTracker::default();
        let before = vec![row(1, None, "init", Some(1)), row(50, Some(1), "make", Some(1))];
        assert_eq!(c.update(&before), None, "nothing to compare the first sample with");
        let after = vec![
            row(1, None, "init", Some(1)),
            row(50, Some(1), "make", Some(1)),
            row(60, Some(50), "cc", Some(1)),
            row(61, Some(50), "cc", Some(1)),
            row(62, Some(1), "sshd", Some(1)),
            // A thread of cc, which is not a process.
            row(63, Some(60), "cc", None),
        ];
        let churn = c.update(&after).unwrap();
        assert_eq!(churn.started, 3);
        assert_eq!(churn.exited, 0);
        assert_eq!(churn.spawners[0], Spawner { pid: 50, name: "make".into(), started: 2 });
        assert_eq!(churn.spawners[1].name, "init");

        let churn = c.update(&after[..2]).unwrap();
        assert_eq!((churn.started, churn.exited), (0, 3));
    }
}
