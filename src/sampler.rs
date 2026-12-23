//! Sampling on its own thread.
//!
//! `App::tick()` used to call the metric source directly from the event loop,
//! so anything slow in a sample froze the whole interface — not just the
//! numbers, but the keyboard, including the key that quits. An SSH round trip,
//! an `nvidia-smi` that takes its time, or a `statvfs` on a wedged NFS mount
//! were each enough.
//!
//! `ThreadedSource` moves the source onto a worker and hands the loop whatever
//! the most recent completed sample was. The UI is then never slower than a
//! redraw, and a stalled source shows stale numbers rather than a dead program.

use std::sync::{
    Arc, Mutex,
    mpsc::{self, Sender},
};
use std::time::{Duration, Instant};

use crate::health::Collector;
use crate::metrics::{MetricSource, SharedSnapshot, Snapshot};

struct Update {
    health: Collector,
    measured: bool,
    snap: SharedSnapshot,
    label: Option<String>,
    /// Why the inner source could not sample, when it could not. Carried
    /// alongside the label because the worker is the only thing that can ask
    /// it, and the fleet view needs the answer rather than a sentence with
    /// the answer somewhere inside it.
    error: Option<String>,
    /// What the inner source calls this frame, when it has an opinion.
    id: Option<u64>,
    received: Instant,
    gap: Duration,
    deliveries: u64,
}

// A slow or absent scraper must never queue a history of process tables.
// Preserve only the information that cannot be recovered from the last frame.
impl Update {
    fn replace(&mut self, mut newer: Update) -> Update {
        newer.health.losses.add(self.health.losses);
        newer.gap = newer.gap.max(self.gap);
        newer.deliveries += self.deliveries;
        if newer.id.is_some() && newer.id == self.id {
            newer.measured |= self.measured;
            std::mem::swap(&mut newer.snap, &mut self.snap);
        } else {
            newer.health.losses.skipped_frames += u64::from(self.measured);
            if !self.snap.notes.is_empty() && self.measured {
                newer.health.losses.dropped_notes += carry_notes(&mut newer.snap, &mut self.snap);
            }
        }
        // Return the old process table to be dropped outside the lock.
        std::mem::replace(self, newer)
    }
}

// A free-running exporter may go indefinitely without a scrape.
const MAX_PENDING_NOTES: usize = 1024;

pub(crate) fn carry_notes(newer: &mut Snapshot, older: &mut Snapshot) -> u64 {
    newer.absorb_notes(older);
    let excess = newer.notes.len().saturating_sub(MAX_PENDING_NOTES);
    if excess > 0 {
        newer.notes.drain(..excess);
    }
    excess as u64
}

/// One consistent view for a remote scrape.
pub struct SampleView<'a> {
    pub health: Collector,
    pub snapshot: &'a Snapshot,
    pub id: Option<u64>,
    pub reachable: bool,
    pub received: Instant,
    pub longest_gap: Duration,
}

pub struct ThreadedSource {
    health: Collector,
    requests: Sender<()>,
    updates: Arc<Mutex<Option<Update>>>,
    latest: SharedSnapshot,
    label: Option<String>,
    error: Option<String>,
    /// A sample has been asked for and has not come back.
    pending: bool,
    /// `latest` has been returned by `snapshot` at least once. A frame that
    /// is replaced before then passes its notes on; see
    /// `Snapshot::absorb_notes`.
    handed_out: bool,
    /// Incremented for every frame that actually arrives, so the caller can
    /// tell a genuinely new sample from the same one handed out again.
    ///
    /// Only used for sources that have no opinion of their own. Counting
    /// deliveries is not the same question as counting measurements: a
    /// `RemoteSource` re-hands its last good frame whenever the far end
    /// stalls, and an outage was charted as flat, real-looking measurement
    /// because every one of those copies arrived as a new delivery.
    frames: u64,
    /// The inner source's own frame id, when it keeps one.
    inner_id: Option<u64>,
    /// Whether the wrapped source describes this machine. Fixed for the life
    /// of a source, so it is read once rather than carried per frame.
    local: bool,
    /// The worker died; nothing more will ever arrive.
    finished: bool,
    received: Instant,
    /// The worker samples on its own cadence rather than when asked.
    free_running: bool,
    /// The longest wait between two new frames since `take_longest_gap`.
    longest_gap: Duration,
    /// The wrapped source's thread switch, taken before it moved to the
    /// worker, so the interface can still reach it.
    threads: Option<Arc<std::sync::atomic::AtomicBool>>,
    timings: Option<Arc<crate::health::Timings>>,
    /// Likewise what is asked of the far end.
    demand: Option<crate::link::Demand>,
}

impl ThreadedSource {
    /// Takes the first sample synchronously, so the interface opens with real
    /// numbers rather than a blank dashboard for one refresh interval.
    pub fn new(inner: Box<dyn MetricSource + Send>) -> ThreadedSource {
        ThreadedSource::start(inner, None)
    }

    /// A worker that samples every `interval` whether or not anyone asks.
    ///
    /// For `--serve`, where the only thing asking is a scraper. Driven by
    /// requests, each scrape was handed the frame the *previous* scrape asked
    /// for: on a 15-second Prometheus interval every remote host was exported
    /// fifteen seconds old, `crabmon_sample_stale` read 1 on a host
    /// streaming a frame a second, and every alert's hold time was
    /// interrupted on every scrape, so a `for_secs` rule could never fire.
    pub fn free_running(inner: Box<dyn MetricSource + Send>, interval: Duration) -> ThreadedSource {
        ThreadedSource::start(inner, Some(interval))
    }

    fn start(mut inner: Box<dyn MetricSource + Send>, cadence: Option<Duration>) -> ThreadedSource {
        let start = Instant::now();
        let first = inner.shared_snapshot(Duration::ZERO);
        let label = inner.label();
        let error = inner.error();
        let inner_id = inner.frame_id();
        let local = inner.is_local();
        let threads = inner.threads_switch();
        let timings = inner.timings();
        let demand = inner.demand();
        let mut health = Collector::default();
        health.observe(start.elapsed(), error.is_none() && inner_id != Some(0));
        health.losses = inner.take_losses();
        let mut observation = health;

        let received = Instant::now();
        let (req_tx, req_rx) = mpsc::channel::<()>();
        let updates = Arc::new(Mutex::new(None::<Update>));
        let slot = Arc::clone(&updates);

        std::thread::spawn(move || {
            let mut last = Instant::now();
            let mut last_id = inner_id;
            let mut received = received;
            let mut pacer = cadence.map(Pacer::new);
            // Dropping the source also wakes a sleeping free-running worker.
            loop {
                let dt = match pacer.as_mut() {
                    Some(pacer) => {
                        if let Err(mpsc::RecvTimeoutError::Disconnected) =
                            req_rx.recv_timeout(pacer.remaining(Instant::now()))
                        {
                            return;
                        }
                        pacer.mark(Instant::now())
                    }
                    None if req_rx.recv().is_ok() => last.elapsed(),
                    None => return,
                };
                last = Instant::now();
                let snap = inner.shared_snapshot(dt);
                let label = inner.label();
                let error = inner.error();
                let id = inner.frame_id();
                let previous = received;
                let measured = id.is_none() || id != last_id;
                observation.losses = inner.take_losses();
                if measured {
                    observation.observe(last.elapsed(), error.is_none());
                    received = Instant::now();
                } else {
                    // This copy may be superseded before the consumer drains
                    // the slot. Never forward already delivered annotations.
                    observation.duration = last.elapsed();
                    observation.available = error.is_none() && observation.last_success.is_some();
                }
                last_id = id;
                let update = Update {
                    health: observation,
                    measured,
                    snap,
                    label,
                    error,
                    id,
                    received,
                    gap: received.duration_since(previous),
                    deliveries: 1,
                };
                let mut pending = slot.lock().unwrap();
                if let Some(old) = pending.as_mut() {
                    let discarded = old.replace(update);
                    drop(pending);
                    drop(discarded);
                } else {
                    *pending = Some(update);
                }
            }
        });

        ThreadedSource {
            health,
            requests: req_tx,
            updates,
            latest: first,
            label,
            error,
            pending: false,
            handed_out: false,
            frames: 1,
            inner_id,
            local,
            finished: false,
            received,
            free_running: cadence.is_some(),
            longest_gap: Duration::ZERO,
            threads,
            timings,
            demand,
        }
    }

    /// The longest the worker went between two new frames since this was last
    /// asked, and reset it. A free-running worker delivers frames nobody
    /// looked at, so the spacing of scrapes says nothing about whether the
    /// host was continuously answering in between; this does.
    pub fn take_longest_gap(&mut self) -> Duration {
        // Do not drain here: the caller is still using the snapshot's id,
        // timestamp and error. A later arrival belongs to the next scrape.
        std::mem::take(&mut self.longest_gap)
    }

    fn drain(&mut self) {
        self.finished = Arc::strong_count(&self.updates) == 1;
        let update = self.updates.lock().unwrap().take();
        if self.finished {
            self.pending = false;
        }
        let Some(mut update) = update else { return };
        self.pending = false;
        update.health.losses.add(self.health.losses);
        self.health = update.health;
        self.longest_gap = self.longest_gap.max(update.gap);
        self.label = update.label;
        self.error = update.error;
        self.frames += update.deliveries;
        if update.id.is_some() && update.id == self.inner_id {
            return;
        }
        if !self.handed_out {
            self.health.losses.skipped_frames += u64::from(self.inner_id != Some(0));
            if !self.latest.notes.is_empty() {
                self.health.losses.dropped_notes += carry_notes(&mut update.snap, &mut self.latest);
            }
        }
        self.handed_out = false;
        self.latest = update.snap;
        self.inner_id = update.id;
        self.received = update.received;
    }

    /// Borrow the most recent completed sample without copying its process
    /// table. All metadata remains tied to this frame until the next poll.
    pub fn poll_latest(&mut self) -> SampleView<'_> {
        self.drain();
        self.handed_out = true;
        SampleView {
            health: self.health,
            longest_gap: self.take_longest_gap(),
            id: self.frame_id(),
            reachable: self.error.is_none() && !self.finished,
            received: self.received,
            snapshot: &self.latest,
        }
    }

    /// The frame the last poll returned, without looking for a newer one.
    pub fn current(&self) -> &Snapshot {
        &self.latest
    }

    /// Worker arrival time of the current measurement, unchanged for cached frames.
    pub fn received_at(&self) -> Instant {
        self.received
    }

    pub fn is_sampling(&self) -> bool {
        self.pending
    }
}

impl MetricSource for ThreadedSource {
    fn demand(&self) -> Option<crate::link::Demand> {
        self.demand.clone()
    }

    fn timings(&self) -> Option<Arc<crate::health::Timings>> {
        self.timings.clone()
    }

    fn threads_switch(&self) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        self.threads.clone()
    }

    fn snapshot(&mut self, dt: Duration) -> Snapshot {
        self.shared_snapshot(dt).into_owned()
    }

    fn shared_snapshot(&mut self, _dt: Duration) -> SharedSnapshot {
        self.drain();
        // One outstanding request at a time: asking again while the worker is
        // still busy would queue work it can never catch up on.
        if !self.free_running && !self.pending && !self.finished && self.requests.send(()).is_ok() {
            self.pending = true;
        }
        self.handed_out = true;
        self.latest.clone()
    }

    fn frame_id(&self) -> Option<u64> {
        // The wrapped source's answer wins: it knows whether it measured
        // anything, and this one only knows that a message arrived.
        self.inner_id.or(Some(self.frames))
    }

    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    fn is_local(&self) -> bool {
        self.local
    }

    /// Why the wrapped source cannot sample, when it cannot.
    ///
    /// The worker has always collected this — it is the only thing that can
    /// ask the inner source — and it was never handed back, so everything
    /// downstream saw `None`: the fleet table's row explanation, its
    /// "(N reachable)" count and `crabmon_up` under `--serve --remote` were
    /// all blind to a host being down. The fleet's own tests used stub
    /// sources that implement `error` directly, so none of them went through
    /// this wrapper.
    fn error(&self) -> Option<String> {
        self.error.clone()
    }
}

/// Paces a headless sampling loop and reports the *real* interval between
/// samples.
///
/// Every rate crabmon publishes is a delta of a monotonic counter divided by
/// the time that passed between the two readings, so the figure handed to
/// `MetricSource::snapshot` has to be that time and not the interval that was
/// asked for. Sampling is not free — on a busy machine, or with `[procs] fds`
/// on, a sample costs a sizeable fraction of a refresh — so a loop that sleeps
/// the whole interval *and then* samples runs slower than it claims, and
/// dividing by the nominal interval inflates every byte-per-second series by
/// `(interval + sample_cost) / interval`. `--serve` already measured the gap
/// between scrapes; `--stream`, `--once` and `--watch` divided by the nominal
/// figure.
///
/// Marking the time just before each sample fixes both halves at once: the
/// reported interval is the distance between two sampling windows, and the
/// sleep is only whatever is left of the interval, so the cadence is the
/// configured one rather than the interval plus the cost of a sample. When a
/// sample costs more than the interval the loop simply runs as fast as it can
/// and reports the longer gap it actually achieved.
#[derive(Debug, Clone)]
pub struct Pacer {
    interval: Duration,
    last: Instant,
}

impl Pacer {
    /// Starts the clock now, i.e. immediately after the priming sample.
    pub fn new(interval: Duration) -> Pacer {
        Pacer::starting_at(interval, Instant::now())
    }

    /// The same, from an explicit origin, so the pacing can be asserted on a
    /// fixed timeline rather than on how long a test itself took.
    pub fn starting_at(interval: Duration, at: Instant) -> Pacer {
        Pacer { interval, last: at }
    }

    /// How much of the interval is left to sleep before the next sample.
    pub fn remaining(&self, now: Instant) -> Duration {
        self.interval.saturating_sub(now.saturating_duration_since(self.last))
    }

    /// Record that a sample is being taken at `now`, and return the real time
    /// since the previous one.
    pub fn mark(&mut self, now: Instant) -> Duration {
        let dt = now.saturating_duration_since(self.last);
        self.last = now;
        dt
    }

    /// Sleep out the rest of the interval, then mark. The returned duration is
    /// what belongs in `MetricSource::snapshot`.
    pub fn wait(&mut self) -> Duration {
        std::thread::sleep(self.remaining(Instant::now()));
        self.mark(Instant::now())
    }
}

#[cfg(test)]
mod wrapper_tests {
    use super::*;

    #[test]
    fn pending_updates_keep_gaps_and_only_recent_notes() {
        let frame = |id: u64, gap| Update {
            health: Collector::default(),
            measured: true,
            snap: Snapshot {
                taken_at_unix: id,
                notes: vec![crate::notes::Note { at_unix: id, text: id.to_string() }],
                ..Default::default()
            }
            .into(),
            label: None,
            error: None,
            id: Some(id),
            received: Instant::now(),
            gap: Duration::from_secs(gap),
            deliveries: 1,
        };
        let mut pending = frame(1, 30);
        for id in 2..=1026 {
            pending.replace(frame(id, 1));
        }
        pending.replace(frame(1026, 0));
        assert_eq!(pending.gap, Duration::from_secs(30));
        assert_eq!(pending.deliveries, 1027);
        assert_eq!(pending.health.losses.skipped_frames, 1025);
        assert_eq!(pending.health.losses.dropped_notes, 2);
        assert_eq!(pending.snap.notes.len(), MAX_PENDING_NOTES);
        assert_eq!(pending.snap.notes[0].at_unix, 3);
        assert_eq!(pending.snap.notes.last().unwrap().at_unix, 1026);

        let mut src = ThreadedSource::new(Box::new(Broken));
        *src.updates.lock().unwrap() = Some(pending);
        assert_eq!(src.take_longest_gap(), Duration::ZERO);
        assert_eq!(src.frame_id(), Some(1));
        let view = src.poll_latest();
        assert_eq!(view.snapshot.taken_at_unix, 1026);
        assert_eq!(view.longest_gap, Duration::from_secs(30));
        assert_eq!(src.frame_id(), Some(1026));
    }

    /// A source that always fails, as an unreachable host does.
    struct Broken;

    impl MetricSource for Broken {
        fn snapshot(&mut self, _dt: Duration) -> Snapshot {
            Snapshot::default()
        }
        fn error(&self) -> Option<String> {
            Some("host-a: UNREACHABLE".into())
        }
        fn label(&self) -> Option<String> {
            Some("host-a".into())
        }
    }

    /// Everything that tells a user a host is down asks the source it is
    /// wrapped in, and this one used to answer `None` whatever the host was
    /// doing.
    #[test]
    fn a_wrapped_sources_error_reaches_the_caller() {
        let src = ThreadedSource::new(Box::new(Broken));
        assert_eq!(src.error().as_deref(), Some("host-a: UNREACHABLE"));
    }

    /// A scraper that calls once a minute must still be handed a frame
    /// sampled on the source's own cadence, not the one its previous call
    /// asked for a minute ago.
    #[test]
    fn fleet_and_worker_share_until_a_consumer_mutates_the_frame() {
        struct Fixed;
        impl MetricSource for Fixed {
            fn snapshot(&mut self, _: Duration) -> Snapshot {
                Snapshot { taken_at_unix: 1, procs: vec![Default::default()], ..Default::default() }
            }
            fn frame_id(&self) -> Option<u64> {
                Some(1)
            }
        }
        let worker = ThreadedSource::new(Box::new(Fixed));
        let ptr = worker.latest.procs.as_ptr();
        let mut fleet = crate::fleet::FleetSource::new(vec![("a".into(), Box::new(worker))]);
        let mut selected = fleet.shared_snapshot(Duration::ZERO);
        assert_eq!(selected.procs.as_ptr(), ptr);
        assert_eq!(fleet.fleet()[0].snapshot.procs.as_ptr(), ptr);
        let id = fleet.frame_id();
        selected.notes.push(crate::notes::Note { at_unix: 1, text: "only here".into() });
        assert!(fleet.shared_snapshot(Duration::ZERO).notes.is_empty());
        assert_eq!(fleet.frame_id(), id);
    }

    #[test]
    fn a_free_running_worker_samples_without_being_asked() {
        struct Counting(u64);
        impl MetricSource for Counting {
            fn snapshot(&mut self, _dt: Duration) -> Snapshot {
                self.0 += 1;
                Snapshot { taken_at_unix: self.0, ..Default::default() }
            }
            fn frame_id(&self) -> Option<u64> {
                Some(self.0)
            }
        }
        let mut src =
            ThreadedSource::free_running(Box::new(Counting(0)), Duration::from_millis(20));
        std::thread::sleep(Duration::from_millis(300));
        let snap = src.snapshot(Duration::ZERO);
        assert!(snap.taken_at_unix >= 5, "only {} frames in 300ms", snap.taken_at_unix);
        assert!(src.received_at().elapsed() < Duration::from_millis(150));
        let gap = src.take_longest_gap();
        assert!(gap < Duration::from_millis(200), "{gap:?}");
        assert_eq!(src.take_longest_gap(), Duration::ZERO, "taking it resets it");
    }

    #[test]
    fn a_healthy_source_reports_no_error() {
        struct Fine;
        impl MetricSource for Fine {
            fn snapshot(&mut self, _dt: Duration) -> Snapshot {
                Snapshot { taken_at_unix: 1, ..Default::default() }
            }
        }
        assert_eq!(ThreadedSource::new(Box::new(Fine)).error(), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source that takes `delay` to produce each frame, counting up.
    struct SlowSource {
        delay: Duration,
        n: u64,
    }

    impl MetricSource for SlowSource {
        fn snapshot(&mut self, _dt: Duration) -> Snapshot {
            std::thread::sleep(self.delay);
            self.n += 1;
            Snapshot { taken_at_unix: self.n, ..Default::default() }
        }
        fn label(&self) -> Option<String> {
            Some(format!("slow {}", self.n))
        }
    }

    fn wait_for(source: &mut ThreadedSource, want: u64) -> Snapshot {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let snap = source.snapshot(Duration::ZERO);
            if snap.taken_at_unix >= want || Instant::now() > deadline {
                return snap;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn the_first_frame_is_ready_before_the_constructor_returns() {
        // Otherwise the dashboard opens blank for a whole refresh interval.
        let mut src = ThreadedSource::new(Box::new(SlowSource { delay: Duration::ZERO, n: 0 }));
        assert_eq!(src.snapshot(Duration::ZERO).taken_at_unix, 1);
        assert_eq!(src.frame_id(), Some(1));
    }

    #[test]
    fn a_slow_sample_never_blocks_the_caller() {
        // This is the whole point: a source that takes 300 ms must not make the
        // event loop wait 300 ms to redraw or read a keystroke.
        let mut src =
            ThreadedSource::new(Box::new(SlowSource { delay: Duration::from_millis(300), n: 0 }));
        let start = Instant::now();
        for _ in 0..20 {
            src.snapshot(Duration::ZERO);
        }
        assert!(start.elapsed() < Duration::from_millis(200), "took {:?}", start.elapsed());
    }

    #[test]
    fn the_frame_id_only_moves_when_a_new_sample_actually_lands() {
        let mut src =
            ThreadedSource::new(Box::new(SlowSource { delay: Duration::from_millis(80), n: 0 }));
        let before = src.frame_id();
        src.snapshot(Duration::ZERO);
        assert_eq!(src.frame_id(), before, "nothing has come back yet");
        assert!(src.is_sampling());

        wait_for(&mut src, 2);
        assert!(src.frame_id().unwrap() > before.unwrap());
    }

    #[test]
    fn a_backlog_collapses_to_the_newest_frame() {
        let mut src = ThreadedSource::new(Box::new(SlowSource { delay: Duration::ZERO, n: 0 }));
        // Pump several samples through, then check we are not replaying them.
        let latest = wait_for(&mut src, 5);
        assert!(latest.taken_at_unix >= 5);
        let again = src.snapshot(Duration::ZERO);
        assert!(again.taken_at_unix >= latest.taken_at_unix, "never goes backwards");
    }

    #[test]
    fn the_label_follows_the_source_so_an_unreachable_host_still_says_so() {
        let mut src = ThreadedSource::new(Box::new(SlowSource { delay: Duration::ZERO, n: 0 }));
        assert_eq!(src.label().as_deref(), Some("slow 1"));
        wait_for(&mut src, 3);
        assert_ne!(src.label().as_deref(), Some("slow 1"), "the label must track the source");
    }

    /// The bug this exists for: a loop that sleeps the full interval and then
    /// samples takes `interval + sample_cost` per frame, so dividing the
    /// counter delta by the nominal interval overstates every rate.
    #[test]
    fn the_reported_interval_is_the_real_gap_between_samples_not_the_nominal_one() {
        let base = Instant::now();
        let mut p = Pacer::starting_at(Duration::from_millis(1000), base);
        // A sample that took 300 ms lands the next mark 1.3 s after the last
        // one only if the loop does not also sleep the full second...
        assert_eq!(p.remaining(base + Duration::from_millis(300)), Duration::from_millis(700));
        // ...and the interval reported is the distance actually travelled.
        assert_eq!(p.mark(base + Duration::from_millis(1000)), Duration::from_millis(1000));
    }

    /// A sampler slower than the refresh must report the gap it achieved. The
    /// alternative is a figure that says 200 ms when 900 ms passed, i.e. every
    /// rate four and a half times too high.
    #[test]
    fn a_sampler_slower_than_the_interval_reports_how_long_it_actually_took() {
        let base = Instant::now();
        let mut p = Pacer::starting_at(Duration::from_millis(200), base);
        assert_eq!(
            p.remaining(base + Duration::from_millis(900)),
            Duration::ZERO,
            "already overdue; there is nothing left to sleep"
        );
        assert_eq!(p.mark(base + Duration::from_millis(900)), Duration::from_millis(900));
        // ...and the next one is measured from there, not from the schedule.
        assert_eq!(p.mark(base + Duration::from_millis(1150)), Duration::from_millis(250));
    }

    /// The cadence is the configured interval, not the interval plus a sample.
    #[test]
    fn marking_before_each_sample_keeps_the_cadence_on_schedule() {
        let base = Instant::now();
        let mut p = Pacer::starting_at(Duration::from_millis(500), base);
        let mut at = base;
        for _ in 0..4 {
            // Sleep whatever is left, sample at that point, then burn 120 ms
            // "sampling" before the loop comes round again.
            at += p.remaining(at);
            assert_eq!(p.mark(at), Duration::from_millis(500));
            at += Duration::from_millis(120);
        }
        assert_eq!(at.saturating_duration_since(base), Duration::from_millis(2120));
    }

    #[test]
    fn wait_sleeps_about_the_interval_and_reports_about_that_much() {
        let mut p = Pacer::new(Duration::from_millis(80));
        let start = Instant::now();
        let dt = p.wait();
        assert!(dt >= Duration::from_millis(70), "{dt:?}");
        assert!(start.elapsed() >= Duration::from_millis(70));
        assert!(start.elapsed() < Duration::from_secs(2), "slept far too long");
    }

    #[test]
    fn a_synchronous_source_reports_no_frame_id() {
        // `None` means "every call is a fresh frame", which is what every
        // in-process source does.
        struct Sync;
        impl MetricSource for Sync {
            fn snapshot(&mut self, _dt: Duration) -> Snapshot {
                Snapshot::default()
            }
        }
        assert_eq!(Sync.frame_id(), None);
    }

    /// Frames counting up, with a note on frame 2 only.
    struct NotedSource {
        n: u64,
    }

    impl MetricSource for NotedSource {
        fn snapshot(&mut self, _dt: Duration) -> Snapshot {
            self.n += 1;
            let notes = match self.n {
                2 => vec![crate::notes::Note { at_unix: 2, text: "deployed".into() }],
                _ => Vec::new(),
            };
            Snapshot { taken_at_unix: self.n, notes, ..Default::default() }
        }
    }

    #[test]
    fn a_note_survives_frames_replaced_before_anyone_looked() {
        let mut src =
            ThreadedSource::free_running(Box::new(NotedSource { n: 0 }), Duration::from_millis(5));
        src.snapshot(Duration::ZERO);
        // Several frames land while nobody asks; the one with the note is
        // among those replaced.
        std::thread::sleep(Duration::from_millis(120));
        let snap = src.snapshot(Duration::ZERO);
        assert!(snap.taken_at_unix > 3, "frames moved on: {}", snap.taken_at_unix);
        assert_eq!(snap.notes.len(), 1, "the skipped frame's note is carried");
        // ...and only once: a frame already handed out passes nothing on.
        std::thread::sleep(Duration::from_millis(60));
        assert!(src.snapshot(Duration::ZERO).notes.is_empty());
    }
}
