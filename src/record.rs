//! Recording snapshots to disk and replaying them.
//!
//! A recording is JSON Lines: one serialised `Snapshot` per line. Because the
//! UI only ever reads a `Snapshot`, replaying one exercises every panel exactly
//! as the live source would — which is what makes "send me a recording of the
//! slowdown" a workable bug report.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::frame::{self, Line};
use crate::gzip::{self, RecordingReader};
use crate::metrics::{MetricSource, Snapshot};
use crate::segments::{FrameLine, Gaps, Index, Recording, frame_time};

/// Appends snapshots to a JSONL file, gzipped if its name ends in `.gz`.
pub struct Recorder {
    path: PathBuf,
    file: File,
    compress: bool,
    /// Bytes of whole frames written, which is where a failed write is undone
    /// to.
    good: u64,
    frames: usize,
    limits: Limits,
}

impl Recorder {
    pub fn create(path: &Path) -> std::io::Result<Recorder> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).write(true).truncate(true).open(path)?;
        Ok(Recorder {
            path: path.to_path_buf(),
            file,
            compress: gzip::is_gzip_path(path),
            good: 0,
            frames: 0,
            limits: Limits::default(),
        })
    }

    /// Bound each frame. `top_n == 0` keeps every process, which on a busy
    /// machine means roughly 1.5 MB per frame.
    pub fn with_limits(mut self, top_n: usize, omit_paths: bool, max_cmd_len: usize) -> Recorder {
        self.limits.top_n = top_n;
        self.limits.omit_paths = omit_paths;
        self.limits.max_cmd_len = max_cmd_len;
        self
    }

    pub fn with_redaction(mut self, enabled: bool) -> Self {
        self.limits.redact_commands = enabled;
        self
    }

    /// Write one frame, whole, so a recording survives a kill.
    pub fn write(&mut self, snap: &Snapshot) -> std::io::Result<()> {
        let trimmed = prepare_frame(snap, self.limits);
        self.write_trimmed(&trimmed)
    }

    /// Write a frame that has already been trimmed, for the flight recorder,
    /// which trims once on the way into its ring rather than once per frame
    /// per dump.
    pub fn write_trimmed(&mut self, snap: &Snapshot) -> std::io::Result<()> {
        self.write_line(&serde_json::to_string(snap)?)
    }

    fn write_line(&mut self, line: &str) -> std::io::Result<()> {
        let bytes = match self.compress {
            true => gzip::member(line)?,
            false => [line.as_bytes(), b"\n"].concat(),
        };
        if let Err(e) = self.file.write_all(&bytes) {
            // A disk that filled half way through a frame may have room again
            // for the next one, and half a gzip member would hide every frame
            // after it. Best effort: a pipe cannot be cut back.
            let _ = self.file.set_len(self.good);
            let _ = self.file.seek(SeekFrom::Start(self.good));
            return Err(e);
        }
        self.good += bytes.len() as u64;
        self.frames += 1;
        Ok(())
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// A rotating recording in `dir`, or `None` when rotation is off. Named
    /// here so a caller does not have to know which type does the rotating.
    pub fn rotating(
        dir: &Path,
        per_segment: usize,
        keep: usize,
        limits: Limits,
    ) -> Option<RotatingRecorder> {
        RotatingRecorder::new(dir, per_segment, keep, limits)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Every recording a run keeps going at once: the explicit `--record` file
/// and the rotating set from `--record-rotate` or `[record] rotate_frames`.
///
/// Resolving "what the flags and the config between them asked for" lives
/// here rather than in each mode because there are four of them now — the
/// interface, `--stream`, `--serve` and `--watch` — and the fallback chain
/// for the rotation directory alone is three deep. That is exactly the sort
/// of thing that ends up right in one copy and wrong in the other three.
pub struct Recordings {
    plain: Option<Recorder>,
    rotating: Option<RotatingRecorder>,
    rotate_dir: PathBuf,
    /// Whether each writer's last attempt failed, so a failure is reported
    /// once rather than once a frame. A read-only directory or a full disk
    /// does not get better by itself, and `--serve` would otherwise write a
    /// line per scrape for as long as it runs.
    plain_failing: bool,
    rotating_failing: bool,
}

impl Recordings {
    /// `record` and `rotate` are the two flags; everything else comes from
    /// `[record]`. Fails only when an explicit `--record` path cannot be
    /// opened — that one was asked for by name, so silently not writing it is
    /// the failure this whole type exists to avoid.
    pub fn open(
        record: Option<&str>,
        rotate: Option<&str>,
        cfg: &crate::config::RecordConfig,
    ) -> Result<Recordings, String> {
        Recordings::for_host(record, rotate, cfg, "")
    }

    /// As `open`, for one host of a fleet.
    ///
    /// A fleet has a timeline per host and the flags name one place, so each
    /// host gets its own file: `run.jsonl` becomes `run-web-1.jsonl`, and a
    /// rotating set gets the host in its segment names. Without that the
    /// hosts would interleave into one recording that replays as a single
    /// machine behaving impossibly.
    pub fn for_host(
        record: Option<&str>,
        rotate: Option<&str>,
        cfg: &crate::config::RecordConfig,
        label: &str,
    ) -> Result<Recordings, String> {
        let plain = match record {
            Some(path) => {
                let path = per_host_path(Path::new(path), label);
                Some(
                    Recorder::create(&path)
                        .map_err(|e| format!("cannot record to {}: {e}", path.display()))?
                        .with_limits(cfg.top_n, cfg.omit_paths, cfg.max_cmd_len)
                        .with_redaction(cfg.redact_commands),
                )
            }
            None => None,
        };
        let rotate_dir = PathBuf::from(match rotate {
            Some(dir) => dir,
            None if !cfg.rotate_dir.is_empty() => &cfg.rotate_dir,
            None if !cfg.flight_dir.is_empty() => &cfg.flight_dir,
            None => ".",
        });
        // The flag turns rotation on by itself: someone who passed it meant
        // it, even with nothing in the config.
        let per_segment = match (rotate.is_some(), cfg.rotate_frames) {
            (true, 0) => DEFAULT_ROTATE_FRAMES,
            (_, n) => n,
        };
        // A host gets a directory of its own rather than a name of its own.
        // Segments are `crabmon-<unix>.jsonl` and a flight dump is
        // `crabmon-<rule>-<unix>.jsonl`, so putting the host in the name
        // would make a three-host fleet's segments indistinguishable from
        // dumps — and `rotate_dir` defaults to `flight_dir`, so rotation
        // would then prune the evidence it sits next to.
        let rotate_dir = match sanitise_label(label) {
            l if l.is_empty() => rotate_dir,
            l => rotate_dir.join(l),
        };
        let rotating =
            RotatingRecorder::new(&rotate_dir, per_segment, cfg.rotate_keep, cfg.limits());
        // Checked now, like an explicit `--record` path. A rotating recorder
        // pointed at a file announced itself, said "File exists (os error
        // 17)" and then ran for ever recording nothing — under systemd, the
        // always-on recorder that is not. Found on a real host.
        if rotating.is_some() {
            if rotate_dir.exists() && !rotate_dir.is_dir() {
                return Err(format!(
                    "cannot keep a rotating recording in {}: not a directory",
                    rotate_dir.display()
                ));
            }
            std::fs::create_dir_all(&rotate_dir).map_err(|e| {
                format!("cannot keep a rotating recording in {}: {e}", rotate_dir.display())
            })?;
        }
        Ok(Recordings {
            plain,
            rotating,
            rotate_dir,
            plain_failing: false,
            rotating_failing: false,
        })
    }

    /// Nothing is being written, so a caller need not thread this through.
    pub fn is_empty(&self) -> bool {
        self.plain.is_none() && self.rotating.is_none()
    }

    /// What to say at startup about what is being written and where.
    pub fn notices(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(rec) = &self.plain {
            out.push(format!("recording to {}", rec.path().display()));
        }
        if self.rotating.is_some() {
            out.push(format!("rotating recording in {}", self.rotate_dir.display()));
        }
        out
    }

    /// Offer one frame to every recording, returning whatever went wrong.
    ///
    /// A recording that cannot be written must not take down the mode writing
    /// it: a full disk under `--serve` would otherwise stop the exporter
    /// answering, which is a worse outcome than a gap in a recording.
    pub fn write(&mut self, snap: &Snapshot) -> Vec<String> {
        let mut errors = Vec::new();
        // Reported on the way into failure and on the way out of it, not once
        // a frame: a read-only directory or a full disk does not get better by
        // itself, and `--serve` would otherwise write an identical line per
        // scrape for as long as it ran. The same shape as an alert, which
        // fires on the crossing rather than on every sample over the line.
        // Both destinations use the same config. Share the expensive part
        // while keeping write failures and recovery independent.
        let shared = match (&self.plain, &self.rotating) {
            (Some(plain), Some(rotating))
                if plain.limits
                    == Limits { compress: plain.limits.compress, ..rotating.limits } =>
            {
                serde_json::to_string(&prepare_frame(snap, plain.limits)).ok()
            }
            _ => None,
        };
        if let Some(rec) = self.plain.as_mut() {
            let result = match &shared {
                Some(line) => rec.write_line(line),
                None => rec.write(snap),
            };
            match (result, self.plain_failing) {
                (Err(e), false) => {
                    errors.push(format!("recording failed: {e}"));
                    self.plain_failing = true;
                }
                (Err(_), true) => {}
                (Ok(()), true) => {
                    errors.push("recording resumed".to_string());
                    self.plain_failing = false;
                }
                (Ok(()), false) => {}
            }
        }
        if let Some(rec) = self.rotating.as_mut() {
            let result = match &shared {
                Some(line) => rec.write_line(line, snap.taken_at_unix),
                None => rec.write(snap, snap.taken_at_unix),
            };
            match (result, self.rotating_failing) {
                (Err(e), false) => {
                    errors.push(format!("rotating recording failed: {e}"));
                    self.rotating_failing = true;
                }
                (Err(_), true) => {}
                (Ok(()), true) => {
                    errors.push("rotating recording resumed".to_string());
                    self.rotating_failing = false;
                }
                (Ok(()), false) => {}
            }
        }
        errors
    }

    /// What to say on the way out, for the modes that have a way out.
    pub fn summary(&self) -> Option<String> {
        let rec = self.plain.as_ref()?;
        Some(format!("wrote {} frames to {}", rec.frames(), rec.path().display()))
    }

    /// Frames written to the explicit `--record` file, for tests.
    pub fn frames(&self) -> usize {
        self.plain.as_ref().map(|r| r.frames()).unwrap_or(0)
    }

    /// The rotating set's segments so far, for tests.
    pub fn segments(&self) -> &[PathBuf] {
        self.rotating.as_ref().map(|r| r.segments()).unwrap_or(&[])
    }
}

/// How a frame budget is spelled everywhere a recording is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub top_n: usize,
    pub omit_paths: bool,
    pub max_cmd_len: usize,
    pub redact_commands: bool,
    /// Gzip the files crabmon names itself: rotating segments and flight
    /// dumps. A `Recorder` given a path goes by the path. Off in this type's
    /// default, on in `[record]`'s, which is what every run uses.
    pub compress: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            top_n: 100,
            omit_paths: false,
            max_cmd_len: 200,
            redact_commands: true,
            compress: false,
        }
    }
}

/// A recording that never ends: segments on disk, oldest deleted.
///
/// `--record` only helps if you started it before the incident, and the
/// flight recorder only helps if an alert rule happened to describe what went
/// wrong. This is the third answer: keep the last hour on disk at all times,
/// so `--replay` always has something to show, whatever happened and whether
/// or not a rule saw it coming.
///
/// Segments rather than one growing file, because "keep the last hour" has to
/// be able to *delete* the part that is older than an hour, and a JSONL file
/// cannot be truncated from the front.
pub struct RotatingRecorder {
    dir: PathBuf,
    /// Frames per segment file.
    per_segment: usize,
    /// Segments kept, including the one being written.
    keep: usize,
    limits: Limits,
    current: Option<Recorder>,
    written: usize,
    /// Oldest-first, so the one to delete is the front.
    segments: Vec<PathBuf>,
}

/// Frames per segment when `--record-rotate` is passed with nothing in the
/// config to size it. At the default 800 ms refresh this is about 24 minutes
/// a segment, so the default four segments is an hour and a half.
pub const DEFAULT_ROTATE_FRAMES: usize = 1800;

/// How a rotating recording's files are named, so `--replay` can be pointed
/// at one and the set can be found again on the next run.
pub fn segment_name(at_unix: u64) -> String {
    format!("crabmon-{at_unix}.jsonl")
}

/// A recording's name, as compression spells it.
fn compressed_name(name: String, compress: bool) -> String {
    match compress {
        true => name + ".gz",
        false => name,
    }
}

/// `run.jsonl` for one host, `run-web-1.jsonl` for another.
///
/// The suffix goes before the extension rather than after it so the file is
/// still obviously a recording, and `--replay run-web-1.jsonl` still works.
pub fn per_host_path(path: &Path, label: &str) -> PathBuf {
    let label = sanitise_label(label);
    if label.is_empty() {
        return path.to_path_buf();
    }
    // `run.jsonl.gz` has two extensions, and the host goes before both.
    if let (true, Some(inner), Some(gz)) =
        (gzip::is_gzip_path(path), path.file_stem(), path.extension())
    {
        let mut name = per_host_path(Path::new(inner), &label).into_os_string();
        name.push(".");
        name.push(gz);
        return path.with_file_name(name);
    }
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let name = match path.extension() {
        Some(ext) => format!("{stem}-{label}.{}", ext.to_string_lossy()),
        None => format!("{stem}-{label}"),
    };
    path.with_file_name(name)
}

/// Filesystem-safe names for a fleet's targets, each distinct from the rest.
///
/// `sanitise_label` reduces one target to something a filesystem will take,
/// and it reduces more than one target to the same thing: `deploy@db-2` and
/// `deploy-db-2` both become `deploy-db-2`, and a target with no usable
/// character left — `@@@` — becomes nothing at all. Both are quiet disasters
/// for a recording. Two hosts that share a name share a directory, and a
/// recorder truncates what it opens, so the second host destroys the first
/// one's segments; a host with no name falls back to the unlabelled path and
/// writes among the flight dumps, where rotation will prune them.
///
/// Uniqueness cannot be decided one target at a time, so it is decided here,
/// where the whole list is known. A name already free is kept exactly as it
/// is, so an ordinary fleet gets the directory names its operator expects.
pub fn unique_labels(targets: &[String]) -> Vec<String> {
    let mut taken: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(targets.len());
    for (i, target) in targets.iter().enumerate() {
        let base = match sanitise_label(target) {
            l if l.is_empty() => format!("host-{}", i + 1),
            l => l,
        };
        let mut name = base.clone();
        let mut n = 2;
        while !taken.insert(name.clone()) {
            name = format!("{base}-{n}");
            n += 1;
        }
        out.push(name);
    }
    out
}

/// A host name reduced to something a filesystem will take, the way
/// `dump_name` reduces a rule's. A target is whatever the user wrote:
/// `deploy@db-2`, `[2001:db8::1]:22`.
pub fn sanitise_label(label: &str) -> String {
    let safe: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    safe.trim_matches('-').to_string()
}

/// Whether a filename is one of ours, so rotation deletes its own files and
/// nothing else in the directory. Compressed or not, so switching
/// `[record] compress` leaves no segments behind that nothing will delete.
pub fn is_segment_name(name: &str) -> bool {
    let name = name.strip_suffix(".gz").unwrap_or(name);
    name.strip_prefix("crabmon-")
        .and_then(|rest| rest.strip_suffix(".jsonl"))
        .is_some_and(|stamp| !stamp.is_empty() && stamp.bytes().all(|b| b.is_ascii_digit()))
}

impl RotatingRecorder {
    /// `per_segment == 0` or `keep == 0` switches rotation off entirely.
    pub fn new(
        dir: &Path,
        per_segment: usize,
        keep: usize,
        limits: Limits,
    ) -> Option<RotatingRecorder> {
        (per_segment > 0 && keep > 0).then(|| RotatingRecorder {
            dir: dir.to_path_buf(),
            per_segment,
            keep,
            limits,
            current: None,
            written: 0,
            // Segments left by previous runs count against the budget: the
            // point is a bounded amount of disk, not a bounded amount per
            // process.
            segments: existing_segments(dir),
        })
    }

    pub fn segments(&self) -> &[PathBuf] {
        &self.segments
    }

    /// Write one frame, rotating and pruning as needed.
    pub fn write(&mut self, snap: &Snapshot, at_unix: u64) -> std::io::Result<()> {
        let trimmed = prepare_frame(snap, self.limits);
        self.write_line(&serde_json::to_string(&trimmed)?, at_unix)
    }

    fn write_line(&mut self, line: &str, at_unix: u64) -> std::io::Result<()> {
        if self.current.is_none() || self.written >= self.per_segment {
            self.rotate(at_unix)?;
        }
        if let Some(rec) = self.current.as_mut() {
            rec.write_line(line)?;
            self.written += 1;
        }
        Ok(())
    }

    fn rotate(&mut self, at_unix: u64) -> std::io::Result<()> {
        // A second segment inside the same second would otherwise reopen and
        // truncate the one just written.
        let mut stamp = at_unix;
        let taken =
            |stamp| [false, true].map(|gz| self.dir.join(compressed_name(segment_name(stamp), gz)));
        while taken(stamp).iter().any(|p| self.segments.contains(p)) {
            stamp += 1;
        }
        let path = self.dir.join(compressed_name(segment_name(stamp), self.limits.compress));
        self.current = Some(Recorder::create(&path)?.with_limits(
            self.limits.top_n,
            self.limits.omit_paths,
            self.limits.max_cmd_len,
        ));
        self.written = 0;
        self.segments.push(path);
        while self.segments.len() > self.keep {
            let oldest = self.segments.remove(0);
            let _ = std::fs::remove_file(crate::segments::index_path(&oldest));
            let _ = std::fs::remove_file(oldest);
        }
        Ok(())
    }
}

/// Our own segment files in `dir`, oldest first by the stamp in the name.
fn existing_segments(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(is_segment_name))
        .collect();
    out.sort();
    out
}

/// A rolling window of recent frames, written out when something goes wrong.
///
/// `--record` only helps if you started it before the incident, which is the
/// one thing nobody does. The flight recorder keeps the last `pre` frames in
/// memory at all times and, when an alert fires, writes them plus the next
/// `post` frames to a file — so the recording of the slowdown exists because
/// the slowdown happened, not because someone predicted it.
///
/// Frames are trimmed on the way *into* the ring, not on the way out: a
/// ten-minute window of untrimmed frames is well over a gigabyte of live
/// memory in a process whose job is to make memory pressure visible.
pub struct FlightRecorder {
    ring: VecDeque<Snapshot>,
    pre: usize,
    post: usize,
    dir: PathBuf,
    limits: Limits,
    active: Option<Dump>,
}

struct Dump {
    recorder: Recorder,
    /// Frames still to be written after the trigger.
    remaining: usize,
}

impl FlightRecorder {
    /// `pre == 0` disables the recorder entirely, which is the default: a
    /// monitor that writes files to disk unasked is not what anyone installed.
    pub fn new(dir: &Path, pre: usize, post: usize, limits: Limits) -> Option<FlightRecorder> {
        (pre > 0).then(|| FlightRecorder {
            ring: VecDeque::with_capacity(pre.min(1024)),
            pre,
            post,
            dir: dir.to_path_buf(),
            limits,
            active: None,
        })
    }

    /// Offer a frame. Returns the path of a dump that this frame completed.
    pub fn push(&mut self, snap: &Snapshot) -> Option<PathBuf> {
        let trimmed = prepare_frame(snap, self.limits);

        let mut finished = None;
        if let Some(dump) = &mut self.active {
            // Already trimmed, so this writes the frame as it stands rather
            // than trimming it a second time.
            let _ = dump.recorder.write_trimmed(&trimmed);
            dump.remaining = dump.remaining.saturating_sub(1);
            if dump.remaining == 0 {
                finished = self.active.take().map(|d| d.recorder.path().to_path_buf());
            }
        }

        while self.ring.len() >= self.pre {
            self.ring.pop_front();
        }
        self.ring.push_back(trimmed);
        finished
    }

    /// Start a dump: the whole ring, then the next `post` frames.
    ///
    /// A trigger while a dump is already running extends that one instead of
    /// opening a second file. A flapping rule would otherwise leave a file per
    /// refresh, each one mostly the same frames.
    /// As `trigger`, and also write the human-readable summary beside the
    /// dump.
    ///
    /// A JSONL recording is evidence nobody can read without crabmon in
    /// front of it. `alert` is what fired, which is the one thing the frames
    /// themselves do not carry.
    pub fn trigger_with_summary(
        &mut self,
        reason: &str,
        at_unix: u64,
        alert: Option<&crate::alerts::ActiveAlert>,
        at: &Snapshot,
    ) -> std::io::Result<Option<PathBuf>> {
        let opened = self.trigger(reason, at_unix)?;
        let (Some(path), Some(alert)) = (&opened, alert) else { return Ok(opened) };
        let first = self.ring.front().cloned().unwrap_or_else(|| at.clone());
        let dump_name = path.file_name().map(|n| n.to_string_lossy().to_string());
        // Every note in the window the dump covers, the frame that tripped
        // the rule included.
        let notes: Vec<crate::notes::Note> =
            self.ring.iter().chain(std::iter::once(at)).flat_map(|f| f.notes.clone()).collect();
        let body = crate::incident::summary(
            alert,
            &first,
            &crate::export::redact_commands(at, self.limits.redact_commands),
            dump_name.as_deref().unwrap_or("recording.jsonl"),
            &notes,
        );
        // Best effort: the recording is the thing that matters, and a
        // summary that could not be written must not lose it.
        let _ = std::fs::write(crate::incident::path_for(path), body);
        Ok(opened)
    }

    pub fn trigger(&mut self, reason: &str, at_unix: u64) -> std::io::Result<Option<PathBuf>> {
        if let Some(dump) = &mut self.active {
            dump.remaining = dump.remaining.max(self.post);
            return Ok(None);
        }
        let path = self.dir.join(compressed_name(dump_name(reason, at_unix), self.limits.compress));
        let mut recorder = Recorder::create(&path)?.with_limits(
            self.limits.top_n,
            self.limits.omit_paths,
            self.limits.max_cmd_len,
        );
        for frame in &self.ring {
            recorder.write_trimmed(frame)?;
        }
        // `post == 0` still leaves a usable file: the context up to and
        // including the frame that tripped the rule.
        if self.post == 0 {
            return Ok(Some(path));
        }
        self.active = Some(Dump { recorder, remaining: self.post });
        Ok(Some(path))
    }

    pub fn is_dumping(&self) -> bool {
        self.active.is_some()
    }

    pub fn buffered(&self) -> usize {
        self.ring.len()
    }
}

/// `crabmon-<rule>-<unix>.jsonl`, with the rule name reduced to something a
/// filesystem will take — an alert may legitimately be called `disk / full`.
pub fn dump_name(reason: &str, at_unix: u64) -> String {
    let safe: String = reason
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let safe = safe.trim_matches('-');
    let safe = if safe.is_empty() { "alert" } else { safe };
    format!(
        "crabmon-{}-{at_unix}.jsonl",
        crate::format::truncate_fit(safe, 40).replace('\u{2026}', "")
    )
}

/// Replays a recording as a `MetricSource`.
/// Where a replay's frames live.
///
/// A recording used to be parsed in full into memory before the first frame
/// was drawn, which costs roughly its JSON size several times over — and the
/// flight recorder makes long captures routine. An indexed replay scans the
/// file once for line offsets, which touches no JSON at all, and parses one
/// frame at a time as it is asked for.
// The two variants differ in size by design: an indexed replay carries a
// file handle and an offset table, an in-memory one carries the frames.
// Boxing the small one to even them up would add an allocation to the path
// that exists because it is cheaper.
#[allow(clippy::large_enum_variant)]
enum Frames {
    /// Already in memory: `from_frames`, and recordings small enough that
    /// indexing them would cost more than holding them.
    Memory(Vec<Snapshot>),
    Indexed {
        parts: Vec<IndexedPart>,
        /// Which part each frame is in, and where, in the uncompressed text.
        lines: Vec<(u32, FrameLine)>,
        /// The part being read. The others are opened as they are reached: a
        /// week of segments is more files than a process should hold.
        open: std::cell::RefCell<Option<(u32, RecordingReader)>>,
        /// The last frame parsed, kept so that drawing a frame several times
        /// — which the event loop does, several times a second — parses it
        /// once.
        cached: std::cell::RefCell<Option<(usize, Snapshot)>>,
    },
}

/// A file of an indexed replay.
struct IndexedPart {
    path: PathBuf,
    members: Vec<(u64, u64)>,
}

impl IndexedPart {
    fn open(&self) -> Option<RecordingReader> {
        let mut reader = RecordingReader::new(File::open(&self.path).ok()?).ok()?;
        reader.know_members(self.members.clone());
        Some(reader)
    }
}

impl Frames {
    /// Whether the file `index` is in can still be opened.
    fn is_there(&self, index: usize) -> bool {
        match self {
            Frames::Memory(_) => true,
            Frames::Indexed { parts, lines, open, .. } => lines.get(index).is_none_or(|(n, _)| {
                open.borrow().as_ref().is_some_and(|(held, _)| held == n)
                    || parts[*n as usize].path.exists()
            }),
        }
    }

    fn part_of(&self, index: usize) -> Option<(u32, &Path)> {
        match self {
            Frames::Memory(_) => None,
            Frames::Indexed { parts, lines, .. } => {
                lines.get(index).map(|(n, _)| (*n, parts[*n as usize].path.as_path()))
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Frames::Memory(f) => f.len(),
            Frames::Indexed { lines, .. } => lines.len(),
        }
    }

    fn get(&self, index: usize) -> Option<Snapshot> {
        match self {
            Frames::Memory(f) => f.get(index).cloned(),
            Frames::Indexed { parts, lines, open, cached } => {
                if let Some((at, snap)) = cached.borrow().as_ref()
                    && *at == index
                {
                    return Some(snap.clone());
                }
                let (part, line) = *lines.get(index)?;
                let mut open = open.borrow_mut();
                if open.as_ref().is_none_or(|(n, _)| *n != part) {
                    *open = None;
                    *open = Some((part, parts[part as usize].open()?));
                }
                let reader = &mut open.as_mut()?.1;
                let buf = reader.read_at(line.offset, line.len as usize).ok()?;
                let snap = serde_json::from_slice::<Snapshot>(&buf).ok()?;
                *cached.borrow_mut() = Some((index, snap.clone()));
                Some(snap)
            }
        }
    }
}

/// Recordings at or below this many bytes are read into memory whole: the
/// indexing machinery only pays for itself on a capture big enough to care
/// about, and holding a small one outright keeps scrubbing instant.
pub const INDEX_ABOVE_BYTES: u64 = 8 * 1024 * 1024;

/// The same line for a compressed recording, which holds about eight times
/// its own size.
pub const INDEX_ABOVE_GZIP_BYTES: u64 = INDEX_ABOVE_BYTES / 8;

pub struct ReplaySource {
    frames: Frames,
    pub skipped_oversized: usize,
    position: usize,
    label: String,
    /// When false, `snapshot` holds position instead of advancing.
    pub advancing: bool,
    /// Frames actually served, counting a position only once however many
    /// times it is handed out. A finished replay holds its final frame
    /// forever; without this the caller kept folding copies of it into the
    /// history until the recorded incident had scrolled out of the charts.
    served: u64,
    last_served: Option<usize>,
    /// When each frame was taken, for seeking by time.
    times: Vec<u64>,
    /// The last segment found deleted when it was reached.
    lost: Option<String>,
}

/// Reduce a snapshot to what is worth keeping in a recording: the busiest
/// processes, optionally without their paths.
pub fn trim_frame(snap: &Snapshot, top_n: usize, omit_paths: bool, max_cmd_len: usize) -> Snapshot {
    prepare_frame(
        snap,
        Limits { top_n, omit_paths, max_cmd_len, redact_commands: false, compress: false },
    )
}

fn prepare_frame(snap: &Snapshot, limits: Limits) -> Snapshot {
    let Limits { top_n, omit_paths, max_cmd_len, redact_commands, compress: _ } = limits;
    let mut out = if top_n > 0 && snap.procs.len() > top_n {
        // Prefer processes over threads. The original index preserves the
        // stable tie order even when selecting only the busiest prefix.
        let mut ranked: Vec<_> = snap.procs.iter().enumerate().collect();
        let compare = |(i, a): &(usize, &crate::metrics::ProcRow),
                       (j, b): &(usize, &crate::metrics::ProcRow)| {
            b.threads
                .is_some()
                .cmp(&a.threads.is_some())
                .then_with(|| b.cpu.total_cmp(&a.cpu))
                .then_with(|| b.mem.cmp(&a.mem))
                .then_with(|| i.cmp(j))
        };
        ranked.select_nth_unstable_by(top_n, compare);
        ranked.truncate(top_n);
        ranked.sort_unstable_by(compare);
        snap.with_procs(ranked.into_iter().map(|(_, p)| p.clone()).collect())
    } else {
        snap.clone()
    };
    // Select rows first, but always redact before cutting command text.
    crate::export::redact_in_place(&mut out, redact_commands && !omit_paths);
    for p in &mut out.procs {
        if omit_paths {
            p.cmd = String::new();
            p.exe = String::new();
            p.cwd = String::new();
        } else if max_cmd_len > 0 {
            p.cmd = crate::format::truncate_fit(&p.cmd, max_cmd_len);
            p.cwd = crate::format::truncate_fit(&p.cwd, max_cmd_len);
        }
    }
    out
}

pub(crate) fn recording_lines(
    file: File,
    limit: usize,
) -> Result<RecordingLines<RecordingReader>, String> {
    let reader = RecordingReader::new(file).map_err(|e| e.to_string())?;
    Ok(RecordingLines::new(reader, limit))
}

/// Keep replay, timeline and diff aligned when a line exceeds the byte budget.
pub(crate) struct RecordingLines<R> {
    pub(crate) reader: R,
    limit: usize,
    buf: Vec<u8>,
    offset: u64,
    pub(crate) skipped: usize,
}

impl<R: BufRead> RecordingLines<R> {
    fn new(reader: R, limit: usize) -> Self {
        Self {
            reader,
            limit: limit.min(frame::MAX_FRAME_BYTES),
            buf: Vec::new(),
            offset: 0,
            skipped: 0,
        }
    }

    pub(crate) fn next(&mut self) -> Result<Option<(u64, &[u8])>, String> {
        loop {
            let start = self.offset;
            match frame::read_line(&mut self.reader, &mut self.buf, self.limit)
                .map_err(|e| e.to_string())?
            {
                Line::End => return Ok(None),
                Line::Oversized(n) => {
                    self.offset += n;
                    self.skipped += 1;
                }
                Line::Data(n) => {
                    self.offset += n;
                    if !self.buf.iter().all(u8::is_ascii_whitespace) {
                        return Ok(Some((start, &self.buf)));
                    }
                }
            }
        }
    }

    fn empty_error(&self) -> String {
        no_frames(self.skipped, self.limit)
    }
}

/// Doctor needs the counts even if every line was rejected. Scan in
/// constant frame space without building an index or running replay rules.
pub(crate) fn inspect_recording(path: &Path, limit: usize) -> Result<(u64, u64), String> {
    let rec = Recording::find(path, None, None, limit)?;
    let (mut frames, mut skipped) = (0, 0);
    for path in rec.parts.iter().map(|p| &p.path) {
        let named = |e| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(|e| named(e.to_string()))?;
        let mut lines = recording_lines(file, limit).map_err(named)?;
        while let Some((offset, line)) = lines.next().map_err(named)? {
            serde_json::from_slice::<Snapshot>(line)
                .map_err(|e| format!("{} at byte {offset}: {e}", path.display()))?;
            frames += 1;
        }
        skipped += lines.skipped as u64;
    }
    Ok((frames, skipped))
}

/// Stream both ends without keeping intermediate process tables. A pretty
/// single export begins with an incomplete first line and gets one budget
/// for the entire document.
pub(crate) fn read_ends(file: File, limit: usize) -> Result<(Snapshot, Snapshot, usize), String> {
    let mut lines = recording_lines(file, limit)?;
    let mut first: Option<Snapshot> = None;
    let mut last = None;
    let mut tail_error = None;
    while let Some((offset, line)) = lines.next()? {
        if let Some(error) = tail_error {
            return Err(error);
        }
        match serde_json::from_slice::<Snapshot>(line) {
            Ok(snap) if first.is_none() => first = Some(snap),
            Ok(snap) => last = Some(snap),
            Err(e) if first.is_none() && e.is_eof() => {
                let mut bytes = std::mem::take(&mut lines.buf);
                bytes.push(b'\n');
                let remaining = (lines.limit + 2).saturating_sub(bytes.len());
                lines
                    .reader
                    .take(remaining as u64)
                    .read_to_end(&mut bytes)
                    .map_err(|e| e.to_string())?;
                if bytes.last() == Some(&b'\n') {
                    bytes.pop();
                }
                if bytes.last() == Some(&b'\r') {
                    bytes.pop();
                }
                if bytes.len() > lines.limit {
                    return Err(format!("document exceeds max_frame_bytes ({})", lines.limit));
                }
                let snap: Snapshot = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                return Ok((snap.clone(), snap, lines.skipped));
            }
            Err(e) => tail_error = Some(format!("at byte {offset}: {e}")),
        }
    }
    let first = first.ok_or_else(|| lines.empty_error())?;
    let last = last.unwrap_or_else(|| first.clone());
    Ok((first, last, lines.skipped))
}

/// Every frame of a recording small enough to hold.
fn read_whole(reader: &mut RecordingLines<RecordingReader>) -> Result<Vec<Snapshot>, String> {
    let mut frames = Vec::new();
    let mut tail_error = None;
    while let Some((offset, line)) = reader.next()? {
        if let Some(error) = tail_error {
            return Err(error);
        }
        let text = std::str::from_utf8(line).map_err(|e| e.to_string())?;
        match serde_json::from_str(text) {
            Ok(snap) => frames.push(snap),
            Err(e) => tail_error = Some(format!("at byte {offset}: {e}")),
        }
    }
    if frames.is_empty() {
        return Err(reader.empty_error());
    }
    Ok(frames)
}

/// Why a recording has nothing in it to show.
fn no_frames(skipped: usize, limit: usize) -> String {
    match skipped {
        0 => "no frames in recording".into(),
        n => format!("no frames in recording, {n} exceeded max_frame_bytes ({limit})"),
    }
}

/// Something worth finding again in a recording: a rule that fired, or a
/// kernel event that first appeared, at a frame position.
#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    pub position: usize,
    pub kind: MarkerKind,
    /// The rule's name, or the kernel event and the process it names.
    pub label: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerKind {
    Alert,
    Kernel,
}

/// What a scan of a whole recording found: every frame's time, for seeking
/// by time, and the markers, in position order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timeline {
    pub at_unix: Vec<u64>,
    pub markers: Vec<Marker>,
    /// The first frame after each stretch that was not recorded, and how many
    /// seconds that lasted.
    pub gaps: Vec<(usize, u64)>,
}

impl Timeline {
    /// The nearest marker strictly before or after `position`.
    pub fn neighbour(&self, position: usize, forward: bool) -> Option<&Marker> {
        match forward {
            true => self.markers.iter().find(|m| m.position > position),
            false => self.markers.iter().rev().find(|m| m.position < position),
        }
    }

    /// The first frame at or after `at_unix`, or the last frame.
    pub fn position_at(&self, at_unix: u64) -> usize {
        self.at_unix
            .iter()
            .position(|t| *t >= at_unix)
            .unwrap_or(self.at_unix.len().saturating_sub(1))
    }
}

/// Builds a `Timeline` a frame at a time.
///
/// The rules are today's `[[alert]]` rules, run over the recording on its
/// own clock — a rule's hold time is measured in the recording's seconds, not
/// in how fast it is being scanned — which is the question being asked of a
/// recording: "where would this have fired". Kernel events are marked where
/// they first appear; the ones already in the first frame are the ring the
/// recorder was started with, and happened before the recording did.
pub struct TimelineScan {
    pub(crate) engine: crate::alerts::AlertEngine,
    first_at: Option<u64>,
    newest_seq: Option<u64>,
    gaps: Gaps,
    pub(crate) timeline: Timeline,
}

impl TimelineScan {
    pub fn new(rules: Vec<crate::alerts::AlertRule>) -> TimelineScan {
        TimelineScan {
            engine: crate::alerts::AlertEngine::new(rules),
            first_at: None,
            newest_seq: None,
            gaps: Gaps::default(),
            timeline: Timeline::default(),
        }
    }

    /// The next frame; `None` for a line that could not be parsed, which
    /// still occupies its position.
    pub fn push(&mut self, snap: Option<&Snapshot>) -> Vec<crate::alerts::ActiveAlert> {
        let position = self.timeline.at_unix.len();
        let Some(snap) = snap else {
            let last = self.timeline.at_unix.last().copied().unwrap_or(0);
            self.timeline.at_unix.push(last);
            return Vec::new();
        };
        self.timeline.at_unix.push(snap.taken_at_unix);
        if let Some(secs) = self.gaps.next(snap.taken_at_unix) {
            // Nobody was watching, so nothing was held over a threshold.
            self.engine.interrupt();
            self.timeline.gaps.push((position, secs));
        }
        let first = *self.first_at.get_or_insert(snap.taken_at_unix);
        let active = self.engine.evaluate(snap, snap.taken_at_unix.saturating_sub(first));
        // Nobody is listening to these; left queued they would only grow.
        self.engine.take_commands();
        self.engine.take_notices();
        for name in self.engine.take_fired() {
            self.timeline.markers.push(Marker { position, kind: MarkerKind::Alert, label: name });
        }
        let newest = self.newest_seq;
        for event in &snap.kernel {
            if position > 0 && newest.is_none_or(|n| event.seq > n) {
                let label = match &event.process {
                    Some(p) => format!("{} {p}", event.kind.key_name()),
                    None => event.kind.key_name().to_string(),
                };
                self.timeline.markers.push(Marker { position, kind: MarkerKind::Kernel, label });
            }
        }
        if let Some(max) = snap.kernel.iter().map(|e| e.seq).max() {
            self.newest_seq = Some(newest.map_or(max, |n| n.max(max)));
        }
        active
    }

    pub fn finish(self) -> Timeline {
        self.timeline
    }
}

/// Scan a recording file into a `Timeline`, reading it line by line — the
/// same positions `ReplaySource` uses, whether it holds the file in memory
/// or indexes it — so a recording of any size costs one pass and one frame
/// of memory.
pub fn scan_timeline(
    path: &Path,
    rules: Vec<crate::alerts::AlertRule>,
) -> Result<Timeline, String> {
    scan_timeline_with_limit(path, rules, frame::DEFAULT_MAX_FRAME_BYTES)
}

pub fn scan_timeline_with_limit(
    recording: impl Into<Recording>,
    rules: Vec<crate::alerts::AlertRule>,
    limit: usize,
) -> Result<Timeline, String> {
    let mut scan = TimelineScan::new(rules);
    for_each_frame(recording, limit, |snap| {
        scan.push(snap);
    })?;
    Ok(scan.finish())
}

/// Every frame of a recording file in order, one in memory at a time, at the
/// positions `ReplaySource` gives them: `None` for a line that does not
/// parse but is followed by one that does, which still holds its place.
pub fn for_each_frame(
    recording: impl Into<Recording>,
    limit: usize,
    mut each: impl FnMut(Option<&Snapshot>),
) -> Result<(), String> {
    let recording = recording.into();
    for part in &recording.parts {
        let file = match File::open(&part.path) {
            Ok(file) => file,
            // Rotated away since the directory was listed. Its frames keep
            // their places if anybody counted them.
            Err(e) if recording.is_directory && e.kind() == std::io::ErrorKind::NotFound => {
                (0..part.frames.unwrap_or(0)).for_each(|_| each(None));
                continue;
            }
            Err(e) => return Err(format!("{}: {e}", part.path.display())),
        };
        let named = |e| format!("{}: {e}", part.path.display());
        let mut reader = recording_lines(file, limit).map_err(named)?;
        // A line that does not parse is held back until another follows it:
        // the last line of a recording killed mid-write is not a frame at all,
        // and `ReplaySource` drops it, so counting it would put every time one
        // position out.
        let mut unparsed: Vec<u64> = Vec::new();
        let mut at_unix = 0;
        let mut passed = 0;
        while let Some((_, line)) = reader.next().map_err(named)? {
            // A segment read again while it is being written has grown.
            if part.frames.is_some_and(|n| recording.is_directory && passed >= n) {
                break;
            }
            at_unix = frame_time(line).unwrap_or(at_unix);
            if !recording.wants(at_unix) {
                // It holds the place of any unreadable line before it.
                for _ in unparsed.drain(..) {
                    passed += 1;
                    each(None);
                }
                continue;
            }
            match serde_json::from_slice::<Snapshot>(line) {
                Ok(snap) => {
                    for _ in unparsed.drain(..) {
                        passed += 1;
                        each(None);
                    }
                    passed += 1;
                    each(Some(&snap));
                }
                Err(_) => unparsed.push(at_unix),
            }
        }
    }
    Ok(())
}

/// Where `:` should take a replay, from what was typed and the frame it is
/// on. `#120` is a frame number; `5m` is that far from the start; `+30s` and
/// `-2m` are relative to the current frame. Durations take the filter
/// language's suffixes, so `90` alone is seconds.
pub fn parse_seek(
    input: &str,
    position: usize,
    len: usize,
    timeline: Option<&Timeline>,
) -> Result<usize, String> {
    let input = input.trim();
    let last = len.saturating_sub(1);
    if let Some(frame) = input.strip_prefix('#') {
        let n: usize = frame.trim().parse().map_err(|_| format!("bad frame number: {frame}"))?;
        if n == 0 {
            return Err("frames are numbered from 1".into());
        }
        return Ok((n - 1).min(last));
    }
    let (sign, rest) = match input.as_bytes().first() {
        Some(b'+') => (1i64, &input[1..]),
        Some(b'-') => (-1, &input[1..]),
        _ => (0, input),
    };
    let secs = crate::format::parse_duration(rest)
        .ok_or_else(|| format!("expected #frame, a time like 5m, or +30s / -2m: {input}"))?;
    // An indexed replay counts a truncated final line as a frame where the
    // scan does not, so the two may differ by one at the end; the result is
    // clamped to the replay either way.
    let timeline = timeline
        .filter(|t| !t.at_unix.is_empty())
        .ok_or_else(|| "still scanning the recording for times; #frame works now".to_string())?;
    let start = timeline.at_unix.first().copied().unwrap_or(0);
    let here = timeline.at_unix.get(position).copied().unwrap_or(start);
    let target = match sign {
        0 => start.saturating_add(secs),
        1 => here.saturating_add(secs),
        _ => here.saturating_sub(secs),
    };
    if sign < 0 {
        // Backwards lands on the last frame at or before the time, so `-1m`
        // never moves forward.
        return Ok(timeline.at_unix.iter().rposition(|t| *t <= target).unwrap_or(0).min(last));
    }
    Ok(timeline.position_at(target).min(last))
}

/// Parse JSONL, skipping blank lines. A truncated final line (the recorder was
/// killed mid-write) is dropped rather than failing the whole file.
pub fn parse_jsonl(content: &str) -> Result<Vec<Snapshot>, String> {
    let mut frames = Vec::new();
    let total = content.lines().count();
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Snapshot>(line) {
            Ok(snap) => frames.push(snap),
            Err(e) => {
                if i + 1 == total {
                    break; // truncated tail
                }
                return Err(format!("line {}: {e}", i + 1));
            }
        }
    }
    if frames.is_empty() {
        return Err("no frames in recording".into());
    }
    Ok(frames)
}

impl ReplaySource {
    /// Every error names the file: "stream did not contain valid UTF-8" and
    /// "no frames in recording" did not, while the rest did.
    pub fn open(path: &Path) -> Result<ReplaySource, String> {
        Self::open_with_limit(path, frame::DEFAULT_MAX_FRAME_BYTES)
    }

    pub fn open_with_limit(path: &Path, limit: usize) -> Result<ReplaySource, String> {
        ReplaySource::open_recording(&mut path.into(), limit)
    }

    /// Open a recording, which may be a directory of segments or a part of
    /// one, and note in it how many frames each file holds.
    pub fn open_recording(rec: &mut Recording, limit: usize) -> Result<ReplaySource, String> {
        let name = rec.path.display().to_string();
        ReplaySource::open_inner(rec, limit).map_err(|e| match e.starts_with(&name) {
            true => e,
            false => format!("{name}: {e}"),
        })
    }

    fn open_inner(rec: &mut Recording, limit: usize) -> Result<ReplaySource, String> {
        let name = rec.path.file_name().unwrap_or(rec.path.as_os_str());
        let label = name.to_string_lossy().to_string();
        if !rec.is_directory {
            let path = &rec.path;
            let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let size = file.metadata().map(|m| m.len()).unwrap_or(0);
            let mut reader = recording_lines(file, limit)?;
            let index_above = match reader.reader.is_gzip() {
                true => INDEX_ABOVE_GZIP_BYTES,
                false => INDEX_ABOVE_BYTES,
            };
            if size <= index_above {
                let mut frames = read_whole(&mut reader)?;
                frames.retain(|f: &Snapshot| rec.wants(f.taken_at_unix));
                if frames.is_empty() {
                    return Err(rec.nothing_there());
                }
                let mut source = ReplaySource::from_frames(frames, label);
                source.skipped_oversized = reader.skipped;
                return Ok(source);
            }
        }
        let mut parts = Vec::new();
        let mut lines = Vec::new();
        let mut skipped = 0;
        let mut empty = None;
        for part in &mut rec.parts {
            let index = match Index::of(&part.path, limit) {
                Ok(index) => index,
                Err(_) if rec.is_directory && !part.path.exists() => {
                    rec.notices.push(format!("{}: deleted, skipped", part.path.display()));
                    part.frames = Some(0);
                    continue;
                }
                // One damaged segment is no reason to lose the others.
                Err(e) if rec.is_directory => {
                    rec.notices.push(format!("{e}, skipped"));
                    part.frames = Some(0);
                    continue;
                }
                Err(e) => return Err(e),
            };
            if index.lines.is_empty() {
                empty = Some((index.skipped, limit.min(frame::MAX_FRAME_BYTES)));
            }
            skipped += index.skipped;
            let n = parts.len() as u32;
            let before = lines.len();
            let wanted = |l: &FrameLine| (rec.from..=rec.to).contains(&l.at_unix);
            lines.extend(index.lines.into_iter().filter(wanted).map(|l| (n, l)));
            part.frames = Some(lines.len() - before);
            parts.push(IndexedPart { path: part.path.clone(), members: index.members });
        }
        if lines.is_empty() {
            return Err(match empty {
                Some((skipped, limit)) if skipped > 0 => no_frames(skipped, limit),
                _ => rec.nothing_there(),
            });
        }
        // A single file is held open from the start, so that deleting it
        // changes nothing.
        let first = lines[0].0;
        let open = parts[first as usize].open().map(|r| (first, r));
        let times = lines.iter().map(|(_, l)| l.at_unix).collect();
        Ok(ReplaySource {
            frames: Frames::Indexed {
                parts,
                lines,
                open: std::cell::RefCell::new(open),
                cached: std::cell::RefCell::new(None),
            },
            skipped_oversized: skipped,
            position: 0,
            label,
            advancing: true,
            served: 0,
            last_served: None,
            times,
            lost: None,
        })
    }

    /// If the frame here was in a segment that has since been deleted, move to
    /// the nearest one that is still there: forwards, or back from the end.
    fn step_over_deleted(&mut self) {
        while !self.frames.is_there(self.position) {
            let Some((gone, path)) = self.frames.part_of(self.position) else { return };
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            self.lost = Some(format!("{name} was deleted, skipped"));
            let elsewhere = |i: &usize| {
                self.frames.part_of(*i).is_some_and(|(n, _)| n != gone) && self.frames.is_there(*i)
            };
            let next = (self.position..self.frames.len())
                .find(elsewhere)
                .or_else(|| (0..self.position).rev().find(elsewhere));
            let Some(next) = next else { return };
            self.position = next;
        }
    }

    pub fn from_frames(frames: Vec<Snapshot>, label: impl Into<String>) -> ReplaySource {
        ReplaySource {
            times: frames.iter().map(|f| f.taken_at_unix).collect(),
            lost: None,
            frames: Frames::Memory(frames),
            skipped_oversized: 0,
            position: 0,
            label: label.into(),
            advancing: true,
            served: 0,
            last_served: None,
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether this replay reads frames from disk as it goes rather than
    /// holding the whole recording in memory.
    pub fn is_indexed(&self) -> bool {
        matches!(self.frames, Frames::Indexed { .. })
    }

    pub fn is_empty(&self) -> bool {
        self.frames.len() == 0
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Move by `delta` frames, clamped to the recording.
    pub fn step(&mut self, delta: isize) {
        let last = self.frames.len().saturating_sub(1);
        let next = (self.position as isize + delta).clamp(0, last as isize);
        self.position = next as usize;
    }

    /// Wall-clock span of the recording, from the frames' own timestamps.
    pub fn duration_secs(&self) -> u64 {
        let last = self.frames.len().saturating_sub(1);
        match (self.frames.get(0), self.frames.get(last)) {
            (Some(a), Some(b)) => b.taken_at_unix.saturating_sub(a.taken_at_unix),
            _ => 0,
        }
    }

    fn current(&self) -> Snapshot {
        // `seek`/`step` already use saturating arithmetic; this did not, so an
        // empty frame list underflowed to usize::MAX and indexed out of bounds.
        // `from_frames` is public and accepts any Vec.
        self.frames.get(self.position.min(self.frames.len().saturating_sub(1))).unwrap_or_default()
    }
}

impl MetricSource for ReplaySource {
    fn snapshot(&mut self, _dt: Duration) -> Snapshot {
        self.step_over_deleted();
        let snap = self.current();
        // A position served twice is the same measurement twice, whether the
        // replay has run out of frames or is paused on one.
        if self.last_served != Some(self.position) {
            self.served = self.served.wrapping_add(1);
            self.last_served = Some(self.position);
        }
        // Advance *after* reading, so the first call returns frame 0 and the
        // final frame is held rather than wrapping around.
        if self.advancing && self.position + 1 < self.frames.len() {
            self.position += 1;
        }
        snap
    }

    fn frame_id(&self) -> Option<u64> {
        Some(self.served)
    }

    fn is_local(&self) -> bool {
        // The PIDs in a recording belong to whatever was running when it was
        // taken, which may be another machine and is certainly another time.
        false
    }

    fn timeline(&self) -> Option<(usize, usize)> {
        Some((self.position, self.frames.len()))
    }

    fn seek(&mut self, position: usize) {
        self.position = position.min(self.frames.len().saturating_sub(1));
        self.step_over_deleted();
    }

    fn frame_times(&self) -> Option<&[u64]> {
        Some(&self.times)
    }

    fn peek(&self) -> Option<Snapshot> {
        Some(self.current())
    }

    fn label(&self) -> Option<String> {
        Some(match &self.lost {
            Some(lost) => format!("replay {} · {lost}", self.label),
            None => format!("replay {}", self.label),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{CpuSample, MemSample, ProcRow};

    fn frame(n: u32) -> Snapshot {
        Snapshot {
            cpu: CpuSample { per_core: vec![n as f32], freq_mhz: vec![1000] },
            mem: MemSample { total: 1024, used: n as u64, ..Default::default() },
            procs: vec![ProcRow { pid: n, name: format!("p{n}"), ..Default::default() }],
            taken_at_unix: 1_700_000_000 + n as u64,
            ..Default::default()
        }
    }

    fn kernel(seq: u64) -> crate::metrics::kmsg::KernelEvent {
        crate::metrics::kmsg::KernelEvent {
            kind: crate::metrics::kmsg::EventKind::OomKill,
            seq,
            monotonic_us: 0,
            text: String::new(),
            pid: Some(7),
            process: Some("java".into()),
        }
    }

    #[test]
    fn a_scan_marks_where_rules_fire_on_the_recording_s_own_clock() {
        // cpu climbs 0..10; a rule at >=5 held for 2 recording-seconds fires
        // at frame 7, however fast the scan runs.
        let mut rule = crate::watch::parse_rule("cpu>=5", 2).unwrap();
        rule.name = "hot".into();
        let mut scan = TimelineScan::new(vec![rule]);
        for n in 0..10 {
            scan.push(Some(&frame(n)));
        }
        let t = scan.finish();
        assert_eq!(t.at_unix.len(), 10);
        assert_eq!(
            t.markers,
            [Marker { position: 7, kind: MarkerKind::Alert, label: "hot".into() }]
        );
    }

    #[test]
    fn kernel_events_are_marked_where_they_first_appear_not_from_the_backlog() {
        let mut scan = TimelineScan::new(Vec::new());
        let mut f0 = frame(0);
        f0.kernel = vec![kernel(1)]; // the ring the recorder started with
        let mut f1 = frame(1);
        f1.kernel = vec![kernel(1)];
        let mut f2 = frame(2);
        f2.kernel = vec![kernel(1), kernel(2)];
        for f in [&f0, &f1, &f2, &f2] {
            scan.push(Some(f));
        }
        let t = scan.finish();
        assert_eq!(
            t.markers,
            [Marker { position: 2, kind: MarkerKind::Kernel, label: "oom java".into() }]
        );
    }

    #[test]
    fn a_scanned_file_has_the_positions_the_replay_has() {
        let path = tmpfile("scan");
        let mut body: String =
            (0..5).map(|n| serde_json::to_string(&frame(n)).unwrap() + "\n\n").collect();
        body.push_str("{\"truncated\": "); // killed mid-write
        std::fs::write(&path, body).unwrap();
        let t = scan_timeline(&path, Vec::new()).unwrap();
        assert_eq!(t.at_unix, (0..5).map(|n| 1_700_000_000 + n).collect::<Vec<_>>());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn seeking_takes_frames_offsets_from_the_start_and_relative_times() {
        let t =
            Timeline { at_unix: (0..100).map(|n| 1000 + n * 10).collect(), ..Default::default() };
        let at = |input: &str, pos: usize| parse_seek(input, pos, 100, Some(&t));
        assert_eq!(at("#1", 50), Ok(0));
        assert_eq!(at("#500", 50), Ok(99), "clamped to the recording");
        assert!(at("#0", 50).is_err());
        assert_eq!(at("5m", 50), Ok(30));
        assert_eq!(at("+30s", 50), Ok(53));
        assert_eq!(at("-25s", 50), Ok(47), "backwards never lands after the target");
        assert_eq!(at("-1h", 50), Ok(0));
        assert!(at("soon", 50).is_err());
        assert!(parse_seek("5m", 0, 100, None).unwrap_err().contains("still scanning"));
        assert_eq!(parse_seek("#3", 0, 100, None), Ok(2), "frame numbers need no scan");
    }

    #[test]
    fn markers_are_found_either_side_of_a_position() {
        let m = |position| Marker { position, kind: MarkerKind::Alert, label: String::new() };
        let t = Timeline { at_unix: vec![], markers: vec![m(3), m(8)], gaps: vec![] };
        assert_eq!(t.neighbour(3, true).map(|m| m.position), Some(8));
        assert_eq!(t.neighbour(3, false).map(|m| m.position), None);
        assert_eq!(t.neighbour(9, false).map(|m| m.position), Some(8));
    }

    fn tmpfile(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("crabmon-rec-{tag}-{}.jsonl", std::process::id()))
    }

    fn flight_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crabmon-flight-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn dumps_in(dir: &Path) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> =
            std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
        out.sort();
        out
    }

    #[test]
    fn a_dump_contains_the_frames_from_before_the_alert() {
        // The whole point: `--record` only helps if you started it before the
        // incident, and nobody does.
        let dir = flight_dir("before");
        let mut fr = FlightRecorder::new(&dir, 4, 2, Limits::default()).unwrap();
        for n in 0..10 {
            assert_eq!(fr.push(&frame(n)), None, "nothing finished yet");
        }
        assert_eq!(fr.buffered(), 4, "the ring holds the last four");

        let path = fr.trigger("cpu-saturated", 1_700_000_042).unwrap().unwrap();
        let written = parse_jsonl(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(written.len(), 4, "the ring is written out immediately");
        let pids: Vec<u32> = written.iter().map(|f| f.procs[0].pid).collect();
        assert_eq!(pids, vec![6, 7, 8, 9], "the four frames leading up to the trigger");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_dump_runs_on_past_the_alert_and_then_closes() {
        let dir = flight_dir("after");
        let mut fr = FlightRecorder::new(&dir, 2, 3, Limits::default()).unwrap();
        fr.push(&frame(1));
        fr.push(&frame(2));
        let path = fr.trigger("disk", 1_700_000_000).unwrap().unwrap();
        assert!(fr.is_dumping());

        assert_eq!(fr.push(&frame(3)), None);
        assert_eq!(fr.push(&frame(4)), None);
        // The frame that completes the budget is the one that reports the path.
        assert_eq!(fr.push(&frame(5)), Some(path.clone()));
        assert!(!fr.is_dumping());

        // ...and later frames do not reopen it.
        assert_eq!(fr.push(&frame(6)), None);

        let written = parse_jsonl(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pids: Vec<u32> = written.iter().map(|f| f.procs[0].pid).collect();
        assert_eq!(pids, vec![1, 2, 3, 4, 5], "two of context, then three of aftermath");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_flapping_rule_extends_one_dump_rather_than_opening_a_file_per_frame() {
        let dir = flight_dir("flap");
        let mut fr = FlightRecorder::new(&dir, 2, 2, Limits::default()).unwrap();
        fr.push(&frame(1));
        assert!(fr.trigger("flappy", 1).unwrap().is_some(), "the first one opens a file");
        for n in 2..8 {
            fr.push(&frame(n));
            // A second trigger extends the window and announces nothing.
            assert_eq!(fr.trigger("flappy", n as u64).unwrap(), None);
        }
        assert_eq!(dumps_in(&dir).len(), 1, "one incident, one file");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_dump_with_no_aftermath_budget_still_leaves_a_usable_file() {
        let dir = flight_dir("nopost");
        let mut fr = FlightRecorder::new(&dir, 3, 0, Limits::default()).unwrap();
        for n in 0..5 {
            fr.push(&frame(n));
        }
        let path = fr.trigger("now", 7).unwrap().unwrap();
        assert!(!fr.is_dumping(), "nothing left to wait for");
        assert_eq!(parse_jsonl(&std::fs::read_to_string(&path).unwrap()).unwrap().len(), 3);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_ring_holds_its_frames_trimmed_so_ten_minutes_is_not_a_gigabyte() {
        // Untrimmed, a busy machine's frame is ~1.5 MB; a window of them is
        // well over a gigabyte of live memory in the process whose job is to
        // make memory pressure visible.
        let dir = flight_dir("trim");
        let mut fr = FlightRecorder::new(
            &dir,
            2,
            0,
            Limits { top_n: 3, omit_paths: false, max_cmd_len: 8, ..Limits::default() },
        )
        .unwrap();
        let mut big = frame(1);
        big.procs = (0..50)
            .map(|i| ProcRow {
                pid: i,
                cpu: i as f32,
                threads: Some(1),
                cmd: "/usr/bin/something --with --many --flags".into(),
                ..Default::default()
            })
            .collect();
        fr.push(&big);
        let path = fr.trigger("big", 1).unwrap().unwrap();
        let written = parse_jsonl(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(written[0].procs.len(), 3, "trimmed on the way in, not on the way out");
        assert!(written[0].procs[0].cmd.chars().count() <= 8);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_zero_frame_window_switches_the_recorder_off_entirely() {
        // The default: a monitor that writes files to disk unasked is not what
        // anyone installed.
        assert!(FlightRecorder::new(Path::new("."), 0, 30, Limits::default()).is_none());
    }

    #[test]
    fn a_rule_name_that_is_not_a_filename_still_produces_one() {
        // Alert names are free text: `disk / full` and `cpu>90%` are both
        // legal, and neither is a path component.
        assert_eq!(dump_name("cpu-saturated", 1700), "crabmon-cpu-saturated-1700.jsonl");
        assert_eq!(dump_name("disk / full", 1700), "crabmon-disk---full-1700.jsonl");
        assert!(!dump_name("../../etc/passwd", 1).contains('/'));
        assert!(!dump_name("", 1).is_empty());
        assert!(dump_name("", 1).starts_with("crabmon-alert-"));
        assert!(dump_name(&"x".repeat(200), 1).len() < 80, "a name is not a filesystem limit");
    }

    #[test]
    fn frames_are_trimmed_to_the_busiest_processes() {
        let mut snap = frame(0);
        snap.procs = (0..500)
            .map(|i| ProcRow {
                pid: i,
                cpu: i as f32,
                cmd: "/usr/bin/something --with --flags".into(),
                exe: "/usr/bin/something".into(),
                ..Default::default()
            })
            .collect();

        let trimmed = trim_frame(&snap, 10, false, 0);
        assert_eq!(trimmed.procs.len(), 10);
        assert!(trimmed.procs.capacity() < 500, "ring must release discarded row storage");
        assert_eq!(trimmed.procs[0].pid, 499, "the busiest process is kept");
        assert!(!trimmed.procs[0].cmd.is_empty());

        let stripped = trim_frame(&snap, 10, true, 0);
        assert!(stripped.procs.iter().all(|p| p.cmd.is_empty() && p.exe.is_empty()));

        // A full-size frame is the thing that made recordings unusable.
        let full = serde_json::to_string(&snap).unwrap().len();
        let small = serde_json::to_string(&trim_frame(&snap, 10, true, 0)).unwrap().len();
        assert!(small * 20 < full, "trimming must actually shrink the frame");
    }

    #[test]
    fn trimming_keeps_processes_in_preference_to_threads() {
        // Otherwise a busy Electron app's threads fill the whole budget and the
        // replay shows an almost empty process list.
        let mut snap = frame(0);
        snap.procs = (0..50)
            .map(|i| ProcRow {
                pid: i,
                cpu: 100.0, // threads are the busiest rows
                threads: None,
                ..Default::default()
            })
            .chain((100..110).map(|i| ProcRow {
                pid: i,
                cpu: 1.0,
                threads: Some(4),
                ..Default::default()
            }))
            .collect();

        let trimmed = trim_frame(&snap, 10, false, 0);
        assert!(
            trimmed.procs.iter().all(|p| p.threads.is_some()),
            "real processes must win the budget"
        );
    }

    #[test]
    fn oversized_command_lines_are_truncated_not_dropped() {
        // A Chromium renderer's argv runs to several kilobytes; a hundred of
        // them was 99% of every recorded frame.
        let snap = Snapshot {
            procs: vec![ProcRow { pid: 1, cmd: "--flag=value ".repeat(500), ..Default::default() }],
            ..Default::default()
        };
        let trimmed = trim_frame(&snap, 0, false, 200);
        assert_eq!(trimmed.procs[0].cmd.chars().count(), 200);
        assert!(trimmed.procs[0].cmd.ends_with('…'), "truncation should be visible");

        // Still readable enough to identify the process.
        assert!(trimmed.procs[0].cmd.starts_with("--flag=value"));
        // And 0 means keep it whole.
        assert_eq!(trim_frame(&snap, 0, false, 0).procs[0].cmd.len(), snap.procs[0].cmd.len());
    }

    #[test]
    fn empty_fields_are_omitted_from_the_wire_format() {
        let snap = Snapshot {
            procs: vec![ProcRow { pid: 1, name: "x".into(), ..Default::default() }],
            ..Default::default()
        };
        let json = serde_json::to_string(&snap).unwrap();
        assert!(!json.contains("\"cmd\""), "empty strings must not be written: {json}");
        assert!(!json.contains("\"service\""), "None must not be written: {json}");
        // ...and they still come back as their defaults.
        let back: Snapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(back.procs[0].cmd, "");
        assert_eq!(back.procs[0].service, None);
    }

    #[test]
    fn a_recording_round_trips_through_the_file() {
        let path = tmpfile("roundtrip");
        let mut rec = Recorder::create(&path).unwrap();
        for n in 0..5 {
            rec.write(&frame(n)).unwrap();
        }
        assert_eq!(rec.frames(), 5);

        let replay = ReplaySource::open(&path).unwrap();
        assert_eq!(replay.len(), 5);
        assert_eq!(replay.duration_secs(), 4);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn every_field_survives_the_round_trip() {
        // Replay is only useful if the recording carries the whole snapshot.
        let path = tmpfile("fields");
        let mut original = frame(7);
        original.host.hostname = "testbox".into();
        original.psi.io = Some(crate::metrics::psi::Pressure {
            some: crate::metrics::psi::PressureLine { avg10: 2.55, ..Default::default() },
            full: None,
        });
        original.power.batteries.push(crate::metrics::power::Battery {
            name: "BAT0".into(),
            percent: 98.0,
            status: "Discharging".into(),
            power_w: Some(-12.0),
            ..Default::default()
        });
        original.procs[0].service = Some("docker.service".into());
        original.procs[0].nice = Some(5);

        let mut rec = Recorder::create(&path).unwrap();
        rec.write(&original).unwrap();
        let replay = ReplaySource::open(&path).unwrap();
        let back = replay.frames.get(0).expect("a frame");

        let back = &back;
        assert_eq!(back.host.hostname, "testbox");
        assert_eq!(back.psi.io.unwrap().some.avg10, 2.55);
        assert_eq!(back.power.batteries[0].power_w, Some(-12.0));
        assert_eq!(back.procs[0].service.as_deref(), Some("docker.service"));
        assert_eq!(back.procs[0].nice, Some(5));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn replay_advances_one_frame_per_snapshot_then_holds_the_last() {
        let mut src = ReplaySource::from_frames((0..3).map(frame).collect(), "t");
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 0);
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 1);
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 2);
        // Holding beats wrapping: a recording that loops looks like live data.
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 2);
    }

    #[test]
    fn seeking_and_stepping_stay_inside_the_recording() {
        let mut src = ReplaySource::from_frames((0..5).map(frame).collect(), "t");
        src.seek(3);
        assert_eq!(src.position(), 3);
        src.seek(99);
        assert_eq!(src.position(), 4, "clamped to the last frame");
        src.step(-10);
        assert_eq!(src.position(), 0, "clamped to the first frame");
        src.step(2);
        assert_eq!(src.position(), 2);
    }

    #[test]
    fn a_paused_replay_holds_its_position() {
        let mut src = ReplaySource::from_frames((0..5).map(frame).collect(), "t");
        src.advancing = false;
        src.seek(2);
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 2);
        assert_eq!(src.snapshot(Duration::ZERO).procs[0].pid, 2);
        assert_eq!(src.position(), 2);
    }

    #[test]
    fn a_truncated_final_line_is_dropped_not_fatal() {
        // The recorder was killed mid-write; the frames before it are still good.
        let good = serde_json::to_string(&frame(1)).unwrap();
        let content = format!("{good}\n{good}\n{{\"cpu\":{{\"per_c");
        let frames = parse_jsonl(&content).unwrap();
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn corruption_in_the_middle_is_reported() {
        let good = serde_json::to_string(&frame(1)).unwrap();
        let err = parse_jsonl(&format!("{good}\nnot json\n{good}\n")).unwrap_err();
        assert!(err.contains("line 2"), "{err}");
    }

    /// Found on a real host: pointed at a file, the rotating recorder ran
    /// for ever recording nothing. And a binary file's error did not say
    /// which file.
    #[test]
    fn a_rotating_recording_needs_a_directory_and_replay_errors_name_the_file() {
        let dir = std::env::temp_dir().join(format!("crabmon-rotfile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a-file");
        std::fs::write(&file, "x").unwrap();
        let cfg = crate::config::RecordConfig::default();
        let err = Recordings::open(None, Some(file.to_str().unwrap()), &cfg).err().unwrap();
        assert!(err.contains("not a directory"), "{err}");
        // A directory that does not exist yet is made.
        let fresh = dir.join("new/sub");
        assert!(Recordings::open(None, Some(fresh.to_str().unwrap()), &cfg).is_ok());
        assert!(fresh.is_dir());

        let bin = dir.join("bin.jsonl");
        std::fs::write(&bin, [0xff, 0xfe, 0x00, 0x80]).unwrap();
        let err = ReplaySource::open(&bin).err().unwrap();
        assert!(err.starts_with(bin.to_str().unwrap()), "{err}");
        let empty = dir.join("empty.jsonl");
        std::fs::write(&empty, "").unwrap();
        let err = ReplaySource::open(&empty).err().unwrap();
        assert!(err.starts_with(empty.to_str().unwrap()) && err.contains("no frames"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_recording_is_an_error_rather_than_a_blank_ui() {
        assert!(parse_jsonl("").is_err());
        assert!(parse_jsonl("\n\n").is_err());
    }

    #[test]
    fn older_recordings_still_load_when_fields_are_added() {
        // `#[serde(default)]` on the snapshot types is what makes a recording
        // from an older crabmon readable by a newer one.
        let minimal = r#"{"taken_at_unix":123}"#;
        let frames = parse_jsonl(minimal).unwrap();
        assert_eq!(frames[0].taken_at_unix, 123);
        assert!(frames[0].procs.is_empty());

        // A recording made before disk saturation and descriptor counts
        // existed still replays; the new fields read as "not measured" rather
        // than as an idle disk and a process holding no files.
        let pre_0_7 = r#"{"taken_at_unix":1,"disks":[{"mount":"/","total":10,"used":5,"read_bps":2048.0}],"procs":[{"pid":1,"name":"init","threads":1}]}"#;
        let frames = parse_jsonl(pre_0_7).unwrap();
        let disk = &frames[0].disks[0];
        assert_eq!(disk.read_bps, 2048.0);
        assert_eq!(disk.util, None);
        assert_eq!(disk.await_ms, None);
        assert_eq!(frames[0].procs[0].fds, None);
        assert_eq!(frames[0].procs[0].fd_ratio(), None);
    }

    /// A finished replay holds its last frame forever. Reporting that as a
    /// new sample every tick fed copies of it into the history until the
    /// recorded incident had scrolled out of the charts.
    #[test]
    fn a_replay_that_has_run_out_of_frames_stops_claiming_new_samples() {
        let mut src = ReplaySource::from_frames(vec![frame(1), frame(2)], "r");
        let first = src.frame_id();
        src.snapshot(Duration::ZERO);
        let second = src.frame_id();
        assert_ne!(first, second, "a fresh frame has to read as one");

        src.snapshot(Duration::ZERO);
        let at_end = src.frame_id();
        for _ in 0..5 {
            src.snapshot(Duration::ZERO);
            assert_eq!(src.frame_id(), at_end, "the held final frame was served as new");
        }
    }

    /// Scrubbing to another frame is new measurement; sitting on one is not.
    #[test]
    fn scrubbing_to_a_new_frame_reads_as_a_new_sample() {
        let mut src = ReplaySource::from_frames(vec![frame(1), frame(2), frame(3)], "r");
        src.advancing = false;
        src.snapshot(Duration::ZERO);
        let held = src.frame_id();
        src.snapshot(Duration::ZERO);
        assert_eq!(src.frame_id(), held, "a paused replay re-serves one frame");

        src.seek(2);
        src.snapshot(Duration::ZERO);
        assert_ne!(src.frame_id(), held);
    }

    /// The third answer to "I did not start recording before it happened":
    /// not a manual recording, not an alert-triggered dump, just the last
    /// hour, always.
    #[test]
    fn a_rotating_recording_keeps_the_newest_segments_and_deletes_the_rest() {
        let dir = std::env::temp_dir().join(format!("crabmon-rot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut rec = RotatingRecorder::new(&dir, 2, 3, Limits::default()).expect("rotation on");
        for i in 0..12u64 {
            rec.write(&frame(i as u32), 1_700_000_000 + i).unwrap();
        }
        assert_eq!(rec.segments().len(), 3, "the budget is segments, not frames");

        let on_disk: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(on_disk.len(), 3, "old segments were left behind: {on_disk:?}");

        // Every surviving segment is a replayable recording.
        for seg in rec.segments() {
            let replay = ReplaySource::open(seg).expect("a segment replays");
            assert!(!replay.is_empty());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Three hosts, one base directory: each must get a timeline of its own.
    ///
    /// A directory per host rather than a name per host, because a segment is
    /// `crabmon-<unix>.jsonl` and a flight dump is `crabmon-<rule>-<unix>.jsonl`
    /// — putting the host in the name would make the two indistinguishable,
    /// and `rotate_dir` defaults to `flight_dir`, so rotation would prune the
    /// evidence it sits beside.
    #[test]
    fn a_fleet_records_a_timeline_per_host_without_touching_the_dumps() {
        use crate::config::RecordConfig;

        let dir = std::env::temp_dir().join(format!("crabmon-fleet-rot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // A flight dump already sitting where the segments will go.
        let dump = dir.join(dump_name("cpu-saturated", 1_700_000_000));
        std::fs::write(&dump, "{}\n").unwrap();

        let cfg = RecordConfig { rotate_frames: 2, rotate_keep: 3, ..RecordConfig::default() };
        let hosts = ["web-1", "db-2", "deploy@cache-3"];
        let mut recs: Vec<_> = hosts
            .iter()
            .map(|h| {
                Recordings::for_host(None, Some(dir.to_str().unwrap()), &cfg, h).expect("open")
            })
            .collect();
        for i in 0..12u64 {
            let mut f = frame(i as u32);
            f.taken_at_unix = 1_700_000_000 + i;
            for rec in recs.iter_mut() {
                assert!(rec.write(&f).is_empty());
            }
        }

        for (rec, host) in recs.iter().zip(hosts) {
            assert_eq!(rec.segments().len(), 3, "{host} kept the wrong number");
            let host_dir = dir.join(sanitise_label(host));
            assert!(host_dir.is_dir(), "{host} got no directory of its own");
            for seg in rec.segments() {
                assert!(seg.exists(), "{seg:?} was deleted by another host's rotation");
                assert_eq!(seg.parent(), Some(host_dir.as_path()), "{seg:?}");
            }
        }
        assert!(dump.exists(), "a fleet's rotation deleted a flight dump");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two targets that reduce to the same filesystem name would share a
    /// recording, and a recorder truncates what it opens — so the second host
    /// silently destroys the first one's frames. `user@host` is the ordinary
    /// way to write an SSH target, which is exactly how two of them collide.
    #[test]
    fn fleet_targets_that_reduce_to_the_same_name_are_kept_apart() {
        let targets: Vec<String> =
            ["deploy@db-2", "deploy-db-2", "web-1"].iter().map(|s| s.to_string()).collect();
        let labels = unique_labels(&targets);
        assert_eq!(labels, vec!["deploy-db-2", "deploy-db-2-2", "web-1"]);

        let mut sorted = labels.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), labels.len(), "two hosts share a name: {labels:?}");
    }

    /// ...and a target with no usable character left gets a name rather than
    /// none, which would otherwise fall back to the unlabelled path and write
    /// among the flight dumps.
    #[test]
    fn a_fleet_target_with_no_usable_name_still_gets_one() {
        let targets: Vec<String> = ["@@@", "...", "web-1"].iter().map(|s| s.to_string()).collect();
        let labels = unique_labels(&targets);
        assert!(labels.iter().all(|l| !l.is_empty()), "{labels:?}");
        assert_eq!(labels, vec!["host-1", "host-2", "web-1"]);
    }

    /// An ordinary fleet keeps the names its operator expects.
    #[test]
    fn a_fleet_with_no_collisions_keeps_its_names() {
        let targets: Vec<String> =
            ["web-1", "web-2", "db-1"].iter().map(|s| s.to_string()).collect();
        assert_eq!(unique_labels(&targets), targets);
    }

    #[test]
    fn a_fleet_record_file_is_named_per_host() {
        assert_eq!(
            per_host_path(Path::new("/var/log/run.jsonl"), "web-1"),
            Path::new("/var/log/run-web-1.jsonl")
        );
        // No host: the single-machine name, exactly as it has always been.
        assert_eq!(per_host_path(Path::new("run.jsonl"), ""), Path::new("run.jsonl"));
        assert_eq!(per_host_path(Path::new("run"), "db-2"), Path::new("run-db-2"));
        // A target is whatever the user wrote.
        assert_eq!(
            per_host_path(Path::new("run.jsonl"), "deploy@db-2"),
            Path::new("run-deploy-db-2.jsonl")
        );
    }

    /// Rotation must delete its own files and nothing else in the directory.
    #[test]
    fn rotation_leaves_other_files_alone() {
        let dir = std::env::temp_dir().join(format!("crabmon-rot-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bystander = dir.join("important.jsonl");
        std::fs::write(&bystander, "not ours\n").unwrap();

        let mut rec = RotatingRecorder::new(&dir, 1, 1, Limits::default()).unwrap();
        for i in 0..5u64 {
            rec.write(&frame(i as u32), 1_700_000_000 + i).unwrap();
        }
        assert!(bystander.exists(), "rotation deleted a file that was not its own");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_our_own_segment_names_are_recognised() {
        assert!(is_segment_name("crabmon-1700000000.jsonl"));
        assert!(!is_segment_name("crabmon-hot-1700000000.jsonl"), "a flight dump is not a segment");
        assert!(!is_segment_name("important.jsonl"));
        assert!(!is_segment_name("crabmon-.jsonl"));
        assert!(!is_segment_name("crabmon-1700000000.json"));
    }

    /// Two segments opened inside the same second must not be the same file.
    #[test]
    fn a_fast_rotation_does_not_overwrite_the_segment_it_just_wrote() {
        let dir = std::env::temp_dir().join(format!("crabmon-rot-fast-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut rec = RotatingRecorder::new(&dir, 1, 4, Limits::default()).unwrap();
        for i in 0..4u32 {
            rec.write(&frame(i), 1_700_000_000).unwrap();
        }
        let names: std::collections::HashSet<_> =
            rec.segments().iter().map(|p| p.file_name().unwrap().to_owned()).collect();
        assert_eq!(names.len(), 4, "segments collided inside one second");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A long recording used to be parsed in full before the first frame was
    /// drawn. The indexed path reads one frame at a time.
    #[test]
    fn a_large_recording_is_indexed_rather_than_loaded_whole() {
        let path = std::env::temp_dir().join(format!("crabmon-big-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut rec = Recorder::create(&path).unwrap();
        // Enough bytes to cross the indexing threshold.
        let mut fat = frame(1);
        fat.procs = (0..400)
            .map(|i| crate::metrics::ProcRow {
                pid: i,
                name: format!("process-{i}"),
                cmd: "x".repeat(200),
                ..Default::default()
            })
            .collect();
        let mut written = 0;
        while std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) <= INDEX_ABOVE_BYTES {
            fat.taken_at_unix = 1_700_000_000 + written;
            rec.write(&fat).unwrap();
            written += 1;
            assert!(written < 10_000, "the fixture never got large enough");
        }
        drop(rec);

        let mut replay = ReplaySource::open(&path).expect("a large recording opens");
        assert!(replay.is_indexed(), "a large recording was loaded whole");
        assert_eq!(replay.len() as u64, written);

        // Frames come back in order, and seeking lands on the right one.
        let first = replay.snapshot(Duration::ZERO);
        assert_eq!(first.taken_at_unix, 1_700_000_000);
        replay.seek(replay.len() - 1);
        let last = replay.peek().unwrap();
        assert_eq!(last.taken_at_unix, 1_700_000_000 + written - 1);
        assert_eq!(replay.duration_secs(), written - 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn peeking_reads_the_current_frame_without_advancing() {
        let mut src = ReplaySource::from_frames((0..3).map(frame).collect(), "t");
        src.seek(1);
        assert_eq!(src.peek().unwrap().procs[0].pid, 1);
        assert_eq!(src.peek().unwrap().procs[0].pid, 1, "peeking must not move");
        assert_eq!(src.position(), 1);
    }

    #[test]
    fn a_replay_source_reports_its_timeline_and_a_live_one_does_not() {
        let src = ReplaySource::from_frames((0..4).map(frame).collect(), "run.jsonl");
        assert_eq!(src.timeline(), Some((0, 4)));
        assert_eq!(src.label().as_deref(), Some("replay run.jsonl"));
    }

    /// `trim_frame` is tested directly above, but the recorder is what carries
    /// the configured limits into it. A builder that set the wrong field would
    /// leave every one of those tests passing while `[record] top_n`,
    /// `omit_paths` and `max_cmd_len` did nothing at all.
    #[test]
    fn the_configured_limits_reach_the_frames_on_disk() {
        let path = tmpfile("limits");
        let mut busy = frame(0);
        busy.procs = (0..10)
            .map(|n| ProcRow {
                pid: n,
                name: format!("p{n}"),
                cpu: n as f32,
                threads: Some(1),
                cmd: "/usr/bin/something --with-a-very-long-argument-list".into(),
                exe: "/usr/bin/something".into(),
                cwd: "/home/vlad/workspace".into(),
                ..Default::default()
            })
            .collect();

        let mut rec = Recorder::create(&path).unwrap().with_limits(3, false, 12);
        assert_eq!(rec.path(), path);
        rec.write(&busy).unwrap();
        drop(rec);

        let replay = ReplaySource::open(&path).unwrap();
        let stored = replay.peek().unwrap();
        assert_eq!(stored.procs.len(), 3, "top_n did not reach the writer");
        assert_eq!(stored.procs[0].pid, 9, "the busiest process should be kept");
        assert!(stored.procs[0].cmd.chars().count() <= 12, "{:?}", stored.procs[0].cmd);
        assert!(!stored.procs[0].exe.is_empty(), "paths were not asked to be omitted");

        // ...and omitting paths wins over truncating them.
        let mut rec = Recorder::create(&path).unwrap().with_limits(0, true, 200);
        rec.write(&busy).unwrap();
        drop(rec);

        let stored = ReplaySource::open(&path).unwrap().peek().unwrap();
        assert_eq!(stored.procs.len(), 10, "top_n = 0 means keep everything");
        assert!(stored.procs.iter().all(|p| p.cmd.is_empty() && p.exe.is_empty()));
        let _ = std::fs::remove_file(&path);
    }

    /// `from_frames` is public and takes any Vec; `len() - 1` on an empty one
    /// underflowed to usize::MAX and indexed out of bounds on first use.
    #[test]
    fn an_empty_replay_source_does_not_panic_on_first_use() {
        let mut src = ReplaySource::from_frames(Vec::new(), "empty");
        assert!(src.is_empty());
        let snap = src.snapshot(Duration::from_millis(100));
        assert!(snap.procs.is_empty());
        assert!(src.peek().is_some());
        src.seek(5);
        let _ = src.snapshot(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod recordings_tests {
    use super::*;
    use crate::config::RecordConfig;
    use crate::metrics::Snapshot;

    fn frame(at: u64) -> Snapshot {
        Snapshot { taken_at_unix: at, ..Default::default() }
    }

    /// A recording that cannot be written says so once, not once a frame.
    /// Under `--serve` the old behaviour was an identical line per scrape for
    /// as long as the process ran.
    #[test]
    fn a_failing_recording_is_reported_once_and_again_when_it_recovers() {
        let dir = std::env::temp_dir().join(format!("crabmon-failrec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = RecordConfig { rotate_frames: 100, rotate_keep: 2, ..RecordConfig::default() };
        let mut rec =
            Recordings::for_host(None, Some(dir.to_str().unwrap()), &cfg, "").expect("open");
        assert!(rec.write(&frame(1_700_000_000)).is_empty(), "a healthy write says nothing");

        // Take the directory away underneath it.
        std::fs::remove_dir_all(&dir).unwrap();
        // The open segment still accepts writes, so force a rotation into the
        // directory that is now gone.
        let mut said = Vec::new();
        for i in 0..4u64 {
            said.extend(rec.write(&frame(1_700_000_001 + i)));
        }
        let failures = said.iter().filter(|n| n.contains("failed")).count();
        assert!(failures <= 1, "it complained {failures} times: {said:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod redaction_tests {
    use super::*;
    #[test]
    fn plain_rotating_and_flight_recordings_respect_redaction_and_opt_out() {
        let dir = std::env::temp_dir().join(format!(
            "crabmon-redaction-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let snap = Snapshot {
            taken_at_unix: 100,
            procs: vec![crate::metrics::ProcRow {
                pid: 123,
                name: "service".into(),
                cmd: "service --password=hunter2".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        for enabled in [true, false] {
            let path = dir.join(format!("plain-{enabled}.jsonl"));
            let mut rec = Recorder::create(&path).unwrap().with_redaction(enabled);
            rec.write(&snap).unwrap();
            let plain = std::fs::read_to_string(&path).unwrap();
            assert_eq!(plain.contains("hunter2"), !enabled);
            let limits = Limits { redact_commands: enabled, ..Limits::default() };
            let mut rotating =
                RotatingRecorder::new(&dir.join(format!("rotate-{enabled}")), 1, 2, limits)
                    .unwrap();
            rotating.write(&snap, 100).unwrap();
            assert_eq!(
                std::fs::read_to_string(&rotating.segments()[0]).unwrap().contains("hunter2"),
                !enabled
            );
            let mut flight = FlightRecorder::new(&dir, 2, 1, limits).unwrap();
            flight.push(&snap);
            let path = flight.trigger(&format!("flight-{enabled}"), 100).unwrap().unwrap();
            flight.push(&snap);
            let text = std::fs::read_to_string(path).unwrap();
            assert_eq!(text.contains("hunter2"), !enabled);
            assert_eq!(text.lines().count(), 2);
        }
        let plain = dir.join("both.jsonl");
        let rotated = dir.join("both");
        let mut both =
            Recordings::open(plain.to_str(), rotated.to_str(), &Default::default()).unwrap();
        assert!(both.write(&snap).is_empty());
        let written = std::fs::read_to_string(plain).unwrap();
        assert!(!written.contains("hunter2"));
        // The rotating copy is compressed unless told otherwise, and is the
        // same text for having been serialised once and shared.
        let mut text = String::new();
        RecordingReader::new(File::open(&both.segments()[0]).unwrap())
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        assert!(both.segments()[0].to_string_lossy().ends_with(".jsonl.gz"));
        assert_eq!(written, text);
        // A secret cut in half by the length budget must never be persisted.
        let path = dir.join("short.jsonl");
        let mut rec = Recorder::create(&path).unwrap().with_limits(0, false, 23);
        rec.write(&snap).unwrap();
        assert!(!std::fs::read_to_string(path).unwrap().contains("hunt"));
        assert!(snap.procs[0].cmd.contains("hunter2"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    #[test]
    fn replay_index_diff_and_timeline_agree_after_an_oversized_line() {
        let path =
            std::env::temp_dir().join(format!("crabmon-bounds-{}.jsonl", std::process::id()));
        for size in [512, INDEX_ABOVE_BYTES as usize + 10] {
            let mut f = File::create(&path).unwrap();
            writeln!(f, r#"{{"taken_at_unix":1}}"#).unwrap();
            f.write_all(&vec![b'x'; size]).unwrap();
            f.write_all(b"\r\n{\"taken_at_unix\":2}").unwrap();
            drop(f);
            let mut src = ReplaySource::open_with_limit(&path, 64).unwrap();
            assert_eq!(src.is_indexed(), size > 1000);
            assert_eq!((src.len(), src.skipped_oversized), (2, 1));
            src.seek(1);
            assert_eq!(src.peek().unwrap().taken_at_unix, 2);
            assert_eq!(scan_timeline_with_limit(&path, vec![], 64).unwrap().at_unix, vec![1, 2]);
            let (first, last, skipped) = read_ends(File::open(&path).unwrap(), 64).unwrap();
            assert_eq!((first.taken_at_unix, last.taken_at_unix, skipped), (1, 2, 1));
        }
        assert_eq!(inspect_recording(&path, 2).unwrap(), (0, 3));
        let err = ReplaySource::open_with_limit(&path, 2).err().unwrap();
        assert!(err.contains("max_frame_bytes"));
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod gzip_tests {
    use super::*;
    use crate::metrics::ProcRow;

    fn dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crabmon-gz-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Frames of `width` barely compressible bytes, so that a file big enough
    /// to be indexed does not take a gigabyte of JSON.
    fn frame(n: u64, width: usize) -> Snapshot {
        let mut x = n.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut cmd = String::with_capacity(width);
        while cmd.len() < width {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            cmd.push_str(&format!("{x:016x}"));
        }
        Snapshot {
            taken_at_unix: 1000 + n,
            procs: vec![ProcRow { pid: n as u32, cmd, ..Default::default() }],
            ..Default::default()
        }
    }

    fn write(path: &Path, frames: u64, width: usize) {
        let mut rec = Recorder::create(path).unwrap().with_limits(0, false, 0);
        for n in 0..frames {
            rec.write(&frame(n, width)).unwrap();
        }
    }

    fn at(src: &mut ReplaySource, n: usize) -> u64 {
        src.seek(n);
        src.peek().unwrap().taken_at_unix
    }

    fn check_every_reader(path: &Path, frames: u64, indexed: bool) {
        let mut src = ReplaySource::open(path).unwrap();
        assert_eq!((src.len() as u64, src.is_indexed()), (frames, indexed));
        // Forward, backward, and jumping about.
        let n = frames as usize;
        for i in (0..n).chain((0..n).rev()).chain((0..n).map(|i| i * 7 % n)) {
            assert_eq!(at(&mut src, i), 1000 + i as u64);
        }
        let times: Vec<u64> = (1000..1000 + frames).collect();
        assert_eq!(scan_timeline(path, vec![]).unwrap().at_unix, times);
        let (first, last, _) =
            read_ends(File::open(path).unwrap(), frame::DEFAULT_MAX_FRAME_BYTES).unwrap();
        assert_eq!((first.taken_at_unix, last.taken_at_unix), (1000, 999 + frames));
    }

    #[test]
    fn a_gz_name_is_written_compressed_and_every_reader_takes_it() {
        let dir = dir("read");
        let (plain, small) = (dir.join("a.jsonl"), dir.join("a.jsonl.gz"));
        write(&plain, 20, 100);
        write(&small, 20, 100);
        // The same text, as any gzip reads it.
        let mut text = String::new();
        flate2::read::MultiGzDecoder::new(File::open(&small).unwrap())
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(text, std::fs::read_to_string(&plain).unwrap());
        assert!(small.metadata().unwrap().len() < plain.metadata().unwrap().len());
        check_every_reader(&small, 20, false);
        assert_eq!(inspect_recording(&small, 1 << 20).unwrap(), (20, 0));

        let big = dir.join("big.jsonl.gz");
        write(&big, 40, 80_000);
        check_every_reader(&big, 40, true);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// What `gzip run.jsonl` leaves: one member for the whole recording, and
    /// here a name that does not say so.
    #[test]
    fn a_recording_compressed_afterwards_replays_whatever_it_is_called() {
        let dir = dir("whole");
        let (plain, whole) = (dir.join("a.jsonl"), dir.join("renamed.jsonl"));
        write(&plain, 40, 80_000);
        let mut out =
            flate2::write::GzEncoder::new(File::create(&whole).unwrap(), Default::default());
        out.write_all(&std::fs::read(&plain).unwrap()).unwrap();
        out.finish().unwrap();
        check_every_reader(&whole, 40, true);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_recorder_killed_mid_write_costs_only_the_frame_it_was_writing() {
        let dir = dir("cut");
        for width in [100, 80_000] {
            let path = dir.join("cut.jsonl.gz");
            write(&path, 39, width);
            let whole = std::fs::read(&path).unwrap();
            let last = gzip::member(&serde_json::to_string(&frame(39, width)).unwrap()).unwrap();
            // In the header, just into the data, and most of the way through.
            for cut in [1, 5, 12, last.len() / 2, last.len() - 12] {
                std::fs::write(&path, [&whole[..], &last[..cut]].concat()).unwrap();
                check_every_reader(&path, 39, width > 1000);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn damage_in_the_middle_is_an_error_that_names_the_file() {
        let dir = dir("bad");
        let path = dir.join("bad.jsonl.gz");
        write(&path, 5, 2000);
        let mut bytes = std::fs::read(&path).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle..middle + 40].fill(0xff);
        std::fs::write(&path, bytes).unwrap();
        let errors = [
            ReplaySource::open(&path).err().unwrap(),
            scan_timeline(&path, vec![]).unwrap_err(),
            inspect_recording(&path, 1 << 20).unwrap_err(),
        ];
        for e in errors {
            assert!(e.contains("bad.jsonl.gz"), "{e}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn segments_and_dumps_are_compressed_and_old_plain_segments_still_expire() {
        let dir = dir("rotate");
        let on = Limits { compress: true, ..Limits::default() };
        let mut plain = RotatingRecorder::new(&dir, 1, 2, Limits::default()).unwrap();
        plain.write(&frame(0, 10), 1000).unwrap();
        plain.write(&frame(1, 10), 1001).unwrap();
        let mut rec = RotatingRecorder::new(&dir, 1, 2, on).unwrap();
        // The stamp of a segment already there, compressed or not, is taken.
        rec.write(&frame(1, 10), 1001).unwrap();
        rec.write(&frame(2, 10), 1002).unwrap();
        let names: Vec<_> =
            existing_segments(&dir).iter().map(|p| p.file_name().unwrap().to_owned()).collect();
        assert_eq!(names, ["crabmon-1002.jsonl.gz", "crabmon-1003.jsonl.gz"]);
        assert_eq!(ReplaySource::open(&rec.segments()[1]).unwrap().len(), 1);

        let mut flight = FlightRecorder::new(&dir, 2, 0, on).unwrap();
        flight.push(&frame(3, 10));
        flight.push(&frame(4, 10));
        let dump = flight.trigger("hot", 1700).unwrap().unwrap();
        assert_eq!(dump, dir.join("crabmon-hot-1700.jsonl.gz"));
        assert_eq!(ReplaySource::open(&dump).unwrap().len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_host_goes_before_both_extensions() {
        assert_eq!(
            per_host_path(Path::new("/var/log/run.jsonl.gz"), "web-1"),
            Path::new("/var/log/run-web-1.jsonl.gz")
        );
        assert_eq!(per_host_path(Path::new("run.gz"), "a@b"), Path::new("run-a-b.gz"));
    }
}
