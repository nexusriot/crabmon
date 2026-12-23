//! What `--replay`, `--report`, `--diff` and `--test-rules` are pointed at:
//! one recording file, or a directory `--record-rotate` keeps, read as one.
//!
//! A segment is a recording in its own right, so nothing about the files
//! changes; this only decides which of them there are, in what order, and
//! which part of them was asked for. Flight dumps in the same directory are
//! copies of moments the segments already hold, and are left out.
//!
//! Each finished segment gets an index beside it the first time it is read,
//! `crabmon-1798000000.jsonl.gz.idx`: where every frame starts and when it was
//! taken. Finding that out means reading, and decompressing, the whole file.
//! An index is only ever a shortcut. One that does not match its segment is
//! made again, and where the directory cannot be written there is none.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::record::{is_segment_name, recording_lines};

/// A file still changed this recently may be the one being written, and is
/// not worth an index that the next frame would put out of date.
const SETTLED: Duration = Duration::from_secs(60);

/// Changed whenever the meaning of anything in an index is.
const INDEX_VERSION: u32 = 1;

/// A time as typed after `--from` or `--to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// A date and time, in UTC as every time crabmon prints is.
    At(u64),
    /// A time of day, in seconds: the last one before the recording's end.
    TimeOfDay(u64),
    /// This long before the recording's end.
    Before(u64),
}

impl When {
    /// `2026-12-22 03:00`, `2026-12-22`, `03:00`, `@1798000000`, or an age
    /// such as `2h`.
    pub fn parse(text: &str) -> Result<When, String> {
        let text = text.trim();
        let bad = || {
            format!(
                "bad time: {text} (expected \"2026-12-22 03:00\", 03:00, @UNIX, or 2h for that \
                 long before the end; times are UTC)"
            )
        };
        if let Some(unix) = text.strip_prefix('@') {
            return unix.parse().map(When::At).map_err(|_| bad());
        }
        if !text.contains(':') {
            if let Some(midnight) = crate::silence::parse_utc(&format!("{text}T00:00")) {
                return Ok(When::At(midnight));
            }
            return crate::format::parse_duration(text).map(When::Before).ok_or_else(bad);
        }
        let of_day = text.strip_suffix('Z').unwrap_or(text);
        crate::silence::parse_utc(text)
            .map(When::At)
            .or_else(|| crate::silence::time_of_day(of_day).map(When::TimeOfDay))
            .ok_or_else(bad)
    }

    fn resolve(self, end: u64) -> u64 {
        match self {
            When::At(t) => t,
            When::Before(secs) => end.saturating_sub(secs),
            When::TimeOfDay(secs) => {
                let today = end / 86_400 * 86_400 + secs;
                if today <= end { today } else { today.saturating_sub(86_400) }
            }
        }
    }
}

/// One file of a recording.
#[derive(Debug, Clone)]
pub struct Part {
    pub path: PathBuf,
    /// How many frames were wanted from it when it was first read, so that
    /// a later pass that finds it deleted still counts them.
    pub frames: Option<usize>,
}

/// The recording to read: its files, oldest first, and the part of it wanted.
#[derive(Debug, Clone)]
pub struct Recording {
    /// As it was named.
    pub path: PathBuf,
    pub parts: Vec<Part>,
    /// A directory of segments rather than one file.
    pub is_directory: bool,
    /// Seconds since 1970, both included.
    pub from: u64,
    pub to: u64,
    /// What was passed over, and why.
    pub notices: Vec<String>,
}

impl From<PathBuf> for Recording {
    /// One file, all of it.
    fn from(path: PathBuf) -> Recording {
        Recording {
            parts: vec![Part { path: path.clone(), frames: None }],
            path,
            is_directory: false,
            from: 0,
            to: u64::MAX,
            notices: Vec::new(),
        }
    }
}

impl<P: AsRef<Path> + ?Sized> From<&P> for Recording {
    fn from(path: &P) -> Recording {
        path.as_ref().to_path_buf().into()
    }
}

impl Recording {
    /// Look at what `path` is, and at where in it `from` and `to` are.
    pub fn find(
        path: &Path,
        from: Option<When>,
        to: Option<When>,
        limit: usize,
    ) -> Result<Recording, String> {
        let mut rec = Recording::from(path);
        if path.is_dir() {
            rec.is_directory = true;
            rec.parts =
                segments_in(path)?.into_iter().map(|path| Part { path, frames: None }).collect();
        }
        if from.is_none() && to.is_none() {
            return Ok(rec);
        }
        let end = rec.end(limit)?;
        rec.from = from.map_or(0, |w| w.resolve(end));
        rec.to = match to {
            None => u64::MAX,
            // `--from 23:00 --to 01:00` is one night, whatever time it is now.
            Some(When::TimeOfDay(secs)) if from.is_some() => {
                let that_day = rec.from / 86_400 * 86_400 + secs;
                if that_day >= rec.from { that_day } else { that_day + 86_400 }
            }
            Some(w) => w.resolve(end),
        };
        if rec.from > rec.to {
            return Err("--from is after --to".into());
        }
        if rec.is_directory {
            // A segment is named for its first frame, so most of them can be
            // ruled out unread. Whatever is left is still checked by frame.
            let starts: Vec<u64> = rec.parts.iter().map(|p| segment_start(&p.path)).collect();
            let mut n = 0;
            rec.parts.retain(|_| {
                let ends_before = starts.get(n + 1).is_some_and(|next| *next < rec.from);
                let wanted = starts[n] <= rec.to && !ends_before;
                n += 1;
                wanted
            });
        }
        Ok(rec)
    }

    /// Whether `at_unix` is in the part asked for.
    pub fn wants(&self, at_unix: u64) -> bool {
        (self.from..=self.to).contains(&at_unix)
    }

    /// All of one file, which can be read the way it always has been.
    pub fn is_whole_file(&self) -> bool {
        !self.is_directory && self.from == 0 && self.to == u64::MAX
    }

    /// When the last frame was taken.
    fn end(&self, limit: usize) -> Result<u64, String> {
        let mut why = format!("{}: no frames in recording", self.path.display());
        for part in self.parts.iter().rev() {
            match Index::of(&part.path, limit) {
                Ok(index) => {
                    if let Some(line) = index.lines.last() {
                        return Ok(line.at_unix);
                    }
                }
                Err(e) => why = e,
            }
        }
        Err(why)
    }

    pub fn nothing_there(&self) -> String {
        match self.from == 0 && self.to == u64::MAX {
            true => format!("{}: no frames in recording", self.path.display()),
            false => {
                format!("{}: nothing was recorded between --from and --to", self.path.display())
            }
        }
    }
}

fn segment_start(path: &Path) -> u64 {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let digits: String = name.chars().filter(char::is_ascii_digit).collect();
    digits.parse().unwrap_or(0)
}

/// The segments of a directory, oldest first, or why there are none.
fn segments_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut found = Vec::new();
    let mut others = Vec::new();
    for path in entries.flatten().map(|e| e.path()) {
        match path.file_name().and_then(|n| n.to_str()).is_some_and(is_segment_name) {
            true => found.push(path),
            false => others.push(path),
        }
    }
    found.sort_by_key(|p| segment_start(p));
    if !found.is_empty() {
        return Ok(found);
    }
    let has_segments = |p: &PathBuf| p.is_dir() && segments_in(p).is_ok();
    let mut hosts: Vec<String> = others
        .iter()
        .filter(|p| has_segments(p))
        .filter_map(|p| Some(p.file_name()?.to_string_lossy().to_string()))
        .collect();
    hosts.sort();
    if !hosts.is_empty() {
        return Err(format!(
            "{} holds one recording per host; name one of them, e.g. {}\nhosts: {}",
            dir.display(),
            dir.join(&hosts[0]).display(),
            hosts.join(", ")
        ));
    }
    Err(format!(
        "{}: no segments of a rotating recording here; open a recording by its file name",
        dir.display()
    ))
}

/// One frame's line in the uncompressed text, and when it was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "(u64, u32, u64)", into = "(u64, u32, u64)")]
pub(crate) struct FrameLine {
    pub offset: u64,
    pub len: u32,
    pub at_unix: u64,
}

impl From<(u64, u32, u64)> for FrameLine {
    fn from((offset, len, at_unix): (u64, u32, u64)) -> Self {
        FrameLine { offset, len, at_unix }
    }
}

impl From<FrameLine> for (u64, u32, u64) {
    fn from(l: FrameLine) -> Self {
        (l.offset, l.len, l.at_unix)
    }
}

/// Where everything is in one recording file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Index {
    version: u32,
    stamp: Stamp,
    /// The `max_frame_bytes` it was made under, which decides what is skipped.
    limit: usize,
    pub skipped: usize,
    pub lines: Vec<FrameLine>,
    /// Where each gzip member starts, uncompressed and in the file.
    pub members: Vec<(u64, u64)>,
}

/// What tells a file from a different one of the same name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Stamp {
    size: u64,
    modified_ns: u64,
    /// Of its first and last few kilobytes, for a file put in its place with
    /// the same size and time.
    ends: u32,
}

impl Stamp {
    fn of(file: &mut File) -> std::io::Result<Stamp> {
        const END: u64 = 4096;
        let meta = file.metadata()?;
        let since = meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default();
        let mut crc = flate2::Crc::new();
        let mut buf = Vec::new();
        for at in [0, meta.len().saturating_sub(END)] {
            buf.clear();
            file.seek(SeekFrom::Start(at))?;
            Read::by_ref(file).take(END).read_to_end(&mut buf)?;
            crc.update(&buf);
        }
        file.seek(SeekFrom::Start(0))?;
        Ok(Stamp { size: meta.len(), modified_ns: since.as_nanos() as u64, ends: crc.sum() })
    }

    fn is_settled(&self) -> bool {
        let changed = UNIX_EPOCH + Duration::from_nanos(self.modified_ns);
        SystemTime::now().duration_since(changed).is_ok_and(|age| age > SETTLED)
    }
}

/// `crabmon-1.jsonl.gz.idx`.
pub fn index_path(segment: &Path) -> PathBuf {
    let mut name = segment.as_os_str().to_os_string();
    name.push(".idx");
    name.into()
}

impl Index {
    /// The index of `path`: the one beside it if that is still true, or a new
    /// one, kept for next time if `path` is a finished segment.
    pub(crate) fn of(path: &Path, limit: usize) -> Result<Index, String> {
        let named = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut file = File::open(path).map_err(named)?;
        let stamp = Stamp::of(&mut file).map_err(named)?;
        let limit = limit.min(crate::frame::MAX_FRAME_BYTES);
        let segment = path.file_name().and_then(|n| n.to_str()).is_some_and(is_segment_name);
        let beside = index_path(path);
        if segment && let Some(index) = Index::load(&beside, &stamp, limit) {
            return Ok(index);
        }
        let index =
            Index::build(file, stamp, limit).map_err(|e| format!("{}: {e}", path.display()))?;
        if segment && index.stamp.is_settled() {
            // A directory that cannot be written to is read without one.
            let _ = index.save(&beside);
        }
        Ok(index)
    }

    fn load(path: &Path, stamp: &Stamp, limit: usize) -> Option<Index> {
        let bytes = std::fs::read(path).ok()?;
        let index: Index = serde_json::from_slice(&bytes).ok()?;
        let fits = index.lines.iter().all(|l| l.len as usize <= limit);
        (index.version == INDEX_VERSION && index.stamp == *stamp && index.limit == limit && fits)
            .then_some(index)
    }

    /// Written under another name first, so that nobody reads half of one.
    fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut partial = path.as_os_str().to_os_string();
        partial.push(format!(".{}", std::process::id()));
        let partial = PathBuf::from(partial);
        let written = File::create(&partial)
            .and_then(|mut f| f.write_all(&serde_json::to_vec(self)?))
            .and_then(|()| std::fs::rename(&partial, path));
        if written.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        written
    }

    fn build(file: File, stamp: Stamp, limit: usize) -> Result<Index, String> {
        let mut reader = recording_lines(file, limit)?;
        let mut lines: Vec<FrameLine> = Vec::new();
        // Of the lines since the last one known to be a frame, whether each is
        // one: a recording killed mid-write ends in part of a frame.
        let mut last_line = Vec::new();
        while let Some((offset, line)) = reader.next()? {
            let before = lines.last().map_or(0, |l| l.at_unix);
            let at_unix = frame_time(line).unwrap_or(before);
            lines.push(FrameLine { offset, len: line.len() as u32, at_unix });
            last_line.clear();
            last_line.extend_from_slice(line);
        }
        let is_frame = |line: &[u8]| serde_json::from_slice::<serde::de::IgnoredAny>(line).is_ok();
        if !lines.is_empty() && !is_frame(&last_line) {
            lines.pop();
            while let Some(l) = lines.last() {
                match reader.reader.read_at(l.offset, l.len as usize) {
                    Ok(line) if is_frame(&line) => break,
                    _ => lines.pop(),
                };
            }
        }
        Ok(Index {
            version: INDEX_VERSION,
            stamp,
            limit,
            skipped: reader.skipped,
            lines,
            members: reader.reader.members(),
        })
    }
}

/// When a frame was taken, without parsing it. The quotes and colon of a key
/// cannot appear unescaped inside a string, so this finds the field itself.
pub(crate) fn frame_time(line: &[u8]) -> Option<u64> {
    const KEY: &[u8] = b"\"taken_at_unix\":";
    let at = line.windows(KEY.len()).rposition(|w| w == KEY)? + KEY.len();
    let rest = line[at..].trim_ascii_start();
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    std::str::from_utf8(&rest[..digits]).ok()?.parse().ok()
}

/// Finds where a recording was not being made: crabmon was stopped, or the
/// machine was off or asleep. There is no mark for it in the file, only two
/// frames much further apart than the ones before them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gaps {
    last: Option<u64>,
    usual: Option<u64>,
}

impl Gaps {
    /// How long nothing was recorded before this frame, if it was a gap.
    pub fn next(&mut self, at_unix: u64) -> Option<u64> {
        let since = at_unix.saturating_sub(self.last.replace(at_unix)?);
        let Some(usual) = self.usual else {
            self.usual = Some(since);
            return None;
        };
        if since > 30.max(usual * 10) {
            return Some(since);
        }
        self.usual = Some(since.max(1));
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{MetricSource, Snapshot};
    use crate::record::{Limits, MarkerKind, ReplaySource, RotatingRecorder, scan_timeline};

    const DAY: u64 = 1_798_000_000 / 86_400 * 86_400;
    const LIMIT: usize = 1 << 20;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crabmon-segments-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn frame(at: u64, cpu: f32) -> Snapshot {
        Snapshot {
            taken_at_unix: at,
            cpu: crate::metrics::CpuSample { per_core: vec![cpu], freq_mhz: Vec::new() },
            ..Default::default()
        }
    }

    /// Four segments of five one-second frames from 01:00, an hour's gap after
    /// the second, busy for one frame on each side of a boundary.
    fn four_segments(tag: &str, compress: bool) -> PathBuf {
        let d = dir(tag);
        let mut rec =
            RotatingRecorder::new(&d, 5, 10, Limits { compress, ..Default::default() }).unwrap();
        for n in 0..20u64 {
            let at = DAY + 3600 + n + if n >= 10 { 3600 } else { 0 };
            rec.write(&frame(at, if n == 4 || n == 5 { 99.0 } else { 1.0 }), at).unwrap();
        }
        d
    }

    fn settle(dir: &Path) {
        for p in segments_in(dir).unwrap() {
            let old = SystemTime::now() - Duration::from_secs(600);
            File::options().write(true).open(p).unwrap().set_modified(old).unwrap();
        }
    }

    fn whole(d: &Path) -> Recording {
        Recording::find(d, None, None, LIMIT).unwrap()
    }

    fn times(d: &Path, from: &str, to: &str) -> Vec<u64> {
        let when = |s: &str| (!s.is_empty()).then(|| When::parse(s).unwrap());
        let mut rec = Recording::find(d, when(from), when(to), LIMIT).unwrap();
        let mut streamed = Vec::new();
        crate::record::for_each_frame(rec.clone(), LIMIT, |s| {
            streamed.push(s.unwrap().taken_at_unix)
        })
        .unwrap();
        let source = ReplaySource::open_recording(&mut rec, LIMIT).unwrap();
        assert_eq!(source.frame_times().unwrap(), streamed, "both readers pick the same frames");
        streamed.iter().map(|t| t - DAY).collect()
    }

    #[test]
    fn times_are_dates_times_of_day_or_ages() {
        let at = When::At;
        assert_eq!(When::parse("2026-12-22 03:00"), Ok(at(1_797_908_400)));
        assert_eq!(When::parse("2026-12-22T03:00:30Z"), Ok(at(1_797_908_430)));
        assert_eq!(When::parse("2026-12-22"), Ok(at(1_797_897_600)));
        assert_eq!(When::parse("@17"), Ok(at(17)));
        assert_eq!(When::parse("03:00"), Ok(When::TimeOfDay(10_800)));
        assert_eq!(When::parse("2h"), Ok(When::Before(7200)));
        for bad in ["", "yesterday", "25:00", "2026-13-01", "@x", "03:00+02:00"] {
            assert!(When::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn four_segments_are_one_timeline_with_marks_and_seeks_across_them() {
        for compress in [false, true] {
            let d = four_segments(&format!("one-{compress}"), compress);
            let mut rec = whole(&d);
            assert_eq!(rec.parts.len(), 4);
            let mut source = ReplaySource::open_recording(&mut rec, LIMIT).unwrap();
            assert_eq!(source.len(), 20);
            // Back and forth over the boundaries.
            for at in [19usize, 4, 5, 0, 10, 9] {
                source.seek(at);
                let expected = source.frame_times().unwrap()[at];
                assert_eq!(source.peek().unwrap().taken_at_unix, expected);
            }
            // Held for a second only if the two segments are one recording.
            let rule = crate::watch::parse_rule("cpu>90", 1).unwrap();
            let t = crate::record::scan_timeline_with_limit(rec, vec![rule], LIMIT).unwrap();
            assert_eq!(t.markers.len(), 1, "{:?}", t.markers);
            assert_eq!((t.markers[0].position, t.markers[0].kind), (5, MarkerKind::Alert));
            assert_eq!(t.gaps, [(10, 3601)]);
            assert_eq!(crate::record::parse_seek("1h", 0, 20, Some(&t)), Ok(10));
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn a_hold_does_not_run_through_a_stretch_nobody_recorded() {
        let d = dir("hold");
        let mut rec = RotatingRecorder::new(&d, 3, 10, Limits::default()).unwrap();
        for at in [0, 1, 2, 5000, 5001] {
            let cpu = if at < 2 { 1.0 } else { 99.0 };
            rec.write(&frame(DAY + at, cpu), DAY + at).unwrap();
        }
        let rule = crate::watch::parse_rule("cpu>90", 60).unwrap();
        let t = crate::record::scan_timeline_with_limit(whole(&d), vec![rule], LIMIT).unwrap();
        assert_eq!(t.markers, []);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn part_of_a_recording_is_picked_by_time() {
        let d = four_segments("range", true);
        assert_eq!(times(&d, "", "").len(), 20);
        assert_eq!(times(&d, "01:00:03", "01:00:06"), [3603, 3604, 3605, 3606]);
        assert_eq!(times(&d, "02:00", ""), (7210..7220).collect::<Vec<_>>());
        assert_eq!(times(&d, "4s", ""), (7215..7220).collect::<Vec<_>>());
        assert_eq!(times(&d, "", "01:00:01"), [3600, 3601]);
        assert_eq!(times(&d, "23:00", "01:00:01"), [3600, 3601], "one night, over midnight");
        let find = |from: &str, to: &str| {
            let (from, to) = (When::parse(from).unwrap(), When::parse(to).unwrap());
            Recording::find(&d, Some(from), Some(to), LIMIT)
                .and_then(|mut r| ReplaySource::open_recording(&mut r, LIMIT).map(|s| s.len()))
        };
        assert!(find("01:30", "01:40").unwrap_err().contains("between"));
        assert!(find("@20", "@10").unwrap_err().contains("--from is after"));
        // One file as well as a directory.
        let one = &whole(&d).parts[0].path;
        assert_eq!(times(one, "3s", ""), [3601, 3602, 3603, 3604]);
        let ends = crate::diff::load_ends_with_limit(whole(&d), LIMIT).unwrap();
        assert_eq!(ends.1.taken_at_unix - ends.0.taken_at_unix, 3619);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn flight_dumps_and_other_files_are_left_out() {
        let d = four_segments("dumps", false);
        let dump = serde_json::to_string(&frame(DAY, 5.0)).unwrap() + "\n";
        for name in ["crabmon-disk-full-1798000000.jsonl", "run.jsonl", "crabmon-1.jsonl.idx"] {
            std::fs::write(d.join(name), &dump).unwrap();
        }
        assert_eq!(whole(&d).parts.len(), 4);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_directory_of_hosts_is_refused_by_naming_them() {
        let d = dir("fleet");
        for host in ["web-1", "db-2"] {
            let mut rec = RotatingRecorder::new(&d.join(host), 5, 5, Limits::default()).unwrap();
            rec.write(&frame(DAY, 1.0), DAY).unwrap();
        }
        let e = Recording::find(&d, None, None, LIMIT).unwrap_err();
        assert!(e.contains("hosts: db-2, web-1"), "{e}");
        let empty = dir("empty");
        assert!(Recording::find(&empty, None, None, LIMIT).unwrap_err().contains("no segments"));
        std::fs::remove_dir_all(d).unwrap();
        std::fs::remove_dir_all(empty).unwrap();
    }

    #[test]
    fn a_segment_deleted_while_open_is_stepped_over_and_said() {
        let d = four_segments("deleted", true);
        let mut rec = whole(&d);
        let mut source = ReplaySource::open_recording(&mut rec, LIMIT).unwrap();
        std::fs::remove_file(&rec.parts[1].path).unwrap();
        source.seek(4);
        assert_eq!(source.snapshot(Duration::ZERO).taken_at_unix, DAY + 3604);
        assert_eq!(source.snapshot(Duration::ZERO).taken_at_unix, DAY + 7210);
        assert!(source.label().unwrap().contains("was deleted, skipped"), "{:?}", source.label());
        // A pass over the same recording keeps every later frame's place.
        let mut frames = Vec::new();
        crate::record::for_each_frame(rec, LIMIT, |s| frames.push(s.is_some())).unwrap();
        assert_eq!(frames.len(), 20);
        assert_eq!(frames.iter().filter(|there| !**there).count(), 5);
        // And one gone before it was opened at all.
        let mut listed = whole(&d);
        std::fs::remove_file(&listed.parts[0].path).unwrap();
        let source = ReplaySource::open_recording(&mut listed, LIMIT).unwrap();
        assert_eq!((source.len(), listed.notices.len()), (10, 1));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_finished_segment_is_indexed_once_and_again_when_it_changes() {
        for compress in [false, true] {
            let d = four_segments(&format!("index-{compress}"), compress);
            let path = whole(&d).parts[0].path.clone();
            Index::of(&path, LIMIT).unwrap();
            assert!(!index_path(&path).exists(), "it may still be being written");
            settle(&d);
            let made = Index::of(&path, LIMIT).unwrap();
            assert!(index_path(&path).exists());
            assert_eq!(Index::of(&path, LIMIT).unwrap(), made);
            let mut source = ReplaySource::open_recording(&mut whole(&d), LIMIT).unwrap();
            source.seek(3);
            assert_eq!(source.peek().unwrap().taken_at_unix, DAY + 3603);

            // Proof that it is used: one that is wrong in a believable way.
            let mut wrong = made.clone();
            wrong.lines.pop();
            wrong.save(&index_path(&path)).unwrap();
            assert_eq!(Index::of(&path, LIMIT).unwrap().lines.len(), 4);

            // Another limit, a truncated file, one replaced with the same size
            // and time, and an index that is not one.
            assert_eq!(Index::of(&path, LIMIT / 2).unwrap().lines.len(), 5);
            let bytes = std::fs::read(&path).unwrap();
            let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
            let put = |bytes: &[u8]| {
                std::fs::write(&path, bytes).unwrap();
                File::options().write(true).open(&path).unwrap().set_modified(modified).unwrap();
            };
            wrong.save(&index_path(&path)).unwrap();
            put(&bytes[..bytes.len() - 60]);
            assert_eq!(Index::of(&path, LIMIT).unwrap().lines.len(), 4, "the last frame is cut");
            put(&bytes);
            wrong.save(&index_path(&path)).unwrap();
            let mut other = bytes.clone();
            other[4] ^= 1;
            put(&other);
            assert_ne!(Index::of(&path, LIMIT).unwrap().stamp, wrong.stamp);
            put(&bytes);
            std::fs::write(index_path(&path), "{").unwrap();
            assert_eq!(Index::of(&path, LIMIT).unwrap().lines.len(), 5);
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn a_directory_that_cannot_be_written_is_read_all_the_same() {
        use std::os::unix::fs::PermissionsExt;
        let d = four_segments("readonly", true);
        settle(&d);
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o555)).unwrap();
        let source = ReplaySource::open_recording(&mut whole(&d), LIMIT).map(|s| s.len());
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(source, Ok(20));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn rotation_deletes_a_segment_s_index_with_it() {
        let d = four_segments("rotate", true);
        settle(&d);
        ReplaySource::open_recording(&mut whole(&d), LIMIT).unwrap();
        let mut rec = RotatingRecorder::new(&d, 1, 2, Limits::default()).unwrap();
        let old = rec.segments()[0].clone();
        assert!(index_path(&old).exists());
        rec.write(&frame(DAY + 90_000, 1.0), DAY + 90_000).unwrap();
        assert!(!old.exists() && !index_path(&old).exists());
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 3, "two segments and one index");
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn the_time_of_a_frame_is_found_without_being_fooled_by_its_text() {
        let mut snap = frame(77, 1.0);
        snap.procs = vec![crate::metrics::ProcRow {
            cmd: r#"echo "taken_at_unix":5"#.into(),
            ..Default::default()
        }];
        assert_eq!(frame_time(&serde_json::to_vec(&snap).unwrap()), Some(77));
        assert_eq!(frame_time(br#"{"taken_at_unix": 9 }"#), Some(9));
        assert_eq!(frame_time(b"{}"), None);
    }

    #[test]
    fn a_slow_recording_has_no_gaps_and_a_stopped_one_does() {
        let gaps = |times: &[u64]| {
            let mut g = Gaps::default();
            times.iter().filter(|t| g.next(**t).is_some()).count()
        };
        assert_eq!(gaps(&[0, 60, 120, 180, 300]), 0, "one a minute, and a late one");
        assert_eq!(gaps(&[0, 1, 2, 3, 20, 21]), 0, "a slow sample is not a gap");
        assert_eq!(gaps(&[0, 1, 2, 60, 61, 200]), 2);
    }

    /// `cargo test --release --lib an_index_makes -- --ignored --nocapture`:
    /// it writes 240 MiB, which is too much for every run.
    #[test]
    #[ignore = "writes 240 MiB"]
    fn an_index_makes_opening_a_long_recording_ten_times_faster() {
        for compress in [false, true] {
            let d = dir(&format!("long-{compress}"));
            let mut snap = frame(DAY, 1.0);
            snap.procs = (0..100u32)
                .map(|pid| crate::metrics::ProcRow {
                    pid,
                    name: format!("worker-{pid}"),
                    cmd: format!("/usr/bin/worker --shard {} {}", pid * 7919, "x".repeat(150)),
                    ..Default::default()
                })
                .collect();
            let size = serde_json::to_string(&snap).unwrap().len();
            let frames = (240 << 20) / size;
            let limits = Limits { compress, ..Default::default() };
            let mut rec = RotatingRecorder::new(&d, frames, 2, limits).unwrap();
            for n in 0..frames as u64 {
                snap.taken_at_unix = DAY + n;
                rec.write(&snap, DAY).unwrap();
            }
            settle(&d);
            let open = || {
                let start = std::time::Instant::now();
                let mut source = ReplaySource::open_recording(&mut whole(&d), LIMIT).unwrap();
                source.seek(frames / 2);
                assert_eq!(source.peek().unwrap().taken_at_unix, DAY + frames as u64 / 2);
                start.elapsed()
            };
            let first = open();
            let again = (0..3).map(|_| open()).max().unwrap();
            println!("{frames} frames of {size}, gzip {compress}: {first:?}, then {again:?}");
            std::fs::remove_dir_all(&d).unwrap();
            assert!(first > again * 10, "{first:?}, then {again:?}");
        }
    }

    #[test]
    fn scanning_a_path_still_reads_one_file() {
        let d = four_segments("path", false);
        let one = whole(&d).parts[0].path.clone();
        assert_eq!(scan_timeline(&one, Vec::new()).unwrap().at_unix.len(), 5);
        std::fs::remove_dir_all(d).unwrap();
    }
}
