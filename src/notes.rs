//! Notes: a line of text pinned to a moment — "deployed v2.3", "restarted
//! the cache by hand" — so a recording read the next morning says what the
//! people at the keyboard knew and the machine did not.
//!
//! A note travels inside the snapshot of the sample it was taken in, which is
//! what makes it reach everything a sample reaches with no more plumbing: the
//! events timeline, recordings and the flight recorder's ring, a replay of
//! either, `--stream` to a fleet. Each note is in exactly one frame.
//!
//! There are two ways in. `N` in the interface attaches one to the next
//! sample. `crabmon --annotate TEXT` appends it to an inbox file in the state
//! directory, which every crabmon sampling this machine reads from on each
//! sample — so a deploy script can mark the moment in a `--serve --record`
//! running as a service, or on a host a fleet watches over `--remote`.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Note {
    pub at_unix: u64,
    pub text: String,
}

/// Longest note kept, in characters. A note is a line in a timeline, not a
/// log; anything longer is cut.
pub const MAX_LEN: usize = 200;

/// Most notes taken in from the inbox per sample, so a runaway script cannot
/// fill a frame.
pub const MAX_PER_SAMPLE: usize = 20;

/// A note's text made fit for one line: control characters become spaces,
/// the ends are trimmed, and it is cut at `MAX_LEN`. `None` if nothing is
/// left.
pub fn clean(text: &str) -> Option<String> {
    let flat: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let t = flat.trim();
    (!t.is_empty()).then(|| t.chars().take(MAX_LEN).collect())
}

pub fn default_path() -> PathBuf {
    let base =
        dirs::state_dir().or_else(dirs::data_local_dir).unwrap_or_else(|| PathBuf::from("."));
    base.join("crabmon").join("notes")
}

/// `--annotate`: add a note to the inbox. One line, `<unix time>\t<text>`.
pub fn append(path: &Path, at_unix: u64, text: &str) -> std::io::Result<()> {
    let Some(text) = clean(text) else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "the note is empty"));
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    // One write, so two scripts annotating at once cannot interleave lines.
    f.write_all(format!("{at_unix}\t{text}\n").as_bytes())
}

fn parse_line(line: &str) -> Option<Note> {
    let (at, text) = line.split_once('\t')?;
    Some(Note { at_unix: at.trim().parse().ok()?, text: clean(text)? })
}

/// The inbox as one sampler reads it: only what was appended after it
/// started, each line once.
#[derive(Debug)]
pub struct Inbox {
    pub dropped: u64,
    path: PathBuf,
    offset: u64,
}

impl Inbox {
    /// Start at the end: notes left from before this crabmon started are
    /// another session's, and are already in whatever it recorded.
    pub fn open(path: PathBuf) -> Inbox {
        let offset = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Inbox { path, offset, dropped: 0 }
    }

    /// Notes appended since the last call. A missing file is no notes; a
    /// file that got shorter was rotated or emptied, and is read from the
    /// start. A partial last line is left for the next call.
    pub fn poll(&mut self) -> Vec<crate::notes::Note> {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            self.offset = 0;
            return Vec::new();
        };
        if meta.len() < self.offset {
            self.offset = 0;
        }
        if meta.len() == self.offset {
            return Vec::new();
        }
        let Ok(mut f) = std::fs::File::open(&self.path) else { return Vec::new() };
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return Vec::new();
        }
        let mut buf = Vec::new();
        // Bounded: a 64 KiB burst is hundreds of notes.
        if f.take(64 * 1024).read_to_end(&mut buf).is_err() {
            return Vec::new();
        }
        let Some(end) = buf.iter().rposition(|b| *b == b'\n') else { return Vec::new() };
        self.offset += end as u64 + 1;
        let text = String::from_utf8_lossy(&buf[..end]);
        let mut valid = text.lines().filter_map(parse_line);
        let notes = valid.by_ref().take(MAX_PER_SAMPLE).collect();
        self.dropped += valid.count() as u64;
        notes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_are_one_clean_line() {
        assert_eq!(clean("  deployed\nv2.3\t "), Some("deployed v2.3".into()));
        assert_eq!(clean(" \n "), None);
        assert_eq!(clean(&"x".repeat(500)).unwrap().len(), MAX_LEN);
    }

    #[test]
    fn the_inbox_yields_what_was_added_after_it_opened_once() {
        let dir = std::env::temp_dir().join(format!("crabmon-notes-{}", std::process::id()));
        let path = dir.join("notes");
        let _ = std::fs::remove_dir_all(&dir);
        append(&path, 1, "before").unwrap();
        let mut inbox = Inbox::open(path.clone());
        assert!(inbox.poll().is_empty(), "an earlier session's note is not this one's");

        append(&path, 2, "deployed v2.3").unwrap();
        append(&path, 3, "rolled back").unwrap();
        let got = inbox.poll();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], Note { at_unix: 2, text: "deployed v2.3".into() });
        assert!(inbox.poll().is_empty(), "each note once");

        // A half-written line waits for its newline.
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"4\thal").unwrap();
        assert!(inbox.poll().is_empty());
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"f\n").unwrap();
        assert_eq!(inbox.poll()[0].text, "half");

        // Emptied: read again from the start.
        std::fs::write(&path, "").unwrap();
        append(&path, 5, "fresh").unwrap();
        assert_eq!(inbox.poll()[0].text, "fresh");
        for i in 0..MAX_PER_SAMPLE + 3 {
            append(&path, i as u64, "burst").unwrap();
        }
        assert_eq!(inbox.poll().len(), MAX_PER_SAMPLE);
        assert_eq!(inbox.dropped, 3);
        assert!(inbox.poll().is_empty());
        assert_eq!(inbox.dropped, 3);
        assert!(append(&path, 6, "\n").is_err(), "an empty note is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
