//! Gzip recordings: one gzip member per frame.
//!
//! A gzip file may be any number of members end to end, and `zcat` reads them
//! as one. Giving each frame a member of its own is what keeps a compressed
//! recording as good as a plain one: every frame is complete on disk the
//! moment it is written, so a kill costs at most the last of them, and each
//! can be decompressed without the ones before it, so a replay can still jump.
//! It costs next to nothing in size, because gzip looks back 32 KiB and a
//! frame is longer than that.
//!
//! Compression is told by a file's first bytes when reading, never its name,
//! so a recording somebody renamed or ran `gzip` over still opens.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::Compression;
use flate2::bufread::GzDecoder;
use flate2::write::GzEncoder;

const MAGIC: [u8; 2] = [0x1f, 0x8b];
const CHUNK: usize = 32 * 1024;

/// Whether a file of this name is written compressed.
pub fn is_gzip_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz"))
}

/// `line` and its newline as one complete gzip member.
pub(crate) fn member(line: &str) -> io::Result<Vec<u8>> {
    let mut out = GzEncoder::new(Vec::with_capacity(line.len() / 6), Compression::default());
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.finish()
}

/// A recording's text, whichever way it is stored. Offsets are always into
/// the uncompressed text.
pub(crate) enum RecordingReader {
    Plain(BufReader<File>),
    Gzip(Box<Members>),
}

impl RecordingReader {
    pub(crate) fn new(file: File) -> io::Result<RecordingReader> {
        let mut reader = BufReader::new(file);
        Ok(match reader.fill_buf()?.starts_with(&MAGIC) {
            true => RecordingReader::Gzip(Box::new(Members::new(reader))),
            false => RecordingReader::Plain(reader),
        })
    }

    pub(crate) fn is_gzip(&self) -> bool {
        matches!(self, RecordingReader::Gzip(_))
    }

    /// Where each member starts, in the text and in the file: found by reading
    /// the recording, or given back with `know_members` to save doing that.
    pub(crate) fn members(&self) -> Vec<(u64, u64)> {
        match self {
            RecordingReader::Plain(_) => Vec::new(),
            RecordingReader::Gzip(m) => m.starts.clone(),
        }
    }

    pub(crate) fn know_members(&mut self, starts: Vec<(u64, u64)>) {
        if let RecordingReader::Gzip(m) = self {
            m.starts = starts;
        }
    }

    /// `len` bytes at `offset`, which must already have been read past once:
    /// that pass is what finds the members a seek starts from.
    pub(crate) fn read_at(&mut self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        match self {
            RecordingReader::Plain(r) => {
                r.seek(SeekFrom::Start(offset))?;
            }
            RecordingReader::Gzip(m) => m.seek_to(offset)?,
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }
}

impl Read for RecordingReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.fill_buf()?.read(out)?;
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for RecordingReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        match self {
            RecordingReader::Plain(r) => r.fill_buf(),
            RecordingReader::Gzip(m) => m.fill_buf(),
        }
    }

    fn consume(&mut self, n: usize) {
        match self {
            RecordingReader::Plain(r) => r.consume(n),
            RecordingReader::Gzip(m) => m.consume(n),
        }
    }
}

/// Decompresses member after member, noting where each one starts.
///
/// `flate2::MultiGzDecoder` reads the same files but does not say where the
/// members are, which is the one thing a seek needs.
pub(crate) struct Members {
    state: State,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    /// Uncompressed bytes handed out so far.
    pos: u64,
    /// Each member's start, uncompressed and in the file, in order.
    starts: Vec<(u64, u64)>,
    cut: bool,
}

enum State {
    Inside(GzDecoder<Counted>),
    Between(Counted),
    /// Only while a transition is in progress.
    Moving,
}

impl Members {
    fn new(reader: BufReader<File>) -> Members {
        Members {
            state: State::Between(Counted { reader, offset: 0 }),
            buf: vec![0; CHUNK],
            start: 0,
            end: 0,
            pos: 0,
            starts: Vec::new(),
            cut: false,
        }
    }

    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        while self.start == self.end && !self.cut {
            match std::mem::replace(&mut self.state, State::Moving) {
                State::Between(mut raw) => {
                    if raw.fill_buf()?.is_empty() {
                        self.state = State::Between(raw);
                        break;
                    }
                    if self.starts.last().is_none_or(|(at, _)| self.pos > *at) {
                        self.starts.push((self.pos, raw.offset));
                    }
                    self.state = State::Inside(GzDecoder::new(raw));
                }
                State::Inside(mut member) => match member.read(&mut self.buf) {
                    Ok(0) => self.state = State::Between(member.into_inner()),
                    Ok(n) => {
                        (self.start, self.end) = (0, n);
                        self.state = State::Inside(member);
                    }
                    // The file ends inside a member. What came before is
                    // whole, as with a plain recording's half-written line.
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                        self.cut = true;
                        self.state = State::Inside(member);
                    }
                    Err(e) => {
                        self.state = State::Inside(member);
                        return Err(io::Error::new(e.kind(), format!("damaged gzip data: {e}")));
                    }
                },
                State::Moving => return Err(io::Error::other("the recording could not be read")),
            }
        }
        Ok(&self.buf[self.start..self.end])
    }

    fn consume(&mut self, n: usize) {
        self.start += n;
        self.pos += n as u64;
    }

    fn seek_to(&mut self, offset: u64) -> io::Result<()> {
        let next = self.starts.partition_point(|(at, _)| *at <= offset);
        let (at, in_file) =
            *next.checked_sub(1).and_then(|i| self.starts.get(i)).ok_or(io::ErrorKind::NotFound)?;
        // Reading on is cheaper than starting the member again, and in a file
        // compressed by `gzip` itself, one member long, it is what keeps
        // playing forward from decompressing the recording once a frame.
        if !(at..=offset).contains(&self.pos) || self.cut {
            let mut raw = match std::mem::replace(&mut self.state, State::Moving) {
                State::Inside(member) => member.into_inner(),
                State::Between(raw) => raw,
                State::Moving => return Err(io::Error::other("the recording could not be read")),
            };
            let moved = raw.reader.seek(SeekFrom::Start(in_file));
            raw.offset = in_file;
            self.state = State::Between(raw);
            (self.start, self.end, self.pos, self.cut) = (0, 0, at, false);
            moved?;
        }
        while self.pos < offset {
            let have = self.fill_buf()?.len();
            if have == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            self.consume(have.min((offset - self.pos) as usize));
        }
        Ok(())
    }
}

/// Counts what is consumed, to know the file offset a member starts at.
struct Counted {
    reader: BufReader<File>,
    offset: u64,
}

impl Read for Counted {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.fill_buf()?.read(out)?;
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for Counted {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.reader.fill_buf()
    }

    fn consume(&mut self, n: usize) {
        self.reader.consume(n);
        self.offset += n as u64;
    }
}
