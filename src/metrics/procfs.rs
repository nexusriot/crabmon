//! Reading `/proc`, `/sys` and cgroup files without the two extra system
//! calls `std::fs::read_to_string` makes per file.
//!
//! `read_to_string` asks the file for its size (`statx`) and its position
//! (`lseek`) to size its buffer before reading. Kernel pseudo-files report a
//! size of zero, so both calls buy nothing — and the sampler reads several of
//! these per process per sample: on a host with 500 processes and 1000
//! threads that was some thousands of wasted calls a second. This reads in
//! chunks until end of file, which is one `openat`, a `read` or two and a
//! `close`.

use std::io::{self, Read};
use std::path::Path;

/// The whole file as UTF-8, failing as `read_to_string` would on a file
/// that is not.
pub fn read(path: impl AsRef<Path>) -> io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    // Most of these files are under a page; the large ones (`smaps_rollup`,
    // `/proc/interrupts` on a big machine) take a few more reads.
    let mut chunk = [0u8; 4096];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    String::from_utf8(out).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_larger_than_one_chunk_is_read_whole() {
        let path = std::env::temp_dir().join(format!("crabmon-procfs-{}", std::process::id()));
        let text = "x".repeat(10_000) + "\nend\n";
        std::fs::write(&path, &text).unwrap();
        assert_eq!(read(&path).unwrap(), text);
        std::fs::write(&path, [0xff, 0xfe]).unwrap();
        assert_eq!(read(&path).unwrap_err().kind(), io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&path);
        assert!(read(&path).is_err(), "a missing file is an error, not an empty string");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_proc_file_reports_no_size_and_is_still_read() {
        let stat = read("/proc/self/stat").unwrap();
        assert!(stat.starts_with(&std::process::id().to_string()), "{stat}");
        assert!(read("/proc/self/status").unwrap().contains("Threads:"));
    }
}
