//! Shared size limit for JSON snapshots. Count payload bytes, excluding LF or CRLF.
use std::io::{self, BufRead, Read};

pub const DEFAULT_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_FRAME_BYTES: usize = 1024 * 1024 * 1024;

pub(crate) enum Line {
    End,
    Data(u64),
    Oversized(u64),
}

/// Read only the permitted prefix plus two possible terminator bytes. Drain
/// the rest without buffering it so a later frame starts at its true offset.
pub(crate) fn read_line(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    limit: usize,
) -> io::Result<Line> {
    buf.clear();
    let mut n = reader.take(limit as u64 + 2).read_until(b'\n', buf)? as u64;
    if n == 0 {
        return Ok(Line::End);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    } else if buf.len() > limit {
        n += reader.skip_until(b'\n')? as u64;
    }
    if buf.len() > limit {
        buf.clear();
        return Ok(Line::Oversized(n));
    }
    Ok(Line::Data(n))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_limit_crlf_overflow_and_unterminated_tail() {
        let mut input = &b"abc\r\n123456789\nxyz\n1234"[..];
        let mut buf = Vec::new();
        assert!(matches!(read_line(&mut input, &mut buf, 3), Ok(Line::Data(5))));
        assert_eq!(buf, b"abc");
        assert!(matches!(read_line(&mut input, &mut buf, 3), Ok(Line::Oversized(10))));
        assert!(buf.is_empty());
        assert!(matches!(read_line(&mut input, &mut buf, 3), Ok(Line::Data(4))));
        assert_eq!(buf, b"xyz");
        assert!(matches!(read_line(&mut input, &mut buf, 3), Ok(Line::Oversized(4))));
        assert!(matches!(read_line(&mut input, &mut buf, 3), Ok(Line::End)));
    }
}
