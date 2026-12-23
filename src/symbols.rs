//! Turning a sampled address into a function name.
//!
//! Three places know: an ELF file's own symbol table (or the separate debug
//! file a distribution ships for a stripped one), `/proc/kallsyms` for the
//! kernel, and `/tmp/perf-<pid>.map`, which runtimes that compile as they go
//! — Node with `--perf-basic-prof`, a JVM with an agent, Python with `-X
//! perf` — write for exactly this purpose.
//!
//! Everything read here belongs to the process being looked at, which may
//! not be friendly to whoever is looking: files are opened without blocking,
//! read only if they are regular, and every offset in them is checked.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use crate::audit::open_regular;

/// No symbol table worth reading is bigger; Chromium's is a tenth of it.
const MAX_SECTION: u64 = 1 << 30;
const MAX_MAP_FILE: u64 = 256 << 20;
/// Longer than any name worth showing, and a bound on what is demangled.
const MAX_NAME: usize = 4096;

/// What a sample landed in.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Place {
    /// `None` where the module has no symbols to say.
    pub symbol: Option<String>,
    /// The file's name, `[kernel]`, or `[jit]`.
    pub module: String,
}

/// Address ranges with names, sorted by start.
#[derive(Debug, Default)]
struct Table {
    /// Start, size (0 when unknown), and where the name is in `names`.
    entries: Vec<(u64, u64, u32)>,
    names: Vec<u8>,
}

impl Table {
    fn push(&mut self, start: u64, size: u64, name: &[u8]) {
        let Ok(at) = u32::try_from(self.names.len()) else { return };
        self.names.extend_from_slice(&name[..name.len().min(MAX_NAME)]);
        self.names.push(0);
        self.entries.push((start, size, at));
    }

    fn sort(&mut self) {
        // Of two names for one address, the sized one, which bounds itself.
        self.entries.sort_by_key(|(start, size, _)| (*start, std::cmp::Reverse(*size)));
        self.entries.dedup_by_key(|(start, _, _)| *start);
    }

    fn find(&self, addr: u64) -> Option<String> {
        let (_, _, name) = self.entry(addr)?;
        let bytes = self.names.get(name as usize..)?;
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len()).min(MAX_NAME);
        Some(demangle(&String::from_utf8_lossy(&bytes[..end])))
    }

    fn entry(&self, addr: u64) -> Option<(u64, u64, u32)> {
        let after = self.entries.partition_point(|(start, _, _)| *start <= addr);
        let (start, size, name) = *self.entries.get(after.checked_sub(1)?)?;
        // Past the end of a function is not in it. One with no size — hand
        // written assembly, all of the kernel — runs to the next.
        if size > 0 && addr - start >= size {
            return None;
        }
        Some((start, size, name))
    }
}

/// A name as it was written in the source, safe to print.
pub fn demangle(name: &str) -> String {
    let readable = match rustc_demangle::try_demangle(name) {
        Ok(d) => format!("{d:#}"),
        Err(_) => cpp(name).unwrap_or_else(|| name.to_string()),
    };
    readable.replace(|c: char| c.is_control(), "?")
}

fn cpp(name: &str) -> Option<String> {
    if !name.starts_with("_Z") {
        return None;
    }
    let options = cpp_demangle::DemangleOptions::new().no_params().no_return_type();
    cpp_demangle::Symbol::new(name).ok()?.demangle_with_options(&options).ok()
}

/// An ELF file's functions, and how file offsets become its addresses.
#[derive(Debug, Default)]
struct Elf {
    /// Offset, address and length of each loaded segment.
    segments: Vec<(u64, u64, u64)>,
    table: Table,
    /// The file itself, to look at the code in it.
    code: Option<File>,
}

/// Longest function whose code is read to find where it links its frame.
const MAX_FUNCTION: u64 = 64 << 10;

/// Whether this code links a stack frame, by the instructions compilers do it
/// with. `None` on processors not known here.
fn links_a_frame(code: &[u8], arch: &str) -> Option<bool> {
    match arch {
        // `mov %rsp,%rbp` in either encoding, or what Go did for years:
        // `mov %rbp,N(%rsp); lea N(%rsp),%rbp`.
        "x86_64" => Some(
            code.windows(3).any(|w| w == [0x48, 0x89, 0xe5] || w == [0x48, 0x8b, 0xec])
                || code.windows(10).any(|w| {
                    w[..4] == [0x48, 0x89, 0x6c, 0x24] && w[5..9] == [0x48, 0x8d, 0x6c, 0x24]
                }),
        ),
        // `stp x29, x30, [sp, ...]`.
        "aarch64" => Some(
            code.as_chunks::<4>().0.iter().any(|i| i[0] == 0xfd && i[1] == 0x7b && i[3] == 0xa9),
        ),
        _ => None,
    }
}

struct Section {
    kind: u32,
    offset: u64,
    size: u64,
    link: u32,
    entry: u64,
}

/// A little-endian field at `at`, `len` bytes long.
fn field(buf: &[u8], at: usize, len: usize) -> Option<u64> {
    let bytes = buf.get(at..at.checked_add(len)?)?;
    Some(bytes.iter().rev().fold(0, |v, b| v << 8 | u64::from(*b)))
}

fn read_range(file: &File, len: u64, offset: u64, size: u64) -> Option<Vec<u8>> {
    if size > MAX_SECTION || offset.checked_add(size)? > len {
        return None;
    }
    let mut buf = vec![0; size as usize];
    file.read_exact_at(&mut buf, offset).ok()?;
    Some(buf)
}

impl Elf {
    /// `debug_roots` are the filesystem roots to look for a separate debug
    /// file under, if this one has been stripped.
    fn read(file: &File, debug_roots: &[PathBuf]) -> Option<Elf> {
        let len = file.metadata().ok()?.len();
        let head = read_range(file, len, 0, 64.min(len))?;
        // Little-endian ELF, 64 or 32 bit.
        if head.get(..4)? != b"\x7fELF" || head.get(5) != Some(&1) {
            return None;
        }
        let wide = *head.get(4)? == 2;
        let (phoff, shoff, sizes) = match wide {
            true => (field(&head, 32, 8)?, field(&head, 40, 8)?, 54),
            false => (field(&head, 28, 4)?, field(&head, 32, 4)?, 42),
        };
        let phentsize = field(&head, sizes, 2)?;
        let phnum = field(&head, sizes + 2, 2)?;
        let shentsize = field(&head, sizes + 4, 2)?;
        let shnum = field(&head, sizes + 6, 2)?;

        let mut elf = Elf::default();
        let headers = read_range(file, len, phoff, phentsize * phnum)?;
        for h in headers.chunks_exact(phentsize.max(1) as usize) {
            if field(h, 0, 4)? != 1 {
                continue;
            }
            elf.segments.push(match wide {
                true => (field(h, 8, 8)?, field(h, 16, 8)?, field(h, 32, 8)?),
                false => (field(h, 4, 4)?, field(h, 8, 4)?, field(h, 16, 4)?),
            });
        }

        let headers = read_range(file, len, shoff, shentsize * shnum).unwrap_or_default();
        let sections: Vec<Section> = headers
            .chunks_exact(shentsize.max(1) as usize)
            .filter_map(|h| {
                Some(match wide {
                    true => Section {
                        kind: field(h, 4, 4)? as u32,
                        offset: field(h, 24, 8)?,
                        size: field(h, 32, 8)?,
                        link: field(h, 40, 4)? as u32,
                        entry: field(h, 56, 8)?,
                    },
                    false => Section {
                        kind: field(h, 4, 4)? as u32,
                        offset: field(h, 16, 4)?,
                        size: field(h, 20, 4)?,
                        link: field(h, 24, 4)? as u32,
                        entry: field(h, 36, 4)?,
                    },
                })
            })
            .collect();

        const SYMTAB: u32 = 2;
        const NOTE: u32 = 7;
        const DYNSYM: u32 = 11;
        elf.load_symbols(file, len, &sections, SYMTAB, wide);
        if elf.table.entries.is_empty() {
            let id = sections
                .iter()
                .filter(|s| s.kind == NOTE)
                .find_map(|s| build_id(&read_range(file, len, s.offset, s.size.min(4096))?));
            for root in debug_roots {
                let Some(id) = &id else { break };
                // The debug file has no build id worth following further.
                if let Some(debug) =
                    open_regular(&root.join(debug_path(id))).and_then(|f| Elf::read(&f, &[]))
                    && !debug.table.entries.is_empty()
                {
                    elf.table = debug.table;
                    break;
                }
            }
        }
        if elf.table.entries.is_empty() {
            elf.load_symbols(file, len, &sections, DYNSYM, wide);
        }
        elf.table.sort();
        elf.code = file.try_clone().ok();
        Some(elf)
    }

    fn load_symbols(
        &mut self,
        file: &File,
        len: u64,
        sections: &[Section],
        kind: u32,
        wide: bool,
    ) -> Option<()> {
        let symbols = sections.iter().find(|s| s.kind == kind)?;
        let strings = sections.get(symbols.link as usize)?;
        let names = read_range(file, len, strings.offset, strings.size)?;
        let data = read_range(file, len, symbols.offset, symbols.size)?;
        for sym in data.chunks_exact(symbols.entry.max(16) as usize) {
            let (info, index, value, size) = match wide {
                true => (4, 6, field(sym, 8, 8)?, field(sym, 16, 8)?),
                false => (12, 14, field(sym, 4, 4)?, field(sym, 8, 4)?),
            };
            // Functions, and functions chosen at load time, defined here.
            let is_code = matches!(field(sym, info, 1)? & 0xf, 2 | 10);
            if !is_code || field(sym, index, 2)? == 0 || value == 0 {
                continue;
            }
            let Some(name) = names.get(field(sym, 0, 4)? as usize..) else { continue };
            let end = name.iter().take(MAX_NAME).position(|b| *b == 0).unwrap_or(0);
            if end > 0 {
                self.table.push(value, size, &name[..end]);
            }
        }
        Some(())
    }

    fn find(&self, offset: u64) -> Option<String> {
        self.table.find(self.address(offset)?)
    }

    fn address(&self, offset: u64) -> Option<u64> {
        let (at, addr, _) =
            self.segments.iter().find(|(at, _, len)| offset >= *at && offset - at < *len)?;
        (offset - at).checked_add(*addr)
    }

    fn links_a_frame(&self, offset: u64, innermost: bool) -> Option<bool> {
        let here = self.address(offset)?;
        let (start, size, _) = self.table.entry(here)?;
        let (at, addr, len) =
            self.segments.iter().find(|(_, a, len)| start >= *a && start - a < *len)?;
        let into = start - addr;
        // The innermost has linked its frame only if it has come that far:
        // compilers put it off until a path that needs one. Anything further
        // out has made a call, and is on such a path.
        let most = match innermost {
            true => here - start,
            false if size > 0 => size,
            false => here - start + 1,
        };
        let most = most.min(MAX_FUNCTION);
        let mut code = vec![0; most.min(len - into) as usize];
        self.code.as_ref()?.read_exact_at(&mut code, at.checked_add(into)?).ok()?;
        links_a_frame(&code, std::env::consts::ARCH)
    }
}

/// The GNU build id in a note section.
fn build_id(mut notes: &[u8]) -> Option<Vec<u8>> {
    loop {
        let name = field(notes, 0, 4)? as usize;
        let desc = field(notes, 4, 4)? as usize;
        let kind = field(notes, 8, 4)?;
        let at = 12 + name.checked_next_multiple_of(4)?;
        let id = notes.get(at..at.checked_add(desc)?)?;
        if kind == 3 && notes.get(12..16) == Some(b"GNU\0") && id.len() > 2 {
            return Some(id.to_vec());
        }
        notes = notes.get(at + desc.checked_next_multiple_of(4)?..)?;
    }
}

/// Where distributions put the debug file for a build id, relative to `/`.
fn debug_path(id: &[u8]) -> PathBuf {
    let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
    PathBuf::from(format!("usr/lib/debug/.build-id/{}/{}.debug", &hex[..2], &hex[2..]))
}

/// An executable mapping from `/proc/<pid>/maps`.
#[derive(Debug, Clone, PartialEq)]
struct Mapping {
    start: u64,
    end: u64,
    offset: u64,
    path: String,
}

fn parse_maps(maps: &str) -> Vec<Mapping> {
    maps.lines()
        .filter_map(|line| {
            // The path is last and may hold spaces, so it is not split.
            let mut fields = line.splitn(6, ' ');
            let (start, end) = fields.next()?.split_once('-')?;
            if fields.next()?.as_bytes().get(2) != Some(&b'x') {
                return None;
            }
            let hex = |s: &str| u64::from_str_radix(s, 16).ok();
            Some(Mapping {
                start: hex(start)?,
                end: hex(end)?,
                offset: hex(fields.next()?)?,
                path: fields.nth(2).unwrap_or("").trim_start().to_string(),
            })
        })
        .collect()
}

/// `start size name` lines, all but the name in hex.
fn parse_perf_map(text: &str) -> Table {
    let mut table = Table::default();
    for line in text.lines() {
        let mut fields = line.splitn(3, ' ');
        let mut hex = || u64::from_str_radix(fields.next()?.trim_start_matches("0x"), 16).ok();
        let (Some(start), Some(size)) = (hex(), hex()) else { continue };
        if let Some(name) = fields.next() {
            table.push(start, size, name.as_bytes());
        }
    }
    table.sort();
    table
}

/// Functions from `/proc/kallsyms`; empty when the kernel hides addresses,
/// which it does by printing every one as zero.
fn parse_kallsyms(text: &str) -> Table {
    let mut table = Table::default();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(addr), Some(kind), Some(name)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if !matches!(kind, "t" | "T" | "w" | "W") {
            continue;
        }
        if let Some(addr) = u64::from_str_radix(addr, 16).ok().filter(|a| *a > 0) {
            table.push(addr, 0, name.as_bytes());
        }
    }
    table.sort();
    table
}

/// Files held open for one process; far more than most map, and well inside
/// the usual limit of 1024.
const MAX_OPENED: usize = 400;

/// Names addresses in one process, reading each file once and only if a
/// sample landed in it.
pub struct Resolver {
    pid: u32,
    maps: Vec<Mapping>,
    files: HashMap<String, Option<Elf>>,
    /// Held from the start, because the process may be gone by the time its
    /// samples are looked up, and `/proc/<pid>/root` with it.
    opened: HashMap<String, File>,
    jit: Option<Table>,
    kernel: Option<Table>,
}

impl Resolver {
    pub fn new(pid: u32) -> Resolver {
        let mut r = Resolver {
            pid,
            maps: Vec::new(),
            files: HashMap::new(),
            opened: HashMap::new(),
            jit: None,
            kernel: None,
        };
        r.reread_maps();
        r
    }

    /// Take in what has been mapped since. Newest first, so a library loaded
    /// where another used to be is the one found; those of a process that
    /// has exited stay as they were.
    pub fn reread_maps(&mut self) {
        let maps = std::fs::read(format!("/proc/{}/maps", self.pid)).unwrap_or_default();
        let mut maps = parse_maps(&String::from_utf8_lossy(&maps));
        for m in &maps {
            if self.opened.len() < MAX_OPENED
                && m.path.starts_with('/')
                && !self.opened.contains_key(&m.path)
                && !self.files.contains_key(&m.path)
                && let Some(file) = self.open(m)
            {
                self.opened.insert(m.path.clone(), file);
            }
        }
        self.maps.retain(|m| !maps.contains(m));
        maps.append(&mut self.maps);
        self.maps = maps;
    }

    fn open(&self, m: &Mapping) -> Option<File> {
        let proc = PathBuf::from(format!("/proc/{}", self.pid));
        // Through the process's own root, so a container's libc is the one
        // read. A file replaced since — an upgrade — is only reachable by
        // the mapping itself.
        open_regular(&match m.path.ends_with(" (deleted)") {
            true => proc.join(format!("map_files/{:x}-{:x}", m.start, m.end)),
            false => proc.join("root").join(m.path.trim_start_matches('/')),
        })
    }

    pub fn user(&mut self, addr: u64) -> Place {
        let jit = |symbol| Place { symbol, module: "[jit]".into() };
        let Some(m) = self.maps.iter().find(|m| (m.start..m.end).contains(&addr)).cloned() else {
            return jit(self.jit_symbol(addr));
        };
        // Code with no file behind it was generated by the program itself.
        // Shared anonymous memory is shown under these names, which are not
        // files either.
        const NO_FILE: [&str; 3] = ["/memfd:", "/dev/zero", "/SYSV"];
        if !m.path.starts_with('/') || NO_FILE.iter().any(|p| m.path.starts_with(p)) {
            return match m.path.starts_with('[') && !m.path.starts_with("[anon") {
                true => Place { symbol: None, module: m.path },
                false => jit(self.jit_symbol(addr)),
            };
        }
        let roots = [PathBuf::from(format!("/proc/{}/root", self.pid)), PathBuf::from("/")];
        let opened = &mut self.opened;
        let elf = self
            .files
            .entry(m.path.clone())
            .or_insert_with(|| Elf::read(&opened.remove(&m.path)?, &roots));
        let symbol = elf.as_ref().and_then(|e| e.find(addr - m.start + m.offset));
        let name = m.path.trim_end_matches(" (deleted)").rsplit('/').next().unwrap_or("");
        Place { symbol, module: name.replace(|c: char| c.is_control(), "?") }
    }

    /// Whether the function at `addr` had linked its stack frame, `innermost`
    /// being the one that was running rather than one waiting for a call to
    /// return. One that had not hides its caller from whoever follows the
    /// frames. `None` where that
    /// cannot be told: no name says where the function starts, or its code is
    /// in no file. Asked after `user`, which reads the file.
    pub fn links_a_frame(&self, addr: u64, innermost: bool) -> Option<bool> {
        let m = self.maps.iter().find(|m| (m.start..m.end).contains(&addr))?;
        self.files.get(&m.path)?.as_ref()?.links_a_frame(addr - m.start + m.offset, innermost)
    }

    pub fn kernel(&mut self, addr: u64) -> Place {
        let table = self.kernel.get_or_insert_with(|| {
            parse_kallsyms(&std::fs::read_to_string("/proc/kallsyms").unwrap_or_default())
        });
        Place { symbol: table.find(addr), module: "[kernel]".into() }
    }

    fn jit_symbol(&mut self, addr: u64) -> Option<String> {
        let pid = self.pid;
        self.jit.get_or_insert_with(|| read_perf_map(pid).unwrap_or_default()).find(addr)
    }
}

fn read_perf_map(pid: u32) -> Option<Table> {
    // In a container the process names the file after the pid it knows.
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    let own = status
        .lines()
        .find_map(|l| l.strip_prefix("NSpid:"))
        .and_then(|l| l.split_whitespace().last()?.parse().ok())
        .unwrap_or(pid);
    let path = PathBuf::from(format!("/proc/{pid}/root/tmp/perf-{own}.map"));
    let mut bytes = Vec::new();
    open_regular(&path)?.take(MAX_MAP_FILE).read_to_end(&mut bytes).ok()?;
    Some(parse_perf_map(&String::from_utf8_lossy(&bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_that_links_no_frame_is_known_by_its_code() {
        let framed = [0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, 0xc3];
        let bare = [0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x85, 0xff, 0xc3];
        // rbp saved to be used for something else is not a frame, and neither
        // is pointing it at a local.
        let saved = [0x55, 0x48, 0x89, 0xfd, 0x48, 0x8d, 0x6c, 0x24, 0x10, 0x5d, 0xc3];
        let go = [0x48, 0x89, 0x6c, 0x24, 0x10, 0x48, 0x8d, 0x6c, 0x24, 0x10];
        assert_eq!(links_a_frame(&go, "x86_64"), Some(true));
        assert_eq!(links_a_frame(&framed, "x86_64"), Some(true));
        assert_eq!(links_a_frame(&bare, "x86_64"), Some(false));
        assert_eq!(links_a_frame(&saved, "x86_64"), Some(false));
        let arm = [0x3f, 0x23, 0x03, 0xd5, 0xfd, 0x7b, 0xbe, 0xa9];
        assert_eq!(links_a_frame(&arm, "aarch64"), Some(true));
        assert_eq!(links_a_frame(&arm[..4], "aarch64"), Some(false));
        assert_eq!(links_a_frame(&framed, "riscv64"), None);
    }

    #[test]
    fn a_symbol_covers_its_own_bytes_and_no_more() {
        let mut t = Table::default();
        t.push(0x200, 0, b"asm");
        t.push(0x100, 0x10, b"main");
        t.push(0x100, 0, b"alias");
        t.sort();
        assert_eq!(t.find(0x10f).as_deref(), Some("main"));
        assert_eq!(t.find(0x110), None, "a gap belongs to nobody");
        assert_eq!(t.find(0x2ff).as_deref(), Some("asm"));
        assert_eq!(t.find(0xff), None);
    }

    #[test]
    fn names_are_shown_as_written_and_cannot_drive_the_terminal() {
        assert_eq!(
            demangle("_ZN4core3fmt9Formatter3pad17h0123456789abcdefE"),
            "core::fmt::Formatter::pad"
        );
        assert_eq!(demangle("_ZN3foo3barEi"), "foo::bar");
        assert_eq!(demangle("malloc"), "malloc");
        assert_eq!(demangle("_Znonsense"), "_Znonsense");
        assert_eq!(demangle("a\u{1b}[2Jb"), "a?[2Jb");
    }

    #[test]
    fn only_executable_mappings_are_kept_and_paths_may_hold_spaces() {
        let maps = parse_maps(
            "55d0c000-55d0d000 r--p 00000000 08:01 42                         /usr/bin/x\n\
             55d0d000-55d0f000 r-xp 00001000 08:01 42                         /opt/my app/x (deleted)\n\
             7f000000-7f001000 rwxp 00000000 00:00 0 \n\
             7fff0000-7fff2000 r-xp 00000000 00:00 0                          [vdso]\n",
        );
        let got: Vec<_> = maps.iter().map(|m| (m.start, m.offset, m.path.as_str())).collect();
        assert_eq!(
            got,
            [
                (0x55d0d000, 0x1000, "/opt/my app/x (deleted)"),
                (0x7f000000, 0, ""),
                (0x7fff0000, 0, "[vdso]")
            ]
        );
    }

    #[test]
    fn a_jit_map_and_kallsyms_are_read_and_a_hidden_kernel_is_empty() {
        let jit = parse_perf_map("1000 20 LazyCompile:*hot /app/x.js:3\nbad\n0x2000 8 y\n");
        assert_eq!(jit.find(0x101f).as_deref(), Some("LazyCompile:*hot /app/x.js:3"));
        assert_eq!(jit.find(0x2001).as_deref(), Some("y"));
        let k = parse_kallsyms(
            "ffffffff81000000 T _text\nffffffff81000100 t do_idle\nffffffff81000180 D data\n",
        );
        assert_eq!(k.find(0xffffffff81000190).as_deref(), Some("do_idle"));
        assert!(parse_kallsyms("0000000000000000 T _text\n").entries.is_empty());
    }

    #[test]
    fn a_function_in_this_very_process_resolves_by_its_address() {
        let addr = demangle as fn(&str) -> String as usize as u64;
        let place = Resolver::new(std::process::id()).user(addr);
        assert_eq!(place.symbol.as_deref(), Some("crabmon::symbols::demangle"), "{place:?}");
        let libc = Resolver::new(std::process::id()).user(libc::getpid as *const () as u64);
        assert!(libc.symbol.is_some_and(|s| s.contains("getpid")));
    }

    /// Found on a real host: shared anonymous memory is `/dev/zero (deleted)`
    /// in the maps, and code generated into it was put down to "zero".
    #[test]
    fn code_in_shared_anonymous_memory_was_generated() {
        // SAFETY: a fresh mapping that nothing else refers to.
        let at = unsafe {
            let flags = libc::MAP_SHARED | libc::MAP_ANONYMOUS;
            libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ, flags, -1, 0)
        };
        assert_ne!(at, libc::MAP_FAILED);
        let place = Resolver::new(std::process::id()).user(at as u64);
        assert_eq!((place.module.as_str(), place.symbol), ("[jit]", None));
    }

    /// Every prefix, and every byte damaged in turn, of a real file's
    /// headers: wrong answers are fine, a panic is not.
    #[test]
    fn a_damaged_file_is_refused_without_a_panic() {
        let path = std::env::temp_dir().join(format!("crabmon-elf-{}", std::process::id()));
        // A 64-byte header, one program header and two sections.
        let mut elf = vec![0u8; 400];
        elf[..6].copy_from_slice(b"\x7fELF\x02\x01");
        for (at, v) in [(32, 64u8), (40, 120), (54, 56), (56, 1), (58, 64), (60, 2)] {
            elf[at] = v;
        }
        (elf[64], elf[124], elf[144], elf[152], elf[176]) = (1, 2, 200, 100, 24);
        for i in 0..elf.len() {
            std::fs::write(&path, &elf[..i]).unwrap();
            let _ = open_regular(&path).and_then(|f| Elf::read(&f, &[]));
        }
        for i in 0..elf.len() {
            let was = std::mem::replace(&mut elf[i], 0xff);
            std::fs::write(&path, &elf).unwrap();
            let _ = open_regular(&path).and_then(|f| Elf::read(&f, &[]));
            elf[i] = was;
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_debug_file_is_found_by_build_id() {
        let mut note = vec![4, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0];
        note.extend(b"GNU\0\xab\xcd\xef\0");
        let id = build_id(&note).unwrap();
        assert_eq!(debug_path(&id), std::path::Path::new("usr/lib/debug/.build-id/ab/cdef.debug"));
        assert_eq!(build_id(&note[..14]), None);
    }
}
