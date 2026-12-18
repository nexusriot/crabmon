//! Where a process is waiting inside the kernel: its wait channel, the system
//! call it is blocked in, and the kernel stack under that call.
//!
//! A process in `D` state is the classic incident question, and the rest of
//! the dashboard can only say *that* it is stuck. WAIT% says it has been
//! blocked on disk for 90% of the last second; this says it is blocked in
//! `read` on fd 7, which is `/mnt/nfs/data.db`, under `nfs_wait_bit_killable`
//! — the difference between "the disk is slow" and "the NFS server is gone".
//!
//! Read once, when the detail pane opens, like the sockets and open files.
//! Every file here is cheap, but there is one per thread, and a pane that
//! shows one process has no business reading them for two thousand.
//!
//! What each file needs, because the pane says which one was missing:
//!
//! - `wchan` — ptrace read access (your own processes, or root). Otherwise
//!   the kernel prints `0`, which is indistinguishable from "not sleeping", so
//!   access is checked separately rather than trusting the `0`.
//! - `syscall` — ptrace *attach* access, which `kernel.yama.ptrace_scope = 1`
//!   (the Ubuntu and Fedora default) denies for anything not a descendant. In
//!   practice, root.
//! - `stack` — `CAP_SYS_ADMIN`, and a kernel built with `CONFIG_STACKTRACE`.

use std::path::Path;

/// Threads inspected for the per-thread summary before giving up. Bounds the
/// cost of opening the pane on a JVM with ten thousand threads.
pub const MAX_THREADS: usize = 4096;

/// Kernel stack frames kept. Real stacks are 5–20 deep; this only stops a
/// corrupted or adversarial file from filling the pane.
pub const MAX_FRAMES: usize = 64;

/// What the kernel says about one process's wait.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KernelWait {
    /// Whether we may read the process's wait channel. Without it the kernel
    /// prints `0` for every thread, which would read as "nothing is waiting".
    pub readable: bool,
    /// The thread the syscall and stack below belong to: the first thread in
    /// uninterruptible sleep if there is one, otherwise the main thread. A
    /// server whose main thread sits in `epoll_wait` while a worker is wedged
    /// in `D` state would otherwise show the one thread that is fine.
    pub tid: u32,
    /// That thread's state letter, as `/proc/<pid>/task/<tid>/stat` gives it.
    pub state: Option<char>,
    /// That thread's wait channel: the kernel function it is asleep in, or
    /// `None` when it is not asleep in the kernel.
    pub wchan: Option<String>,
    pub syscall: Syscall,
    pub stack: Stack,
    /// What every thread is waiting in, most common first: `("futex_wait_queue",
    /// 38)`. Threads not asleep in the kernel are counted as `running`.
    pub threads: Vec<(String, usize)>,
    /// Threads in the process, which may exceed what was inspected.
    pub thread_total: usize,
    /// A kernel thread (`PF_KTHREAD`): it has no user space, so it is never
    /// in a system call, and its `syscall` file is a row of zeros that would
    /// otherwise read as `read` on fd 0.
    pub kernel_thread: bool,
}

/// The system call a thread is in, from `/proc/<pid>/task/<tid>/syscall`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Syscall {
    /// Not readable: no ptrace attach access, or the thread is gone.
    #[default]
    Unknown,
    /// On a CPU; the kernel will not report a call it is still executing.
    Running,
    /// Blocked in the kernel but not in a system call — a page fault, most
    /// often, which is itself the answer for a process thrashing swap.
    NotInSyscall,
    /// In a system call. `fd` is its first argument when that argument is a
    /// descriptor, so the pane can say which file it is blocked on.
    In { nr: i64, name: Option<&'static str>, fd: Option<u64> },
}

/// The kernel stack of a thread, from `/proc/<pid>/task/<tid>/stack`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Stack {
    /// The kernel has no stack file (no `CONFIG_STACKTRACE`), or the thread
    /// is gone.
    #[default]
    Unavailable,
    /// The file is there and refuses us: it needs `CAP_SYS_ADMIN`.
    NeedsRoot,
    /// Innermost frame first, as the kernel lists them, offsets removed.
    Frames(Vec<String>),
}

impl Stack {
    pub fn frames(&self) -> &[String] {
        match self {
            Stack::Frames(f) => f,
            _ => &[],
        }
    }
}

impl KernelWait {
    /// The "Wchan" line.
    pub fn wchan_text(&self) -> String {
        // A zombie has nothing left to wait in: it has exited, and only its
        // entry in the process table remains until its parent reaps it.
        if self.is_zombie() {
            return "- (exited; waiting for its parent to reap it)".into();
        }
        if !self.readable {
            return "not readable".into();
        }
        let tid = self.tid_note();
        match &self.wchan {
            Some(w) => format!("{w}{tid}"),
            None => format!("- (not asleep in the kernel){tid}"),
        }
    }

    /// The "Syscall" line. `fd_target` resolves a descriptor to what it points
    /// at, from the open-files list the pane already read.
    pub fn syscall_text(&self, fd_target: impl Fn(u64) -> Option<String>) -> String {
        let tid = self.tid_note();
        if self.is_zombie() {
            return "- (exited)".into();
        }
        if self.kernel_thread {
            return "- (kernel thread: no system calls)".into();
        }
        match &self.syscall {
            Syscall::Unknown if self.readable => {
                "not readable (needs root, or kernel.yama.ptrace_scope=0)".into()
            }
            Syscall::Unknown => "not readable".into(),
            Syscall::Running => format!("running{tid}"),
            Syscall::NotInSyscall => format!("in the kernel, not in a syscall (page fault?){tid}"),
            Syscall::In { nr, name, fd } => {
                let call = match name {
                    Some(n) => n.to_string(),
                    None => format!("syscall {nr}"),
                };
                let on = match fd {
                    Some(fd) => match fd_target(*fd) {
                        Some(t) => format!(" on fd {fd} → {t}"),
                        None => format!(" on fd {fd}"),
                    },
                    None => String::new(),
                };
                format!("{call}{on}{tid}")
            }
        }
    }

    /// The "Thr waits" line: `38 futex_wait_queue · 2 ep_poll · 1 running`.
    pub fn threads_text(&self, width: usize) -> String {
        if !self.readable || self.threads.is_empty() {
            return "-".into();
        }
        let mut out = String::new();
        for (i, (what, n)) in self.threads.iter().enumerate() {
            let part = format!("{n} {what}");
            let sep = if out.is_empty() { "" } else { " · " };
            let rest = self.threads.len() - i;
            // Leave room to say how many kinds were cut, rather than letting
            // the cell truncate mid-word and hide that anything was.
            let more = format!(" · +{rest} more");
            if !out.is_empty() && out.len() + sep.len() + part.len() + more.len() > width {
                out.push_str(&more);
                break;
            }
            out.push_str(sep);
            out.push_str(&part);
        }
        let inspected: usize = self.threads.iter().map(|(_, n)| n).sum();
        if self.thread_total > inspected {
            out.push_str(&format!(" (first {inspected} of {})", self.thread_total));
        }
        out
    }

    /// The "Kstack" line, which says why the frames below are missing.
    pub fn stack_text(&self) -> String {
        match &self.stack {
            Stack::Unavailable => "not available in this kernel".into(),
            Stack::NeedsRoot => "needs root".into(),
            Stack::Frames(f) if f.is_empty() => "-".into(),
            Stack::Frames(f) => format!("{} frames, listed below{}", f.len(), self.tid_note()),
        }
    }

    fn is_zombie(&self) -> bool {
        matches!(self.state, Some('Z' | 'X'))
    }

    fn tid_note(&self) -> String {
        match self.state {
            // Which thread, only when it is not the obvious one.
            Some(s) if self.tid != 0 && self.thread_total > 1 => {
                format!("  (tid {} · {s})", self.tid)
            }
            _ => String::new(),
        }
    }
}

/// Read what the kernel says about `pid`. `None` off Linux, where none of
/// these files exist.
pub fn read(pid: u32) -> Option<KernelWait> {
    #[cfg(target_os = "linux")]
    {
        Some(read_at(Path::new("/proc"), pid))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// [`read`] against any `/proc`-shaped tree, so tests can build one.
pub fn read_at(proc_root: &Path, pid: u32) -> KernelWait {
    let base = proc_root.join(pid.to_string());
    // Listing `fd/` takes the same ptrace read check as `wchan`, and unlike
    // `wchan` it fails rather than printing a plausible `0` when refused.
    // Opening it is enough. `environ` was used first and is wrong: a kernel
    // thread has no memory map, so its `environ` refuses even root, and
    // every kernel thread read as unreadable.
    let readable = std::fs::read_dir(base.join("fd")).is_ok();
    let kernel_thread = std::fs::read_to_string(base.join("stat"))
        .ok()
        .and_then(|s| parse_flags(&s))
        .is_some_and(|f| f & PF_KTHREAD != 0);

    let mut tids: Vec<u32> = std::fs::read_dir(base.join("task"))
        .map(|d| d.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect())
        .unwrap_or_default();
    tids.sort_unstable();
    let thread_total = tids.len();
    if tids.is_empty() {
        tids.push(pid);
    }

    let mut threads: Vec<(String, usize)> = Vec::new();
    let mut stuck: Option<(u32, char, Option<String>)> = None;
    let mut main: Option<(char, Option<String>)> = None;
    for &tid in tids.iter().take(MAX_THREADS) {
        let dir = task_dir(&base, pid, tid);
        let state = std::fs::read_to_string(dir.join("stat")).ok().and_then(|s| parse_state(&s));
        let wchan = std::fs::read_to_string(dir.join("wchan")).ok().and_then(|s| parse_wchan(&s));
        if readable {
            let label = wchan.clone().unwrap_or_else(|| "running".into());
            match threads.iter_mut().find(|(w, _)| *w == label) {
                Some((_, n)) => *n += 1,
                None => threads.push((label, 1)),
            }
        }
        if tid == pid {
            main = Some((state.unwrap_or('?'), wchan.clone()));
        }
        if stuck.is_none() && state == Some('D') {
            stuck = Some((tid, 'D', wchan));
        }
    }
    // Most common first; ties alphabetically, so the line does not reshuffle
    // between two openings of the same pane.
    threads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let (tid, state, wchan) = match (stuck, main) {
        (Some(s), _) => (s.0, Some(s.1), s.2),
        (None, Some((st, w))) => (pid, Some(st), w),
        (None, None) => (pid, None, None),
    };
    let dir = task_dir(&base, pid, tid);
    let syscall = std::fs::read_to_string(dir.join("syscall"))
        .ok()
        .map(|s| parse_syscall(&s, std::env::consts::ARCH))
        .unwrap_or_default();
    let stack = match std::fs::read_to_string(dir.join("stack")) {
        Ok(s) => Stack::Frames(parse_stack(&s)),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => Stack::NeedsRoot,
        Err(_) => Stack::Unavailable,
    };

    KernelWait {
        readable,
        tid,
        state,
        wchan: if readable { wchan } else { None },
        syscall,
        stack,
        threads,
        thread_total,
        kernel_thread,
    }
}

/// `PF_KTHREAD` in a task's `stat` flags.
pub const PF_KTHREAD: u64 = 0x0020_0000;

/// The flags word from a `stat` line: the seventh field after the command.
pub fn parse_flags(stat: &str) -> Option<u64> {
    stat.get(stat.rfind(')')? + 1..)?.split_whitespace().nth(6)?.parse().ok()
}

/// The main thread's files are the process's own; any other thread's live
/// under `task/`. Falls back to the process directory when there is no
/// `task/` at all.
fn task_dir(base: &Path, pid: u32, tid: u32) -> std::path::PathBuf {
    let t = base.join("task").join(tid.to_string());
    if tid == pid && !t.exists() { base.to_path_buf() } else { t }
}

/// `0`, or an empty file, means not asleep in the kernel.
pub fn parse_wchan(raw: &str) -> Option<String> {
    let w = raw.trim();
    (!w.is_empty() && w != "0").then(|| w.to_string())
}

/// The state letter from a `stat` line. The command name is in parentheses
/// and may itself contain `)` and spaces, so the state is found after the
/// *last* `)`.
pub fn parse_state(stat: &str) -> Option<char> {
    stat.get(stat.rfind(')')? + 1..)?.split_whitespace().next()?.chars().next()
}

/// `/proc/<pid>/syscall`: `running`, `-1 sp pc` when blocked outside a
/// system call, or `nr arg1 … arg6 sp pc` with the arguments in hex.
pub fn parse_syscall(raw: &str, arch: &str) -> Syscall {
    let mut it = raw.split_whitespace();
    let Some(first) = it.next() else { return Syscall::Unknown };
    if first == "running" {
        return Syscall::Running;
    }
    let Ok(nr) = first.parse::<i64>() else { return Syscall::Unknown };
    if nr < 0 {
        return Syscall::NotInSyscall;
    }
    let arg1 = it.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
    let entry = syscall_entry(arch, nr);
    let fd = match entry {
        Some((_, true)) => arg1,
        _ => None,
    };
    Syscall::In { nr, name: entry.map(|(n, _)| n), fd }
}

/// One stack frame line, `[<0>] nfs_wait_bit_killable+0x24/0xa0 [nfs]`,
/// becomes `nfs_wait_bit_killable [nfs]`: the address is zeroed for anyone
/// without `kptr_restrict` access anyway, and the offset means nothing to
/// someone deciding whether the NFS server is down.
pub fn parse_stack(raw: &str) -> Vec<String> {
    raw.lines()
        .filter_map(|line| {
            let line = line.trim();
            let rest = match line.strip_prefix("[<") {
                Some(r) => r.split_once("] ")?.1,
                None => line,
            };
            let (sym, module) = match rest.split_once(" [") {
                Some((s, m)) => (s, Some(m.trim_end_matches(']'))),
                None => (rest, None),
            };
            let name = sym.split('+').next()?.trim();
            // Older kernels end the list with the 0xffffffffffffffff sentinel.
            if name.is_empty() || name.starts_with("0x") {
                return None;
            }
            Some(match module {
                Some(m) => format!("{name} [{m}]"),
                None => name.to_string(),
            })
        })
        .take(MAX_FRAMES)
        .collect()
}

/// A syscall's name, and whether its first argument is a file descriptor.
///
/// Not the whole table: the calls a thread is found *blocked* in, plus the
/// common ones around them. Anything else is shown by number, which is
/// still enough to look up.
fn syscall_entry(arch: &str, nr: i64) -> Option<(&'static str, bool)> {
    let table: &[(i64, &str, bool)] = match arch {
        "x86_64" => X86_64,
        // The asm-generic numbering, which every newer architecture uses.
        "aarch64" | "riscv64" | "loongarch64" => GENERIC,
        _ => return None,
    };
    table.iter().find(|(n, ..)| *n == nr).map(|&(_, name, fd)| (name, fd))
}

#[rustfmt::skip]
const X86_64: &[(i64, &str, bool)] = &[
    (0, "read", true), (1, "write", true), (2, "open", false), (3, "close", true),
    (4, "stat", false), (5, "fstat", true), (7, "poll", false), (8, "lseek", true),
    (9, "mmap", false), (16, "ioctl", true), (17, "pread64", true), (18, "pwrite64", true),
    (19, "readv", true), (20, "writev", true), (23, "select", false), (24, "sched_yield", false),
    (26, "msync", false), (34, "pause", false), (35, "nanosleep", false),
    (40, "sendfile", true), (42, "connect", true), (43, "accept", true), (44, "sendto", true),
    (45, "recvfrom", true), (46, "sendmsg", true), (47, "recvmsg", true), (56, "clone", false),
    (57, "fork", false), (59, "execve", false), (61, "wait4", false), (62, "kill", false),
    (72, "fcntl", true), (73, "flock", true), (74, "fsync", true), (75, "fdatasync", true),
    (76, "truncate", false), (77, "ftruncate", true), (82, "rename", false),
    (83, "mkdir", false), (84, "rmdir", false), (87, "unlink", false),
    (128, "rt_sigtimedwait", false), (130, "rt_sigsuspend", false), (162, "sync", false),
    (165, "mount", false), (166, "umount2", false), (202, "futex", false),
    (217, "getdents64", true), (230, "clock_nanosleep", false), (232, "epoll_wait", true),
    (247, "waitid", false), (257, "openat", false), (262, "newfstatat", false),
    (270, "pselect6", false), (271, "ppoll", false), (275, "splice", true),
    (277, "sync_file_range", true), (281, "epoll_pwait", true), (288, "accept4", true),
    (299, "recvmmsg", true), (306, "syncfs", true), (307, "sendmmsg", true),
    (332, "statx", false), (426, "io_uring_enter", true), (435, "clone3", false),
    (441, "epoll_pwait2", true), (449, "futex_waitv", false),
];

#[rustfmt::skip]
const GENERIC: &[(i64, &str, bool)] = &[
    (22, "epoll_pwait", true), (25, "fcntl", true), (29, "ioctl", true), (32, "flock", true),
    (34, "mkdirat", false), (35, "unlinkat", false), (38, "renameat", false),
    (39, "umount2", false), (40, "mount", false), (45, "truncate", false),
    (46, "ftruncate", true), (56, "openat", false), (57, "close", true),
    (61, "getdents64", true), (62, "lseek", true), (63, "read", true), (64, "write", true),
    (65, "readv", true), (66, "writev", true), (67, "pread64", true), (68, "pwrite64", true),
    (71, "sendfile", true), (72, "pselect6", false), (73, "ppoll", false), (76, "splice", true),
    (79, "newfstatat", false), (80, "fstat", true), (81, "sync", false), (82, "fsync", true),
    (83, "fdatasync", true), (84, "sync_file_range", true), (95, "waitid", false),
    (98, "futex", false), (101, "nanosleep", false), (115, "clock_nanosleep", false),
    (124, "sched_yield", false), (129, "kill", false), (133, "rt_sigsuspend", false),
    (137, "rt_sigtimedwait", false), (202, "accept", true), (203, "connect", true),
    (206, "sendto", true), (207, "recvfrom", true), (211, "sendmsg", true),
    (212, "recvmsg", true), (220, "clone", false), (221, "execve", false), (222, "mmap", false),
    (227, "msync", false), (242, "accept4", true), (243, "recvmmsg", true), (260, "wait4", false),
    (267, "syncfs", true), (269, "sendmmsg", true), (291, "statx", false),
    (426, "io_uring_enter", true), (435, "clone3", false), (441, "epoll_pwait2", true),
    (449, "futex_waitv", false),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_wait_channel_means_not_asleep() {
        assert_eq!(parse_wchan("0"), None);
        assert_eq!(parse_wchan(""), None);
        assert_eq!(parse_wchan("do_wait\n"), Some("do_wait".into()));
    }

    #[test]
    fn the_state_is_read_after_the_last_parenthesis() {
        assert_eq!(parse_state("42 (a) b) c) D 1 42 42"), Some('D'));
        assert_eq!(parse_state("1 (systemd) S 0 1 1"), Some('S'));
        assert_eq!(parse_state("garbage"), None);
    }

    #[test]
    fn a_blocked_read_names_its_descriptor() {
        let s = parse_syscall("0 0x7 0x7ffd 0x1000 0x0 0x0 0x0 0x7ffd 0x7f12", "x86_64");
        assert_eq!(s, Syscall::In { nr: 0, name: Some("read"), fd: Some(7) });
        let s = parse_syscall("63 0x7 0x7ffd 0x1000 0x0 0x0 0x0 0x7ffd 0x7f12", "aarch64");
        assert_eq!(s, Syscall::In { nr: 63, name: Some("read"), fd: Some(7) });
    }

    #[test]
    fn a_futex_has_no_descriptor_and_an_unknown_call_keeps_its_number() {
        let s = parse_syscall("202 0x55d0 0x80 0x0 0x0 0x0 0x0 0x7ffd 0x7f12", "x86_64");
        assert_eq!(s, Syscall::In { nr: 202, name: Some("futex"), fd: None });
        let s = parse_syscall("9999 0x1 0x0 0x0 0x0 0x0 0x0 0x0 0x0", "x86_64");
        assert_eq!(s, Syscall::In { nr: 9999, name: None, fd: None });
        let s = parse_syscall("0 0x3 0 0 0 0 0 0 0", "mips");
        assert_eq!(s, Syscall::In { nr: 0, name: None, fd: None }, "no table, no guess");
    }

    #[test]
    fn running_and_outside_a_syscall_are_their_own_answers() {
        assert_eq!(parse_syscall("running\n", "x86_64"), Syscall::Running);
        assert_eq!(parse_syscall("-1 0x7ffd 0x7f12", "x86_64"), Syscall::NotInSyscall);
        assert_eq!(parse_syscall("", "x86_64"), Syscall::Unknown);
    }

    #[test]
    fn stack_frames_lose_their_addresses_and_offsets_but_keep_their_module() {
        let raw = "[<0>] nfs_wait_bit_killable+0x24/0xa0 [nfs]\n\
                   [<0>] __wait_on_bit+0x31/0x90\n\
                   [<0>] do_syscall_64+0x5b/0x110\n\
                   [<ffffffffffffffff>] 0xffffffffffffffff\n";
        assert_eq!(
            parse_stack(raw),
            vec!["nfs_wait_bit_killable [nfs]", "__wait_on_bit", "do_syscall_64"]
        );
    }

    #[test]
    fn the_syscall_line_resolves_its_descriptor_from_the_open_files() {
        let w = KernelWait {
            readable: true,
            tid: 42,
            state: Some('D'),
            syscall: Syscall::In { nr: 0, name: Some("read"), fd: Some(7) },
            thread_total: 1,
            ..Default::default()
        };
        let text = w.syscall_text(|fd| (fd == 7).then(|| "/mnt/nfs/data.db".into()));
        assert_eq!(text, "read on fd 7 → /mnt/nfs/data.db");
        assert_eq!(w.syscall_text(|_| None), "read on fd 7");
    }

    #[test]
    fn a_refused_wait_channel_is_not_reported_as_not_waiting() {
        let w = KernelWait::default();
        assert_eq!(w.wchan_text(), "not readable");
        assert_eq!(w.threads_text(80), "-");
    }

    #[test]
    fn the_thread_summary_says_what_it_cut() {
        let w = KernelWait {
            readable: true,
            threads: vec![
                ("futex_wait_queue".into(), 38),
                ("ep_poll".into(), 2),
                ("running".into(), 1),
            ],
            thread_total: 41,
            ..Default::default()
        };
        assert_eq!(w.threads_text(200), "38 futex_wait_queue · 2 ep_poll · 1 running");
        let short = w.threads_text(40);
        assert!(short.starts_with("38 futex_wait_queue"), "{short}");
        assert!(short.contains("more"), "{short}");
        let capped = KernelWait { thread_total: 5000, ..w };
        assert!(capped.threads_text(200).contains("first 41 of 5000"));
    }

    /// The thread that is stuck is the one worth showing, not the main
    /// thread idling in `epoll_wait` beside it.
    #[test]
    fn a_thread_in_uninterruptible_sleep_is_the_one_inspected() {
        let root = std::env::temp_dir().join(format!("crabmon-kstack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pid = 100;
        let base = root.join(pid.to_string());
        let thread = |tid: u32, state: char, wchan: &str, syscall: &str| {
            let d = base.join("task").join(tid.to_string());
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("stat"), format!("{tid} (srv) {state} 1 1 1")).unwrap();
            std::fs::write(d.join("wchan"), wchan).unwrap();
            std::fs::write(d.join("syscall"), syscall).unwrap();
        };
        thread(100, 'S', "ep_poll", "232 0x4 0x0 0x0 0x0 0x0 0x0 0x0 0x0");
        thread(101, 'S', "futex_wait_queue", "202 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0");
        thread(102, 'D', "rpc_wait_bit_killable", "0 0x9 0x0 0x0 0x0 0x0 0x0 0x0 0x0");
        thread(103, 'S', "futex_wait_queue", "202 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0");
        std::fs::create_dir_all(base.join("fd")).unwrap();
        std::fs::write(
            base.join("task/102/stack"),
            "[<0>] rpc_wait_bit_killable+0x1e/0xa0 [sunrpc]\n",
        )
        .unwrap();

        let w = read_at(&root, pid);
        let _ = std::fs::remove_dir_all(&root);
        assert!(w.readable);
        assert_eq!(w.tid, 102);
        assert_eq!(w.state, Some('D'));
        assert_eq!(w.wchan.as_deref(), Some("rpc_wait_bit_killable"));
        assert_eq!(w.thread_total, 4);
        assert_eq!(w.threads[0], ("futex_wait_queue".into(), 2));
        assert_eq!(w.stack, Stack::Frames(vec!["rpc_wait_bit_killable [sunrpc]".into()]));
        if std::env::consts::ARCH == "x86_64" {
            assert_eq!(w.syscall, Syscall::In { nr: 0, name: Some("read"), fd: Some(9) });
        }
        assert!(w.wchan_text().contains("tid 102"), "{}", w.wchan_text());
    }

    /// Found on a real host: kthreadd read as "not readable" with syscall
    /// "read on fd 0", from a probe that refuses kernel threads and a
    /// `syscall` file of zeros.
    #[test]
    fn a_kernel_thread_is_readable_and_never_in_a_system_call() {
        let stat = "2 (kthreadd) S 0 0 0 0 -1 2129984 0 0 0 0 0 100 0 0 20 0 1 0 13";
        assert_eq!(parse_flags(stat), Some(2_129_984));
        assert!(parse_flags(stat).unwrap() & PF_KTHREAD != 0);
        assert!(parse_flags("1 (systemd) S 0 1 1 0 -1 4194560 0").unwrap() & PF_KTHREAD == 0);
        let w = KernelWait {
            readable: true,
            state: Some('S'),
            wchan: Some("kthreadd".into()),
            syscall: parse_syscall("0 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0", "x86_64"),
            kernel_thread: true,
            thread_total: 1,
            ..Default::default()
        };
        assert_eq!(w.wchan_text(), "kthreadd");
        assert!(w.syscall_text(|_| None).contains("kernel thread"), "{}", w.syscall_text(|_| None));
    }

    /// Also found on a real host: a zombie read as "not readable" and "not
    /// in a syscall (page fault?)", both wrong for a process that has exited.
    #[test]
    fn a_zombie_says_it_has_exited() {
        let w = KernelWait {
            readable: false,
            state: Some('Z'),
            syscall: Syscall::NotInSyscall,
            thread_total: 1,
            ..Default::default()
        };
        assert!(w.wchan_text().contains("exited"), "{}", w.wchan_text());
        assert!(!w.syscall_text(|_| None).contains("page fault"));
    }

    /// Reading our own process must not panic, whatever the platform does.
    #[test]
    fn reading_this_process_is_safe() {
        let me = std::process::id();
        let w = read(me);
        #[cfg(target_os = "linux")]
        {
            let w = w.expect("Linux has these files");
            assert!(w.readable, "a process may read its own wait channel");
            assert!(w.thread_total >= 1);
        }
        let _ = w;
    }
}
