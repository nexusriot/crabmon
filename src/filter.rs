//! The process filter language.
//!
//! Whitespace-separated terms, all ANDed, each optionally negated with `!`.
//! A bare `|` between terms is OR, which binds looser than the implicit AND,
//! so `a b | c` is `(a AND b) OR c`. Parentheses group, and `!` negates a
//! group as well as a term:
//!
//! ```text
//! firefox            name contains "firefox"
//! !kworker           name does not contain "kworker"
//! user:vlad          user name contains "vlad"
//! user:root,www      either: a comma is OR within one field
//! pid:1234           exact pid       ppid:1  exact parent
//! state:R            process state letter; state:RD is either
//! service:sshd       systemd unit contains "sshd"
//! container:abc123   container id or name contains "abc123"
//! cmd:--headless     substring of the full command line
//! re:^chrom(e|ium)$  regex over the name (also name~)
//! cmd~'--port=\d+'   regex over the command line; also user~ service~
//!                    container~
//! port:443           listening on TCP/UDP port 443; port:80,443 either
//! cpu>5  mem>100M    numeric comparisons (> >= < <= =)
//! pss>500M uss>100M   proportional and unique memory (needs [procs] pss)
//! swap>100M          swapped-out memory (needs [procs] pss)
//! net>1M rx>1M tx>1M TCP bytes per second (needs [procs] net)
//! gpu>20 gpumem>1G   share of a GPU and its memory (needs [procs] gpu)
//! majflt>10          major page faults per second
//! virt>2G  thr>50    virtual size, thread count
//! nice<0   fd>1000   scheduling priority, open descriptors
//! time>2h            run time, in s/m/h/d
//! nginx | apache     either
//! (nginx | apache) cpu>5     either, and busy
//! !(user:root | user:www)    neither
//! ```
//!
//! OR is spelled with a standalone `|` token rather than by splitting on the
//! character, because `re:^chrom(e|ium)$` contains one and splitting it would
//! turn a working regex into two broken queries. Parentheses are taken off
//! the edges of a token only where the token's own parentheses do not
//! balance, for the same reason: `re:^chrom(e|ium)$` and a process called
//! `(sd-pam)` stay whole, while `(nginx` and `apache)` open and close a group.
//! A comma is OR only in the fields that name things — name, user, service,
//! container, pid, ppid and port — and never inside `cmd:`, where commands
//! are full of them.

use std::collections::HashMap;

use regex::Regex;

use crate::format::{parse_duration, parse_size};
use crate::metrics::ProcRow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
}

impl Cmp {
    fn test(self, a: f64, b: f64) -> bool {
        match self {
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Eq => (a - b).abs() < f64::EPSILON,
        }
    }
}

/// What a regex term is matched against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReField {
    Name,
    Cmd,
    User,
    Service,
    Container,
}

#[derive(Debug, Clone)]
pub enum Term {
    Name(String),
    Cmd(String),
    User(String),
    Pid(u32),
    Ppid(u32),
    State(char),
    /// systemd unit; `service:-` matches processes with no unit at all.
    Service(String),
    /// Container id; `container:-` matches processes outside any container.
    Container(String),
    /// A regex over one field. `re:` is the name's.
    Regex(ReField, Regex),
    /// Listening on this TCP or UDP port. Needs the per-process listener
    /// table, which only a local sample has; see `Filter::needs_ports`.
    Port(u16),
    Cpu(Cmp, f64),
    Mem(Cmp, f64),
    Io(Cmp, f64),
    Virt(Cmp, f64),
    /// Thread count. A row that does not report one — a thread itself — never
    /// matches, rather than counting as zero threads.
    Threads(Cmp, f64),
    Nice(Cmp, f64),
    /// Seconds since the process started.
    Time(Cmp, f64),
    /// Open file descriptors. Needs `[procs] fds`; without it no row reports a
    /// count and the term matches nothing, which is the honest answer.
    Fds(Cmp, f64),
    /// Descriptors as a percentage of the process's own soft limit.
    FdPercent(Cmp, f64),
    /// Proportional set size. Needs `[procs] pss`; without it no row reports
    /// one and the term matches nothing, which is the honest answer.
    Pss(Cmp, f64),
    /// Unique set size: what killing the process would actually free.
    Uss(Cmp, f64),
    /// Swapped-out memory. Read with PSS, so it needs `[procs] pss` too.
    Swap(Cmp, f64),
    /// TCP bytes per second both ways, received, and sent. `[procs] net`.
    Net(Cmp, f64),
    NetRx(Cmp, f64),
    NetTx(Cmp, f64),
    /// Major page faults per second.
    MajFlt(Cmp, f64),
    /// Time queued for a CPU, percent; needs `[procs] wait`.
    Wait(Cmp, f64),
    /// Time blocked on block IO, percent; needs delay accounting.
    IoWait(Cmp, f64),
    /// Share of a GPU, percent, and GPU memory; both need `[procs] gpu`.
    Gpu(Cmp, f64),
    GpuMem(Cmp, f64),
}

/// A parsed query: terms combined with AND, OR and NOT.
#[derive(Debug, Clone)]
pub enum Expr {
    Term(Term),
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
}

/// What a term may need beyond the row itself.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    /// Listening ports by PID. `None` when nobody looked them up, in which
    /// case a `port:` term matches nothing rather than guessing.
    pub ports: Option<&'a HashMap<u32, Vec<u16>>>,
    /// What a row's CPU% is multiplied by before `cpu>` compares it: 1, or
    /// one over the core count when the table shows shares of the machine,
    /// so a filter means what the column says.
    pub cpu_scale: f32,
}

impl Default for Context<'_> {
    fn default() -> Self {
        Context { ports: None, cpu_scale: 1.0 }
    }
}

impl Expr {
    fn matches(&self, p: &ProcRow, cx: Context) -> bool {
        match self {
            Expr::Term(t) => t.matches(p, cx),
            Expr::Not(e) => !e.matches(p, cx),
            Expr::And(es) => es.iter().all(|e| e.matches(p, cx)),
            Expr::Or(es) => es.iter().any(|e| e.matches(p, cx)),
        }
    }

    fn any_term(&self, f: &dyn Fn(&Term) -> bool) -> bool {
        match self {
            Expr::Term(t) => f(t),
            Expr::Not(e) => e.any_term(f),
            Expr::And(es) | Expr::Or(es) => es.iter().any(|e| e.any_term(f)),
        }
    }
}

/// The empty query, or an expression. The empty query matches everything —
/// not nothing, which would blank the table.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub expr: Option<Expr>,
}

impl Filter {
    pub fn is_empty(&self) -> bool {
        self.expr.is_none()
    }

    pub fn matches(&self, p: &ProcRow) -> bool {
        self.matches_in(p, Context::default())
    }

    pub fn matches_in(&self, p: &ProcRow, cx: Context) -> bool {
        self.expr.as_ref().is_none_or(|e| e.matches(p, cx))
    }

    /// Whether any term asks about listening ports. Finding those means
    /// reading every process's fd table, so callers only do it when asked.
    pub fn needs_ports(&self) -> bool {
        self.expr.as_ref().is_some_and(|e| e.any_term(&|t| matches!(t, Term::Port(_))))
    }

    /// A negated or disjunctive term still depends on its collector.
    pub(crate) fn uses_cached_scan(&self, snap: &crate::Snapshot) -> bool {
        self.expr.as_ref().is_some_and(|e| {
            e.any_term(&|t| match t {
                Term::Fds(..) | Term::FdPercent(..) => snap.fds_age_ms.unwrap_or(0) > 0,
                Term::Pss(..) | Term::Uss(..) | Term::Swap(..) => snap.pss_age_ms.unwrap_or(0) > 0,
                _ => false,
            })
        })
    }
}

fn split_cmp(s: &str) -> Option<(&str, Cmp, &str)> {
    for (token, cmp) in
        [(">=", Cmp::Ge), ("<=", Cmp::Le), (">", Cmp::Gt), ("<", Cmp::Lt), ("=", Cmp::Eq)]
    {
        if let Some(idx) = s.find(token) {
            return Some((&s[..idx], cmp, &s[idx + token.len()..]));
        }
    }
    None
}

/// Match an optional grouping field. `-` is how the grouped view labels the
/// rows that have no value, so it has to mean the same thing here — otherwise
/// drilling into the "-" group would filter to nothing.
fn field_matches(field: Option<&str>, want: &str) -> bool {
    // "-" means *absent*, and only absent. Letting it fall through to the
    // substring arm made `service:-` match every unit with a hyphen in its
    // name — `systemd-journald.service`, `user-1000.slice`, `docker-<id>.scope`
    // — so drilling into the "no unit" group listed most of the machine, and
    // `!service:-` hid it.
    if want == "-" {
        return field.is_none_or(|v| v.trim().is_empty());
    }
    match field {
        Some(v) => want == v.to_lowercase() || v.to_lowercase().contains(want),
        None => false,
    }
}

impl Term {
    fn matches(&self, p: &ProcRow, cx: Context) -> bool {
        match self {
            Term::Name(n) => p.name.to_lowercase().contains(n),
            Term::Cmd(c) => p.cmd.to_lowercase().contains(c),
            Term::User(u) => {
                p.user.as_deref().map(|s| s.to_lowercase().contains(u)).unwrap_or(false)
            }
            Term::Pid(pid) => p.pid == *pid,
            Term::Ppid(pid) => p.ppid == Some(*pid),
            Term::State(s) => p.state.eq_ignore_ascii_case(s),
            Term::Service(v) => field_matches(p.service.as_deref(), v),
            // The id or the name: `container:postgres` is how people think
            // of it, and `container:3f9a1c` is what drilling into a group
            // writes. `container:-` still means "in none", which only the id
            // can say.
            Term::Container(v) => {
                field_matches(p.container.as_deref(), v)
                    || (v != "-" && field_matches(p.container_name.as_deref(), v))
            }
            // A field that is absent has nothing to match, so even `.*` does
            // not match a process with no user or no unit.
            Term::Regex(field, re) => match field {
                ReField::Name => re.is_match(&p.name),
                ReField::Cmd => re.is_match(&p.cmd),
                ReField::User => p.user.as_deref().is_some_and(|u| re.is_match(u)),
                ReField::Service => p.service.as_deref().is_some_and(|s| re.is_match(s)),
                ReField::Container => {
                    p.container.as_deref().is_some_and(|s| re.is_match(s))
                        || p.container_name.as_deref().is_some_and(|s| re.is_match(s))
                }
            },
            Term::Port(port) => {
                cx.ports.and_then(|m| m.get(&p.pid)).is_some_and(|ports| ports.contains(port))
            }
            Term::Cpu(c, v) => c.test((p.cpu * cx.cpu_scale) as f64, *v),
            Term::Mem(c, v) => c.test(p.mem as f64, *v),
            Term::Io(c, v) => c.test(p.io_bps(), *v),
            Term::Virt(c, v) => c.test(p.virt as f64, *v),
            // An absent value is unknown, not zero: a thread has no thread
            // count and a process whose fd table is another user's is not a
            // process holding no files. Comparing against 0 would sweep every
            // one of them into `thr<2` and `fd<100`.
            Term::Threads(c, v) => p.threads.is_some_and(|t| c.test(t as f64, *v)),
            Term::Nice(c, v) => p.nice.is_some_and(|n| c.test(n as f64, *v)),
            Term::Time(c, v) => c.test(p.run_time as f64, *v),
            Term::Fds(c, v) => p.fds.is_some_and(|n| c.test(n as f64, *v)),
            Term::FdPercent(c, v) => p.fd_ratio().is_some_and(|r| c.test(r * 100.0, *v)),
            // Absent is unknown, not zero, exactly as for threads and
            // descriptors: a process whose maps cannot be read is not a
            // process using no memory.
            Term::Pss(c, v) => p.pss.is_some_and(|n| c.test(n as f64, *v)),
            Term::Uss(c, v) => p.uss.is_some_and(|n| c.test(n as f64, *v)),
            Term::Swap(c, v) => p.swap.is_some_and(|n| c.test(n as f64, *v)),
            Term::Net(c, v) => p.net_bps().is_some_and(|n| c.test(n, *v)),
            Term::NetRx(c, v) => p.net_rx_bps.is_some_and(|n| c.test(n, *v)),
            Term::NetTx(c, v) => p.net_tx_bps.is_some_and(|n| c.test(n, *v)),
            Term::MajFlt(c, v) => p.major_faults_ps.is_some_and(|n| c.test(n, *v)),
            Term::Wait(c, v) => p.cpu_wait.is_some_and(|n| c.test(n as f64, *v)),
            Term::IoWait(c, v) => p.io_wait.is_some_and(|n| c.test(n as f64, *v)),
            Term::Gpu(c, v) => p.gpu.is_some_and(|n| c.test(n as f64, *v)),
            Term::GpuMem(c, v) => p.gpu_mem.is_some_and(|n| c.test(n as f64, *v)),
        }
    }
}

/// A lexical token: a group delimiter, NOT, OR, or a term's text.
#[derive(Debug, PartialEq)]
enum Tok<'a> {
    Open,
    Close,
    Not,
    Or,
    Word(&'a str),
}

fn paren_balance(s: &str) -> i32 {
    s.chars().fold(0, |n, c| match c {
        '(' => n + 1,
        ')' => n - 1,
        _ => n,
    })
}

/// Split one whitespace-separated word into tokens. Leading `!` and `(` and
/// trailing `)` are peeled off only while the word's own parentheses do not
/// balance, so a regex's groups and a process named `(sd-pam)` survive.
fn lex_word<'a>(mut w: &'a str, out: &mut Vec<Tok<'a>>) {
    if w == "|" || w == "||" {
        out.push(Tok::Or);
        return;
    }
    let mut tail = 0;
    loop {
        if let Some(rest) = w.strip_prefix('!') {
            out.push(Tok::Not);
            w = rest;
        } else if w.starts_with('(') && paren_balance(w) > 0 {
            out.push(Tok::Open);
            w = &w[1..];
        } else {
            break;
        }
    }
    while w.ends_with(')') && paren_balance(w) < 0 {
        tail += 1;
        w = &w[..w.len() - 1];
    }
    if !w.is_empty() {
        out.push(Tok::Word(w));
    }
    out.extend(std::iter::repeat_with(|| Tok::Close).take(tail));
}

struct Parser<'a> {
    toks: Vec<Tok<'a>>,
    at: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok<'a>> {
        self.toks.get(self.at)
    }

    /// `or := and ('|' and)*`
    fn or(&mut self) -> Result<Expr, String> {
        let mut alts = vec![self.and()?];
        while self.peek() == Some(&Tok::Or) {
            self.at += 1;
            alts.push(self.and()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Expr::Or(alts) })
    }

    /// `and := unary+`
    fn and(&mut self) -> Result<Expr, String> {
        let mut terms = Vec::new();
        while matches!(self.peek(), Some(Tok::Word(_) | Tok::Not | Tok::Open)) {
            terms.push(self.unary()?);
        }
        match terms.len() {
            // `| a`, `a | | b` and `()` are typos, and treating them as
            // no-ops would silently widen the query to everything.
            0 => Err(match self.peek() {
                Some(Tok::Close) => "empty parentheses".into(),
                _ => "`|` needs a term on both sides".into(),
            }),
            1 => Ok(terms.pop().unwrap()),
            _ => Ok(Expr::And(terms)),
        }
    }

    /// `unary := '!' unary | '(' or ')' | word`
    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Not) => {
                self.at += 1;
                // A lone `!` with nothing after it negates nothing; it used
                // to be skipped, and still is.
                match self.peek() {
                    Some(Tok::Word(_) | Tok::Not | Tok::Open) => {
                        Ok(Expr::Not(Box::new(self.unary()?)))
                    }
                    _ => Err("`!` needs a term after it".into()),
                }
            }
            Some(Tok::Open) => {
                self.at += 1;
                let inner = self.or()?;
                if self.peek() != Some(&Tok::Close) {
                    return Err("unclosed `(`".into());
                }
                self.at += 1;
                Ok(inner)
            }
            Some(Tok::Word(w)) => {
                let w = *w;
                self.at += 1;
                parse_word(w)
            }
            _ => Err("`|` needs a term on both sides".into()),
        }
    }
}

/// Parse a query. Returns the first syntax error so the UI can flag it.
pub fn parse(query: &str) -> Result<Filter, String> {
    let mut toks = Vec::new();
    for word in query.split_whitespace() {
        lex_word(word, &mut toks);
    }
    // A `!` with nothing after it was always ignored rather than refused;
    // keep it so. A spaced-out `! (a | b)` still negates the group.
    while toks.last() == Some(&Tok::Not) {
        toks.pop();
    }
    if toks.is_empty() {
        return Ok(Filter::default());
    }
    let mut p = Parser { toks, at: 0 };
    let expr = p.or()?;
    match p.peek() {
        None => Ok(Filter { expr: Some(expr) }),
        Some(Tok::Close) => Err("unmatched `)`".into()),
        Some(_) => Err("`|` needs a term on both sides".into()),
    }
}

/// As `parse`, for the places that see no listener table — alert rules,
/// `--watch` — where a `port:` term could only ever match nothing.
pub fn parse_headless(query: &str) -> Result<Filter, String> {
    let f = parse(query)?;
    if f.needs_ports() {
        return Err("port: is only available in the interface and --once".into());
    }
    Ok(f)
}

/// The fields a comma separates alternatives in.
const LIST_FIELDS: [&str; 7] = ["name", "user", "service", "container", "pid", "ppid", "port"];

/// One word: a term, or for `field:a,b` an OR of terms.
fn parse_word(body: &str) -> Result<Expr, String> {
    if let Some((field, rest)) = body.split_once(':')
        && LIST_FIELDS.contains(&field)
        && rest.contains(',')
    {
        let alts = rest
            .split(',')
            .map(|v| match v.is_empty() {
                true => Err(format!("empty value in {field}: list")),
                false => parse_term(&format!("{field}:{v}")).map(Expr::Term),
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Expr::Or(alts));
    }
    // `state:RD` is either letter: a state is one character, so more than
    // one can only mean a set.
    if let Some(rest) = body.strip_prefix("state:")
        && rest.chars().count() > 1
    {
        return Ok(Expr::Or(rest.chars().map(|c| Expr::Term(Term::State(c))).collect()));
    }
    parse_term(body).map(Expr::Term)
}

fn regex(field: ReField, pattern: &str) -> Result<Term, String> {
    Regex::new(pattern).map(|re| Term::Regex(field, re)).map_err(|e| format!("bad regex: {e}"))
}

fn parse_term(body: &str) -> Result<Term, String> {
    if let Some(rest) = body.strip_prefix("re:") {
        return regex(ReField::Name, rest);
    }
    // `field~regex`. Checked before comparisons, because a regex is full of
    // `=` and `<`.
    if let Some((field, pattern)) = body.split_once('~') {
        let field = match field {
            "name" => Some(ReField::Name),
            "cmd" => Some(ReField::Cmd),
            "user" => Some(ReField::User),
            "service" => Some(ReField::Service),
            "container" => Some(ReField::Container),
            _ => None,
        };
        if let Some(field) = field {
            return regex(field, pattern);
        }
    }
    if let Some(rest) = body.strip_prefix("user:") {
        return Ok(Term::User(rest.to_lowercase()));
    }
    if let Some(rest) = body.strip_prefix("cmd:") {
        return Ok(Term::Cmd(rest.to_lowercase()));
    }
    if let Some(rest) = body.strip_prefix("pid:") {
        return rest.parse().map(Term::Pid).map_err(|_| format!("bad pid: {rest}"));
    }
    if let Some(rest) = body.strip_prefix("ppid:") {
        return rest.parse().map(Term::Ppid).map_err(|_| format!("bad ppid: {rest}"));
    }
    if let Some(rest) = body.strip_prefix("port:") {
        return rest.parse().map(Term::Port).map_err(|_| format!("bad port: {rest}"));
    }
    if let Some(rest) = body.strip_prefix("service:") {
        return Ok(Term::Service(rest.to_lowercase()));
    }
    if let Some(rest) = body.strip_prefix("container:") {
        return Ok(Term::Container(rest.to_lowercase()));
    }
    if let Some(rest) = body.strip_prefix("state:") {
        return rest
            .chars()
            .next()
            .map(Term::State)
            .ok_or_else(|| "state: needs a letter".to_string());
    }
    // A bare word already matches the name; `name:` is what people type
    // first, and it used to be read as a name containing "name:..." — which
    // nothing has, so `!name:crabmon` matched everything. Found on a real
    // host.
    if let Some(rest) = body.strip_prefix("name:") {
        return Ok(Term::Name(rest.to_lowercase()));
    }
    // Any other `word:value` is a field that does not exist, and is said so
    // rather than searched for as a name. A word with anything but letters
    // before the colon (`kworker/u8:2`), or nothing after it (`sshd:`), is
    // still a name.
    if let Some((field, rest)) = body.split_once(':')
        && !rest.is_empty()
        && field.len() >= 2
        && field.chars().all(|c| c.is_ascii_lowercase())
    {
        return Err(format!(
            "unknown field {field}: — known: name: user: cmd: pid: ppid: port: state: service: \
             container: re:, regexes such as cmd~x, and comparisons such as cpu>5"
        ));
    }

    if let Some((field, cmp, value)) = split_cmp(body) {
        let field = field.to_ascii_lowercase();
        let number = |f: fn(Cmp, f64) -> Term| {
            value.parse::<f64>().map(|v| f(cmp, v)).map_err(|_| format!("bad number: {value}"))
        };
        let size = |f: fn(Cmp, f64) -> Term| {
            parse_size(value).map(|v| f(cmp, v as f64)).ok_or_else(|| format!("bad size: {value}"))
        };
        return match field.as_str() {
            "cpu" => number(Term::Cpu),
            "mem" | "rss" => size(Term::Mem),
            "io" | "disk" => size(Term::Io),
            "virt" | "vsz" => size(Term::Virt),
            "thr" | "threads" => number(Term::Threads),
            "ni" | "nice" => number(Term::Nice),
            "time" | "age" => parse_duration(value)
                .map(|v| Term::Time(cmp, v as f64))
                .ok_or_else(|| format!("bad duration: {value}")),
            "fd" | "fds" => number(Term::Fds),
            "pss" => size(Term::Pss),
            "uss" => size(Term::Uss),
            "swap" => size(Term::Swap),
            "net" => size(Term::Net),
            "rx" => size(Term::NetRx),
            "tx" => size(Term::NetTx),
            "majflt" => number(Term::MajFlt),
            "wait" => number(Term::Wait),
            "iowait" => number(Term::IoWait),
            "gpu" => number(Term::Gpu),
            "gpumem" => size(Term::GpuMem),
            "fd%" | "fdpct" => number(Term::FdPercent),
            // Not a known field — fall through and treat the whole token as a
            // name substring, so searching for "a=b" still works.
            _ => Ok(Term::Name(body.to_lowercase())),
        };
    }

    Ok(Term::Name(body.to_lowercase()))
}

#[cfg(test)]
mod field_tests {
    use super::*;
    use crate::metrics::ProcRow;

    #[test]
    fn name_is_a_field_and_an_unknown_field_is_an_error() {
        let p = ProcRow { pid: 1, name: "crabmon".into(), ..Default::default() };
        assert!(parse("name:crab").unwrap().matches(&p));
        assert!(!parse("!name:crabmon").unwrap().matches(&p), "negation now excludes it");
        let e = parse("nmae:crab").unwrap_err();
        assert!(e.contains("unknown field nmae:") && e.contains("name:"), "{e}");
        // Names that merely contain a colon are still names.
        for name in ["kworker/u8:2", "sshd:", "a:b", "Foo:bar"] {
            assert!(parse(name).is_ok(), "{name}");
        }
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use crate::metrics::ProcRow;

    fn row(mem: u64, pss: Option<u64>, uss: Option<u64>) -> ProcRow {
        ProcRow { pid: 1, name: "p".into(), mem, pss, uss, ..Default::default() }
    }

    #[test]
    fn pss_and_uss_take_the_same_suffixes_the_other_sizes_take() {
        let f = parse("pss>100M").unwrap();
        assert!(f.matches(&row(1 << 30, Some(200 << 20), None)));
        assert!(!f.matches(&row(1 << 30, Some(50 << 20), None)));

        let f = parse("uss>100M").unwrap();
        assert!(f.matches(&row(1 << 30, None, Some(200 << 20))));
    }

    /// Absent is unknown, not zero: without `[procs] pss` no row reports one,
    /// and a term that matched everything would be worse than one that
    /// matches nothing.
    #[test]
    fn an_unmeasured_process_matches_neither_way() {
        let row = row(1 << 30, None, None);
        assert!(!parse("pss>1").unwrap().matches(&row));
        assert!(!parse("pss<1T").unwrap().matches(&row));
        assert!(!parse("uss>1").unwrap().matches(&row));
    }

    #[test]
    fn a_bad_size_is_an_error_rather_than_an_inert_term() {
        assert!(parse("pss>nonsense").is_err());
        assert!(parse("uss>").is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: u32, name: &str, cpu: f32, mem: u64) -> ProcRow {
        ProcRow {
            pid,
            ppid: Some(1),
            name: name.into(),
            cpu,
            mem,
            state: 'S',
            user: Some("vlad".into()),
            cmd: format!("/usr/bin/{name} --flag"),
            ..ProcRow::default()
        }
    }

    #[test]
    fn a_bare_word_is_a_case_insensitive_name_substring() {
        let f = parse("FIRE").unwrap();
        assert!(f.matches(&p(1, "firefox", 0.0, 0)));
        assert!(!f.matches(&p(2, "chrome", 0.0, 0)));
    }

    #[test]
    fn an_empty_query_matches_everything() {
        let f = parse("   ").unwrap();
        assert!(f.is_empty());
        assert!(f.matches(&p(1, "anything", 0.0, 0)));
    }

    #[test]
    fn terms_are_anded_together() {
        let f = parse("chrome cpu>10").unwrap();
        assert!(f.matches(&p(1, "chrome", 50.0, 0)));
        assert!(!f.matches(&p(2, "chrome", 1.0, 0)));
        assert!(!f.matches(&p(3, "firefox", 50.0, 0)));
    }

    #[test]
    fn negation_excludes_matches() {
        let f = parse("!kworker").unwrap();
        assert!(f.matches(&p(1, "firefox", 0.0, 0)));
        assert!(!f.matches(&p(2, "kworker/3:1", 0.0, 0)));
    }

    #[test]
    fn grouping_fields_are_filterable_so_a_group_can_be_drilled_into() {
        let mut p = p(1, "dockerd", 0.0, 0);
        p.service = Some("docker.service".into());
        p.container = Some("abc123def456".into());
        assert!(parse("service:docker.service").unwrap().matches(&p));
        assert!(parse("service:DOCKER").unwrap().matches(&p));
        assert!(parse("container:abc123def456").unwrap().matches(&p));
        p.container_name = Some("Postgres".into());
        assert!(parse("container:postgres").unwrap().matches(&p), "by name, any case");
        assert!(parse("container:abc123").unwrap().matches(&p), "still by id");
        assert!(!parse("container:-").unwrap().matches(&p));
        assert!(!parse("service:sshd").unwrap().matches(&p));

        // `-` is what the grouped view calls "no value", so it has to filter
        // to the same set the group displayed.
        let bare = p2(2, "kworker");
        assert!(parse("service:-").unwrap().matches(&bare));
        assert!(parse("container:-").unwrap().matches(&bare));
        assert!(!parse("service:-").unwrap().matches(&p));
    }

    fn p2(pid: u32, name: &str) -> ProcRow {
        ProcRow { pid, name: name.into(), ..ProcRow::default() }
    }

    #[test]
    fn field_terms_target_the_right_columns() {
        assert!(parse("user:VLA").unwrap().matches(&p(1, "x", 0.0, 0)));
        assert!(parse("pid:42").unwrap().matches(&p(42, "x", 0.0, 0)));
        assert!(!parse("pid:42").unwrap().matches(&p(43, "x", 0.0, 0)));
        assert!(parse("ppid:1").unwrap().matches(&p(1, "x", 0.0, 0)));
        assert!(parse("state:s").unwrap().matches(&p(1, "x", 0.0, 0)));
        assert!(parse("cmd:--flag").unwrap().matches(&p(1, "x", 0.0, 0)));
    }

    #[test]
    fn size_comparisons_understand_suffixes() {
        let f = parse("mem>100M").unwrap();
        assert!(f.matches(&p(1, "x", 0.0, 200 * 1024 * 1024)));
        assert!(!f.matches(&p(2, "x", 0.0, 50 * 1024 * 1024)));
        assert!(parse("mem<=1G").unwrap().matches(&p(3, "x", 0.0, 1024 * 1024 * 1024)));
    }

    #[test]
    fn regex_terms_anchor_like_regexes() {
        let f = parse("re:^chrom(e|ium)$").unwrap();
        assert!(f.matches(&p(1, "chromium", 0.0, 0)));
        assert!(!f.matches(&p(2, "chromium-sandbox", 0.0, 0)));
    }

    #[test]
    fn a_broken_regex_is_reported_not_swallowed() {
        let err = parse("re:[unclosed").unwrap_err();
        assert!(err.contains("bad regex"), "{err}");
        assert!(parse("cpu>abc").is_err());
        assert!(parse("mem>huge").is_err());
    }

    #[test]
    fn unknown_fields_degrade_to_a_name_search() {
        // Would otherwise be a confusing hard error while typing.
        let f = parse("foo=bar").unwrap();
        assert!(f.matches(&p(1, "xfoo=barx", 0.0, 0)));
    }

    #[test]
    fn all_comparison_operators_work() {
        assert!(parse("cpu>=5").unwrap().matches(&p(1, "x", 5.0, 0)));
        assert!(parse("cpu<5").unwrap().matches(&p(1, "x", 4.0, 0)));
        assert!(parse("cpu<=5").unwrap().matches(&p(1, "x", 5.0, 0)));
        assert!(parse("cpu=5").unwrap().matches(&p(1, "x", 5.0, 0)));
        assert!(!parse("cpu>5").unwrap().matches(&p(1, "x", 5.0, 0)));
    }

    #[test]
    fn a_bare_pipe_is_or_and_binds_looser_than_the_implicit_and() {
        let f = parse("nginx cpu>10 | apache").unwrap();
        assert!(f.matches(&p(1, "nginx", 50.0, 0)), "left side, both terms");
        assert!(!f.matches(&p(2, "nginx", 1.0, 0)), "left side, only one term");
        assert!(f.matches(&p(3, "apache", 0.0, 0)), "right side alone");
        assert!(!f.matches(&p(4, "postgres", 99.0, 0)));
    }

    #[test]
    fn or_does_not_split_a_regex_that_contains_a_pipe() {
        // The reason `|` is only an operator as a standalone token: splitting
        // on the character turns this working query into two broken ones.
        let f = parse("re:^chrom(e|ium)$").unwrap();
        assert!(f.matches(&p(1, "chromium", 0.0, 0)));
        assert!(f.matches(&p(2, "chrome", 0.0, 0)));
        assert!(!f.matches(&p(3, "chromium-sandbox", 0.0, 0)));
        assert!(matches!(f.expr, Some(Expr::Term(_))), "one term, not an OR of two");
    }

    #[test]
    fn a_dangling_pipe_is_an_error_rather_than_a_query_that_matches_everything() {
        for bad in ["| firefox", "firefox |", "a | | b", "|"] {
            let err = parse(bad).unwrap_err();
            assert!(err.contains('|'), "{bad}: {err}");
        }
        // `||` is the same operator, for anyone typing out of shell habit.
        assert!(matches!(parse("a || b").unwrap().expr, Some(Expr::Or(ref v)) if v.len() == 2));
    }

    #[test]
    fn every_column_the_table_can_sort_on_can_also_be_filtered_on() {
        // The asymmetry this closes: `--sort nice` worked and `nice<0` did not.
        let mut row = p(1, "worker", 0.0, 0);
        row.virt = 4 * 1024 * 1024 * 1024;
        row.threads = Some(64);
        row.nice = Some(-5);
        row.run_time = 7_200;

        assert!(parse("virt>2G").unwrap().matches(&row));
        assert!(!parse("virt>8G").unwrap().matches(&row));
        assert!(parse("thr>=64").unwrap().matches(&row));
        assert!(parse("threads<100").unwrap().matches(&row));
        assert!(parse("nice<0").unwrap().matches(&row), "negatives parse as values, not operators");
        assert!(parse("ni=-5").unwrap().matches(&row));
        assert!(parse("time>1h").unwrap().matches(&row));
        assert!(!parse("time>3h").unwrap().matches(&row));
        assert!(parse("age>=7200").unwrap().matches(&row), "a bare number is seconds");
    }

    #[test]
    fn an_absent_value_never_satisfies_a_comparison() {
        // A thread reports no thread count and a process whose fd table
        // belongs to another user reports no descriptors. Reading either as
        // zero would sweep every one of them into `thr<2` and `fd<100`.
        let unknown = p2(1, "kworker/3:1");
        assert!(!parse("thr<2").unwrap().matches(&unknown));
        assert!(!parse("thr>2").unwrap().matches(&unknown));
        assert!(!parse("nice<1").unwrap().matches(&unknown));
        assert!(!parse("fd<10").unwrap().matches(&unknown));
        assert!(!parse("fd%>0").unwrap().matches(&unknown));
        // ...and the negation does match it, which is how you find them.
        assert!(parse("!thr>2").unwrap().matches(&unknown));
    }

    #[test]
    fn descriptors_can_be_filtered_by_count_or_by_share_of_the_limit() {
        // 4000 fds is unremarkable against a limit of a million and fatal
        // against the default 1024, so both spellings have to exist.
        let roomy = ProcRow { fds: Some(4_000), fd_limit: Some(1_048_576), ..p2(1, "envoy") };
        let doomed = ProcRow { fds: Some(1_000), fd_limit: Some(1_024), ..p2(2, "api") };

        assert!(parse("fd>2000").unwrap().matches(&roomy));
        assert!(!parse("fd>2000").unwrap().matches(&doomed));
        assert!(parse("fd%>90").unwrap().matches(&doomed), "97% of its own limit");
        assert!(!parse("fd%>90").unwrap().matches(&roomy));
    }

    #[test]
    fn a_bad_value_in_a_new_field_is_reported_like_any_other() {
        assert!(parse("time>yesterday").unwrap_err().contains("duration"));
        assert!(parse("virt>huge").unwrap_err().contains("size"));
        assert!(parse("thr>many").unwrap_err().contains("number"));
        assert!(parse("fd>lots").unwrap_err().contains("number"));
    }

    /// The grouped view labels rows with no unit "-", and drilling into that
    /// group filters on `service:-`. Falling through to the substring arm made
    /// it match every unit with a hyphen in its name, i.e. most of the machine.
    #[test]
    fn the_absent_value_sentinel_does_not_match_hyphenated_names() {
        let f = parse("service:-").unwrap();
        let with = |unit: Option<&str>| ProcRow {
            service: unit.map(String::from),
            ..ProcRow { pid: 1, name: "x".into(), ..Default::default() }
        };

        assert!(f.matches(&with(None)), "a process in no unit must match");
        assert!(f.matches(&with(Some(""))), "an empty unit is also no unit");
        for unit in ["systemd-journald.service", "user-1000.slice", "docker-abc.scope"] {
            assert!(!f.matches(&with(Some(unit))), "{unit} is not an absent unit");
        }
        assert!(!f.matches(&with(Some("nginx.service"))));

        // ...and the negation is the exact complement.
        let neg = parse("!service:-").unwrap();
        assert!(neg.matches(&with(Some("systemd-journald.service"))));
        assert!(!neg.matches(&with(None)));
    }
}

#[cfg(test)]
mod expression_tests {
    use super::*;

    fn row(name: &str, user: &str) -> ProcRow {
        ProcRow {
            pid: 7,
            name: name.into(),
            user: Some(user.into()),
            cmd: format!("/usr/sbin/{name} --port=8080 -c a,b"),
            cpu: 20.0,
            state: 'R',
            ..Default::default()
        }
    }

    #[test]
    fn parentheses_group_and_override_precedence() {
        let f = parse("(nginx | apache) cpu>10").unwrap();
        assert!(f.matches(&row("nginx", "www")));
        assert!(f.matches(&row("apache", "www")));
        assert!(!f.matches(&row("sshd", "root")));
        // Without the parentheses AND binds tighter, so a busy sshd is out
        // but an idle apache is in.
        let mut idle = row("apache", "www");
        idle.cpu = 0.0;
        assert!(parse("nginx cpu>10 | apache").unwrap().matches(&idle));
        assert!(!f.matches(&idle));
    }

    #[test]
    fn a_negated_group_is_neither() {
        let f = parse("!(user:root | user:www)").unwrap();
        assert!(!f.matches(&row("a", "root")));
        assert!(!f.matches(&row("a", "www")));
        assert!(f.matches(&row("a", "vlad")));
        // Spaced out, and nested.
        assert!(parse("! ( ( user:root ) | user:www )").unwrap().matches(&row("a", "vlad")));
    }

    #[test]
    fn parentheses_inside_a_word_that_balance_are_part_of_it() {
        assert!(parse("(sd-pam)").unwrap().matches(&row("(sd-pam)", "u")));
        let f = parse("(re:^chrom(e|ium)$ | sshd)").unwrap();
        assert!(f.matches(&row("chromium", "u")));
        assert!(f.matches(&row("sshd", "u")));
        assert!(!f.matches(&row("chromium-sandbox", "u")));
    }

    #[test]
    fn unbalanced_parentheses_are_errors() {
        for bad in ["(nginx", "nginx)", "( )", "(a | )", "a ) (", "!"] {
            if bad == "!" {
                // A lone `!` has always been ignored.
                assert!(parse(bad).unwrap().is_empty());
                continue;
            }
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_comma_is_or_within_a_naming_field() {
        let f = parse("user:root,www").unwrap();
        assert!(f.matches(&row("a", "root")));
        assert!(f.matches(&row("a", "www")));
        assert!(!f.matches(&row("a", "vlad")));
        assert!(parse("pid:1,7").unwrap().matches(&row("a", "u")));
        assert!(parse("state:SR").unwrap().matches(&row("a", "u")));
        assert!(!parse("state:SD").unwrap().matches(&row("a", "u")));
        assert!(parse("user:root,").is_err(), "an empty alternative is a typo");
        // ...but not in a command line, where commas are ordinary.
        assert!(parse("cmd:a,b").unwrap().matches(&row("a", "u")));
    }

    #[test]
    fn regexes_reach_the_command_line_user_and_unit() {
        let r = row("nginx", "www-data");
        assert!(parse(r"cmd~--port=\d+").unwrap().matches(&r));
        assert!(!parse(r"cmd~--port=9\d+").unwrap().matches(&r));
        assert!(parse("user~^www").unwrap().matches(&r));
        assert!(parse("name~^ng").unwrap().matches(&r));
        assert!(!parse("service~.*").unwrap().matches(&r), "no unit has nothing to match");
        assert!(parse("cmd~[").is_err());
    }

    #[test]
    fn swap_net_and_fault_rates_are_filterable_and_unknown_when_absent() {
        let mut r = row("db", "u");
        for q in ["swap>1", "net>1", "rx>1", "tx>1", "majflt>1", "swap<1T", "net<1T"] {
            assert!(!parse(q).unwrap().matches(&r), "{q} on an unmeasured row");
        }
        r.swap = Some(200 << 20);
        r.net_rx_bps = Some(3_000_000.0);
        r.net_tx_bps = Some(1_000.0);
        r.major_faults_ps = Some(42.0);
        assert!(parse("swap>100M").unwrap().matches(&r));
        assert!(parse("net>2M").unwrap().matches(&r));
        assert!(parse("rx>2M tx<2K").unwrap().matches(&r));
        assert!(parse("majflt>=42").unwrap().matches(&r));
    }

    #[test]
    fn a_port_term_needs_the_listener_table_and_says_so() {
        let f = parse("port:80,443").unwrap();
        assert!(f.needs_ports());
        let r = row("nginx", "u");
        assert!(!f.matches(&r), "no table, no guess");
        let ports = HashMap::from([(7, vec![22, 443])]);
        let cx = Context { ports: Some(&ports), ..Context::default() };
        assert!(f.matches_in(&r, cx));
        assert!(!parse("port:8080").unwrap().matches_in(&r, cx));
        assert!(parse("port:http").is_err());
        assert!(parse_headless("nginx port:80").is_err());
        assert!(parse_headless("nginx").is_ok());
        assert!(!parse("nginx cpu>1").unwrap().needs_ports());
    }
}
