//! Snapshot export: `P` in the TUI, or `--once --format json|csv|text` headless.

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::metrics::{ProcRow, Snapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Json,
    Csv,
    /// An aligned table for a person to read, the `top -b -n1` shape.
    ///
    /// Without it the only way to get the numbers out of crabmon was JSON or
    /// CSV, so "what is this box doing right now" over SSH meant either
    /// opening a full-screen interface or piping through `jq`.
    Text,
}

/// Every format a snapshot can be written in, so the docs and `.gitignore`
/// can be checked against the code rather than against a hand-kept list —
/// the same reason `ALL_SORTS` and `ALL_ALERT_KINDS` exist. A format added
/// without a matching ignore rule is an exported snapshot committed by
/// accident, which is how `.txt` slipped through.
pub const ALL_EXPORT_FORMATS: [ExportFormat; 3] =
    [ExportFormat::Json, ExportFormat::Csv, ExportFormat::Text];

impl ExportFormat {
    pub fn parse(s: &str) -> Option<ExportFormat> {
        match s.trim().to_ascii_lowercase().as_str() {
            "json" => Some(ExportFormat::Json),
            "csv" => Some(ExportFormat::Csv),
            "text" | "txt" | "plain" => Some(ExportFormat::Text),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Json => "json",
            ExportFormat::Csv => "csv",
            ExportFormat::Text => "txt",
        }
    }
}

/// What lands in the file: the snapshot with the process list already trimmed.
#[derive(Serialize)]
struct Export<'a> {
    crabmon_version: &'static str,
    #[serde(flatten)]
    snapshot: &'a Snapshot,
}

/// `top_n == 0` keeps every process.
pub fn trim_procs(snap: &Snapshot, top_n: usize) -> Snapshot {
    if top_n > 0 && snap.procs.len() > top_n {
        snap.with_procs(snap.procs[..top_n].to_vec())
    } else {
        snap.clone()
    }
}

/// Redact common credential arguments while keeping the live snapshot untouched.
/// Apply before truncation: truncating first can remove a closing quote or key.
pub fn redact_commands(snap: &Snapshot, enabled: bool) -> Snapshot {
    let mut out = snap.clone();
    redact_in_place(&mut out, enabled);
    out
}

/// For callers that own the frame and have finished observing it.
pub fn redact_in_place(out: &mut Snapshot, enabled: bool) {
    if enabled {
        for proc in &mut out.procs {
            proc.cmd = redact_command(&proc.cmd);
        }
    }
}

pub fn redact_command(command: &str) -> String {
    use regex::Regex;
    use std::sync::OnceLock;
    static ARGS: OnceLock<Regex> = OnceLock::new();
    static URL: OnceLock<Regex> = OnceLock::new();
    static BEARER: OnceLock<Regex> = OnceLock::new();
    let args = ARGS.get_or_init(|| Regex::new(
        r#"(?i)((?:--?)?[\w-]*(?:password|passwd|passphrase|token|secret|api[_-]?key|access[_-]?key|credential|authorization)[\w-]*\s*(?:[=:]\s*|\s+))(?:bearer\s+)?(?:\[REDACTED\]|"[^"]*"|'[^']*'|[\s\S]+)"#
    ).expect("credential argument regex"));
    let url = URL.get_or_init(|| {
        Regex::new(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s@]+@").expect("URL credential regex")
    });
    let bearer = BEARER
        .get_or_init(|| Regex::new(r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]+").expect("bearer regex"));
    let out = args.replace_all(command, "${1}[REDACTED]");
    let out = url.replace_all(&out, "${1}[REDACTED]@");
    bearer.replace_all(&out, "${1}[REDACTED]").into_owned()
}

/// Redact credentials in a line a service wrote to its journal.
///
/// Narrower than `redact_command` on purpose. A command line is argv joined
/// with spaces, so after `--password` the only safe thing is to hide the
/// rest of it; a log line is prose, and hiding everything after the word
/// `token` turns `failed to read token file /etc/api.key` — the reason the
/// unit is down — into nothing. Here only a *value* goes: what follows
/// `key=`, `key:` or `"key": ` for a credential-looking key, up to the next
/// space, comma, semicolon or `&`; the credential after an `Authorization`
/// header's scheme; a bearer token; and the user and password in a URL.
/// Still a heuristic: a secret logged with no key in front of it is not
/// recognisable as one.
pub fn redact_log(line: &str) -> String {
    use regex::Regex;
    use std::sync::OnceLock;
    static PAIR: OnceLock<Regex> = OnceLock::new();
    static AUTH: OnceLock<Regex> = OnceLock::new();
    static URL: OnceLock<Regex> = OnceLock::new();
    static BEARER: OnceLock<Regex> = OnceLock::new();
    let auth = AUTH.get_or_init(|| {
        Regex::new(
            r#"(?i)(\bauthorization"?\s*[=:]\s*"?(?:(?:bearer|basic|token|digest)\s+)?)[^\s",;&]+"#,
        )
        .expect("authorization regex")
    });
    let pair = PAIR.get_or_init(|| {
        Regex::new(
            r#"(?i)(\b[\w.-]*(?:password|passwd|passphrase|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|credential)[\w.-]*"?\s*[=:]\s*)("[^"]*"|'[^']*'|[^\s,;&"]+)"#,
        )
        .expect("credential pair regex")
    });
    let url = URL.get_or_init(|| {
        Regex::new(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s@]+@").expect("URL credential regex")
    });
    let bearer = BEARER
        .get_or_init(|| Regex::new(r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]+").expect("bearer regex"));
    let out = auth.replace_all(line, "${1}[REDACTED]");
    let out = pair.replace_all(&out, |c: &regex::Captures| {
        // A value already hidden by the authorization rule stays as it is.
        match &c[2] {
            "[REDACTED]" => c[0].to_string(),
            v if v.starts_with('"') => format!("{}\"[REDACTED]\"", &c[1]),
            v if v.starts_with('\'') => format!("{}'[REDACTED]'", &c[1]),
            _ => format!("{}[REDACTED]", &c[1]),
        }
    });
    let out = url.replace_all(&out, "${1}[REDACTED]@");
    bearer.replace_all(&out, "${1}[REDACTED]").into_owned()
}

pub fn to_json(snap: &Snapshot) -> String {
    let export = Export { crabmon_version: env!("CARGO_PKG_VERSION"), snapshot: snap };
    serde_json::to_string_pretty(&export).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
}

/// Escape a field for RFC 4180 CSV.
pub(crate) fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Column order of the CSV export. Every `ProcRow` field the JSON carries is
/// here too: a CSV that silently drops the cgroup, nice and path columns sends
/// people back to the JSON for exactly the questions CSV is good at.
///
/// Columns added after the first release go on the end, so a reader that
/// takes them by position keeps finding the old ones where they were.
pub const CSV_COLUMNS: [&str; 32] = [
    "pid",
    "ppid",
    "name",
    "cpu_percent",
    "mem_bytes",
    "pss_bytes",
    "uss_bytes",
    "virt_bytes",
    "state",
    "user",
    "uid",
    "nice",
    "run_time_secs",
    "start_time_unix",
    "threads",
    "fds",
    "fd_limit",
    "read_bps",
    "write_bps",
    "service",
    "container",
    "exe",
    "cwd",
    "cmd",
    "swap_bytes",
    "net_rx_bps",
    "net_tx_bps",
    "major_faults_ps",
    "cpu_wait_percent",
    "io_wait_percent",
    "gpu_percent",
    "gpu_mem_bytes",
];

pub fn procs_to_csv(procs: &[ProcRow]) -> String {
    csv_rows(procs, None)
}

fn csv_rows(procs: &[ProcRow], target: Option<&str>) -> String {
    let mut out = CSV_COLUMNS.join(",");
    if target.is_some() {
        out.push_str(",remote");
    }
    out.push('\n');
    for p in procs {
        let opt = |v: &Option<String>| csv_field(v.as_deref().unwrap_or(""));
        out.push_str(&format!(
            "{},{},{},{:.1},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.0},{:.0},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            p.pid,
            p.ppid.map(|v| v.to_string()).unwrap_or_default(),
            csv_field(&p.name),
            p.cpu,
            p.mem,
            p.pss.map(|v| v.to_string()).unwrap_or_default(),
            p.uss.map(|v| v.to_string()).unwrap_or_default(),
            p.virt,
            p.state,
            opt(&p.user),
            p.uid.map(|v| v.to_string()).unwrap_or_default(),
            p.nice.map(|v| v.to_string()).unwrap_or_default(),
            p.run_time,
            p.start_time_unix,
            p.threads.map(|t| t.to_string()).unwrap_or_default(),
            p.fds.map(|v| v.to_string()).unwrap_or_default(),
            p.fd_limit.map(|v| v.to_string()).unwrap_or_default(),
            p.read_bps,
            p.write_bps,
            opt(&p.service),
            opt(&p.container),
            csv_field(&p.exe),
            csv_field(&p.cwd),
            csv_field(&p.cmd),
            p.swap.map(|v| v.to_string()).unwrap_or_default(),
            p.net_rx_bps.map(|v| format!("{v:.0}")).unwrap_or_default(),
            p.net_tx_bps.map(|v| format!("{v:.0}")).unwrap_or_default(),
            p.major_faults_ps.map(|v| format!("{v:.1}")).unwrap_or_default(),
            p.cpu_wait.map(|v| format!("{v:.1}")).unwrap_or_default(),
            p.io_wait.map(|v| format!("{v:.1}")).unwrap_or_default(),
            p.gpu.map(|v| format!("{v:.1}")).unwrap_or_default(),
            p.gpu_mem.map(|v| v.to_string()).unwrap_or_default(),
        ));
        if let Some(target) = target {
            out.truncate(out.len() - 1);
            out.push_str(&format!(",{}\n", csv_field(target)));
        }
    }
    out
}

pub fn render(snap: &Snapshot, format: ExportFormat) -> String {
    match format {
        ExportFormat::Json => to_json(snap),
        ExportFormat::Csv => procs_to_csv(&snap.procs),
        ExportFormat::Text => to_text(snap),
    }
}

/// The same, saying which `--remote` host it is about in a way each format's
/// readers can use: a field, a last column, a heading.
pub fn render_from(snap: &Snapshot, format: ExportFormat, target: &str) -> String {
    match format {
        ExportFormat::Json => name_in_json(&to_json(snap), target),
        ExportFormat::Csv => csv_rows(&snap.procs, Some(target)),
        ExportFormat::Text => crate::ask::heading(target) + &to_text(snap),
    }
}

/// A JSON object, printed over several lines, with `remote` as its first field.
pub fn name_in_json(object: &str, target: &str) -> String {
    let name = serde_json::Value::from(target);
    object.replacen("{\n", &format!("{{\n  \"remote\": {name},\n"), 1)
}

/// Width the text table assumes when nothing says otherwise. Wide enough for
/// the columns worth having, narrow enough to paste into a ticket.
pub const TEXT_WIDTH: u16 = 100;

/// A readable summary: a header line of machine-wide figures, then the
/// process table as the TUI would lay it out at `TEXT_WIDTH`.
///
/// The column planner does the laying out, so the text dump and the
/// interface agree about what is worth showing and in what order.
pub fn to_text(snap: &Snapshot) -> String {
    to_text_with(snap, &[], TEXT_WIDTH)
}

/// As `to_text`, honouring a configured column list and a width.
///
/// A `[procs] columns` list is a statement about which columns are worth
/// having, and it would be odd for that to apply to the interface and not to
/// the dump of the same table.
pub fn to_text_with(snap: &Snapshot, columns: &[String], width: u16) -> String {
    use crate::format::{human_bps, human_bytes, human_duration};

    let mut out = String::new();
    let host = match snap.host.hostname.is_empty() {
        true => "localhost".to_string(),
        false => snap.host.hostname.clone(),
    };
    out.push_str(&format!(
        "{host}  {} {}  up {}  load {:.2} {:.2} {:.2}\n",
        snap.host.os,
        snap.host.kernel,
        human_duration(snap.host.uptime_secs),
        snap.host.load[0],
        snap.host.load[1],
        snap.host.load[2],
    ));
    let modes = snap
        .cpu_time
        .as_ref()
        .map(|m| format!(" ({})", crate::ui::cpu::modes_summary(m)))
        .unwrap_or_default();
    out.push_str(&format!(
        "cpu {:>5.1}%{modes}   mem {} / {} ({} cache)",
        snap.cpu.avg(),
        human_bytes(snap.mem.used),
        human_bytes(snap.mem.total),
        human_bytes(snap.mem.detail.buff_cache()),
    ));
    if snap.mem.swap_total > 0 {
        out.push_str(&format!(
            "   swap {} / {}",
            human_bytes(snap.mem.swap_used),
            human_bytes(snap.mem.swap_total)
        ));
        if let Some(vm) = &snap.vm {
            out.push_str(&format!(
                " (in {} out {})",
                human_bps(vm.swap_in_bps),
                human_bps(vm.swap_out_bps)
            ));
        }
    }
    let (rx, tx) = snap.net_totals(false);
    if rx > 0.0 || tx > 0.0 {
        out.push_str(&format!("   net ↓ {} ↑ {}", human_bps(rx), human_bps(tx)));
    }
    // A failed or crash-looping service is the "what is this box doing"
    // answer more often than any figure above, and the text report is what
    // is read over SSH. It was missing; found against a real host with an
    // OOM-killed unit.
    let troubled: Vec<String> = snap
        .units
        .iter()
        .filter(|u| u.state != crate::metrics::units::UnitState::Ok)
        .map(|u| format!("{} {}", u.name, u.summary()))
        .collect();
    if !troubled.is_empty() {
        out.push_str(&format!("\nunits  {}", troubled.join(", ")));
    }
    // Likewise a lost mirror or a failing disk, which nothing else in the
    // report would show. Found against a real host.
    let storage = crate::metrics::storage::subject(&snap.storage, "");
    if let Some(list) = storage.strip_prefix(" (").and_then(|s| s.strip_suffix(')')) {
        out.push_str(&format!("\nstorage  {list}"));
    }
    if let Some(why) = snap.clock.as_ref().and_then(|c| c.trouble()) {
        out.push_str(&format!("\n{why}"));
    }
    if let Some(sample) = &snap.deleted {
        for d in &snap.disks {
            if let Some(bytes) = sample.notable(&d.mount, d.total) {
                let worst = sample.files.iter().find(|f| f.mount == d.mount);
                let by = worst
                    .map(|f| format!(", most by {} ({}): {}", f.process, f.pid, f.path))
                    .unwrap_or_default();
                let by = by.replace(|c: char| c.is_control(), "?");
                out.push_str(&format!(
                    "\ndeleted but open  {} on {}{by}",
                    human_bytes(bytes),
                    d.mount
                ));
            }
        }
    }
    for line in crate::ui::checks::lines(snap) {
        out.push_str(&format!("\n{line}"));
    }
    if !snap.numa.is_empty() {
        let nodes: Vec<String> = snap
            .numa
            .iter()
            .map(|n| {
                let cpu = n.cpu_percent.map(|c| format!("cpu {c:.0}% ")).unwrap_or_default();
                format!(
                    "node{} {cpu}mem {} / {}",
                    n.id,
                    human_bytes(n.mem_used),
                    human_bytes(n.mem_total)
                )
            })
            .collect();
        out.push_str(&format!("\nnuma  {}", nodes.join("   ")));
    }
    out.push_str("\n\n");
    out.push_str(&crate::ui::procs::text_table_with(&snap.procs, columns, width));
    out
}

/// `crabmon-<unix-timestamp>.<ext>` inside `dir`.
pub fn export_path(dir: &Path, unix_secs: u64, format: ExportFormat) -> PathBuf {
    dir.join(format!("crabmon-{unix_secs}.{}", format.extension()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{CpuSample, MemSample};

    fn snap() -> Snapshot {
        Snapshot {
            cpu: CpuSample { per_core: vec![10.0, 20.0], freq_mhz: vec![800, 900] },
            mem: MemSample { total: 16_035_467_264, used: 5_866_434_560, ..Default::default() },
            procs: vec![
                ProcRow { pid: 1, name: "init".into(), cpu: 0.5, mem: 1024, ..Default::default() },
                ProcRow {
                    pid: 2,
                    name: "we, \"ird\"".into(),
                    cmd: "a,b\nc".into(),
                    ..Default::default()
                },
            ],
            taken_at_unix: 1_788_297_407,
            ..Default::default()
        }
    }

    #[test]
    fn json_is_valid_and_carries_the_real_byte_counts() {
        let json = to_json(&snap());
        let v: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(v["mem"]["total"], 16_035_467_264u64);
        assert_eq!(v["procs"][0]["name"], "init");
        assert_eq!(v["crabmon_version"], env!("CARGO_PKG_VERSION"));
    }

    /// Every variant must round-trip through the spelling the config file
    /// and `--format` use, or a format is unreachable from either.
    #[test]
    fn every_format_parses_from_its_own_name_and_has_an_extension() {
        for format in ALL_EXPORT_FORMATS {
            let name = match format {
                ExportFormat::Json => "json",
                ExportFormat::Csv => "csv",
                ExportFormat::Text => "text",
            };
            assert_eq!(ExportFormat::parse(name), Some(format), "{name}");
            assert!(!format.extension().is_empty(), "{name} has no extension");
        }
    }

    #[test]
    fn every_format_names_the_remote_host_it_is_about() {
        let json = render_from(&snap(), ExportFormat::Json, "db-1");
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["remote"], "db-1");
        assert!(value["procs"].is_array() && value["crabmon_version"].is_string());
        let csv = render_from(&snap(), ExportFormat::Csv, "a,b");
        assert!(csv.lines().next().unwrap().ends_with(",remote"), "{csv}");
        assert!(csv.trim_end().ends_with(",\"a,b\""), "{csv}");
        assert!(render_from(&snap(), ExportFormat::Text, "db-1").starts_with("== db-1 ==\n"));
    }

    #[test]
    fn csv_quotes_commas_quotes_and_newlines() {
        let csv = procs_to_csv(&snap().procs);
        let header = csv.lines().next().unwrap();
        assert_eq!(header.split(',').count(), CSV_COLUMNS.len());
        assert!(csv.contains("\"we, \"\"ird\"\"\""), "{csv}");
        assert!(csv.contains("\"a,b\nc\""), "{csv}");
    }

    #[test]
    fn csv_carries_the_columns_the_json_does() {
        let p = ProcRow {
            pid: 7,
            uid: Some(1000),
            nice: Some(-5),
            service: Some("docker.service".into()),
            container: Some("abc123def456".into()),
            exe: "/usr/bin/dockerd".into(),
            cwd: "/".into(),
            start_time_unix: 1_700_000_042,
            swap: Some(4096),
            net_rx_bps: Some(1500.0),
            major_faults_ps: Some(3.0),
            cpu_wait: Some(37.5),
            io_wait: Some(12.25),
            ..Default::default()
        };
        let csv = procs_to_csv(&[p]);
        let row = csv.lines().nth(1).unwrap();
        for expected in [
            "1000",
            "-5",
            "docker.service",
            "abc123def456",
            "/usr/bin/dockerd",
            "1700000042",
            ",4096,1500,,3.0,37.5,12.2",
        ] {
            assert!(row.contains(expected), "{expected} missing from {row}");
        }
        assert_eq!(row.split(',').count(), CSV_COLUMNS.len());
    }

    #[test]
    fn csv_of_an_empty_process_list_is_still_a_valid_header() {
        let csv = procs_to_csv(&[]);
        assert_eq!(csv.lines().count(), 1);
    }

    #[test]
    fn trimming_keeps_the_first_n_processes_and_zero_means_all() {
        let s = snap();
        assert_eq!(trim_procs(&s, 1).procs.len(), 1);
        assert_eq!(trim_procs(&s, 0).procs.len(), 2);
        assert_eq!(trim_procs(&s, 99).procs.len(), 2);
    }

    #[test]
    fn formats_parse_and_name_their_files() {
        assert_eq!(ExportFormat::parse("JSON"), Some(ExportFormat::Json));
        assert_eq!(ExportFormat::parse("csv"), Some(ExportFormat::Csv));
        assert_eq!(ExportFormat::parse("yaml"), None);
        assert_eq!(
            export_path(Path::new("/tmp"), 1234, ExportFormat::Csv),
            PathBuf::from("/tmp/crabmon-1234.csv")
        );
    }
}

#[cfg(test)]
mod redaction_tests {
    use super::*;
    #[test]
    fn credentials_are_hidden_in_common_argument_and_url_spellings() {
        for cmd in [
            "service --password=hunter2 --port 80",
            "service --api-key 'hunter2 multi word' --port 80",
            "service DB_PASSWORD=hunter2",
            "service --token hunter2 multi word",
            "curl https://alice:hunter2@example.org/path",
            "curl https://hunter2@example.org/path",
            "service --password hunter2\nsecond-line",
            "curl -H 'Authorization: Bearer hunter2'",
        ] {
            let out = redact_command(cmd);
            assert!(!out.contains("hunter2"), "{out}");
            assert!(out.contains("[REDACTED]"), "{out}");
            assert_eq!(redact_command(&out), out);
        }
        assert_eq!(
            redact_command("service --port 80 --user alice"),
            "service --port 80 --user alice"
        );
    }
    #[test]
    fn redaction_does_not_mutate_live_data_and_applies_to_every_export_format() {
        let snap = Snapshot {
            procs: vec![ProcRow {
                pid: 1,
                cmd: "service --password=hunter2".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let safe = redact_commands(&snap, true);
        for format in ALL_EXPORT_FORMATS {
            assert!(!render(&safe, format).contains("hunter2"));
            if format != ExportFormat::Text {
                assert!(render(&redact_commands(&snap, false), format).contains("hunter2"));
            }
        }
        assert!(snap.procs[0].cmd.contains("hunter2"));
    }

    #[test]
    fn the_text_report_names_services_in_trouble_and_only_those() {
        use crate::metrics::units::{UnitHealth, UnitState};
        let mut snap = Snapshot::default();
        assert!(!to_text(&snap).contains("units"));
        snap.units = vec![
            UnitHealth {
                name: "cm3-oom.service".into(),
                state: UnitState::Failed,
                result: "oom-kill".into(),
                ..Default::default()
            },
            UnitHealth { name: "fine.service".into(), restarts: 3, ..Default::default() },
        ];
        let text = to_text(&snap);
        assert!(text.contains("units  cm3-oom.service failed (oom-kill)"), "{text}");
        assert!(!text.contains("fine.service"), "{text}");
    }
    #[test]
    fn the_text_report_names_unhealthy_arrays_and_disks() {
        use crate::metrics::storage::{ArrayState, StorageArray};
        let mut snap = crate::metrics::Snapshot::default();
        let row = |name: &str, state| StorageArray {
            kind: "smart".into(),
            name: name.into(),
            state,
            detail: "8 reallocated 38°C".into(),
            ..Default::default()
        };
        snap.storage = vec![row("sda", ArrayState::Healthy)];
        assert!(!to_text(&snap).contains("storage"));
        snap.storage.push(row("sdz", ArrayState::Degraded));
        let text = to_text(&snap);
        assert!(text.contains("storage  sdz degraded 8 reallocated"), "{text}");
    }

    /// Values go, the words around them stay: a journal line is the reason
    /// a unit is down, and hiding the rest of it after `token` loses that.
    #[test]
    fn journal_lines_lose_credential_values_and_keep_their_reasons() {
        let cases = [
            ("api: db password=hunter2 rejected", "api: db password=[REDACTED] rejected"),
            ("API_TOKEN: abc123, retrying", "API_TOKEN: [REDACTED], retrying"),
            (
                r#"{"password": "s3cret", "user": "bob"}"#,
                r#"{"password": "[REDACTED]", "user": "bob"}"#,
            ),
            ("GET /x?api_key=XYZ&page=2 401", "GET /x?api_key=[REDACTED]&page=2 401"),
            ("Authorization: Basic dXNlcjpwYXNz failed", "Authorization: Basic [REDACTED] failed"),
            ("sent Bearer eyJhbGciOi.payload.sig", "sent Bearer [REDACTED]"),
            (
                "connect postgres://app:pw@db:5432/x refused",
                "connect postgres://[REDACTED]@db:5432/x refused",
            ),
            ("client_secret='a b c' expired", "client_secret='[REDACTED]' expired"),
        ];
        for (line, want) in cases {
            assert_eq!(redact_log(line), want, "{line}");
        }
        // Prose about credentials keeps every word: the reason is the point.
        for line in [
            "failed to read token file /etc/api.key: permission denied",
            "password authentication failed for user app",
            "rotating secrets in 5m",
        ] {
            assert_eq!(redact_log(line), line);
        }
    }
}
