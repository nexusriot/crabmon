//! Guards against documentation drifting away from the code. Every one of
//! these has a matching failure mode in the pre-rewrite tree, where the README
//! advertised behaviour the binary did not have.

use std::fs;

/// A repository file, with its line endings normalised to LF.
///
/// git checks out with CRLF on Windows by default, and the helpers below
/// slice on `"\n\n"` and count blank-line-separated blocks — so on a Windows
/// checkout `.gitignore` read as a single section and every `between()` whose
/// marker spans a line break stopped matching. These tests are about what the
/// documentation *says*; how a checkout spells a line break is not their
/// subject.
fn read(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}")).replace("\r\n", "\n")
}

/// The long flags the parser actually accepts, taken from the parser itself so
/// this list cannot drift from it. `--no-colour` is a spelling alias that the
/// docs deliberately do not repeat.
fn long_flags() -> Vec<&'static str> {
    crabmon::cli::LONG_FLAGS.iter().copied().filter(|f| *f != "--no-colour").collect()
}

#[test]
fn the_man_page_documents_every_flag() {
    let man = read("docs/crabmon.1");
    for flag in long_flags() {
        // roff escapes the leading dashes as \- .
        let escaped = flag.replace('-', "\\-");
        assert!(man.contains(&escaped), "{flag} is missing from the man page");
    }
}

#[test]
fn every_completion_offers_every_flag() {
    for path in ["completions/crabmon.bash", "completions/crabmon.zsh", "completions/crabmon.fish"]
    {
        let text = read(path);
        for flag in long_flags() {
            let needle = flag.trim_start_matches('-');
            assert!(text.contains(needle), "{path} does not offer {flag}");
        }
    }
}

#[test]
fn completions_list_the_real_enum_values() {
    let sorts: Vec<&str> = crabmon::sort::ALL_SORTS.iter().map(|s| s.key_name()).collect();
    for path in ["completions/crabmon.bash", "completions/crabmon.zsh", "completions/crabmon.fish"]
    {
        let text = read(path);
        for key in &sorts {
            assert!(text.contains(key), "{path} is missing sort key {key}");
        }
        for theme in crabmon::theme::PRESETS {
            assert!(text.contains(theme), "{path} is missing theme {theme}");
        }
    }
}

#[test]
fn the_readme_documents_every_key_the_help_popup_lists() {
    let readme = read("README.md");
    for (_, description) in crabmon::ui::popups::KEYS {
        // Each help entry's first word should appear somewhere in the README's
        // key table; this catches a binding added without a doc update.
        let word = description.split_whitespace().next().unwrap();
        assert!(
            readme.to_lowercase().contains(&word.to_lowercase()),
            "README never mentions '{word}' (from help entry '{description}')"
        );
    }
}

#[test]
fn the_readme_does_not_promise_a_refresh_floor_the_code_rejects() {
    let readme = read("README.md");
    assert!(
        readme.contains(&crabmon::MIN_REFRESH_MS.to_string()),
        "the README should state the {} ms refresh floor",
        crabmon::MIN_REFRESH_MS
    );
    assert!(!readme.contains("100 ms"), "the old 100 ms floor is below what the sampler supports");
}

#[test]
fn the_packaged_deb_ships_the_files_that_exist() {
    let manifest = read("Cargo.toml");
    for asset in [
        "docs/crabmon.1",
        "completions/crabmon.bash",
        "completions/crabmon.zsh",
        "completions/crabmon.fish",
        "docs/CHANGELOG.md",
        "docs/DESIGN.md",
    ] {
        assert!(manifest.contains(asset), "{asset} is not packaged");
        assert!(fs::metadata(asset).is_ok(), "{asset} is packaged but missing");
    }
}

#[test]
fn the_deb_description_matches_the_features_that_exist() {
    let manifest = read("Cargo.toml");
    // The old description advertised "per-core CPU charts" that were never built.
    assert!(manifest.contains("per-core CPU history"));
    assert!(manifest.contains("tree view"));
}

/// Every field name that appears in a serialised default config, including the
/// nested tables. This is what the docs have to keep up with.
fn config_field_names() -> Vec<String> {
    let toml = crabmon::Config::default().to_toml();
    let mut names: Vec<String> = toml
        .lines()
        .filter_map(|l| l.split_once(" = ").map(|(k, _)| k.trim().to_string()))
        .filter(|k| !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
        .collect();
    // Table headers: [thresholds], [panels], [[alert]] ...
    names.extend(
        toml.lines()
            .filter_map(|l| l.trim().strip_prefix('[').and_then(|r| r.strip_suffix(']')))
            .map(|t| t.trim_matches('[').trim_matches(']').to_string()),
    );
    names.sort();
    names.dedup();
    names
}

#[test]
fn the_readme_documents_every_config_field() {
    let readme = read("README.md");
    for field in config_field_names() {
        assert!(readme.contains(&field), "config field `{field}` is not documented in the README");
    }
}

#[test]
fn the_man_page_documents_every_config_field() {
    let man = read("docs/crabmon.1");
    for field in config_field_names() {
        // roff escapes hyphens; config keys use underscores, so a plain
        // substring match is enough.
        assert!(man.contains(&field), "config field `{field}` is not documented in the man page");
    }
}

#[test]
fn the_man_page_version_matches_the_crate() {
    let man = read("docs/crabmon.1");
    let version = env!("CARGO_PKG_VERSION");
    assert!(
        man.contains(&format!("crabmon {version}")),
        "the man page .TH line still says an older version than {version}"
    );
}

#[test]
fn the_design_notes_name_every_module_that_exists() {
    // The crate layout is a map, and a map missing six of the rooms is worse
    // than no map: `incident`, `smaps`, `kmsg`, `ioprio`, `procdetail` and
    // the kernel panel were all added without an entry, and nothing noticed.
    let design = read("docs/DESIGN.md");
    let layout = between(&design, "## Crate layout", "## The metric boundary");

    let mut missing: Vec<String> = Vec::new();
    let mut stack = vec![std::path::PathBuf::from("src")];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("src is readable").flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_string()) else {
                continue;
            };
            if name.ends_with(".rs") && !layout.contains(&name) {
                missing.push(name);
            }
        }
    }
    missing.sort();
    assert!(
        missing.is_empty(),
        "docs/DESIGN.md's crate layout never mentions: {}",
        missing.join(", ")
    );
}

#[test]
fn the_docs_name_every_test_suite_that_exists() {
    let design = read("docs/DESIGN.md");
    let mut suites: Vec<String> = fs::read_dir("tests")
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".rs"))
        .collect();
    suites.sort();
    for suite in &suites {
        assert!(design.contains(suite), "docs/DESIGN.md never mentions tests/{suite}");
    }
    assert!(
        design.contains(&format!("{} integration suites", number_word(suites.len()))),
        "docs/DESIGN.md does not say there are {} integration suites",
        suites.len()
    );
}

fn number_word(n: usize) -> &'static str {
    match n {
        4 => "four",
        5 => "five",
        6 => "six",
        7 => "seven",
        8 => "eight",
        _ => "many",
    }
}

#[test]
fn the_docs_list_every_theme_and_layout_that_exists() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    for theme in crabmon::theme::PRESETS {
        assert!(readme.contains(theme), "README omits theme {theme}");
        assert!(man.contains(theme), "man page omits theme {theme}");
    }
    for layout in crabmon::ui::ALL_LAYOUTS {
        let name = layout.name();
        assert!(readme.contains(name), "README omits layout {name}");
        assert!(man.contains(name), "man page omits layout {name}");
    }
    assert!(
        readme.contains(&format!("{} layouts", number_word(crabmon::ui::ALL_LAYOUTS.len()))),
        "the README's layout count is stale"
    );
    // And the counts quoted in prose.
    assert!(
        readme.contains(&format!("{} colour themes", number_word(crabmon::theme::PRESETS.len()))),
        "the README's theme count is stale"
    );
}

#[test]
fn the_readme_and_man_page_agree_on_the_filter_language() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    for term in ["user:", "pid:", "ppid:", "state:", "cmd:", "re:", "cpu>", "mem>", "io>"] {
        assert!(readme.contains(term), "README omits filter term {term}");
        assert!(man.contains(term), "man page omits filter term {term}");
    }
}

#[test]
fn every_sort_key_is_documented_where_the_option_is_described() {
    // Scoped to the rows that describe `--sort` and `sort_by`, the way the
    // `--group` check is. Searching the whole file let `nice` go undocumented
    // in four places at once, because the word appears in "renice".
    let readme = read("README.md");
    let man = read("docs/crabmon.1");

    let readme_row = readme
        .lines()
        .find(|l| l.contains("`--sort <KEY>`"))
        .expect("the README options table should describe --sort");
    let readme_cfg = readme
        .lines()
        .find(|l| l.trim_start().starts_with("sort_by ="))
        .expect("the README config block should describe sort_by");
    let man_flag = section_after(&man, "\\-\\-sort", 300);
    let man_cfg = section_after(&man, "\n.B sort_by", 240);

    for key in crabmon::sort::ALL_SORTS {
        let k = key.key_name();
        assert!(readme_row.contains(k), "the README's --sort row omits {k}");
        assert!(readme_cfg.contains(k), "the README's sort_by comment omits {k}");
        assert!(man_flag.contains(k), "the man page's --sort entry omits {k}");
        assert!(man_cfg.contains(k), "the man page's sort_by entry omits {k}");
    }

    // The help text is a fourth place the same list is written out.
    let help = crabmon::cli::help_text();
    let help_row = help.lines().find(|l| l.contains("--sort")).expect("--sort in the help");
    for key in crabmon::sort::ALL_SORTS {
        assert!(help_row.contains(key.key_name()), "--help omits sort key {}", key.key_name());
    }
}

/// `--help` is the one list a user reads without leaving the shell, and
/// nothing checked the enumerations in it beyond `--sort`. Its `--layout` row
/// sat at `dashboard|processes|cpu|io` for the whole life of the fleet
/// layout, so the only documented way to reach it was the README.
#[test]
fn the_help_text_enumerates_every_layout_and_theme() {
    let help = crabmon::cli::help_text();
    let layout_row = help.lines().find(|l| l.contains("--layout")).expect("--layout in the help");
    for layout in crabmon::ui::ALL_LAYOUTS {
        assert!(layout_row.contains(layout.name()), "--help omits layout {}", layout.name());
    }
    let theme_row = help.lines().find(|l| l.contains("--theme")).expect("--theme in the help");
    for theme in crabmon::theme::PRESETS {
        assert!(theme_row.contains(theme), "--help omits theme {theme}");
    }
}

/// `len` bytes of `text` starting at `needle`, for scoping a check to one
/// man-page entry rather than the whole document.
fn section_after(text: &str, needle: &str, len: usize) -> String {
    let i = text.find(needle).unwrap_or_else(|| panic!("{needle} is missing"));
    text[i..(i + len).min(text.len())].to_string()
}

#[test]
fn the_refresh_bounds_quoted_in_the_docs_are_the_real_ones() {
    let min = crabmon::MIN_REFRESH_MS.to_string();
    let max = crabmon::MAX_REFRESH_MS.to_string();
    for path in ["README.md", "docs/crabmon.1"] {
        let text = read(path);
        assert!(text.contains(&min), "{path} does not state the {min} ms floor");
        assert!(text.contains(&max), "{path} does not state the {max} ms ceiling");
    }
}

/// Every key the normal-mode handler binds, extracted from the source so a new
/// binding cannot be added without documenting it.
fn bound_keys() -> Vec<char> {
    let src = read("src/app.rs");
    let start = src.find("fn on_normal_key").expect("on_normal_key");
    let end = src[start..].find("fn set_sort").expect("end of on_normal_key") + start;
    let body = &src[start..end];

    let mut keys = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find("KeyCode::Char('") {
        rest = &rest[i + "KeyCode::Char('".len()..];
        if let Some(c) = rest.chars().next() {
            keys.push(c);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The README's key-bindings table only. Checking the whole file would pass on
/// an incidental mention of the letter somewhere in the prose.
fn readme_key_table() -> String {
    let readme = read("README.md");
    let start = readme.find("### Key bindings").expect("key bindings section");
    let rest = &readme[start..];
    let end = rest.find("\n### ").or_else(|| rest.find("\n## ")).unwrap_or(rest.len());
    rest[..end].to_string()
}

/// The man page's KEYS section only, for the same reason.
fn man_keys_section() -> String {
    let man = read("docs/crabmon.1");
    let start = man.find(".SH KEYS").expect("KEYS section");
    let rest = &man[start..];
    let end = rest[1..].find("\n.SH ").map(|i| i + 1).unwrap_or(rest.len());
    rest[..end].to_string()
}

/// The `?` popup is the only key list a user sees without leaving the
/// program, and it was the one nothing checked in this direction: the other
/// test goes popup → README, so a key bound in `on_normal_key` and never
/// added to `KEYS` was invisible everywhere it mattered. `W` reached a
/// release that way.
#[test]
fn every_bound_key_appears_in_the_help_popup() {
    let listed: String = crabmon::ui::popups::KEYS.iter().map(|(k, _)| format!("{k} ")).collect();
    // The popup lists the canonical spelling of a key that has more than one.
    // The README and man page carry the aliases, which the test below checks;
    // repeating them on a screen that already needs scrolling would cost more
    // than it explains.
    let canonical = |c: char| match c {
        ',' => '<',
        '.' => '>',
        '=' => '+',
        '_' => '-',
        other => other,
    };
    for key in bound_keys() {
        // Some rows group several keys (`c m p n`), so matching a character
        // inside the key column is the right granularity.
        assert!(
            listed.contains(canonical(key)),
            "key '{key}' is bound in on_normal_key but missing from the ? popup"
        );
    }
}

#[test]
fn every_bound_key_appears_in_the_readme_and_the_man_page() {
    let readme = readme_key_table();
    let man = man_keys_section();
    for key in bound_keys() {
        // The number keys are documented as a range, and space by name.
        let (r_needle, m_needle) = match key {
            ' ' => ("Space".to_string(), "Space".to_string()),
            '1'..='9' => ("`1`–`9`".to_string(), "1-9".to_string()),
            c => (format!("`{c}`"), c.to_string()),
        };
        assert!(
            readme.contains(&r_needle),
            "key '{key}' is missing from the README's key-bindings table"
        );
        assert!(man.contains(&m_needle), "key '{key}' is missing from the man page's KEYS section");
    }
}

#[test]
fn the_readme_and_man_page_agree_on_the_key_aliases() {
    // `,` `.` `=` `_` and F1 all work; documenting them in only one place is
    // exactly the drift this suite exists to catch.
    let readme = readme_key_table();
    let man = man_keys_section();
    let pairs = [
        ("(or `,` `.`)", r#", " and " ."#),
        ("(or `=` `_`)", r#"= " and " _"#),
        ("`?`, `F1`", "F1"),
    ];
    for (in_readme, in_man) in pairs {
        assert!(readme.contains(in_readme), "the README's key table omits {in_readme}");
        assert!(man.contains(in_man), "the man page's KEYS section omits {in_man}");
    }
}

#[test]
fn every_grouping_mode_is_documented_where_the_option_is_described() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    // Scope to the lines describing --group / group_by, so an incidental
    // mention of the word "container" elsewhere cannot satisfy this.
    let readme_row = readme
        .lines()
        .find(|l| l.contains("`--group <BY>`"))
        .expect("the README options table should describe --group");
    let man_block = {
        let i = man.find("\\-\\-group").expect("man page should describe --group");
        man[i..i + 200].to_string()
    };
    for g in crabmon::metrics::procgroup::ALL_GROUPINGS {
        assert!(readme_row.contains(g.label()), "the README's --group row omits {}", g.label());
        assert!(man_block.contains(g.label()), "the man page's --group entry omits {}", g.label());
    }
}

#[test]
fn every_panel_that_can_be_switched_off_is_documented() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    // Field names of the [panels] table, from a serialised default config.
    let toml = crabmon::Config::default().to_toml();
    let panels_section = toml.split("[panels]").nth(1).expect("[panels] table");
    let panels: Vec<&str> = panels_section
        .lines()
        .take_while(|l| !l.trim_start().starts_with('['))
        .filter_map(|l| l.split_once(" = ").map(|(k, _)| k.trim()))
        .collect();
    assert!(panels.len() >= 9, "expected the full panel list, got {panels:?}");
    for panel in panels {
        assert!(readme.contains(panel), "README omits panel {panel}");
        assert!(man.contains(panel), "man page omits panel {panel}");
    }
}

#[test]
fn the_deb_description_covers_the_current_feature_set() {
    let manifest = read("Cargo.toml");
    let description = manifest
        .split("extended-description")
        .nth(1)
        .and_then(|s| s.split("\"\"\"").nth(1))
        .expect("extended-description");
    for feature in ["recording", "Prometheus", "SSH", "pressure", "battery", "sockets"] {
        assert!(description.contains(feature), "the packaged description never mentions {feature}");
    }
}

#[test]
fn the_test_count_quoted_in_design_is_not_wildly_stale() {
    // Not exact — that would be churn on every added test — but it must not
    // claim a number the suite has long since passed.
    let design = read("docs/DESIGN.md");
    let quoted: usize = design
        .split("Over ")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .and_then(|n| n.parse().ok())
        .expect("docs/DESIGN.md should quote a test count as 'Over N tests'");
    // The suites are counted at build time in CI; here just sanity-check the
    // claim is in the right order of magnitude and not above the real figure.
    assert!(quoted >= 200, "the quoted count {quoted} looks stale");
    assert!(quoted <= 1500, "the quoted count {quoted} looks invented");
}

/// Ask git whether it would ignore `path`. `None` when git is unavailable or
/// this is not a checkout, so the test can skip rather than fail spuriously.
fn git_ignores(path: &str) -> Option<bool> {
    let out = std::process::Command::new("git").args(["check-ignore", "-q", path]).output().ok()?;
    match out.status.code() {
        Some(0) => Some(true),  // ignored
        Some(1) => Some(false), // not ignored
        _ => None,              // not a repo, or git is unhappy
    }
}

#[test]
fn gitignore_covers_the_files_crabmon_writes_into_the_working_directory() {
    // With `[export] dir` unset, `P` writes here — which is the checkout while
    // developing. These names come from `export_path` itself, not a guess.
    // Every format, not a hardcoded pair: `--format text` was added without
    // a matching ignore rule, and nothing noticed.
    for format in crabmon::export::ALL_EXPORT_FORMATS {
        let path = crabmon::export::export_path(std::path::Path::new("."), 1_788_297_407, format);
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        match git_ignores(&name) {
            Some(true) => {}
            Some(false) => panic!("an exported snapshot ({name}) would be committed"),
            None => return, // not a git checkout; nothing to assert
        }
    }

    // Recordings and rotating segments, wherever they are written.
    for name in [
        "run.jsonl",
        "run.jsonl.gz",
        "recordings/slowdown.jsonl",
        "crabmon-1788297407.jsonl",
        "crabmon-1788297407.jsonl.gz",
    ] {
        if git_ignores(name) == Some(false) {
            panic!("a recording ({name}) would be committed");
        }
    }

    // A fleet records a timeline per host: a file beside the one `--record`
    // names, and a directory per host under the one `--record-rotate` names.
    // Through `unique_labels`, which is what actually names them — including
    // the disambiguated forms two colliding targets and a nameless one get,
    // which are the shapes least likely to be thought of by hand.
    let targets: Vec<String> =
        ["web-1", "deploy@db-2", "deploy-db-2", "@@@"].iter().map(|s| s.to_string()).collect();
    for label in crabmon::record::unique_labels(&targets) {
        let file = crabmon::record::per_host_path(std::path::Path::new("run.jsonl"), &label);
        let name = file.to_string_lossy().to_string();
        if git_ignores(&name) == Some(false) {
            panic!("a fleet host's recording ({name}) would be committed");
        }
        let segment =
            std::path::Path::new(&label).join(crabmon::record::segment_name(1_788_297_407));
        let name = segment.to_string_lossy().to_string();
        if git_ignores(&name) == Some(false) {
            panic!("a fleet host's segment ({name}) would be committed");
        }
    }

    // The incident summary beside a flight dump, from the name the recorder
    // itself produces — so a change to either naming scheme is caught here.
    let dump = crabmon::record::dump_name("disk / full", 1_788_297_407);
    for dir in [".", "recordings"] {
        let summary = crabmon::incident::path_for(&std::path::Path::new(dir).join(&dump));
        let name = summary.to_string_lossy().to_string();
        if git_ignores(&name) == Some(false) {
            panic!("an incident summary ({name}) would be committed");
        }
    }

    // A Unix socket from `--serve unix:./crabmon.sock`.
    if git_ignores("crabmon.sock") == Some(false) {
        panic!("a serving socket would be committed");
    }

    // The temporary file an atomic config save renames over the real one.
    if git_ignores("config.toml.1234.tmp") == Some(false) {
        panic!("a half-written config would be committed");
    }

    // The audit log, when pointed somewhere relative.
    // ...and the generation it rotates to, named by the code that rotates it.
    let rotated = crabmon::audit::rotated_path(std::path::Path::new("actions.log"));
    if git_ignores(&rotated.display().to_string()) == Some(false) {
        panic!("the rotated action log ({}) would be committed", rotated.display());
    }
    if git_ignores("actions.log") == Some(false) {
        panic!("the action log would be committed");
    }
}

#[test]
fn gitignore_does_not_swallow_the_projects_own_files() {
    // The mirror of the above: an over-broad pattern that hides real sources is
    // worse than a missing one.
    for path in [
        "src/main.rs",
        "src/metrics/psi.rs",
        "tests/docs.rs",
        "README.md",
        "docs/DESIGN.md",
        "Cargo.toml",
        "Cargo.lock",
        "docs/crabmon.1",
        "docs/crabmon.png",
        "docs/CHANGELOG.md",
        // The summary rule is `crabmon-*.md`, which must not reach these.
        "docs/crabmon.png",
        ".gitignore",
        "completions/crabmon.bash",
        // The incident-summary rule is `crabmon-*.md`, and the socket and
        // temp-file rules are globs: none of them may reach a real file.
        "docs/crabmon.png",
        ".gitignore",
        ".github/workflows/ci.yml",
        "scripts/build-deb.sh",
        "scripts/build.sh",
        "Makefile",
        "rustfmt.toml",
    ] {
        if git_ignores(path) == Some(true) {
            panic!("{path} is a tracked project file but .gitignore hides it");
        }
    }
}

#[test]
fn the_readme_documents_the_build_driver() {
    let readme = read("README.md");
    for target in ["make test", "make bin", "make install", "make clean"] {
        assert!(readme.contains(target), "the README never mentions `{target}`");
    }
}

#[test]
fn every_gitignore_rule_says_what_it_is_for() {
    // A bare list of globs rots; a commented one tells the next person whether
    // a rule is still needed.
    let text = read(".gitignore");
    let mut sections = 0;
    for block in text.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        sections += 1;
        assert!(
            block.lines().any(|l| l.trim_start().starts_with('#')),
            "this .gitignore block has no comment explaining it:\n{block}"
        );
    }
    assert!(sections >= 4, "expected the file to stay grouped by purpose");
}

/// The version at the top of the changelog.
fn changelog_latest_version() -> String {
    let text = read("docs/CHANGELOG.md");
    text.lines()
        .find_map(|l| l.strip_prefix("## "))
        .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
        .expect("docs/CHANGELOG.md should open with a '## <version>' heading")
}

#[test]
fn the_changelog_leads_with_the_current_version() {
    assert_eq!(
        changelog_latest_version(),
        env!("CARGO_PKG_VERSION"),
        "the changelog's newest entry does not match the crate version"
    );
}

#[test]
fn the_changelog_accounts_for_every_released_version() {
    // A version bump with no entry is how a changelog stops being useful.
    let text = read("docs/CHANGELOG.md");
    let versions: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("## "))
        .map(|l| l.split_whitespace().next().unwrap_or(""))
        .collect();
    assert!(versions.len() >= 2, "expected a history, got {versions:?}");

    // Every heading must parse as a version, newest first.
    let parsed: Vec<Vec<u32>> = versions
        .iter()
        .map(|v| {
            v.split('.')
                .map(|p| p.parse().unwrap_or_else(|_| panic!("bad version heading: {v}")))
                .collect()
        })
        .collect();
    for pair in parsed.windows(2) {
        assert!(pair[0] > pair[1], "changelog versions must run newest first: {versions:?}");
    }

    // The version the repository last shipped must still be listed.
    assert!(versions.contains(&"0.2.2"), "the released 0.2.2 entry was dropped");
}

/// Every flag arrived in some release, so every flag should appear somewhere in
/// the changelog. Derived from the parser rather than a hand-written list,
/// which is what used to go stale at each version bump.
#[test]
fn the_changelog_accounts_for_every_flag_the_parser_accepts() {
    let text = read("docs/CHANGELOG.md");
    for flag in long_flags() {
        // `--help` and `--version` are not features anyone announces.
        if matches!(flag, "--help" | "--version") {
            continue;
        }
        assert!(text.contains(flag), "no changelog entry ever mentions {flag}");
    }
}

#[test]
fn the_newest_changelog_entry_describes_this_version() {
    let text = read("docs/CHANGELOG.md");
    // Element 0 is the file preamble; element 1 is the newest release section.
    let latest = text.split("\n## ").nth(1).expect("a release section");
    assert!(
        latest.starts_with(env!("CARGO_PKG_VERSION")),
        "the newest section is not this version"
    );
    assert!(
        latest.lines().filter(|l| l.trim_start().starts_with("- ")).count() >= 3,
        "a release with no entries is not a release note"
    );
}

/// A whitespace/punctuation-delimited token set, so a documented list is
/// compared as a *list* rather than by substring. `contains("fd")` is
/// satisfied by the word "fds" three lines further down, which is how the man
/// page lost the `fd` column without any test noticing.
fn tokens(text: &str) -> std::collections::HashSet<String> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '%'))
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

/// The words roff marks up with `\\fB...\\fR` or `\\fI...\\fR`, which in a
/// man-page enumeration are exactly the list items and never the prose joining
/// them — so "and" does not read as a documented value.
fn roff_marked(text: &str) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for (open, close) in [("\\fB", "\\fR"), ("\\fI", "\\fR")] {
        for piece in text.split(open).skip(1) {
            if let Some(word) = piece.split(close).next() {
                out.extend(tokens(word));
            }
        }
    }
    out
}

/// The text between `start` and the next occurrence of `end`.
fn between(text: &str, start: &str, end: &str) -> String {
    let i = text.find(start).unwrap_or_else(|| panic!("{start} is missing"));
    let rest = &text[i + start.len()..];
    let j = rest.find(end).unwrap_or_else(|| panic!("{end} is missing after {start}"));
    rest[..j].to_string()
}

/// The `[procs] columns` list is written out in three places — the code, the
/// README's config block and the man page — and the man page silently lost
/// `fd` when the column was added. Derived from `ALL_COLUMNS`, and compared as
/// a token list so a mention elsewhere in the same paragraph cannot stand in
/// for a missing entry.
#[test]
fn every_configurable_column_is_documented_where_the_option_is_described() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");

    // Just the enumeration, in each document.
    let readme_names = tokens(&between(&readme, "# for. Names:", "COMMAND is always"));
    let man_names = roff_marked(&between(&man, "Names are", "COMMAND is always"));

    let expected: std::collections::HashSet<String> =
        crabmon::ui::procs::ALL_COLUMNS.iter().map(|c| c.id.to_string()).collect();

    for id in &expected {
        assert!(readme_names.contains(id), "the README's column list omits `{id}`");
        assert!(man_names.contains(id), "the man page's column list omits `{id}`");
    }
    // ...and the mirror: a column removed from the code but left in the docs.
    for listed in readme_names.union(&man_names) {
        assert!(
            expected.contains(listed),
            "the docs list a column `{listed}` that no longer exists"
        );
    }
}

#[test]
fn every_alert_kind_is_documented_where_the_rule_is_described() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");

    // Scoped to the lines that spell out the vocabulary, so an incidental
    // "cpu" or "io" elsewhere in either document cannot satisfy this.
    let readme_row = readme
        .lines()
        .find(|l| l.trim_start().starts_with("kind = "))
        .expect("the README config block should describe an alert kind")
        .to_string();
    let readme_kinds = tokens(&readme_row);
    // The kinds are an `.IR` alternating list rather than inline `\\fB` markup,
    // so the plain token set of that one sentence is the list.
    let man_kinds = tokens(&between(&man, "is one of", "A rule fires"));

    for kind in crabmon::alerts::ALL_ALERT_KINDS {
        let k = kind.key_name();
        assert!(readme_kinds.contains(k), "the README's `kind =` comment omits {k}");
        assert!(man_kinds.contains(k), "the man page's [[alert]] entry omits {k}");
    }
}

/// The per-process series a `trend` rule can follow are a third enumeration
/// written out in both documents, and the one most likely to gain a member:
/// `rss` was the only one for several releases.
#[test]
fn every_trend_series_is_documented_in_both_places() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    for series in crabmon::alerts::ALL_TREND_SERIES {
        let name = series.key_name();
        assert!(
            readme.contains(&format!("`{name}`")),
            "the README never names the `{name}` trend series"
        );
        assert!(
            man.contains(&format!("\\fB{name}\\fR")),
            "the man page never names the {name} trend series"
        );
    }
}

/// Filter fields, like sort keys, are written out in the README and the man
/// page; both lists are hand-maintained and both went stale before. Scoped to
/// the worked example in each, which is the list a reader actually consults.
#[test]
fn every_filter_field_is_documented_in_both_places() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");

    let readme_block = between(&readme, "### Filter language", "```\n\nOnly a");
    let man_block = between(&man, ".SH FILTER LANGUAGE", ".fi");

    for term in [
        "user:",
        "pid:",
        "ppid:",
        "state:",
        "cmd:",
        "re:",
        "service:",
        "container:",
        "cpu>",
        "mem>",
        "io>",
        "virt>",
        "thr>",
        "nice<",
        "time>",
        "fd>",
        "fd%>",
        "port:",
        "swap>",
        "net>",
        "rx>",
        "tx>",
        "majflt>",
        "cmd~",
    ] {
        assert!(readme_block.contains(term), "the README's filter table omits {term}");
        assert!(man_block.contains(term), "the man page's filter table omits {term}");
    }
    // `|` is an operator rather than a term, and is the easiest thing here to
    // leave undocumented.
    for (doc, name) in [(&readme_block, "README"), (&man_block, "man page")] {
        assert!(doc.contains('|'), "the {name}'s filter table never shows the OR operator");
    }
}

/// The hook contract is an enumeration like the others, and it is the one a
/// user writes a script against: a variable that exists and is undocumented
/// is as bad as one that is documented and does not exist.
#[test]
fn every_hook_variable_is_documented_in_both_places() {
    let readme = read("README.md");
    let man = read("docs/crabmon.1");
    for var in crabmon::alerts::HOOK_VARS {
        assert!(readme.contains(var), "the README never mentions {var}");
        assert!(man.contains(var), "the man page never mentions {var}");
    }
    // ...and the mirror: nothing documented that the code does not set.
    for doc in [&readme, &man] {
        for word in doc.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            // The two crabmon *reads* rather than sets for a hook.
            const READ_NOT_SET: [&str; 2] = ["CRABMON_SERVE_TOKEN", "CRABMON_E2E"];
            if word.starts_with("CRABMON_") && !READ_NOT_SET.contains(&word) {
                assert!(
                    crabmon::alerts::HOOK_VARS.contains(&word),
                    "the docs promise {word}, which no hook is ever given"
                );
            }
        }
    }
}

/// The README carries a captured terminal frame, which is the one thing in
/// these documents that is not derived from the code and so the one thing that
/// can rot silently. It is a picture of one machine at one moment, so most of
/// what is in it cannot be asserted — but the interface it is a picture *of*
/// can be, and a renamed column would make it a picture of a program that no
/// longer exists.
///
/// The header is compared as a *token list* rather than by substring, for the
/// reason the rest of this file is: `contains("PID")` is satisfied by the word
/// `OLDPID`, which is exactly how a first attempt at this test passed against
/// a snapshot it should have rejected.
#[test]
fn the_readme_snapshot_is_of_the_interface_this_code_draws() {
    let readme = read("README.md");
    let shot = between(&readme, "<!-- snapshot:begin -->", "<!-- snapshot:end -->");
    assert!(shot.contains("```text"), "the snapshot is not in a fenced block");
    assert!(shot.lines().count() > 10, "the snapshot looks truncated");
    assert!(shot.contains('┌') && shot.contains('│'), "this is not a drawn interface");

    // The process table's header row, found by the one column that is always
    // last and always present.
    let name = crabmon::ui::procs::column_by_name("name").expect("a name column").title;
    let header = shot
        .lines()
        .find(|l| tokens(l).contains(&name.to_ascii_lowercase()))
        .unwrap_or_else(|| panic!("the snapshot has no {name} column: the table was re-laid out"));
    let cells = tokens(header);

    // The columns `procs::plan` keeps at every width. `mark` is a space and
    // has no title to find.
    for col in ["pid", "cpu", "mem", "name"] {
        let title = crabmon::ui::procs::column_by_name(col)
            .unwrap_or_else(|| panic!("{col} is no longer a column"))
            .title
            .to_ascii_lowercase();
        assert!(
            cells.contains(&title),
            "the snapshot's header is {cells:?}, which has no {title}: it predates this table"
        );
    }

    // The panels the dashboard always draws, whatever the machine has. Which
    // of the side panels appear is a property of the host that was captured —
    // this VPS has no GPU and no sensors — so they cannot be asserted here.
    for panel in ["CPU", "Memory", "Swap", "Processes"] {
        assert!(
            shot.contains(&format!("{panel} ")) || shot.contains(&format!("{panel}─")),
            "the snapshot has no {panel} panel; the dashboard was rearranged"
        );
    }
}

/// ...and it can be regenerated, rather than being a paste nobody can refresh.
#[test]
fn the_readme_snapshot_can_be_regenerated() {
    let make = read("Makefile");
    assert!(make.contains("snapshot:"), "there is no `make snapshot`");
    let script = read("scripts/build.sh");
    assert!(script.contains("cmd_snapshot()"), "the build script cannot take one");
    assert!(
        fs::metadata("scripts/embed-snapshot.py").is_ok(),
        "the helper that puts the capture into the README is missing"
    );
    // The markers the regeneration replaces between have to still be there.
    let readme = read("README.md");
    assert!(readme.contains("<!-- snapshot:begin -->") && readme.contains("<!-- snapshot:end -->"));
}

#[test]
fn gitignore_covers_python_helpers_and_exports_in_relative_directories() {
    for path in [
        "scripts/__pycache__/e2e-ssh.cpython-312.pyc",
        "scripts/__pycache__/embed-snapshot.cpython-312.pyc",
        "scripts/e2e-ssh.pyc",
        "scripts/e2e-ssh.pyo",
    ] {
        assert_ne!(
            git_ignores(path),
            Some(false),
            "generated Python bytecode is not ignored: {path}"
        );
    }
    for format in crabmon::export::ALL_EXPORT_FORMATS {
        let path =
            crabmon::export::export_path(std::path::Path::new("exports/nested"), 100, format);
        assert_ne!(
            git_ignores(&path.to_string_lossy()),
            Some(false),
            "configured export directory is not covered"
        );
    }
    for path in ["scripts/e2e-ssh.py", "scripts/embed-snapshot.py", "tests/e2e_local.rs"] {
        assert_ne!(git_ignores(path), Some(true), "source file is hidden: {path}");
    }
}

#[test]
fn documented_safety_settings_and_freshness_metrics_match_the_current_config() {
    let readme = read("README.md");
    let sample = readme
        .split("```toml\n")
        .skip(1)
        .filter_map(|block| block.split("```").next())
        .find(|block| block.contains("[export]") && block.contains("[record]"))
        .expect("a complete sample config");
    let cfg = crabmon::Config::parse_checked(sample).expect("README's config must parse");
    let defaults = crabmon::Config::default();
    assert_eq!(cfg.export.redact_commands, defaults.export.redact_commands);
    assert_eq!(cfg.record.redact_commands, defaults.record.redact_commands);
    assert_eq!(cfg.alerts[0].hysteresis, defaults.alerts[0].hysteresis);
    // Check explicitly written settings; serde defaults alone could hide omissions.
    for section in ["export", "record"] {
        let table =
            sample.split(&format!("[{section}]")).nth(1).unwrap().split("\n[").next().unwrap();
        assert!(table.contains("redact_commands = true"), "{section} omits the redaction default");
    }
    assert!(sample.contains("hysteresis = 0.0"));
    let metrics = crabmon::serve::render_freshness(Some(1.0), false);
    for path in ["README.md", "docs/crabmon.1", "docs/DESIGN.md"] {
        let doc = read(path);
        for name in metrics
            .lines()
            .filter_map(|line| line.strip_prefix("# TYPE "))
            .filter_map(|line| line.split_whitespace().next())
        {
            assert!(doc.contains(name), "{path} omits {name}");
        }
        for setting in ["redact_commands", "hysteresis"] {
            assert!(doc.contains(setting), "{path} omits {setting}");
        }
    }
}
