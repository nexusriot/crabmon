//! Headless rendering: the whole dashboard is drawn onto a `TestBackend` and
//! the resulting buffer is asserted on, so panel content is verified without a
//! terminal or a screenshot.

mod common;

use ratatui::Terminal;
use ratatui::backend::TestBackend;

use common::{FakeSource, app, snapshot};
use crabmon::app::Mode;
use crabmon::ui::Layout;

/// Render `app` at the given size and return the screen as lines of text.
fn render(app: &mut crabmon::App, w: u16, h: u16) -> Vec<String> {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| crabmon::ui::draw(f, app)).unwrap();
    let buf = terminal.backend().buffer().clone();
    (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                // `cell` rather than the deprecated `get`: it returns an
                // Option instead of panicking, and a blank is the honest
                // reading of a cell the backend never wrote.
                .map(|x| buf.cell((x, y)).map_or(" ".to_string(), |c| c.symbol().to_string()))
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

fn screen(app: &mut crabmon::App, w: u16, h: u16) -> String {
    render(app, w, h).join("\n")
}

#[test]
fn the_dashboard_shows_every_panel() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    for needle in ["crabmon", "CPU", "Memory", "Swap", "Processes", "Network", "Sensors", "Disks"] {
        assert!(s.contains(needle), "{needle} missing from the dashboard:\n{s}");
    }
}

#[test]
fn the_cpu_title_says_where_the_time_went_and_swap_says_whether_it_is_paging() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("usr 30.5 sys 8.0 io 2.5 irq 1.0 st 3.0"), "no CPU mode summary:\n{s}");
    assert!(s.contains("in 512.0 KiB/s out 0 B/s"), "no swap rate:\n{s}");
    assert!(s.contains("42 majflt/s"), "no major-fault rate:\n{s}");
}

#[test]
fn a_source_without_cpu_modes_draws_the_old_title_rather_than_zeros() {
    let snap = crabmon::metrics::Snapshot { cpu_time: None, vm: None, ..snapshot() };
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("usr "), "a missing breakdown was drawn:\n{s}");
    assert!(!s.contains("majflt"), "a missing paging rate was drawn:\n{s}");
}

#[test]
fn memory_is_rendered_in_gibibytes_not_a_thousand_times_too_large() {
    // The bug that started the rewrite: 16 GB of RAM used to render as
    // "15292.6 GiB" because sysinfo bytes were treated as KiB.
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("14.9 GiB"), "expected real GiB in:\n{s}");
    assert!(!s.contains("15292"), "the KiB/bytes confusion is back:\n{s}");
}

#[test]
fn the_header_reports_host_load_and_uptime() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("testbox"), "{s}");
    assert!(s.contains("Debian 12"), "{s}");
    assert!(s.contains("0.86"), "load average missing:\n{s}");
    assert!(s.contains("up 04:27:00"), "uptime missing:\n{s}");
    assert!(s.contains("2c/4t"), "core counts missing:\n{s}");
}

#[test]
fn the_process_table_shows_the_new_columns() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    for header in ["PID", "USER", "CPU%", "MEM", "VIRT", "THR", "DISK", "TIME", "COMMAND"] {
        assert!(s.contains(header), "column {header} missing:\n{s}");
    }
    assert!(s.contains("firefox"), "{s}");
    assert!(s.contains("vlad"), "{s}");
}

#[test]
fn sensors_are_grouped_so_the_nvme_and_chassis_rows_stay_visible() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("coretemp ×2"), "grouping missing:\n{s}");
    assert!(s.contains("acpitz"), "acpitz pushed off the panel:\n{s}");
    assert!(s.contains("nvme"), "nvme pushed off the panel:\n{s}");
    // Ungrouped, the raw labels come back.
    a.cfg.group_sensors = false;
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("coretemp Core"), "{s}");
}

#[test]
fn the_network_panel_reports_physical_traffic_only_by_default() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("[phys]"), "{s}");
    assert!(s.contains("wlp67s0"), "{s}");
    assert!(!s.contains("\nlo "), "loopback must be hidden by default:\n{s}");

    a.cfg.show_virtual_ifaces = true;
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("[all]"), "{s}");
}

#[test]
fn disk_io_rates_reach_the_gauge_label() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    // The dm-0 mapping is what makes this non-zero on an encrypted root.
    assert!(s.contains("W 1.0 MiB/s"), "disk write rate missing:\n{s}");
}

#[test]
fn every_layout_renders_without_panicking_and_shows_its_own_content() {
    let expectations = [
        (Layout::Dashboard, "Processes"),
        (Layout::Processes, "COMMAND"),
        (Layout::Cpu, "CPU"),
        (Layout::Io, "Network"),
    ];
    for (layout, needle) in expectations {
        let mut a = app();
        a.cfg.layout = layout;
        a.tick();
        let s = screen(&mut a, 160, 48);
        assert!(s.contains(needle), "{:?} missing {needle}:\n{s}", layout);
    }
}

#[test]
fn the_cpu_layout_draws_one_row_per_core() {
    let mut a = app();
    a.cfg.layout = Layout::Cpu;
    a.tick();
    let s = screen(&mut a, 160, 48);
    for core in 0..4 {
        assert!(s.contains(&format!("{core} [")), "core {core} row missing:\n{s}");
    }
    assert!(s.contains("95.0%"), "the busy core's percentage is missing:\n{s}");

    // Narrow terminals stack the cores instead of overflowing sideways.
    let lines = render(&mut a, 40, 24);
    let stacked = lines.iter().filter(|l| l.contains(" [")).count();
    assert!(stacked >= 4, "cores did not stack on a narrow screen:\n{}", lines.join("\n"));
}

#[test]
fn the_tree_view_draws_indent_guides() {
    let mut a = app();
    a.cfg.tree = true;
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Processes (tree)"), "{s}");
    assert!(s.contains("└─") || s.contains("├─"), "no tree guides drawn:\n{s}");
}

#[test]
fn every_popup_renders_its_own_content() {
    let cases = [
        (Mode::Help, "quit"),
        (Mode::SignalMenu, "SIGKILL"),
        (Mode::ConfirmKill, "Confirm"),
        (Mode::Renice, "nice value"),
        (Mode::Affinity, "CPU list"),
        (Mode::Detail, "Parent"),
    ];
    for (mode, needle) in cases {
        let mut a = app();
        a.tick();
        a.select(0);
        a.mode = mode.clone();
        if matches!(mode, Mode::SignalMenu | Mode::ConfirmKill | Mode::Renice | Mode::Affinity) {
            a.target = Some(crabmon::app::Target {
                pid: 1,
                name: "systemd".into(),
                start_time_unix: 0,
                start_time_ticks: None,
            });
        }
        let s = screen(&mut a, 120, 40);
        assert!(s.contains(needle), "{mode:?} popup missing {needle}:\n{s}");
    }
}

#[test]
fn the_alert_popup_lists_rules_and_says_so_when_there_are_none() {
    let mut a = app();
    a.tick();
    a.mode = Mode::Alerts;
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("no alert rules configured"), "{s}");

    let mut cfg = common::config();
    cfg.alerts = crabmon::alerts::default_rules();
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.tick();
    a.mode = Mode::Alerts;
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("Rule"), "{s}");
    assert!(s.contains("disk-nearly-full"), "{s}");
    assert!(s.contains("FIRING"), "the /boot mount is at 98%:\n{s}");
}

#[test]
fn the_filter_prompt_and_its_errors_are_visible() {
    let mut a = app();
    a.tick();
    a.mode = Mode::Filter;
    a.filter_text = "re:[bad".into();
    a.filter_error = Some("bad regex: unclosed".into());
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Filter:"), "{s}");
    assert!(s.contains("bad regex"), "the error is not shown:\n{s}");
}

#[test]
fn a_firing_alert_takes_over_the_status_line() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::alerts::AlertRule {
        name: "disk-full".into(),
        kind: crabmon::alerts::AlertKind::Disk,
        threshold: 90.0,
        hysteresis: 0.0,
        for_secs: 0,
        over_secs: 0,
        below: false,
        query: String::new(),
        target: "/boot".into(),
        command: String::new(),
        command_clear: String::new(),
        ..Default::default()
    }];
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("ALERT"), "{s}");
    assert!(s.contains("disk-full"), "{s}");
}

#[test]
fn the_cgroup_panel_appears_only_when_the_process_is_confined() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("cgroup (container)"), "{s}");

    let mut plain = snapshot();
    plain.cgroup = None;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(plain)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("cgroup"), "the panel should be hidden:\n{s}");
}

#[test]
fn the_gpu_panel_marks_a_clock_ratio_as_an_estimate() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Intel i915"), "{s}");
    assert!(s.contains("~25%"), "the clock-ratio estimate is missing:\n{s}");
}

#[test]
fn tiny_and_awkward_terminal_sizes_never_panic() {
    for (w, h) in [(10, 3), (20, 6), (40, 10), (80, 24), (300, 100), (81, 7)] {
        let mut a = app();
        a.tick();
        let _ = screen(&mut a, w, h);
    }
}

#[test]
fn every_theme_renders() {
    for name in crabmon::theme::PRESETS {
        let mut a = crabmon::App::new(
            crabmon::Config { theme: name.into(), ..Default::default() },
            Box::new(FakeSource::single(snapshot())),
        );
        a.tick();
        let s = screen(&mut a, 120, 40);
        assert!(s.contains("testbox"), "theme {name} rendered nothing:\n{s}");
    }
}

#[test]
fn disabled_panels_disappear_from_the_dashboard() {
    let mut cfg = common::config();
    cfg.panels.net = false;
    cfg.panels.sensors = false;
    cfg.panels.header = false;
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("Sensors"), "{s}");
    assert!(!s.contains("Network"), "{s}");
    assert!(s.contains("Processes"), "the rest must still render:\n{s}");
}

#[test]
fn the_status_line_summarises_the_current_view() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("of 6 tasks"), "{s}");
    assert!(s.contains("[?] help"), "{s}");
}

#[test]
fn the_cpu_layout_shows_each_core_s_clock_speed() {
    // The README's CPU bullet promises "one bar per core and live clock speeds".
    let mut a = app();
    a.cfg.layout = Layout::Cpu;
    a.tick();
    let s = screen(&mut a, 160, 40);
    assert!(s.contains("2.40 GHz"), "per-core clocks missing:\n{s}");
    assert!(s.contains("800 MHz"), "the idle core's clock is missing:\n{s}");
}

/// A NIC whose queues all land on one core caps throughput with the rest
/// idle, and a machine-wide `si` share cannot show it.
#[test]
fn the_cpu_layout_shows_which_core_takes_the_interrupts() {
    use crabmon::metrics::irq::{IrqSample, IrqSource};
    let mut app = common::app();
    app.cfg.layout = crabmon::ui::Layout::Cpu;
    let cpus = app.snap.cpu.per_core.len().max(1);
    app.snap.irq = Some(IrqSample {
        cpus: (0..cpus as u32).collect(),
        hard_ps: vec![100.0; cpus],
        soft_ps: (0..cpus).map(|i| if i == 0 { 30_000.0 } else { 10.0 }).collect(),
        sources: vec![IrqSource {
            name: "NET_RX".into(),
            soft: true,
            rate: 30_100.0,
            busiest_cpu: 0,
            busiest_share: 0.94,
        }],
    });
    let screen = screen(&mut app, 120, 40);
    assert!(screen.contains("Interrupts"), "{screen}");
    assert!(screen.contains("NET_RX (soft)"), "{screen}");
    assert!(screen.contains("cpu0 94%"), "{screen}");
    assert!(screen.contains("30k"), "{screen}");

    // A short terminal keeps the chart rather than squeezing both.
    let short = crate::screen(&mut app, 120, 14);
    assert!(!short.contains("MOSTLY ON"), "{short}");
}

#[test]
fn the_cpu_layout_omits_the_clock_column_when_the_platform_has_no_frequencies() {
    let mut snap = snapshot();
    snap.cpu.freq_mhz = vec![0, 0, 0, 0];
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.layout = Layout::Cpu;
    a.tick();
    let s = screen(&mut a, 160, 40);
    assert!(!s.contains("MHz"), "an empty clock column should not be drawn:\n{s}");
    assert!(s.contains("95.0%"), "the bars must still render:\n{s}");
}

// ---------------------------------------------------------------- Tier A-C

#[test]
fn the_pressure_panel_shows_some_and_full_stall_time() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Pressure"), "{s}");
    // The fixture's IO pressure is the real reading from the dev machine.
    assert!(s.contains("2.6%") || s.contains("2.5%"), "io some/full missing:\n{s}");
    assert!(s.contains("io"), "{s}");
}

#[test]
fn a_machine_without_psi_says_so_instead_of_showing_zeros() {
    let mut snap = snapshot();
    snap.psi = Default::default();
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    // The panel is dropped entirely when there is nothing to show.
    assert!(!s.contains("Pressure"), "{s}");
}

#[test]
fn the_power_panel_shows_charge_draw_and_time_remaining() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Power (battery)"), "{s}");
    assert!(s.contains("BAT0"), "{s}");
    assert!(s.contains("98%"), "{s}");
    assert!(s.contains("-12.0 W"), "discharge rate missing:\n{s}");
    assert!(s.contains("left"), "time remaining missing:\n{s}");
}

#[test]
fn a_machine_with_no_battery_hides_the_power_panel() {
    let mut snap = snapshot();
    snap.power = Default::default();
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    assert!(!screen(&mut a, 160, 48).contains("Power"));
}

#[test]
fn the_process_table_gains_nice_and_trend_columns() {
    let mut a = app();
    for _ in 0..4 {
        a.tick();
    }
    let s = screen(&mut a, 200, 48);
    assert!(s.contains("NI"), "nice column missing:\n{s}");
    assert!(s.contains("TREND"), "sparkline column missing:\n{s}");
    // A sparkline is drawn from the accumulated per-process history.
    assert!(s.chars().any(|c| ('▁'..='█').contains(&c)), "no sparkline glyphs rendered:\n{s}");
}

#[test]
fn tagged_processes_are_marked_in_the_table() {
    let mut a = app();
    a.tick();
    a.select(0);
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char(' '),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("1 tagged"), "the tag count belongs in the title:\n{s}");
}

#[test]
fn pausing_is_visible_in_the_process_panel_title() {
    let mut a = app();
    a.tick();
    a.paused = true;
    assert!(screen(&mut a, 160, 48).contains("PAUSED"));
}

#[test]
fn the_grouped_view_replaces_the_process_table() {
    let mut a = app();
    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("By service"), "{s}");
    assert!(s.contains("GROUP"), "{s}");
    assert!(s.contains("PROCS"), "{s}");
    assert!(s.contains("firefox.service"), "{s}");
    // The flat table's own header is gone.
    assert!(!s.contains("COMMAND"), "{s}");
}

/// Per-container network is the honest version of the per-process byte count
/// the kernel does not keep, so the grouped view is where it belongs. The
/// column only appears when something in view actually has a namespace — a
/// machine running no containers should not be given a column of dashes.
#[test]
fn the_grouped_view_shows_container_network_only_when_there_is_some() {
    use crabmon::metrics::NetNamespace;

    let mut a = app();
    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    a.tick();
    assert!(!screen(&mut a, 160, 48).contains("NET"), "no namespaces, no column");

    let mut snap = common::snapshot();
    for p in &mut snap.procs {
        p.netns = Some(4_026_532_001);
        p.container = Some("abc123def456".into());
    }
    snap.netns = vec![NetNamespace {
        id: 4_026_532_001,
        container: Some("abc123def456".into()),
        rx_bps: 2_097_152.0,
        tx_bps: 1_048_576.0,
        procs: snap.procs.len(),
        ..Default::default()
    }];
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(crabmon::record::ReplaySource::from_frames(vec![snap], "t")),
    );
    a.cfg.group_by = crabmon::metrics::GroupBy::Container;
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("NET"), "{s}");
    assert!(s.contains("abc123def456"), "{s}");
    // 3 MiB/s across the namespace, counted once rather than once per process.
    assert!(s.contains("3.0M"), "{s}");
}

#[test]
fn a_container_group_is_drawn_by_name_with_its_throttling_and_oom_kills() {
    use crabmon::metrics::cgroup::CgroupStat;

    let mut snap = common::snapshot();
    for p in &mut snap.procs {
        p.container = Some("abc123def456".into());
        p.container_name = Some("payments-api".into());
    }
    snap.cgroups = vec![CgroupStat {
        path: "/system.slice/docker-abc123def456.scope".into(),
        name: "abc123def456".into(),
        container: true,
        container_name: Some("payments-api".into()),
        mem_current: Some(400 << 20),
        mem_max: Some(512 << 20),
        throttled_ratio: Some(0.42),
        oom_kills: Some(3),
        ..Default::default()
    }];
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(crabmon::record::ReplaySource::from_frames(vec![snap], "t")),
    );
    a.cfg.group_by = crabmon::metrics::GroupBy::Container;
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("payments-api"), "the name, not the id:\n{s}");
    assert!(!s.contains("abc123def456"), "the id stands behind the name:\n{s}");
    for needle in ["THROTL", "42%", "OOM"] {
        assert!(s.contains(needle), "{needle} missing:\n{s}");
    }
}

#[test]
fn a_machine_with_no_quotas_and_no_kills_gets_no_throttle_or_oom_columns() {
    let mut a = app();
    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("THROTL") && !s.contains("OOM"), "{s}");
}

#[test]
fn the_network_panel_says_how_tcp_is_doing_not_just_how_much_moved() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(
        s.contains("tcp 87 est 40 tw 3 cw · ct 88% · retr 2.5% · drop 4.0/s"),
        "no TCP health line:\n{s}"
    );
}

#[test]
fn a_degraded_array_is_named_in_the_disks_title_and_listed_first() {
    use crabmon::metrics::storage::{ArrayState, StorageArray};
    let mut snap = snapshot();
    snap.storage = vec![
        StorageArray {
            kind: "md".into(),
            name: "md0".into(),
            level: "raid1".into(),
            state: ArrayState::Rebuilding,
            detail: "[2/1] [U_]".into(),
            progress: Some(12.6),
            activity: Some("recovery".into()),
            errors: None,
            smart: None,
        },
        StorageArray {
            kind: "zfs".into(),
            name: "tank".into(),
            state: ArrayState::Healthy,
            detail: "ONLINE".into(),
            ..Default::default()
        },
    ];
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("! md0 rebuilding"), "no warning in the title:\n{s}");
    assert!(s.contains("md0 raid1 rebuilding [2/1] [U_] recovery 12.6%"), "{s}");
    assert!(s.contains("tank zfs ok ONLINE"), "{s}");
    assert!(!s.contains("tank ok,"), "a healthy pool is not in the warning:\n{s}");
}

/// A healthy SMART disk is not news and waits for room after the mounts; a
/// failing one goes up with the arrays and into the title.
#[test]
fn smart_disks_are_drawn_failing_first_and_healthy_last() {
    use crabmon::metrics::storage::{ArrayState, StorageArray};
    let disk = |name: &str, state, detail: &str| StorageArray {
        kind: "smart".into(),
        name: name.into(),
        level: "WDC WD40EFRX".into(),
        state,
        detail: detail.into(),
        ..Default::default()
    };
    let mut snap = snapshot();
    snap.storage = vec![
        disk("sdb", ArrayState::Degraded, "8 reallocated 38°C"),
        disk("sda", ArrayState::Healthy, "36°C"),
    ];
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let lines = render(&mut a, 160, 48);
    let s = lines.join("\n");
    assert!(s.contains("! sdb degraded"), "no warning in the title:\n{s}");
    assert!(!s.contains("sda ok,"), "a healthy disk is not in the warning:\n{s}");
    let row = |needle: &str| lines.iter().position(|l| l.contains(needle));
    let failing = row("sdb WDC WD40EFRX degraded 8 reallocated").expect("failing disk drawn");
    let healthy = row("sda WDC WD40EFRX ok 36°C").expect("healthy disk drawn with room to spare");
    let mount = row("/boot").expect("a mount drawn");
    assert!(failing < mount && mount < healthy, "order: {failing} {mount} {healthy}\n{s}");
}

/// `E` lists what happened, newest first.
#[test]
fn the_events_popup_lists_what_happened() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("Events"), "{s}");
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('E'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("nothing has happened yet"), "{s}");
    a.apply_silence(crabmon::silence::SilenceRequest::For { secs: 600, rule: None });
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Events · newest first"), "{s}");
    assert!(s.contains("action") && s.contains("silenced every rule until"), "{s}");
}

#[test]
fn a_machine_without_arrays_draws_the_disks_panel_as_before() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(!s.contains("! "), "no warning without arrays:\n{s}");
}

/// A fleet row has to answer "which machine" before anyone has picked one,
/// so every host is drawn whether or not it is the selected one.
#[test]
fn the_fleet_table_draws_a_row_per_host() {
    use crabmon::fleet::FleetSource;
    use crabmon::metrics::{CpuSample, HostInfo, MetricSource, Snapshot};

    let host = |name: &str, cpu: f32| -> Box<dyn MetricSource> {
        Box::new(common::FakeSource::single(Snapshot {
            host: HostInfo {
                hostname: name.into(),
                uptime_secs: 90_061,
                load: [1.5, 1.0, 0.8],
                ..Default::default()
            },
            cpu: CpuSample { per_core: vec![cpu], freq_mhz: vec![] },
            mem: crabmon::metrics::MemSample {
                total: 16_000_000_000,
                used: 8_000_000_000,
                ..Default::default()
            },
            taken_at_unix: 1_700_000_000,
            ..Default::default()
        }))
    };
    let fleet = FleetSource::new(vec![
        ("web-1".into(), host("web-1", 12.0)),
        ("db-1".into(), host("db-1", 95.0)),
    ]);

    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=90", 0).unwrap()];
    let mut a = crabmon::App::new(cfg, Box::new(fleet));
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.tick();
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('>'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 24);

    assert!(s.contains("ALERT"), "{s}");
    assert!(s.contains("HOST↑"), "the sorted column is marked: {s}");
    let db = s.lines().find(|l| l.contains("db-1") && l.contains("95.0")).expect(&s);
    assert!(db.trim_end().contains("    1 "), "db-1 has one rule firing: {db}");
    assert!(s.contains("Fleet"), "{s}");
    assert!(s.contains("2 hosts"), "{s}");
    assert!(s.contains("web-1"), "{s}");
    assert!(s.contains("db-1"), "the unselected host must be drawn too: {s}");
    assert!(s.contains("95.0"), "its numbers too, not just its name: {s}");
    assert!(s.contains("LOAD"), "{s}");
}

/// One unreachable machine is one bad row. Drawing it as zeroes would say the
/// host is idle, which is the opposite of what is happening.
#[test]
fn an_unreachable_host_explains_itself_instead_of_reading_as_idle() {
    use crabmon::fleet::FleetSource;
    use crabmon::metrics::{MetricSource, Snapshot};

    struct Down;
    impl MetricSource for Down {
        fn snapshot(&mut self, _dt: std::time::Duration) -> Snapshot {
            Snapshot::default()
        }
        fn error(&self) -> Option<String> {
            Some("db-9: No route to host".into())
        }
    }

    let fleet = FleetSource::new(vec![("db-9".into(), Box::new(Down) as Box<dyn MetricSource>)]);
    let mut a = crabmon::App::new(common::config(), Box::new(fleet));
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    let s = screen(&mut a, 160, 24);

    assert!(s.contains("unreachable"), "{s}");
    assert!(s.contains("No route"), "the reason belongs on the row: {s}");
}

/// Five database hosts, the last of them busy, behind crabmons of two ages.
fn a_group_with_an_odd_one() -> crabmon::App {
    use crabmon::link::{Demand, FarEnd};
    use crabmon::metrics::MetricSource;

    let sources = (0..5).map(|i| {
        let mut snap = snapshot();
        snap.cpu.per_core = vec![if i == 4 { 92.0 } else { 11.0 }];
        let demand = Demand::default();
        demand.meet(match i {
            0 => FarEnd::parse(b"crabmon 0.18.0").unwrap(),
            _ => FarEnd::this(),
        });
        let source: Box<dyn MetricSource> = Box::new(common::Fed(snap, demand));
        (format!("db-{i}"), source)
    });
    let mut cfg = common::config();
    cfg.fleet_groups = vec![crabmon::fleet::FleetGroup {
        name: "db".into(),
        hosts: (0..5).map(|i| format!("db-{i}")).collect(),
    }];
    let fleet = crabmon::fleet::FleetSource::new(sources.collect());
    let mut a = crabmon::App::new(cfg, Box::new(fleet));
    a.cfg.layout = Layout::Fleet;
    a.tick();
    a.tick();
    a
}

#[test]
fn the_fleet_table_marks_the_odd_host_and_the_old_crabmon() {
    let mut a = a_group_with_an_odd_one();
    let s = screen(&mut a, 180, 24);
    let row = |host: &str| s.lines().find(|l| l.contains(host)).expect(&s).to_string();
    assert!(row("db-4").contains("≠ cpu 92% against 11% in @db"), "{s}");
    assert_eq!(s.matches('≠').count(), 1, "only that one: {s}");
    assert!(row("db-0").contains("crabmon 0.18.0, always sends everything"), "{s}");
    assert!(row("db-1").contains(&format!("crabmon {}", env!("CARGO_PKG_VERSION"))), "{s}");
    assert!(!row("db-1").contains("always"), "{s}");
    // What is wrong with a host does not push out what it runs.
    assert!(row("db-4").contains("@db · crabmon "), "{s}");
}

#[test]
fn a_fleet_search_lists_matches_by_host_and_who_has_not_answered() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut a = a_group_with_an_odd_one();
    let press = |a: &mut crabmon::App, c| a.on_key(KeyEvent::new(c, KeyModifiers::NONE));
    press(&mut a, KeyCode::Char('/'));
    assert!(screen(&mut a, 160, 30).contains("Processes on every host"));
    for c in "name:sshd".chars() {
        press(&mut a, KeyCode::Char(c));
    }
    press(&mut a, KeyCode::Enter);
    let s = screen(&mut a, 160, 30);
    assert!(s.contains("not answered: "), "they have only just been asked: {s}");
    a.tick();
    let s = screen(&mut a, 160, 30);
    assert!(!s.contains("not answered"), "{s}");
    for host in 0..5 {
        let named = |l: &&str| l.contains(&format!("db-{host}")) && l.contains("sshd");
        assert!(s.lines().any(|l| named(&l)), "db-{host}: {s}");
    }
}

/// The layout is reachable by name on a single-host run, so it has to say what
/// it is for rather than drawing an empty table.
#[test]
fn the_fleet_layout_on_a_single_host_explains_what_it_is_for() {
    let mut a = app();
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    let s = screen(&mut a, 160, 24);
    assert!(s.contains("no fleet"), "{s}");
    assert!(s.contains("--remote"), "{s}");
}

#[test]
fn a_replay_shows_its_position_in_the_status_line() {
    let frames: Vec<crabmon::Snapshot> = (0..8).map(|_| snapshot()).collect();
    let source = crabmon::record::ReplaySource::from_frames(frames, "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("frame"), "{s}");
    assert!(s.contains("/8"), "{s}");
    assert!(s.contains("run.jsonl"), "{s}");
}

#[test]
fn the_audit_log_popup_renders_entries_and_an_empty_state() {
    let mut a = app();
    a.tick();
    a.mode = Mode::AuditLog;
    assert!(screen(&mut a, 120, 40).contains("action log is disabled"));

    a.audit_path = Some(std::path::PathBuf::from("/tmp/whatever.log"));
    a.audit_entries = vec![
        "1788297407\tsignal SIGTERM\tpid=4242\tname=firefox\tok".into(),
        "1788297400\trenice 5\tpid=1\tname=init\tfailed: Operation not permitted".into(),
    ];
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("SIGTERM"), "{s}");
    assert!(s.contains("firefox"), "{s}");
    assert!(s.contains("failed"), "{s}");
    assert!(s.contains("Action"), "{s}");
}

#[test]
fn the_detail_pane_shows_service_and_container() {
    let mut a = app();
    a.tick();
    a.select(0);
    a.mode = Mode::Detail;
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("Service"), "{s}");
    assert!(s.contains("Container"), "{s}");
}

#[test]
fn memory_shows_how_much_of_the_usage_is_reclaimable_cache() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    // buffers + cached + sreclaimable from the fixture is 6.0 GiB.
    assert!(s.contains("6.0 GiB cache") || s.contains("cache"), "{s}");
}

#[test]
fn a_filesystem_low_on_inodes_says_so() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 160, 48);
    // /boot in the fixture is 98% full by bytes but 99% by inodes.
    assert!(s.contains("inode"), "inode pressure is not surfaced:\n{s}");
}

#[test]
fn an_unreachable_remote_host_explains_the_empty_dashboard() {
    struct BrokenRemote;
    impl crabmon::MetricSource for BrokenRemote {
        fn snapshot(&mut self, _dt: std::time::Duration) -> crabmon::Snapshot {
            crabmon::Snapshot::default()
        }
        fn label(&self) -> Option<String> {
            Some("remote build01 UNREACHABLE — ssh: Could not resolve hostname".into())
        }
    }
    let mut a = crabmon::App::new(common::config(), Box::new(BrokenRemote));
    let s = screen(&mut a, 140, 30);
    assert!(s.contains("UNREACHABLE"), "{s}");
    assert!(s.contains("build01"), "{s}");
}

#[test]
fn a_pinned_row_is_marked_and_hoisted_to_the_top() {
    let mut app = common::app();
    app.cfg.layout = crabmon::ui::Layout::Processes;
    screen(&mut app, 120, 24);
    app.select(app.index_of_pid(1).expect("systemd"));
    app.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('f'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let screen = screen(&mut app, 120, 24);
    // The marker column means a pinned row is recognisable in the mono theme
    // too, where the only other cue would be a colour it does not paint.
    assert!(screen.contains('▸'), "no pin marker on screen:\n{screen}");
    let first_row = screen.lines().find(|l| l.contains("systemd")).expect("systemd row");
    assert!(first_row.contains('▸'), "{first_row}");
}

#[test]
fn a_tagged_row_is_marked_without_relying_on_colour() {
    let mut app = common::app();
    app.cfg.layout = crabmon::ui::Layout::Processes;
    // Draw once so the table has told `App` its real page size; otherwise
    // tagging scrolls the row being tested off the top.
    screen(&mut app, 120, 24);
    app.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char(' '),
        crossterm::event::KeyModifiers::NONE,
    ));
    let screen = screen(&mut app, 120, 24);
    assert!(screen.contains('•'), "no tag marker on screen:\n{screen}");
}

#[test]
fn the_grouped_view_shows_a_cursor_and_a_position() {
    let mut app = common::app();
    app.cfg.group_by = crabmon::metrics::GroupBy::Service;
    let screen = screen(&mut app, 120, 10);
    assert!(screen.contains("By service"), "{screen}");
    assert!(screen.contains("GROUP"), "{screen}");
    // The aggregate table now has a real selection, so something is highlighted.
    assert!(app.groups().len() > 1);
}

#[test]
fn a_truncated_popup_says_there_is_more_of_it() {
    // Silently dropping the rows past the bottom made a half-shown key list
    // look like the whole key list.
    let mut app = common::app();
    app.mode = crabmon::Mode::Help;
    let screen = screen(&mut app, 100, 16);
    let total = crabmon::ui::popups::KEYS.len();
    assert!(screen.contains(&format!("of {total}")), "the help popup hides its length:\n{screen}");
    assert!(screen.contains("scroll"), "{screen}");
}

#[test]
fn the_detail_pane_lists_listening_ports_and_socket_count() {
    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    app.detail_sockets = vec![crabmon::metrics::sockets::Socket {
        protocol: "tcp".into(),
        local: "0.0.0.0:8080".into(),
        remote: "0.0.0.0:0".into(),
        state: "LISTEN".into(),
    }];
    let screen = screen(&mut app, 120, 60);
    assert!(screen.contains("Listening"), "{screen}");
    assert!(screen.contains("8080"), "{screen}");
}

/// "Which log is filling the disk" and "what is this wedged process still
/// holding" are questions a monitor is open for, and the answer used to mean
/// leaving it for `lsof` — which loses the process you were looking at.
#[test]
fn the_detail_pane_lists_the_files_the_process_has_open() {
    use crabmon::metrics::fds::OpenFile;

    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    app.detail_files = Some(vec![
        OpenFile { fd: 0, target: "/dev/null".into() },
        OpenFile { fd: 3, target: "/var/log/crabmon-test.log".into() },
        OpenFile { fd: 4, target: "pipe:[90210]".into() },
    ]);
    let screen = screen(&mut app, 120, 60);

    assert!(screen.contains("Open files"), "{screen}");
    assert!(screen.contains("crabmon-test.log"), "the path itself must be shown: {screen}");
    assert!(screen.contains("fd 3"), "{screen}");
    // Pipes and anonymous inodes are listed but not counted as files: a
    // process holding three pipes is not a process holding three files.
    assert!(screen.contains("pipe:[90210]"), "{screen}");
    assert!(screen.contains("2 files"), "{screen}");
}

/// The dashboard shows memory *now*; the process that was killed is by
/// definition no longer in the table.
#[test]
fn the_kernel_panel_names_what_was_killed_and_when() {
    let mut app = common::app();
    app.snap.host.uptime_secs = 2_000;
    app.snap.kernel = vec![
        crabmon::metrics::kmsg::parse_record(
            "4,1,1234567890,-;Out of memory: Killed process 4242 (postgres)",
        )
        .unwrap(),
    ];

    let screen = screen(&mut app, 120, 50);
    assert!(screen.contains("Kernel"), "{screen}");
    assert!(screen.contains("OOM"), "{screen}");
    assert!(screen.contains("postgres"), "{screen}");
}

/// "Nothing has gone wrong" and "I am not allowed to look" are different
/// answers, and only one of them is reassuring.
#[test]
fn an_unreadable_kernel_log_says_why_rather_than_showing_an_empty_panel() {
    let mut app = common::app();
    app.snap.kernel_unreadable = Some("needs root or dmesg_restrict=0".into());

    let screen = screen(&mut app, 120, 50);
    assert!(screen.contains("unreadable"), "{screen}");
    assert!(screen.contains("dmesg_restrict"), "{screen}");
}

/// A healthy machine should not carry a panel that says "nothing reported"
/// for ever.
#[test]
fn a_quiet_readable_kernel_log_takes_no_space_at_all() {
    let mut app = common::app();
    app.snap.kernel.clear();
    app.snap.kernel_unreadable = None;
    let screen = screen(&mut app, 120, 50);
    assert!(!screen.contains("Kernel"), "an idle panel took space: {screen}");
}

/// "Why did the OOM killer pick *that* process" is the most common
/// postmortem question a monitor is asked, and nothing on any panel could
/// answer it.
#[test]
fn the_detail_pane_says_how_a_process_stands_with_the_oom_killer() {
    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    app.detail_oom = crabmon::metrics::procdetail::OomScore { score: Some(820), adj: Some(500) };
    app.detail_ioprio =
        Some(crabmon::metrics::ioprio::IoPriority::new(crabmon::metrics::ioprio::IoClass::Idle, 0));
    app.detail_cgroup = Some("/system.slice/nginx.service".into());

    let screen = screen(&mut app, 120, 60);
    assert!(screen.contains("OOM score"), "{screen}");
    assert!(screen.contains("820"), "{screen}");
    assert!(screen.contains("adj +500"), "the thumb on the scale is the point: {screen}");
    assert!(screen.contains("IO prio"), "{screen}");
    assert!(screen.contains("idle"), "{screen}");
    assert!(screen.contains("nginx.service"), "{screen}");
}

/// WAIT% says a process is blocked; the pane has to say on what — the
/// syscall, the file behind its descriptor, and the kernel stack under it.
#[test]
fn the_detail_pane_says_where_a_process_is_stuck_in_the_kernel() {
    use crabmon::metrics::kstack::{KernelWait, Stack, Syscall};

    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    let pid = app.selected_row().expect("the fixture has processes").pid;
    app.detail_files =
        Some(vec![crabmon::metrics::fds::OpenFile { fd: 7, target: "/mnt/nfs/data.db".into() }]);
    app.detail_kwait = Some(KernelWait {
        readable: true,
        tid: pid,
        state: Some('D'),
        wchan: Some("rpc_wait_bit_killable".into()),
        syscall: Syscall::In { nr: 0, name: Some("read"), fd: Some(7) },
        stack: Stack::Frames(vec!["rpc_wait_bit_killable [sunrpc]".into(), "nfs_read".into()]),
        threads: vec![("rpc_wait_bit_killable".into(), 1)],
        thread_total: 1,
        kernel_thread: false,
    });

    let screen = screen(&mut app, 120, 80);
    assert!(screen.contains("Wchan"), "{screen}");
    assert!(screen.contains("read on fd 7 → /mnt/nfs/data.db"), "{screen}");
    assert!(screen.contains("2 frames, listed below"), "{screen}");
    assert!(screen.contains("rpc_wait_bit_killable [sunrpc]"), "{screen}");

    // Without root the stack is withheld, and the pane says why.
    app.detail_kwait = Some(KernelWait { stack: Stack::NeedsRoot, ..Default::default() });
    let screen = crate::screen(&mut app, 120, 80);
    assert!(screen.contains("needs root"), "{screen}");
    assert!(screen.contains("not readable"), "{screen}");
}

/// A monitor is a thing people screenshot into tickets and project onto a
/// wall during an incident.
#[test]
fn the_detail_pane_shows_environment_names_but_withholds_credentials() {
    use crabmon::metrics::procdetail::EnvVar;

    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    app.detail_env = Some(vec![
        EnvVar { name: "PATH".into(), value: "/usr/bin".into(), hidden: false },
        EnvVar { name: "AWS_SECRET_ACCESS_KEY".into(), value: String::new(), hidden: true },
    ]);

    let screen = screen(&mut app, 120, 70);
    assert!(screen.contains("PATH=/usr/bin"), "{screen}");
    assert!(
        screen.contains("AWS_SECRET_ACCESS_KEY"),
        "knowing it is set is the point, so the name must not be truncated: {screen}"
    );
    assert!(screen.contains("<hidden>"), "{screen}");
    assert!(screen.contains("1 withheld"), "the summary has to admit it: {screen}");
}

/// A process whose fd table belongs to someone else is not a process holding
/// nothing, and the pane has to say which of the two it is.
#[test]
fn an_unreadable_fd_table_says_so_rather_than_showing_no_files() {
    let mut app = common::app();
    app.mode = crabmon::Mode::Detail;
    // The environment line draws the same distinction, so it is pinned here
    // to keep this test about the fd table.
    app.detail_env = Some(Vec::new());
    app.detail_files = None;
    assert!(screen(&mut app, 120, 60).contains("not readable"));

    app.detail_files = Some(Vec::new());
    let screen = screen(&mut app, 120, 60);
    assert!(screen.contains("Open files"), "{screen}");
    assert!(!screen.contains("not readable"), "an empty table is readable: {screen}");
}

#[test]
fn a_stalled_sampler_says_so_rather_than_looking_frozen() {
    struct Stuck(crabmon::Snapshot);
    impl crabmon::MetricSource for Stuck {
        fn snapshot(&mut self, _dt: std::time::Duration) -> crabmon::Snapshot {
            self.0.clone()
        }
        fn frame_id(&self) -> Option<u64> {
            Some(3)
        }
    }
    let mut app = crabmon::App::new(common::config(), Box::new(Stuck(common::snapshot())));
    app.tick();
    assert!(screen(&mut app, 100, 20).contains("sampling"));
}

#[test]
fn the_sampling_notice_never_buries_the_source_label() {
    // A remote host that only said "sampling…" would be exactly the
    // unexplained blank dashboard the UNREACHABLE banner exists to prevent.
    struct Unreachable(crabmon::Snapshot);
    impl crabmon::MetricSource for Unreachable {
        fn snapshot(&mut self, _dt: std::time::Duration) -> crabmon::Snapshot {
            self.0.clone()
        }
        fn frame_id(&self) -> Option<u64> {
            Some(3)
        }
        fn label(&self) -> Option<String> {
            Some("remote build-server UNREACHABLE - no route to host".into())
        }
    }
    let mut app = crabmon::App::new(common::config(), Box::new(Unreachable(common::snapshot())));
    app.tick();
    let screen = screen(&mut app, 160, 20);
    assert!(screen.contains("UNREACHABLE"), "{screen}");
    assert!(screen.contains("sampling"), "{screen}");
}

#[test]
fn the_fd_column_appears_only_when_descriptors_are_being_counted() {
    // Without `[procs] fds` nothing has a count, so a column of dashes would
    // be a column of nothing.
    let mut a = app();
    a.tick();
    assert!(!screen(&mut a, 160, 48).contains("FD"), "unasked-for column");

    let mut cfg = common::config();
    cfg.procs.fds = true;
    let mut snap = snapshot();
    for (i, p) in snap.procs.iter_mut().enumerate() {
        p.fds = Some(40 + i as u32 * 10);
        p.fd_limit = Some(1024);
    }
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("FD"), "the column is missing:\n{s}");
    assert!(s.contains(" 40"), "the count is missing:\n{s}");
}

#[test]
fn a_process_near_its_descriptor_limit_reads_as_a_percentage_not_a_count() {
    // 1000 descriptors means nothing on its own; 98% of the limit is the whole
    // story, and only one of the two fits in the column.
    let mut cfg = common::config();
    cfg.procs.fds = true;
    let mut snap = snapshot();
    for p in snap.procs.iter_mut() {
        p.fds = Some(1004);
        p.fd_limit = Some(1024);
    }
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("98%"), "expected the share of the limit in:\n{s}");
}

#[test]
fn the_detail_pane_charts_what_the_process_has_been_doing() {
    // One sample cannot answer "is this leaking or is it just big", and
    // leaving the program to find out loses the process.
    let mut a = app();
    for _ in 0..6 {
        a.tick();
    }
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    assert_eq!(a.mode, Mode::Detail);
    let s = screen(&mut a, 120, 48);
    for needle in ["CPU trend", "RSS trend", "IO trend", "peak"] {
        assert!(s.contains(needle), "{needle} missing from the detail pane:\n{s}");
    }
}

#[test]
fn a_process_with_no_history_yet_says_so_rather_than_drawing_a_flat_line() {
    // A blank sparkline reads as a measured, idle process.
    let mut a = app();
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 120, 46);
    assert!(s.contains("no history yet"), "{s}");
}

#[test]
fn the_detail_pane_reports_descriptors_against_the_limit_that_bounds_them() {
    let mut cfg = common::config();
    cfg.procs.fds = true;
    let mut snap = snapshot();
    for p in snap.procs.iter_mut() {
        p.fds = Some(900);
        p.fd_limit = Some(1024);
    }
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snap)));
    a.tick();
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 120, 44);
    assert!(s.contains("900 / 1024 max"), "{s}");
    assert!(s.contains("88%"), "{s}");
}

#[test]
fn a_saturated_disk_is_labelled_busy_even_when_it_is_nearly_empty() {
    // The failure a capacity gauge and a throughput figure both hide.
    let mut snap = snapshot();
    snap.disks[0].util = Some(0.97);
    snap.disks[0].await_ms = Some(11.2);
    snap.disks[0].read_bps = 4_000_000.0;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("97% busy"), "expected the utilisation in:\n{s}");
}

/// A replay's status line shows where it is in the recording and where the
/// markers are.
#[test]
fn a_replay_draws_its_markers_on_a_bar_in_the_status_line() {
    use crabmon::record::{Marker, MarkerKind, ReplaySource, Timeline};
    let frames: Vec<_> = (0..40).map(|_| crabmon::Snapshot::default()).collect();
    let mut a =
        crabmon::App::new(common::config(), Box::new(ReplaySource::from_frames(frames, "rec")));
    a.tick();
    a.set_replay_timeline(Timeline {
        gaps: Vec::new(),
        at_unix: (0..40).collect(),
        markers: vec![
            Marker { position: 30, kind: MarkerKind::Alert, label: "hot".into() },
            Marker { position: 20, kind: MarkerKind::Kernel, label: "oom".into() },
        ],
    });
    let s = screen(&mut a, 160, 24);
    let status = s.lines().last().unwrap_or_default().to_string();
    let before_label = status.split(" replay").next().unwrap_or_default();
    let bar: String = before_label.chars().filter(|c| matches!(c, '●' | '!' | 'k' | '─')).collect();
    let at = |c: char| bar.chars().position(|x| x == c).expect(&status);
    assert!(at('●') < at('k'), "drawing has only moved a few frames in: {status}");
    assert!(at('k') < at('!'), "the kernel event comes before the alert: {status}");
}

/// A crash-looping service has nothing running at most samples, and a
/// failed one nothing at all, so grouping what runs left them out. They get
/// rows of their own, first, and the header says so on every layout.
#[test]
fn units_in_trouble_are_shown_even_with_no_processes_and_named_in_the_header() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let mut snap = common::snapshot();
    snap.units = vec![
        UnitHealth {
            name: "api.service".into(),
            active: "activating".into(),
            sub: "auto-restart".into(),
            restarts: 12,
            recent_restarts: 7,
            state: UnitState::CrashLoop,
            ..Default::default()
        },
        UnitHealth {
            name: "backup.service".into(),
            active: "failed".into(),
            result: "exit-code".into(),
            exit_status: Some(2),
            state: UnitState::Failed,
            ..Default::default()
        },
    ];
    let mut a = crabmon::App::new(common::config(), Box::new(common::FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("1 unit failed, 1 crash-looping"), "the header says it: {s}");
    assert!(!s.contains("UNIT "), "the column is the grouped view's: {s}");

    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("UNIT"), "{s}");
    let api = s.lines().find(|l| l.contains("api.service")).expect(&s);
    assert!(api.contains("crash-loop 7×/10m"), "{api}");
    let backup = s.lines().find(|l| l.contains("backup.service")).expect(&s);
    assert!(backup.contains("failed (exit 2)"), "{backup}");
    let firefox = s.lines().position(|l| l.contains("firefox.service")).expect(&s);
    let first = s.lines().position(|l| l.contains("api.service") || l.contains("backup.service"));
    assert!(first.unwrap() < firefox, "broken services come before busy ones: {s}");
}

/// Found replaying a real recording: an alert firing in the replay took the
/// whole status line, so the bar — the one thing that says where in the
/// recording you are — vanished, and with it every "jumped to" message.
#[test]
fn a_replay_keeps_its_bar_when_an_alert_fires() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=0", 0).unwrap()];
    let frames: Vec<_> = (0..10).map(|_| common::snapshot()).collect();
    let mut a =
        crabmon::App::new(cfg, Box::new(crabmon::record::ReplaySource::from_frames(frames, "rec")));
    a.tick();
    assert!(!a.active_alerts.is_empty(), "the rule fires in the replay");
    let s = screen(&mut a, 160, 24);
    let status = s.lines().last().unwrap_or_default();
    assert!(status.contains("frame ") && status.contains('●'), "{status}");
    assert!(status.contains("ALERT"), "the alert is still said: {status}");

    // A jump is a gap: the alert of the frame left behind is not carried.
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char(']'),
        crossterm::event::KeyModifiers::NONE,
    ));
    assert!(a.active_alerts.is_empty());
}

/// Found live: a notification that failed while its alert was firing said so
/// on the status line — which the alert owned — and nowhere else.
#[test]
fn delivery_notes_and_key_feedback_are_visible_while_an_alert_fires() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=0", 0).unwrap()];
    let mut a = crabmon::App::new(cfg, Box::new(common::FakeSource::single(common::snapshot())));
    a.tick();
    assert!(!a.active_alerts.is_empty());

    a.set_status("notify ops failed (timed out, curl exit 28)");
    let s = screen(&mut a, 160, 30);
    let status = s.lines().last().unwrap_or_default();
    assert!(status.contains("curl exit 28") && status.contains("ALERT"), "{status}");

    a.alert_notes.push_back((1_700_000_000, "notify ops failed (timed out, curl exit 28)".into()));
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('!'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 30);
    let popup = s.lines().filter(|l| l.contains("curl exit 28")).count();
    assert!(popup >= 2, "kept in the alerts popup, not only the status line:\n{s}");
}

/// Found at 80×24 against a real host: the header clipped `1 unit failed`
/// to `1 unit fai` behind a long hostname, and the grouped view squeezed the
/// UNIT column to `fail` while empty LIMIT and NET columns kept their room.
#[test]
fn unit_trouble_survives_a_narrow_terminal() {
    use crabmon::metrics::NetNamespace;
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let mut snap = common::snapshot();
    snap.host.hostname = "vps0000000.example-host.net".into();
    snap.units = vec![UnitHealth {
        name: "cm3-oom.service".into(),
        active: "failed".into(),
        result: "oom-kill".into(),
        state: UnitState::Failed,
        ..Default::default()
    }];
    // Something in view with a namespace and a limit, so NET and LIMIT want
    // their columns too.
    for p in &mut snap.procs {
        p.netns = Some(9);
        p.service = Some("app.service".into());
    }
    snap.netns = vec![NetNamespace { id: 9, rx_bps: 5.0, ..Default::default() }];
    let mut a = crabmon::App::new(common::config(), Box::new(common::FakeSource::single(snap)));
    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    a.tick();
    let s = screen(&mut a, 80, 24);
    let header = s.lines().nth(1).unwrap_or_default();
    assert!(header.contains("1 unit failed") || header.contains("1 failed"), "{header}");
    let row = s.lines().find(|l| l.contains("cm3-oom")).expect(&s);
    assert!(row.contains("oom-kill"), "the reason survives: {row}\n{s}");
    assert!(!header.contains("failed2c") && !header.contains("failed1 cpu"), "{header}");
}

/// Found at 50 columns against a real host: even the compact warning was
/// wider than the left half and ran into the CPU count, `1 failed, 1 lo1 cpu`.
#[test]
fn a_very_narrow_header_keeps_a_gap_after_the_unit_warning() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let mut snap = common::snapshot();
    snap.host.hostname = "vps0000000.example-host.net".into();
    let unit = |name: &str, state| UnitHealth { name: name.into(), state, ..Default::default() };
    snap.units =
        vec![unit("a.service", UnitState::Failed), unit("b.service", UnitState::CrashLoop)];
    let mut a = crabmon::App::new(common::config(), Box::new(common::FakeSource::single(snap)));
    a.tick();
    for width in [50u16, 60, 80, 120] {
        let s = screen(&mut a, width, 24);
        let header = s.lines().nth(1).unwrap_or_default().to_string();
        let cores = header.find("2c/4t").expect(&header);
        let before: String = header.chars().take(header[..cores].chars().count()).collect();
        assert!(before.ends_with(' '), "{width} columns, no gap before the right half: {header}");
        assert!(header.contains("failed"), "{width} columns: {header}");
    }

    // Found regenerating the README snapshot: at 100 columns the OS name was
    // cut to `Debian 1…` for a gap the right half did not need.
    let mut quiet = common::snapshot();
    quiet.host.hostname = "vps0000000.example-host.net".into();
    quiet.host.os = "Linux (Ubuntu 26.04)".into();
    quiet.host.kernel = "7.0.0-42-generic".into();
    let mut a = crabmon::App::new(common::config(), Box::new(common::FakeSource::single(quiet)));
    a.tick();
    let s = screen(&mut a, 100, 24);
    let header = s.lines().nth(1).unwrap_or_default();
    assert!(header.contains("Linux (Ubuntu 26.04)"), "{header}");
    assert!(!header.contains('…'), "the kernel goes before the OS name is cut: {header}");
}

/// The unit popup says what systemd says, then why — the journal — and asks
/// before it restarts anything.
#[test]
fn the_unit_popup_shows_state_journal_and_the_confirmation() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let mut snap = common::snapshot();
    snap.units_unreadable = None;
    snap.units = vec![UnitHealth {
        name: "api.service".into(),
        active: "failed".into(),
        sub: "failed".into(),
        result: "exit-code".into(),
        exit_status: Some(3),
        restarts: 41,
        recent_restarts: 7,
        window_secs: 600,
        state: UnitState::Failed,
        log_tail: vec!["2026-11-15T07:45:06 api[7]: bind: address already in use".into()],
        user: false,
    }];
    for p in &mut snap.procs {
        p.service = Some("api.service".into());
    }
    let mut a = crabmon::App::new(common::config(), Box::new(common::FakeSource::single(snap)));
    a.unit_journal = |_: &str, _: usize, _: bool| Vec::new();
    a.unit_scope = |_: &str| false;
    a.tick();
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('u'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 140, 40);
    for want in [
        "api.service",
        "failed (exit 3)",
        "failed (failed) · result exit-code · exit status 3",
        "41 since it was last started by hand, 7 in the last 10m",
        "Recent journal",
        "bind: address already in use",
        "[r] restart",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('r'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 140, 40);
    assert!(s.contains("systemctl restart api.service?  [y] yes   [n] no"), "{s}");
}

/// A silenced rule leaves the red banner to the rules paging somebody, and
/// is still said, quietly, with when its silence ends.
#[test]
fn silenced_alerts_leave_the_red_banner_but_are_still_shown() {
    let mut cfg = common::config();
    let rule = |expr: &str, name: &str| {
        let mut r = crabmon::watch::parse_rule(expr, 0).unwrap();
        r.name = name.into();
        r
    };
    cfg.alerts = vec![rule("cpu>=0", "always"), rule("load>=0", "loaded")];
    let mut a = crabmon::App::new(cfg, Box::new(common::FakeSource::single(common::snapshot())));
    a.apply_silence(crabmon::silence::SilenceRequest::For {
        secs: 3600,
        rule: Some("always".into()),
    });
    a.status = None;
    a.tick();
    let s = screen(&mut a, 160, 30);
    let status = s.lines().last().unwrap_or_default();
    assert!(status.contains("ALERT  loaded"), "{status}");
    assert!(!status.contains("ALERT  always"), "{status}");
    assert!(status.contains("+1 silenced"), "{status}");

    a.apply_silence(crabmon::silence::SilenceRequest::For { secs: 3600, rule: None });
    a.status = None;
    a.tick();
    let s = screen(&mut a, 160, 30);
    let status = s.lines().last().unwrap_or_default();
    assert!(!status.contains("ALERT"), "{status}");
    assert!(status.contains("silenced  always (silenced until"), "{status}");

    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('!'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 30);
    assert!(s.contains("S to silence") && s.contains("MUTED"), "{s}");
}

// ---- the small-screen dashboard ---------------------------------------

#[test]
fn a_small_terminal_gets_the_compact_dashboard_with_the_battery_in_it() {
    let mut a = app();
    a.cfg.compact = crabmon::ui::Compact::Auto;
    a.tick();
    // 80x24 is what a handheld's terminal gives: below both thresholds.
    let s = screen(&mut a, 80, 24);
    for needle in ["CPU", "MEM", "NET", "BAT 98%", "Processes"] {
        assert!(s.contains(needle), "{needle} missing from the compact dashboard:\n{s}");
    }
    // The side column's panels are what compact gives up.
    for gone in ["Sensors", "Disks", "Swap"] {
        assert!(!s.contains(gone), "{gone} drawn in the compact dashboard:\n{s}");
    }
}

#[test]
fn a_large_terminal_keeps_the_full_dashboard() {
    let mut a = app();
    a.cfg.compact = crabmon::ui::Compact::Auto;
    a.tick();
    let s = screen(&mut a, 160, 48);
    assert!(s.contains("Sensors") && s.contains("Disks"), "{s}");
    assert!(!s.contains("BAT 98%"), "the compact line leaked into the full dashboard:\n{s}");
}

#[test]
fn compact_can_be_forced_either_way_and_the_key_cycles_it() {
    use crabmon::ui::Compact;
    let mut a = app();
    a.tick();
    a.cfg.compact = Compact::On;
    let forced = screen(&mut a, 160, 48);
    assert!(forced.contains("BAT 98%"), "compact = on ignored on a large terminal:\n{forced}");
    a.cfg.compact = Compact::Off;
    let off = screen(&mut a, 80, 24);
    assert!(!off.contains("BAT 98%"), "compact = off ignored on a small terminal:\n{off}");

    a.cfg.compact = Compact::Auto;
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('C'),
        crossterm::event::KeyModifiers::NONE,
    ));
    assert_eq!(a.cfg.compact, Compact::On, "C should step auto -> on");
}

#[test]
fn every_compact_line_fits_the_width_it_was_given() {
    let mut a = app();
    a.tick();
    for width in [20usize, 40, 80] {
        for line in crabmon::ui::compact_lines(&a, width) {
            assert!(line.chars().count() <= width, "{width}: {line:?}");
        }
    }
}

#[test]
fn an_undervolted_board_says_so_in_the_compact_view() {
    use crabmon::metrics::soc::ThrottleFlags;
    let mut snap = snapshot();
    snap.power.soc.throttle = Some(ThrottleFlags(0x1));
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.compact = crabmon::ui::Compact::On;
    a.tick();
    let s = screen(&mut a, 100, 24);
    assert!(s.contains("! undervoltage now"), "{s}");
}

#[test]
fn the_power_panel_shows_the_boards_state_and_the_batterys_wear() {
    use crabmon::metrics::soc::{SocSample, ThrottleFlags};
    let mut snap = snapshot();
    snap.power.soc = SocSample {
        model: Some("Raspberry Pi 4 Model B Rev 1.5".into()),
        throttle: Some(ThrottleFlags(0x10000)),
        cur_khz: Some(1_500_000),
        max_khz: Some(1_500_000),
        governor: Some("ondemand".into()),
    };
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 200, 60);
    assert!(s.contains("Raspberry Pi 4 Model B"), "{s}");
    assert!(s.contains("ondemand"), "{s}");
    assert!(s.contains("undervoltage since boot"), "{s}");
    assert!(s.contains("212"), "no cycle count:\n{s}");
}

#[test]
fn measured_swap_and_network_columns_join_the_process_table() {
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.pss = Some(p.mem / 2);
        p.swap = Some(3 << 20);
        p.net_rx_bps = Some(2048.0);
        p.net_tx_bps = Some(1024.0);
    }
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    a.cfg.layout = Layout::Processes;
    let s = screen(&mut a, 160, 40);
    assert!(s.contains("SWAP"), "no SWAP column:\n{s}");
    assert!(s.contains("NET/s"), "no NET column:\n{s}");
    assert!(s.contains("3.0M"), "no swap figure:\n{s}");
    assert!(s.contains("3.0K"), "no network figure (2K rx + 1K tx):\n{s}");
}

// ---- backlight and SoC GPUs ---------------------------------------------

#[test]
fn the_power_panel_shows_the_screen_backlight() {
    let mut a = app();
    a.tick();
    let s = screen(&mut a, 200, 60);
    assert!(s.contains("Screen  50%  intel_backlight"), "no backlight line:\n{s}");
}

#[test]
fn the_compact_view_shows_the_backlight_beside_the_battery() {
    let mut a = app();
    a.cfg.compact = crabmon::ui::Compact::On;
    a.tick();
    let s = screen(&mut a, 100, 24);
    assert!(s.contains("BRT 50%"), "{s}");
}

#[test]
fn a_machine_without_a_backlight_draws_no_screen_line() {
    let mut snap = snapshot();
    snap.power.backlights.clear();
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 200, 60);
    assert!(!s.contains("Screen "), "{s}");
}

/// A source that is somebody else's machine, as `--remote` and `--replay` are.
struct Elsewhere(FakeSource);

impl crabmon::metrics::MetricSource for Elsewhere {
    fn snapshot(&mut self, dt: std::time::Duration) -> crabmon::metrics::Snapshot {
        self.0.snapshot(dt)
    }
    fn is_local(&self) -> bool {
        false
    }
}

fn press(a: &mut crabmon::App, key: char) {
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char(key),
        crossterm::event::KeyModifiers::NONE,
    ));
}

/// A backlight directory in a temporary place, so no test here ever writes to
/// the real `/sys/class/backlight` — which, run as root, would move the screen.
fn fake_backlight(tag: &str, level: u64) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("crabmon-render-bl-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("bl");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("brightness"), level.to_string()).unwrap();
    std::fs::write(dir.join("max_brightness"), "100").unwrap();
    std::fs::write(dir.join("type"), "raw").unwrap();
    root
}

#[test]
fn the_brightness_keys_move_the_backlight_and_say_what_they_did() {
    let root = fake_backlight("keys", 50);
    let mut a = app();
    a.backlight_root = root.clone();
    a.tick();
    press(&mut a, 'b');
    assert_eq!(std::fs::read_to_string(root.join("bl/brightness")).unwrap(), "60");
    assert_eq!(a.status_text(), Some("bl 60%"));
    press(&mut a, 'B');
    press(&mut a, 'B');
    assert_eq!(std::fs::read_to_string(root.join("bl/brightness")).unwrap(), "40");
    let _ = std::fs::remove_dir_all(&root);
}

/// Under `--replay` or `--remote` the screen in front of the user is not the
/// machine in the data, and the keys must not touch this one's sysfs.
#[test]
fn the_brightness_keys_refuse_when_the_data_is_not_from_this_machine() {
    let root = fake_backlight("remote", 50);
    let mut a =
        crabmon::App::new(common::config(), Box::new(Elsewhere(FakeSource::single(snapshot()))));
    a.backlight_root = root.clone();
    a.tick();
    for key in ['b', 'B'] {
        press(&mut a, key);
        let status = a.status_text().unwrap_or_default().to_string();
        assert!(status.contains("only adjustable on this machine"), "{key}: {status}");
    }
    assert_eq!(
        std::fs::read_to_string(root.join("bl/brightness")).unwrap(),
        "50",
        "a refused key still wrote"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_mali_and_a_videocore_get_gpu_rows_with_their_clocks() {
    use crabmon::metrics::GpuInfo;
    let mut snap = snapshot();
    snap.gpus = vec![
        GpuInfo {
            name: "Mali panfrost".into(),
            vendor: "ARM".into(),
            busy_percent: Some(35.0),
            temp_c: Some(47.0),
            freq_mhz: Some(600),
            max_freq_mhz: Some(800),
            ..Default::default()
        },
        GpuInfo {
            name: "VideoCore VI".into(),
            vendor: "Broadcom".into(),
            vram_total: Some(76 << 20),
            freq_mhz: Some(500),
            ..Default::default()
        },
    ];
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    let s = screen(&mut a, 200, 60);
    assert!(s.contains("Mali panfrost") && s.contains("35%"), "{s}");
    assert!(s.contains("VideoCore VI"), "{s}");
    assert!(s.contains("76.0 MiB reserved"), "{s}");
}

/// A `--remote` host or a recording can carry PSS and descriptor counts this
/// machine's config never asked for. The columns follow the data, as SWAP and
/// NET/s do, rather than the local `[procs]` switches.
#[test]
fn pss_and_fd_columns_follow_the_data_not_the_local_config() {
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.pss = Some(p.mem / 2);
        p.swap = Some(1 << 20);
        p.fds = Some(12);
        p.fd_limit = Some(1024);
    }
    let cfg = common::config();
    assert!(!cfg.procs.pss && !cfg.procs.fds, "premise: the local config has both off");
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snap)));
    a.tick();
    a.cfg.layout = Layout::Processes;
    let s = screen(&mut a, 200, 40);
    for col in ["PSS", "SWAP", "FD"] {
        assert!(s.contains(col), "{col} missing though the rows carry it:\n{s}");
    }
}

/// A fractional threshold is drawn as written; rounded, `0.5` read as `0`.
#[test]
fn the_alerts_popup_draws_a_fractional_threshold_as_written() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("vm:majfault>0.25", 0).unwrap()];
    let mut a = crabmon::App::new(cfg, Box::new(common::FakeSource::single(common::snapshot())));
    a.tick();
    a.on_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('!'),
        crossterm::event::KeyModifiers::NONE,
    ));
    let s = screen(&mut a, 160, 30);
    assert!(s.contains("0.25"), "{s}");
}

#[test]
fn a_maximised_panel_fills_the_screen_and_says_so_in_the_status() {
    let mut a = app();
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('M')));
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('M')));
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('M')));
    assert_eq!(a.maximized, Some("procs"));
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("firefox"), "{s}");
    assert!(!s.contains("wlp67s0"), "the network panel is not drawn:\n{s}");
}

#[test]
fn the_process_table_shows_cpu_as_a_share_of_the_machine_when_asked() {
    let mut a = app();
    a.cfg.layout = Layout::Processes;
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('%')));
    let s = screen(&mut a, 140, 30);
    assert!(s.contains("CPU% of machine"), "{s}");
    assert!(s.contains("21.9"), "87.5% of one core on four: {s}");
    assert!(!s.contains("87.5"), "{s}");
}

#[test]
fn the_help_lists_the_configs_key_remaps() {
    let mut cfg = common::config();
    cfg.keys = [("x".to_string(), "t".to_string())].into();
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('?')));
    // On the first page, without scrolling, even on a short terminal.
    let s = screen(&mut a, 120, 24);
    assert!(s.contains("acts as t"), "{s}");
    assert!(s.find("acts as t").unwrap() < s.find("quit").unwrap(), "ahead of the built-ins: {s}");
}

#[test]
fn gpu_columns_join_the_table_when_measured() {
    let mut snap = snapshot();
    let p = snap.procs.iter_mut().find(|p| p.pid == 300).unwrap();
    (p.gpu, p.gpu_mem) = (Some(42.5), Some(320 << 20));
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.layout = Layout::Processes;
    let s = screen(&mut a, 180, 30);
    assert!(s.contains("GPU%") && s.contains("GPUMEM"), "{s}");
    assert!(s.contains("42.5") && s.contains("320M"), "{s}");
    let mut plain = app();
    plain.cfg.layout = Layout::Processes;
    assert!(!screen(&mut plain, 180, 30).contains("GPUMEM"), "only where it was measured");
}

#[test]
fn the_checks_panel_is_there_only_with_something_to_check() {
    use crabmon::metrics::{custom::*, probe::*};
    assert!(!screen(&mut app(), 140, 50).contains(" Checks "));
    let mut snap = snapshot();
    snap.probes = (0..12)
        .map(|i| Probe {
            name: format!("svc{i}"),
            outcome: if i == 11 { Outcome::NoAnswer } else { Outcome::Up },
            latency_ms: Some(12.0),
            at_unix: Some(1),
            ..Default::default()
        })
        .collect();
    snap.custom = vec![CustomMetric {
        name: "queue_depth".into(),
        unit: "jobs".into(),
        values: vec![Value { name: String::new(), value: 1204.0 }],
        ..Default::default()
    }];
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    let s = screen(&mut a, 140, 60);
    assert!(s.contains(" Checks "), "{s}");
    assert!(s.contains("svc11") && s.contains("no answer"), "the one down is on top: {s}");
    assert!(s.contains("+6 more"), "{s}");
    a.maximized = Some("checks");
    let s = screen(&mut a, 140, 60);
    assert!(s.contains("queue_depth") && s.contains("1204 jobs"), "{s}");
}

#[test]
fn waiting_columns_join_the_table_when_measured() {
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.cpu_wait = Some(0.0);
        p.io_wait = Some(0.0);
    }
    snap.procs.iter_mut().find(|p| p.pid == 300).unwrap().cpu_wait = Some(37.5);
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.layout = Layout::Processes;
    let s = screen(&mut a, 180, 30);
    assert!(s.contains("WAIT%") && s.contains("IOW%"), "{s}");
    assert!(s.contains("37.5"), "{s}");
    assert!(s.find("CPU%").unwrap() < s.find("WAIT%").unwrap(), "beside CPU%: {s}");

    // Unmeasured, they stay out of the way.
    let mut a = app();
    a.cfg.layout = Layout::Processes;
    assert!(!screen(&mut a, 180, 30).contains("WAIT%"));
}

#[test]
fn the_header_says_when_something_is_spawning_processes_fast() {
    use crabmon::metrics::waits::{Churn, Spawner};
    let mut snap = snapshot();
    snap.vm.as_mut().unwrap().forks_ps = Some(820.0);
    snap.churn = Some(Churn {
        started: 40,
        exited: 38,
        spawners: vec![Spawner { pid: 50, name: "make".into(), started: 31 }],
    });
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    let s = screen(&mut a, 160, 40);
    assert!(s.contains("spawning 820/s (make)"), "{s}");
    assert!(s.contains("load"), "and the load average is still there: {s}");

    // The fixture's idle 12/s is not worth a word.
    let mut a = app();
    assert!(!screen(&mut a, 160, 40).contains("spawning"));
}

fn key_event(code: crossterm::event::KeyCode) -> crossterm::event::KeyEvent {
    crossterm::event::KeyEvent::new(code, crossterm::event::KeyModifiers::NONE)
}

/// Where every exit is counted, the header names what is being run, and `X`
/// lists it with its parent, failures and CPU.
#[test]
fn exits_name_what_is_spawned_and_x_lists_them() {
    use crabmon::metrics::exits::{ExitGroup, ExitSample};
    let mut snap = snapshot();
    snap.vm.as_mut().unwrap().forks_ps = Some(820.0);
    snap.exits = Some(ExitSample {
        window_secs: 60.0,
        exited_ps: 790.0,
        exited: 47_400,
        short_lived: 47_000,
        failed: 120,
        cpu_secs: 95.5,
        groups: vec![
            ExitGroup {
                name: "git".into(),
                exited: 47_000,
                short_lived: 46_990,
                cpu_secs: 90.25,
                mean_life_secs: 0.012,
                parent_pid: Some(50),
                parent_name: "make".into(),
                ..Default::default()
            },
            ExitGroup {
                name: "flaky-check".into(),
                exited: 120,
                failed: 120,
                cpu_secs: 5.0,
                mean_life_secs: 2.5,
                parent_pid: Some(1),
                parent_name: "systemd".into(),
                last_failure: Some(11),
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    let s = screen(&mut a, 180, 40);
    assert!(s.contains("spawning 820/s (git from make, X)"), "{s}");

    a.on_key(key_event(crossterm::event::KeyCode::Char('X')));
    let s = screen(&mut a, 180, 40);
    assert!(s.contains("Exited processes, last 60s"), "{s}");
    assert!(
        s.contains("47400 exited (790.0/s now), 47000 lived under 1s, 120 failed, 95.5s CPU"),
        "{s}"
    );
    assert!(
        s.contains("git") && s.contains("12ms") && s.contains("90.2s") && s.contains("make (50)"),
        "{s}"
    );
    assert!(s.contains("120 (SIGSEGV)") && s.contains("systemd (1)"), "{s}");
    a.on_key(key_event(crossterm::event::KeyCode::Esc));
    assert!(!screen(&mut a, 180, 40).contains("Exited processes"));
}

#[test]
fn x_says_why_exits_are_not_counted() {
    let mut snap = snapshot();
    snap.exits_unavailable = Some("needs root (CAP_NET_ADMIN) to hear about exits".into());
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    screen(&mut a, 160, 40);
    a.on_key(key_event(crossterm::event::KeyCode::Char('X')));
    let s = screen(&mut a, 160, 40);
    assert!(s.contains("needs root"), "{s}");
}

/// `M` on the memory panel: the gauge says how much, the table says where.
#[test]
fn the_maximised_memory_panel_says_where_memory_is() {
    let mut s = snapshot();
    let total = s.mem.total;
    s.mem.detail.free = total / 4;
    s.mem.detail.anon = total / 4;
    s.mem.detail.sunreclaim = total / 10;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(s)));
    a.tick();
    a.maximized = Some("mem");
    let out = screen(&mut a, 140, 40);
    for part in ["Where it is", "slab unreclaimable", " 10.0%", "unaccounted", "page tables"] {
        assert!(out.contains(part), "{part} missing:\n{out}");
    }
    // Too little room: the gauges stay and the table goes.
    let _ = screen(&mut a, 40, 9);
}

#[test]
fn a_profile_is_listed_with_what_it_could_not_see() {
    use crabmon::app::{ProfileRun, ProfileState};
    let mut a = app();
    a.tick();
    let functions = (0..60)
        .map(|n| crabmon::profile::Function {
            symbol: (n > 0).then(|| format!("func_{n}")),
            module: "libapi.so".into(),
            kernel: false,
            percent: 1.5,
            samples: 3,
        })
        .collect();
    let profile = crabmon::profile::Profile {
        samples: 180,
        kernel_percent: 30.0,
        functions,
        ..Default::default()
    };
    a.profile = Some(ProfileRun { pid: 7, name: "api".into(), state: ProfileState::Done(profile) });
    a.mode = Mode::Profile;
    let out = screen(&mut a, 120, 40);
    for part in ["CPU profile", "api (pid 7)", "libapi.so", "(no symbols)", "func_1", "needs root"]
    {
        assert!(out.contains(part), "{part} missing:\n{out}");
    }
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::End));
    let out = screen(&mut a, 120, 40);
    assert!(out.contains("func_59"), "the end cannot be scrolled to:\n{out}");
    for (w, h) in [(20, 5), (30, 8), (10, 3)] {
        let _ = screen(&mut a, w, h);
    }
}

#[test]
fn a_profile_turns_into_a_call_tree_that_says_what_it_missed() {
    use crabmon::app::{ProfileRun, ProfileState};
    use crabmon::profile::{Call, Profile, Stacks};
    let call = |name: &str, percent: f64, calls: Vec<Call>| Call {
        name: name.into(),
        module: "api".into(),
        percent,
        samples: percent as u64,
        calls,
        ..Default::default()
    };
    let tree = call("main", 95.0, vec![call("parse", 60.0, vec![]), call("send", 35.0, vec![])]);
    let stacks = Stacks { cut_percent: 5.0, roots: vec![tree], ..Default::default() };
    let profile = Profile { samples: 100, stacks: Some(stacks), ..Default::default() };
    let mut a = app();
    a.tick();
    a.profile = Some(ProfileRun { pid: 7, name: "api".into(), state: ProfileState::Done(profile) });
    a.mode = Mode::Profile;
    assert!(!screen(&mut a, 120, 40).contains("parse"));
    a.on_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('t')));
    let out = screen(&mut a, 120, 40);
    let column = |name: &str| {
        let name = format!("{name}  [api]");
        let line = out.lines().find(|l| l.contains(&name)).expect(&out);
        line.split(&name).next().unwrap().chars().count()
    };
    assert!(column("parse") > column("main"), "callees are set in from their caller:\n{out}");
    assert_eq!(column("parse"), column("send"), "{out}");
    assert!(out.contains("5%"), "the share that could not be followed is said:\n{out}");
}

fn numa_nodes() -> Vec<crabmon::metrics::numa::NumaNode> {
    let node = |id, cpus: &str, cpu, used: u64| crabmon::metrics::numa::NumaNode {
        id,
        cpus: cpus.into(),
        cpu_percent: cpu,
        mem_total: 64u64 << 30,
        mem_used: used << 30,
        spill_bps: Some(if id == 0 { 5e6 } else { 0.0 }),
    };
    vec![node(0, "0-15", Some(97.0), 62), node(1, "16-31", Some(3.0), 8), node(2, "", None, 1)]
}

#[test]
fn numa_nodes_are_shown_apart_in_the_cpu_and_memory_views() {
    let mut s = snapshot();
    s.numa = numa_nodes();
    s.mem.detail.free = s.mem.total / 4;
    s.mem.detail.anon = s.mem.total / 4;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(s)));
    a.tick();
    a.maximized = Some("mem");
    let out = screen(&mut a, 140, 45);
    for part in ["NUMA nodes", "96.9%", "97.0%", "16-31", "none", "Where it is", "unaccounted"] {
        assert!(out.contains(part), "{part} missing:\n{out}");
    }
    let out = screen(&mut a, 140, 26);
    assert!(!out.contains("NUMA"), "no room for both:\n{out}");
    a.maximized = Some("cpu");
    let out = screen(&mut a, 140, 45);
    assert!(out.contains("NUMA nodes") && out.contains("62.0 GiB / 64.0 GiB"), "{out}");
    for (w, h) in [(10, 4), (30, 12), (80, 24)] {
        let _ = screen(&mut a, w, h);
    }
}

#[test]
fn deleted_files_are_named_with_who_holds_them_and_the_header_doubts_the_clock() {
    use crabmon::metrics::deleted::{DeletedFile, DeletedSample, MountTotal};
    let mut s = snapshot();
    let mount = s.disks[0].mount.clone();
    let held = s.disks[0].total / 10;
    s.deleted = Some(DeletedSample {
        files: vec![DeletedFile {
            path: "/var/log/app\u{1b}[31m.log".into(),
            mount: mount.clone(),
            bytes: held,
            pid: 4321,
            process: "java".into(),
            holders: 3,
            fd: Some(7),
        }],
        mounts: vec![MountTotal { mount, bytes: held, files: 1 }],
        unreadable: 12,
    });
    s.clock = Some(Default::default());
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(s)));
    a.tick();
    let out = screen(&mut a, 180, 45);
    assert!(out.contains("clock unsynced"), "{out}");
    assert!(out.contains("deleted but open"), "{out}");
    a.maximized = Some("disks");
    let out = screen(&mut a, 180, 45);
    for part in ["java (4321) +2", "/var/log/app?[31m.log", "12 processes not readable"] {
        assert!(out.contains(part), "{part} missing:\n{out}");
    }
    for (w, h) in [(10, 4), (30, 8), (80, 12)] {
        let _ = screen(&mut a, w, h);
    }
}
