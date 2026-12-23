//! End-to-end behaviour of the interaction model, driven through `App` with a
//! fixture metric source — no terminal, no host access.

mod common;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

use common::{FakeSource, app, proc_row, snapshot};
use crabmon::app::{Action, Mode};
use crabmon::sort::SortBy;

fn key(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
}

fn code(c: KeyCode) -> KeyEvent {
    KeyEvent::new(c, KeyModifiers::NONE)
}

#[test]
fn q_quits_and_ctrl_c_quits_from_every_mode() {
    let mut a = app();
    assert_eq!(a.on_key(key('q')), Action::Quit);

    // The old build swallowed Ctrl-C entirely: raw mode meant the terminal
    // would not deliver SIGINT and nothing handled the key.
    let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
    for mode in [Mode::Normal, Mode::Filter, Mode::SignalMenu, Mode::Help] {
        let mut a = app();
        a.mode = mode.clone();
        assert_eq!(a.on_key(ctrl_c), Action::Quit, "ctrl-c ignored in {mode:?}");
    }
}

#[test]
fn ctrl_q_does_not_quit() {
    let mut a = app();
    let ctrl_q = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL);
    assert_eq!(a.on_key(ctrl_q), Action::None);
}

#[test]
fn escape_clears_the_filter_instead_of_quitting() {
    let mut a = app();
    a.on_key(key('/'));
    for c in "firefox".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.rows().len(), 1);

    assert_eq!(a.on_key(code(KeyCode::Esc)), Action::None, "esc must not quit");
    assert_eq!(a.rows().len(), 5, "esc clears the filter");
}

#[test]
fn selection_follows_the_process_not_the_row_number() {
    let mut a = app();
    a.set_page(10);
    // Sort by name ascending, then select `firefox`.
    a.on_key(key('n'));
    let pos = a.rows().iter().position(|r| r.name == "firefox").unwrap();
    a.select(pos);
    assert_eq!(a.selected_row().unwrap().name, "firefox");

    // Re-sorting by CPU used to leave the highlight on whatever row index the
    // cursor happened to be on.
    a.on_key(key('c'));
    assert_eq!(a.selected_row().unwrap().name, "firefox");
}

#[test]
fn sorting_keys_set_the_column_and_toggle_direction_on_repeat() {
    let mut a = app();
    a.on_key(key('m'));
    assert_eq!(a.cfg.sort_by, SortBy::Mem);
    let first = a.cfg.sort_desc;
    a.on_key(key('m'));
    assert_eq!(a.cfg.sort_desc, !first, "pressing the same key reverses");

    a.on_key(key('>'));
    assert_ne!(a.cfg.sort_by, SortBy::Mem);
    a.on_key(key('<'));
    assert_eq!(a.cfg.sort_by, SortBy::Mem);
}

#[test]
fn descending_cpu_sort_puts_the_busiest_process_first() {
    let mut a = app();
    a.on_key(key('n')); // move off CPU first, since a repeat press reverses
    a.on_key(key('c'));
    assert!(a.cfg.sort_desc);
    assert_eq!(a.rows()[0].name, "firefox");
}

#[test]
fn navigation_keys_move_and_clamp_the_selection() {
    let mut a = app();
    a.set_page(3);
    let n = a.rows().len();

    a.on_key(code(KeyCode::End));
    assert_eq!(a.selected, n - 1);
    a.on_key(code(KeyCode::Down));
    assert_eq!(a.selected, n - 1, "must not walk off the end");

    a.on_key(code(KeyCode::Home));
    assert_eq!(a.selected, 0);
    a.on_key(code(KeyCode::Up));
    assert_eq!(a.selected, 0, "must not walk off the start");

    a.on_key(code(KeyCode::PageDown));
    assert_eq!(a.selected, 3);
    a.on_key(code(KeyCode::PageUp));
    assert_eq!(a.selected, 0);
}

#[test]
fn scrolling_up_moves_the_cursor_not_just_the_window() {
    // The old viewport pinned the highlight to the bottom row, so moving up
    // scrolled the list while the cursor stayed put.
    let procs = (1..=50u32).map(|i| proc_row(i, Some(1), "p", 0.0, 0)).collect();
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(FakeSource::single(crabmon::Snapshot { procs, ..snapshot() })),
    );
    a.set_page(10);
    a.on_key(code(KeyCode::End));
    let bottom_scroll = a.scroll;

    a.on_key(code(KeyCode::Up));
    assert_eq!(a.scroll, bottom_scroll, "the window must not move yet");
    assert_eq!(a.selected, a.rows().len() - 2, "the cursor moved instead");
}

#[test]
fn the_filter_language_is_live_and_reports_errors() {
    let mut a = app();
    a.on_key(key('/'));
    for c in "user:vlad cpu>1".chars() {
        a.on_key(key(c));
    }
    assert_eq!(a.mode, Mode::Filter);
    assert!(a.rows().iter().all(|r| r.cpu > 1.0));
    assert!(a.filter_error.is_none());

    let mut a = app();
    a.on_key(key('/'));
    for c in "re:[bad".chars() {
        a.on_key(key(c));
    }
    assert!(a.filter_error.is_some(), "an unclosed class must be reported");
}

#[test]
fn tree_view_orders_children_under_their_parents() {
    let mut a = app();
    a.on_key(key('T'));
    assert!(a.cfg.tree);
    let names: Vec<&str> = a.rows().iter().map(|r| r.name.as_str()).collect();
    let sshd = names.iter().position(|n| *n == "sshd").unwrap();
    let bash = names.iter().position(|n| *n == "bash").unwrap();
    let firefox = names.iter().position(|n| *n == "firefox").unwrap();
    assert!(sshd < bash && bash < firefox, "{names:?}");
    assert_eq!(a.tree_rows.len(), a.rows().len());
}

#[test]
fn the_signal_flow_needs_two_confirmations_and_survives_cancelling() {
    let mut a = app();
    a.select(0);
    a.on_key(key('t'));
    assert_eq!(a.mode, Mode::SignalMenu);
    assert!(a.target.is_some());

    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
    assert!(a.target.is_none(), "cancelling must forget the target");

    a.on_key(key('t'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::ConfirmKill);
    a.on_key(key('n'));
    assert_eq!(a.mode, Mode::Normal);
    assert!(a.target.is_none());
}

#[test]
fn a_recycled_pid_is_not_signalled() {
    // Frame 2 has the same PID with a different start time: the kernel reused
    // it for a different process while the confirmation prompt was open.
    let first = snapshot();
    let mut second = snapshot();
    second.procs[0].start_time_unix += 999;

    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![first, second])));
    a.cfg.sort_by = SortBy::Pid;
    a.cfg.sort_desc = false;
    a.rebuild_view();
    a.select(0);
    a.on_key(key('t'));
    a.on_key(code(KeyCode::Enter));

    a.tick(); // the process is replaced underneath us
    a.on_key(key('y'));
    assert_eq!(a.mode, Mode::Normal);
    assert!(
        a.status_text().unwrap_or_default().contains("gone"),
        "expected a refusal, got {:?}",
        a.status_text()
    );
}

#[test]
fn refresh_nudging_respects_the_floor_sysinfo_needs() {
    let mut a = app();
    for _ in 0..50 {
        a.on_key(key('+'));
    }
    assert_eq!(a.refresh.as_millis() as u64, crabmon::MIN_REFRESH_MS);
    for _ in 0..200 {
        a.on_key(key('-'));
    }
    assert_eq!(a.refresh.as_millis() as u64, crabmon::MAX_REFRESH_MS);
}

#[test]
fn layout_and_display_toggles_round_trip() {
    let mut a = app();
    let start = a.cfg.layout;
    a.on_key(code(KeyCode::Tab));
    assert_ne!(a.cfg.layout, start);
    a.on_key(code(KeyCode::BackTab));
    assert_eq!(a.cfg.layout, start);

    let virt = a.cfg.show_virtual_ifaces;
    a.on_key(key('v'));
    assert_eq!(a.cfg.show_virtual_ifaces, !virt);

    let grouped = a.cfg.group_sensors;
    a.on_key(key('g'));
    assert_eq!(a.cfg.group_sensors, !grouped);
}

#[test]
fn popups_open_and_close_without_leaving_a_stuck_mode() {
    for (open, mode) in
        [(key('?'), Mode::Help), (key('!'), Mode::Alerts), (code(KeyCode::Enter), Mode::Detail)]
    {
        let mut a = app();
        a.select(0);
        a.on_key(open);
        assert_eq!(a.mode, mode);
        a.on_key(code(KeyCode::Esc));
        assert_eq!(a.mode, Mode::Normal);
    }
}

#[test]
fn renice_input_rejects_out_of_range_values_before_calling_the_kernel() {
    assert!(crabmon::app::parse_nice("0").is_ok());
    assert_eq!(crabmon::app::parse_nice("-20").unwrap(), -20);
    assert_eq!(crabmon::app::parse_nice("19").unwrap(), 19);
    assert!(crabmon::app::parse_nice("20").is_err());
    assert!(crabmon::app::parse_nice("-21").is_err());
    assert!(crabmon::app::parse_nice("x").is_err());

    let mut a = app();
    a.select(0);
    a.on_key(key('r'));
    assert_eq!(a.mode, Mode::Renice);
    a.input.clear();
    for c in "99".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Renice, "an invalid value keeps the prompt open");
    assert!(a.input_error.is_some());
}

#[test]
fn affinity_input_rejects_cpus_that_do_not_exist() {
    let mut a = app();
    a.select(0);
    a.on_key(key('A'));
    assert_eq!(a.mode, Mode::Affinity);
    a.input.clear();
    for c in "0-99".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Affinity);
    assert!(a.input_error.unwrap().contains("does not exist"));
}

#[test]
fn export_is_requested_rather_than_performed_by_the_key_handler() {
    let mut a = app();
    assert_eq!(a.on_key(key('P')), Action::Export);
}

#[test]
fn the_mouse_wheel_scrolls_and_clicks_select() {
    let mut a = app();
    a.set_page(10);
    a.proc_area = ratatui::layout::Rect { x: 0, y: 0, width: 80, height: 10 };

    let wheel = |kind| MouseEvent { kind, column: 5, row: 5, modifiers: KeyModifiers::NONE };
    a.on_mouse(wheel(MouseEventKind::ScrollDown));
    assert_eq!(a.selected, 3);
    a.on_mouse(wheel(MouseEventKind::ScrollUp));
    assert_eq!(a.selected, 0);

    // Row 0 is the border, row 1 the header, so row 3 is the second entry.
    a.on_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 5,
        row: 3,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(a.selected, 1);
}

#[test]
fn clicking_a_header_cell_sorts_by_that_column() {
    let mut a = app();
    a.proc_area = ratatui::layout::Rect { x: 0, y: 0, width: 100, height: 20 };
    a.header_cols = vec![(0, 7, SortBy::Pid), (8, 14, SortBy::Cpu)];
    a.on_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 10,
        row: 1,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(a.cfg.sort_by, SortBy::Cpu);
}

#[test]
fn history_grows_on_each_tick_and_stays_bounded() {
    let mut a = crabmon::App::new(
        crabmon::Config { history_len: 16, theme: "mono".into(), ..Default::default() },
        Box::new(FakeSource::single(snapshot())),
    );
    assert_eq!(a.cpu_hist.len(), 0, "no fake flat line before the first sample");
    for _ in 0..40 {
        a.tick();
    }
    assert_eq!(a.cpu_hist.len(), 16);
    assert_eq!(a.per_core_hist.len(), 4, "one series per core");
    assert!(a.net_rx_hist.last() > 0.0);
}

#[test]
fn aggregate_network_history_excludes_loopback_by_default() {
    let mut a = app();
    a.tick();
    // 125_000 from wlp67s0; `lo` contributes 900_000 and must be excluded.
    assert_eq!(a.net_rx_hist.last(), 125_000.0);
    a.on_key(key('v'));
    a.tick();
    assert_eq!(a.net_rx_hist.last(), 1_025_000.0);
}

#[test]
fn alerts_fire_once_their_hold_time_elapses() {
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
    assert_eq!(a.active_alerts.len(), 1);
    assert_eq!(a.active_alerts[0].name, "disk-full");
}

#[test]
fn an_empty_process_list_does_not_panic_any_handler() {
    let empty = crabmon::Snapshot { procs: vec![], ..snapshot() };
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(empty)));
    assert!(a.selected_row().is_none());
    for k in ['j', 'k', 't', 'r', 'A', 'c', 'T', '/'] {
        a.on_key(key(k));
    }
    a.on_key(code(KeyCode::Enter));
    a.on_key(code(KeyCode::End));
    assert_eq!(a.selected, 0);
}

#[test]
fn an_app_with_no_config_path_never_touches_the_filesystem() {
    // Regression: `App` used to save straight to the user's real config file,
    // so merely pressing `-` in a test rewrote ~/.config/crabmon/config.toml.
    let mut a = app();
    assert!(a.config_path.is_none());
    for _ in 0..10 {
        a.on_key(key('-'));
    }
    a.persist();
    assert!(a.refresh.as_millis() > 800, "the in-memory value still changes");
}

#[test]
fn persisting_writes_the_current_settings_to_the_given_path() {
    let path = std::env::temp_dir().join(format!("crabmon-persist-{}.toml", std::process::id()));
    let _ = std::fs::remove_file(&path);

    let mut a = app();
    a.config_path = Some(path.clone());
    a.on_key(key('T'));
    a.on_key(key('m'));
    a.persist();

    let back = crabmon::config::load_from(&path);
    assert!(back.tree);
    assert_eq!(back.sort_by, SortBy::Mem);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn threads_are_hidden_by_default_and_toggle_back_with_h() {
    // On Linux the sampler reports every task, so a stock process list is
    // several times longer than the number of actual processes.
    let mut a = app();
    assert!(!a.cfg.show_threads);
    assert!(
        a.rows().iter().all(|r| r.name != "StreamTrans"),
        "threads should be hidden by default"
    );
    let processes = a.rows().len();

    a.on_key(key('H'));
    assert!(a.cfg.show_threads);
    assert_eq!(a.rows().len(), processes + 1);
    assert!(a.rows().iter().any(|r| r.name == "StreamTrans"));

    a.on_key(key('H'));
    assert_eq!(a.rows().len(), processes);
}

#[test]
fn hiding_threads_does_nothing_on_platforms_that_cannot_tell_them_apart() {
    // macOS and Windows never report a task count. Filtering on it there would
    // hide every single row.
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.threads = None;
    }
    let total = snap.procs.len();
    let a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    assert!(!a.cfg.show_threads);
    assert_eq!(a.rows().len(), total, "no rows may be hidden");
}

#[test]
fn a_hidden_thread_cannot_be_selected_or_signalled() {
    let mut a = app();
    a.on_key(code(KeyCode::End));
    assert!(a.selected_row().is_some());
    assert_ne!(a.selected_row().unwrap().name, "StreamTrans");
}

/// The PID-reuse guard must cover every action that targets a process, not just
/// the signal path — the README promises it for all three.
#[test]
fn a_recycled_pid_is_not_reniced_or_repinned() {
    for open_key in ['r', 'A'] {
        let first = snapshot();
        let mut second = snapshot();
        second.procs[0].start_time_unix += 999;

        let mut a =
            crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![first, second])));
        a.cfg.sort_by = SortBy::Pid;
        a.cfg.sort_desc = false;
        a.rebuild_view();
        a.select(0);
        a.on_key(key(open_key));

        // The process is replaced while the prompt is open.
        a.tick();
        a.input = if open_key == 'r' { "5".into() } else { "0".into() };
        a.on_key(code(KeyCode::Enter));

        assert_eq!(a.mode, Mode::Normal, "{open_key}: the prompt should close");
        assert!(
            a.status_text().unwrap_or_default().contains("gone"),
            "{open_key}: expected a refusal, got {:?}",
            a.status_text()
        );
    }
}

// ---------------------------------------------------------------- Tier A-C

#[test]
fn pausing_stops_sampling_and_resuming_starts_it_again() {
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(FakeSource::new(vec![snapshot(), snapshot(), snapshot()])),
    );
    a.on_key(key('z'));
    assert!(a.paused);
    assert!(!a.due(), "a paused app never becomes due");
    assert_eq!(a.status_text(), Some("paused"));

    a.on_key(key('z'));
    assert!(!a.paused);
}

#[test]
fn tagging_builds_a_bulk_target_set_and_clears_after_acting() {
    let mut a = app();
    a.set_page(10);
    a.select(0);
    let first = a.selected_row().unwrap().pid;
    a.on_key(key(' '));
    assert!(a.tagged.contains(&first));
    assert_eq!(a.selected, 1, "tagging advances, so a run can be tagged quickly");

    let second = a.selected_row().unwrap().pid;
    a.on_key(key(' '));
    assert_eq!(a.tagged.len(), 2);

    // A signal targets everything tagged, not just the cursor.
    a.on_key(key('t'));
    assert_eq!(a.action_targets().len(), 2);
    let pids: Vec<u32> = a.action_targets().iter().map(|t| t.pid).collect();
    assert!(pids.contains(&first) && pids.contains(&second));

    a.on_key(code(KeyCode::Esc));
    a.on_key(key('U'));
    assert!(a.tagged.is_empty());
}

#[test]
fn tagging_the_same_process_twice_untags_it() {
    let mut a = app();
    a.select(0);
    let pid = a.selected_row().unwrap().pid;
    a.on_key(key(' '));
    a.select(0);
    a.on_key(key(' '));
    assert!(!a.tagged.contains(&pid));
}

#[test]
fn saved_filters_are_bound_to_the_number_keys() {
    let mut cfg = common::config();
    cfg.saved_filters = vec![
        crabmon::config::SavedFilter { name: "busy".into(), query: "cpu>50".into() },
        crabmon::config::SavedFilter { name: "none".into(), query: "cpu>9999".into() },
    ];
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));

    a.on_key(key('1'));
    assert_eq!(a.filter_text, "cpu>50");
    assert_eq!(a.rows().len(), 1, "only firefox is over 50%");
    assert!(a.status_text().unwrap().contains("busy"));

    a.on_key(key('2'));
    assert!(a.rows().is_empty());

    a.on_key(key('0'));
    assert!(a.filter_text.is_empty());
    assert!(a.rows().len() > 1);

    // A key with no preset behind it says so rather than doing nothing.
    a.on_key(key('9'));
    assert!(a.status_text().unwrap().contains("no saved filter"));
}

#[test]
fn grouping_aggregates_processes_by_service() {
    let mut a = app();
    assert!(a.groups().is_empty(), "no grouping by default");

    a.on_key(key('G'));
    assert_eq!(a.cfg.group_by, crabmon::metrics::GroupBy::Service);
    let groups = a.groups();
    assert!(!groups.is_empty());
    // The fixture gives every process its own service.
    let total_procs: usize = groups.iter().map(|g| g.procs).sum();
    assert_eq!(total_procs, a.rows().len(), "every process lands in exactly one group");
    let total_cpu: f32 = groups.iter().map(|g| g.cpu).sum();
    let row_cpu: f32 = a.rows().iter().map(|r| r.cpu).sum();
    assert!((total_cpu - row_cpu).abs() < 0.01, "CPU must add up");
}

#[test]
fn grouping_puts_processes_without_a_group_under_a_placeholder() {
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.service = None;
    }
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.group_by = crabmon::metrics::GroupBy::Service;
    let groups = a.groups();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].name, "-");
}

/// Signals, renice and affinity act on a *local* PID. Under `--replay` or
/// `--remote` the PIDs on screen belong to another machine or another time,
/// and a local process holding the same number is a different program — so
/// the prompts refuse to open at all rather than acting on it.
#[test]
fn process_control_is_refused_when_the_processes_are_not_on_this_machine() {
    let source = crabmon::record::ReplaySource::from_frames(vec![snapshot()], "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    assert!(!a.samples_this_host());
    assert!(!a.rows().is_empty(), "the test needs a row to aim at");

    for k in ['t', 'r', 'A'] {
        a.on_key(key(k));
        assert_eq!(a.mode, crabmon::app::Mode::Normal, "{k} opened a prompt on a replay");
        assert!(
            a.status_text().is_some_and(|s| s.contains("not on this machine")),
            "{k}: {:?}",
            a.status_text()
        );
    }
}

/// ...and the same keys still work on the machine crabmon is running on.
#[test]
fn process_control_still_opens_for_local_processes() {
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snapshot())));
    assert!(a.samples_this_host());
    a.on_key(key('t'));
    assert_eq!(a.mode, crabmon::app::Mode::SignalMenu);
}

/// The detail pane reads sockets and open files from the local /proc by PID,
/// which describes a different program entirely when the rows are a replay's.
#[test]
fn the_detail_pane_says_so_rather_than_describing_a_local_process() {
    let source = crabmon::record::ReplaySource::from_frames(vec![snapshot()], "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, crabmon::app::Mode::Detail);
    assert!(a.detail_sockets.is_empty(), "local sockets were attributed to a replayed process");
    assert!(a.detail_files.is_none());
}

/// The IO-priority prompt behaves like the other three process controls:
/// it takes what `ionice(1)` takes, refuses nonsense in place rather than
/// acting on it, and is bulk over tagged rows.
#[test]
fn the_io_priority_prompt_validates_before_it_acts() {
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snapshot())));
    a.on_key(key('I'));
    assert_eq!(a.mode, Mode::IoPriority);

    a.input.clear();
    for c in "nonsense".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::IoPriority, "a bad class closed the prompt anyway");
    assert!(a.input_error.is_some(), "the prompt said nothing about it");

    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

/// Editing a config mid-incident is exactly when restarting costs the most.
#[test]
fn reloading_the_config_keeps_the_session_and_takes_the_new_rules() {
    let dir = std::env::temp_dir().join(format!("crabmon-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, "refresh_ms = 1500\n").unwrap();

    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snapshot())));
    a.config_path = Some(path.clone());
    // Session state the reload must not touch.
    a.cfg.sort_by = SortBy::Mem;
    a.cfg.layout = crabmon::ui::Layout::Cpu;
    a.on_key(key('/'));
    for c in "firefox".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));

    std::fs::write(
        &path,
        r#"refresh_ms = 2500
[[alert]]
name = "hot"
kind = "cpu"
threshold = 1.0
"#,
    )
    .unwrap();
    let ctrl_r = KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL);
    a.on_key(ctrl_r);

    assert_eq!(a.cfg.refresh_ms, 2500, "the new file was not applied");
    assert_eq!(a.alerts.rules.len(), 1, "the new rules were not picked up");
    assert_eq!(a.cfg.sort_by, SortBy::Mem, "the sort is session state");
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Cpu, "the layout is session state");
    assert_eq!(a.filter_text, "firefox", "the filter is session state");
    assert!(a.status_text().is_some_and(|s| s.contains("reloaded")), "{:?}", a.status_text());

    // A broken file changes nothing at all and says so.
    std::fs::write(&path, "refresh_ms = \n[[alert\n").unwrap();
    a.on_key(ctrl_r);
    assert_eq!(a.cfg.refresh_ms, 2500, "a broken file was applied anyway");
    assert_eq!(a.alerts.rules.len(), 1, "a broken file dropped the rules");
    assert!(a.status_text().is_some_and(|s| s.contains("unchanged")), "{:?}", a.status_text());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scrubbing_a_recording_steps_frames_and_pauses() {
    let frames: Vec<crabmon::Snapshot> = (0..5)
        .map(|i| {
            let mut s = snapshot();
            s.taken_at_unix = 1000 + i;
            s
        })
        .collect();
    let source = crabmon::record::ReplaySource::from_frames(frames, "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));

    assert_eq!(a.timeline(), Some((1, 5)), "constructing consumed the first frame");
    a.on_key(key(']'));
    assert!(a.paused, "scrubbing implies stepping, not playing");
    assert!(a.status_text().unwrap().contains("frame"));

    let (before, _) = a.timeline().unwrap();
    a.on_key(key('['));
    assert!(a.timeline().unwrap().0 < before);

    // Stepping past either end clamps instead of wrapping.
    for _ in 0..20 {
        a.on_key(key('}'));
    }
    assert_eq!(a.timeline().unwrap().0, 4);
    for _ in 0..20 {
        a.on_key(key('{'));
    }
    assert_eq!(a.timeline().unwrap().0, 0);
}

#[test]
fn scrubbing_a_live_source_says_it_is_not_a_recording() {
    let mut a = app();
    assert_eq!(a.timeline(), None);
    a.on_key(key(']'));
    assert_eq!(a.status_text(), Some("not a recording"));
    assert!(!a.paused);
}

#[test]
fn actions_are_written_to_the_audit_log() {
    let path = std::env::temp_dir().join(format!("crabmon-audit-app-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);

    let mut a = app();
    a.audit_path = Some(path.clone());
    a.select(0);
    a.on_key(key('r'));
    a.input = "5".into();
    a.on_key(code(KeyCode::Enter));

    let log = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(log.contains("renice 5"), "{log}");
    assert!(log.contains("pid="), "{log}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_audit_log_viewer_opens_and_closes() {
    let mut a = app();
    a.on_key(key('L'));
    assert_eq!(a.mode, Mode::AuditLog);
    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

#[test]
fn opening_the_detail_pane_fetches_that_process_s_sockets() {
    let mut a = app();
    a.select(0);
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Detail);
    // The fixture PIDs do not exist, so the list is empty — but the lookup ran
    // and did not panic, which is what the wiring test is for.
    assert!(a.detail_sockets.is_empty());
}

#[test]
fn per_process_cpu_history_accumulates_and_evicts_dead_processes() {
    let mut a = app();
    for _ in 0..3 {
        a.tick();
    }
    let pid = a.rows()[0].pid;
    assert_eq!(a.cpu_spark(pid).len(), 3);

    // A process that disappears must not leak its history.
    let mut gone = snapshot();
    gone.procs.clear();
    let mut a2 =
        crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![snapshot(), gone])));
    a2.tick();
    a2.tick();
    assert!(a2.cpu_spark(1).is_empty());
}

#[test]
fn per_process_history_is_bounded() {
    let mut a = app();
    for _ in 0..(crabmon::app::PROC_SPARK_LEN * 3) {
        a.tick();
    }
    let pid = a.rows()[0].pid;
    assert_eq!(a.cpu_spark(pid).len(), crabmon::app::PROC_SPARK_LEN);
}

#[test]
fn nice_is_sortable_like_any_other_column() {
    let mut snap = snapshot();
    snap.procs[0].nice = Some(19);
    snap.procs[1].nice = Some(-5);
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.cfg.sort_by = SortBy::Nice;
    a.cfg.sort_desc = false;
    a.rebuild_view();
    assert_eq!(a.rows()[0].nice, Some(-5));
}

// ---------------------------------------------------------------- pinning

#[test]
fn a_pinned_process_stays_at_the_top_whatever_the_sort() {
    let mut a = app();
    // systemd is the quietest process in the fixture, so it sorts last by CPU.
    a.select(a.index_of_pid(1).expect("systemd"));
    a.on_key(key('f'));

    assert!(a.pinned.contains(&1));
    assert_eq!(a.rows()[0].pid, 1, "a pin floats to the top");

    // ...and stays there when the ordering is inverted.
    a.on_key(key('s'));
    assert_eq!(a.rows()[0].pid, 1, "reversing the sort must not drop the pin");
    a.on_key(key('m'));
    assert_eq!(a.rows()[0].pid, 1, "nor must changing the column");
}

#[test]
fn a_pinned_process_survives_a_filter_that_would_hide_it() {
    // The point of pinning is to watch one process while the rest churns; a
    // filter that hid it would defeat that.
    let mut a = app();
    a.select(a.index_of_pid(1).expect("systemd"));
    a.on_key(key('f'));

    a.on_key(key('/'));
    for c in "firefox".chars() {
        a.on_key(key(c));
    }
    assert!(a.rows().iter().any(|r| r.pid == 1), "the pinned row was filtered away");
    assert_eq!(a.rows()[0].pid, 1);
}

#[test]
fn pins_are_cleared_in_bulk_and_dropped_when_the_process_exits() {
    let mut a = app();
    a.on_key(key('f'));
    assert_eq!(a.pinned.len(), 1);
    a.on_key(key('F'));
    assert!(a.pinned.is_empty(), "F unpins everything");

    // A pin outliving its process would hoist whatever recycled the PID.
    let mut before = snapshot();
    before.procs.push(proc_row(999, Some(1), "doomed", 1.0, 1024));
    let after = snapshot();
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![before, after])));
    a.select(a.index_of_pid(999).expect("doomed"));
    a.on_key(key('f'));
    assert!(a.pinned.contains(&999));

    a.tick();
    assert!(!a.pinned.contains(&999), "the pin outlived the process");
}

#[test]
fn tags_are_also_dropped_when_their_process_exits() {
    // The "[N tagged]" counter used to keep counting the dead.
    let mut before = snapshot();
    before.procs.push(proc_row(998, Some(1), "doomed", 1.0, 1024));
    let after = snapshot();
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![before, after])));
    a.select(a.index_of_pid(998).expect("doomed"));
    a.on_key(key(' '));
    assert_eq!(a.tagged.len(), 1);

    a.tick();
    assert!(a.tagged.is_empty());
}

// ------------------------------------------------------------ grouped view

#[test]
fn the_grouped_view_has_its_own_cursor_and_viewport() {
    let mut a = app();
    a.on_key(key('G')); // → by service
    assert!(a.grouped());
    a.set_group_page(2, a.groups().len());

    assert_eq!(a.group_selected, 0);
    a.on_key(code(KeyCode::Down));
    assert_eq!(a.group_selected, 1, "j/↓ moves the group cursor, not the process one");
    a.on_key(code(KeyCode::End));
    assert_eq!(a.group_selected, a.groups().len() - 1);
    assert!(a.group_scroll > 0, "the viewport followed the cursor past the panel height");
    a.on_key(code(KeyCode::Home));
    assert_eq!((a.group_selected, a.group_scroll), (0, 0));
}

#[test]
fn opening_a_group_filters_the_process_table_down_to_it() {
    // Without this the grouped view is a dead end: it can say docker.service is
    // eating the machine but not which process inside it.
    let mut a = app();
    a.on_key(key('G'));
    a.set_group_page(10, a.groups().len());
    let name = a.groups()[0].name.clone();

    a.on_key(code(KeyCode::Enter));
    assert!(!a.grouped(), "opening a group returns to the process table");
    assert_eq!(a.filter_text, format!("service:{}", name.to_lowercase()));
    assert!(!a.rows().is_empty());
    assert!(a.rows().iter().all(|r| r.service.as_deref() == Some(name.as_str())));
}

#[test]
fn process_actions_refuse_to_fire_from_the_aggregate_table() {
    // The grouped table shows no process rows, so acting from it would signal
    // whichever process the invisible cursor happened to be on.
    for k in ['t', 'r', 'A', ' '] {
        let mut a = app();
        a.on_key(key('G'));
        a.set_group_page(10, a.groups().len());
        a.on_key(key(k));
        assert_eq!(a.mode, Mode::Normal, "'{k}' opened a prompt from the grouped view");
        assert!(a.tagged.is_empty(), "'{k}' tagged an invisible row");
        assert!(
            a.status_text().unwrap_or_default().contains("press Enter"),
            "'{k}' gave no explanation"
        );
    }
}

// --------------------------------------------------------- popup scrolling

#[test]
fn the_help_popup_scrolls_instead_of_truncating() {
    let mut a = app();
    a.on_key(key('?'));
    assert_eq!(a.mode, Mode::Help);
    assert_eq!(a.popup_scroll, 0);
    a.popup_height = 5;

    a.on_key(code(KeyCode::Down));
    assert_eq!(a.popup_scroll, 1);
    a.on_key(code(KeyCode::PageDown));
    assert_eq!(a.popup_scroll, 6);
    a.on_key(code(KeyCode::End));
    assert_eq!(a.popup_scroll, a.popup_lines() - 5, "End lands on the last page");
    a.on_key(code(KeyCode::Up));
    assert_eq!(a.popup_scroll, a.popup_lines() - 6);
    a.on_key(code(KeyCode::Home));
    assert_eq!(a.popup_scroll, 0);
}

#[test]
fn a_popup_always_opens_at_the_top() {
    let mut a = app();
    a.popup_height = 4;
    a.on_key(key('?'));
    a.on_key(code(KeyCode::End));
    assert!(a.popup_scroll > 0);
    a.on_key(code(KeyCode::Esc));

    a.on_key(key('?'));
    assert_eq!(a.popup_scroll, 0, "reopening mid-scroll reads as a rendering bug");
}

#[test]
fn scrolling_stops_at_both_ends_of_every_popup() {
    for k in ['?', '!', 'L'] {
        let mut a = app();
        a.on_key(key(k));
        a.popup_height = 3;
        for _ in 0..200 {
            a.on_key(code(KeyCode::Down));
        }
        assert!(a.popup_scroll <= a.popup_lines(), "{k} scrolled past the end");
        for _ in 0..200 {
            a.on_key(code(KeyCode::Up));
        }
        assert_eq!(a.popup_scroll, 0, "{k} scrolled above the start");
    }
}

#[test]
fn q_and_esc_still_close_a_scrolled_popup() {
    for closer in [KeyCode::Esc, KeyCode::Enter, KeyCode::Char('q')] {
        let mut a = app();
        a.on_key(key('?'));
        a.on_key(code(KeyCode::Down));
        a.on_key(code(closer));
        assert_eq!(a.mode, Mode::Normal, "{closer:?} did not close the popup");
        assert_eq!(a.popup_scroll, 0);
    }
}

// ------------------------------------------------------------ bulk prompts

#[test]
fn a_bulk_renice_prompt_says_how_many_processes_it_will_change() {
    // Signals get a confirmation step that names the count; renice and affinity
    // apply on one keystroke, so the count has to be in the prompt itself.
    let mut a = app();
    for _ in 0..3 {
        a.on_key(key(' '));
    }
    assert_eq!(a.tagged.len(), 3);

    a.on_key(key('r'));
    assert_eq!(a.mode, Mode::Renice);
    assert_eq!(a.prompt_subject(), "3 tagged processes");

    let mut a = app();
    a.on_key(key('r'));
    assert!(a.prompt_subject().contains('('), "a single target still names itself");
}

// ------------------------------------------------------- async sampling

#[test]
fn a_repeated_frame_is_not_recorded_into_the_history_twice() {
    // A source that samples on another thread hands back the same frame until a
    // new one is ready; charting it would draw a flat line that looks measured.
    struct Stuck(crabmon::Snapshot);
    impl crabmon::MetricSource for Stuck {
        fn snapshot(&mut self, _dt: std::time::Duration) -> crabmon::Snapshot {
            self.0.clone()
        }
        fn frame_id(&self) -> Option<u64> {
            Some(7) // never advances
        }
    }

    let mut a = crabmon::App::new(common::config(), Box::new(Stuck(snapshot())));
    let before = a.cpu_hist.len();
    a.tick();
    a.tick();
    assert_eq!(a.cpu_hist.len(), before, "a stale frame reached the chart");
    assert!(a.is_stale(), "and the status line should say so");
}

#[test]
fn pausing_clears_a_stale_sampler_notice() {
    // `tick` stops while paused, so a leftover "sampling…" would sit in the
    // status line for the rest of the session.
    struct Stuck(crabmon::Snapshot);
    impl crabmon::MetricSource for Stuck {
        fn snapshot(&mut self, _dt: std::time::Duration) -> crabmon::Snapshot {
            self.0.clone()
        }
        fn frame_id(&self) -> Option<u64> {
            Some(1)
        }
    }
    let mut a = crabmon::App::new(common::config(), Box::new(Stuck(snapshot())));
    a.tick();
    assert!(a.is_stale());
    a.on_key(key('z'));
    assert!(a.paused);
    assert!(!a.is_stale());
}

#[test]
fn per_process_history_covers_memory_and_io_as_well_as_cpu() {
    // One sample cannot distinguish a leak from a process that is simply big,
    // and the answer has to be there the moment the detail pane opens rather
    // than start accumulating then.
    // `App::new` takes the first frame for itself, so the four ticks below
    // read frames 1..=4.
    let mut frames = Vec::new();
    for i in 0..5u64 {
        let mut snap = snapshot();
        for p in snap.procs.iter_mut() {
            p.mem = 100_000_000 * (i + 1);
            p.read_bps = 1024.0 * i as f64;
        }
        frames.push(snap);
    }
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::new(frames)));
    for _ in 0..4 {
        a.tick();
    }

    let pid = a.rows()[0].pid;
    let series = a.proc_series(pid).expect("the selected process has a series");
    assert_eq!(series.len(), 4);
    assert_eq!(series.mem, vec![200_000_000, 300_000_000, 400_000_000, 500_000_000]);
    assert_eq!(series.io, vec![1024.0, 2048.0, 3072.0, 4096.0]);
    // ...and the TREND column still reads the same buffer.
    assert_eq!(a.cpu_spark(pid).len(), 4);
}

#[test]
fn every_per_process_series_is_bounded_not_just_the_cpu_one() {
    let mut a = app();
    for _ in 0..(crabmon::app::PROC_HIST_LEN + 40) {
        a.tick();
    }
    let pid = a.rows()[0].pid;
    let series = a.proc_series(pid).unwrap();
    assert_eq!(series.cpu.len(), crabmon::app::PROC_HIST_LEN);
    assert_eq!(series.mem.len(), crabmon::app::PROC_HIST_LEN);
    assert_eq!(series.io.len(), crabmon::app::PROC_HIST_LEN);
}

#[test]
fn a_dead_process_takes_all_of_its_series_with_it() {
    let mut gone = snapshot();
    gone.procs.clear();
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(FakeSource::new(vec![snapshot(), snapshot(), gone])),
    );
    a.tick();
    let pid = a.rows()[0].pid;
    assert!(a.proc_series(pid).is_some());
    a.tick();
    assert!(a.proc_series(pid).is_none(), "the whole entry goes, not just the CPU vector");
}

#[test]
fn descriptors_can_be_filtered_on_like_any_other_column() {
    // The asymmetry this closes: the table could sort on a column the filter
    // language could not name.
    let mut snap = snapshot();
    for (i, p) in snap.procs.iter_mut().enumerate() {
        p.fds = Some(if i == 0 { 5_000 } else { 12 });
        p.fd_limit = Some(1_024);
    }
    let busiest = snap.procs[0].pid;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();

    let retype = |a: &mut crabmon::App, query: &str| {
        a.on_key(code(KeyCode::Esc));
        a.on_key(key('/'));
        for c in query.chars() {
            a.on_key(key(c));
        }
        a.on_key(code(KeyCode::Enter));
    };

    retype(&mut a, "fd>1000");
    assert!(a.filter_error.is_none());
    assert_eq!(a.rows().len(), 1);
    assert_eq!(a.rows()[0].pid, busiest);

    retype(&mut a, "fd%>90");
    assert_eq!(a.rows().len(), 1, "well past its own limit");

    retype(&mut a, "fd>1000 | thr>0");
    assert!(a.rows().len() > 1, "`|` widens rather than narrows");
}

// ------------------------------------------------------------------- fleet

/// An `App` over several hosts, each a fixture with a recognisable hostname
/// and CPU.
fn fed_fleet(cfg: crabmon::Config) -> (crabmon::App, Vec<crabmon::link::Demand>) {
    let demands: Vec<crabmon::link::Demand> = (0..3).map(|_| Default::default()).collect();
    let sources = demands.iter().enumerate().map(|(i, d)| {
        let source: Box<dyn crabmon::metrics::MetricSource> =
            Box::new(common::Fed(snapshot(), d.clone()));
        (format!("db-{i}"), source)
    });
    let fleet = crabmon::fleet::FleetSource::new(sources.collect());
    let mut a = crabmon::App::new(cfg, Box::new(fleet));
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.tick();
    a.tick();
    (a, demands)
}

#[test]
fn a_host_sends_its_processes_once_it_is_opened_and_not_before() {
    let (mut a, _) = fed_fleet(common::config());
    let sent = |a: &crabmon::App| -> Vec<usize> {
        a.fleet().iter().map(|h| h.snapshot.procs.len()).collect()
    };
    let all = snapshot().procs.len();
    assert_eq!(sent(&a), [all, 0, 0]);
    let count = snapshot().processes().count();
    assert!(a.fleet().iter().all(|h| h.snapshot.process_count() == count), "the count is known");
    a.set_fleet_page(10, 3);
    a.on_key(code(KeyCode::Down));
    a.on_key(code(KeyCode::Enter));
    a.tick();
    assert_eq!(a.snap.procs.len(), all, "there by the next refresh");
    assert_eq!(sent(&a), [0, all, 0]);
}

#[test]
fn a_rule_about_processes_is_measured_on_every_host() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("proc:nosuchthing<1", 0).unwrap()];
    let (a, _) = fed_fleet(cfg);
    let all = snapshot().procs.len();
    assert!(a.fleet().iter().all(|h| h.snapshot.procs.len() == all));
}

#[test]
fn a_search_asks_every_host_and_only_while_it_is_open() {
    use crabmon::link::Want;
    let (mut a, demands) = fed_fleet(common::config());
    let wants = || demands.iter().map(|d| d.want()).collect::<Vec<_>>();
    a.on_key(key('/'));
    for c in "name:sshd".chars() {
        a.on_key(key(c));
    }
    assert_eq!(wants(), [Want::Full, Want::Summary, Want::Summary], "not at each letter");
    a.on_key(code(KeyCode::Enter));
    let query = Want::Search { query: "name:sshd".into() };
    assert_eq!(wants(), [Want::Full, query.clone(), query]);
    let found = a.fleet_found().unwrap();
    assert_eq!((found.hits.len(), found.silent.len()), (1, 2), "two are yet to answer");
    a.tick();
    let found = a.fleet_found().unwrap();
    assert_eq!((found.hits.len(), found.silent.len()), (3, 0));
    // Down to the last host's, and to it.
    a.on_key(code(KeyCode::Down));
    a.on_key(code(KeyCode::Down));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.fleet_target().as_deref(), Some("db-2"));
    assert_eq!(a.selected_row().map(|p| p.name.clone()).as_deref(), Some("sshd"));
    assert_eq!(wants(), [Want::Summary, Want::Summary, Want::Full]);
}

fn fleet_app(hosts: &[(&str, f32)]) -> crabmon::App {
    fleet_app_with(common::config(), hosts)
}

fn fleet_app_with(cfg: crabmon::Config, hosts: &[(&str, f32)]) -> crabmon::App {
    use crabmon::fleet::FleetSource;
    use crabmon::metrics::{CpuSample, HostInfo, MetricSource, Snapshot};

    let sources: Vec<(String, Box<dyn MetricSource>)> = hosts
        .iter()
        .map(|(name, cpu)| {
            let snap = Snapshot {
                host: HostInfo { hostname: (*name).into(), ..Default::default() },
                cpu: CpuSample { per_core: vec![*cpu], freq_mhz: vec![] },
                procs: vec![proc_row(1, None, name, *cpu, 1024)],
                taken_at_unix: 1_700_000_000,
                ..Default::default()
            };
            let source: Box<dyn MetricSource> = Box::new(FakeSource::single(snap));
            ((*name).to_string(), source)
        })
        .collect();
    crabmon::App::new(cfg, Box::new(FleetSource::new(sources)))
}

/// Rules run on every host, not only the one opened: the machine in trouble
/// is the one nobody has selected yet.
#[test]
fn rules_fire_on_hosts_that_are_not_selected_and_are_counted_per_host() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=90", 0).unwrap()];
    let mut a = fleet_app_with(cfg, &[("web-1", 10.0), ("db-1", 95.0)]);
    a.tick();

    let hosts = a.fleet();
    let count = |name: &str| a.fleet_alert_count(hosts.iter().find(|h| h.target == name).unwrap());
    assert_eq!(count("web-1"), 0);
    assert_eq!(count("db-1"), 1, "db-1 is over the line while web-1 is selected");
    assert!(a.active_alerts.is_empty(), "the selected host's own status line is unaffected");

    let notes = a.drain_alert_side_effects(None);
    assert!(notes.iter().any(|n| n.starts_with("db-1: ")), "{notes:?}");
    // Fired once, not once per tick.
    a.tick();
    assert!(a.drain_alert_side_effects(None).iter().all(|n| !n.starts_with("db-1")));

    // Opening it carries its engine over, still firing.
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.set_fleet_page(10, 2);
    a.on_key(key('j'));
    a.on_key(code(KeyCode::Enter));
    a.tick();
    assert_eq!(a.active_alerts.len(), 1);
}

#[test]
fn the_fleet_sorts_by_column_and_the_cursor_stays_on_its_host() {
    use crabmon::fleet::FleetSort;
    let mut a = fleet_app(&[("web-1", 10.0), ("web-2", 50.0), ("db-1", 90.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.tick();
    a.set_fleet_page(10, 3);
    a.on_key(key('j')); // web-2
    let names = |a: &crabmon::App| a.fleet().iter().map(|h| h.target.clone()).collect::<Vec<_>>();

    a.on_key(key('>'));
    assert_eq!(a.fleet_sort, FleetSort::Host);
    assert_eq!(names(&a), ["db-1", "web-1", "web-2"]);
    a.on_key(key('>'));
    assert_eq!(a.fleet_sort, FleetSort::Cpu);
    assert!(a.fleet_sort_desc, "a figure sorts busiest first");
    assert_eq!(names(&a), ["db-1", "web-2", "web-1"]);
    a.on_key(key('s'));
    assert_eq!(names(&a), ["web-1", "web-2", "db-1"]);

    let hosts = a.fleet();
    a.follow_fleet_cursor(&hosts);
    assert_eq!(hosts[a.fleet_selected].target, "web-2", "the cursor followed its host");

    // ...and Enter opens that host, not whatever named-order row it is on.
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.fleet_target().as_deref(), Some("web-2"));
    // The process table's sort was not touched by any of it.
    assert_eq!(a.cfg.sort_by, common::config().sort_by);
}

/// A fleet opens on the fleet table and `Enter` switches to a host's
/// dashboard. Saving either used to leave `layout = "fleet"` in the config,
/// so the next plain `crabmon` opened on an empty "no fleet" table.
#[test]
fn a_fleet_session_saves_the_layout_it_started_with() {
    use crabmon::ui::Layout;
    let path =
        std::env::temp_dir().join(format!("crabmon-fleet-layout-{}.toml", std::process::id()));
    let _ = std::fs::remove_file(&path);

    let mut cfg = common::config();
    cfg.layout = Layout::Processes;
    let mut a = fleet_app_with(cfg, &[("web-1", 10.0), ("db-1", 90.0)]);
    a.config_path = Some(path.clone());
    // What `main` does for a fleet started without `--layout`.
    a.cfg.layout = Layout::Fleet;
    a.tick();
    a.persist();
    assert_eq!(crabmon::config::load_from(&path).layout, Layout::Processes);

    // Opening a host is not a choice of layout either.
    a.set_fleet_page(10, 2);
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.cfg.layout, Layout::Dashboard);
    a.persist();
    assert_eq!(crabmon::config::load_from(&path).layout, Layout::Processes);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_fleet_layout_is_never_saved_even_when_asked_for() {
    use crabmon::ui::Layout;
    let path =
        std::env::temp_dir().join(format!("crabmon-fleet-asked-{}.toml", std::process::id()));
    let _ = std::fs::remove_file(&path);

    // `crabmon -l fleet` with no hosts, and the same with a fleet.
    for fleet in [false, true] {
        let mut cfg = common::config();
        cfg.layout = Layout::Fleet;
        let mut a = if fleet {
            fleet_app_with(cfg, &[("web-1", 10.0)])
        } else {
            crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())))
        };
        a.config_path = Some(path.clone());
        a.persist();
        assert_eq!(crabmon::config::load_from(&path).layout, Layout::Dashboard, "fleet={fleet}");
    }

    // Outside a fleet a layout chosen with Tab is still remembered.
    let mut a = app();
    a.config_path = Some(path.clone());
    a.on_key(code(KeyCode::Tab));
    let chosen = a.cfg.layout;
    assert_ne!(chosen, Layout::Dashboard);
    a.persist();
    assert_eq!(crabmon::config::load_from(&path).layout, chosen);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_single_host_run_has_no_fleet_and_no_fleet_layout_in_the_way() {
    // Everything about `--remote box` has to go on working exactly as before,
    // which means not gaining an extra stop in the Tab cycle.
    let mut a = app();
    assert!(a.fleet().is_empty());

    let mut seen = Vec::new();
    for _ in 0..8 {
        a.on_key(code(KeyCode::Tab));
        seen.push(a.cfg.layout);
    }
    assert!(
        !seen.contains(&crabmon::ui::Layout::Fleet),
        "Tab should not stop at a panel with nothing in it: {seen:?}"
    );
}

#[test]
fn the_fleet_cursor_moves_without_re_pointing_every_other_panel() {
    // Moving the cursor is looking; Enter is choosing. A dashboard that
    // followed the cursor would redraw every panel on every keypress.
    let mut a = fleet_app(&[("web-1", 10.0), ("web-2", 20.0), ("db-1", 90.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.set_fleet_page(10, 3);

    assert_eq!(a.fleet_selected, 0);
    assert_eq!(a.fleet_target().as_deref(), Some("web-1"));

    a.on_key(key('j'));
    a.on_key(key('j'));
    assert_eq!(a.fleet_selected, 2);
    assert_eq!(a.fleet_target().as_deref(), Some("web-1"), "the chosen host has not changed");
    assert_eq!(a.snap.host.hostname, "web-1");
}

#[test]
fn enter_chooses_the_host_under_the_cursor_and_goes_back_to_the_dashboard() {
    let mut a = fleet_app(&[("web-1", 10.0), ("db-1", 90.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.set_fleet_page(10, 2);

    a.on_key(key('j'));
    a.on_key(code(KeyCode::Enter));

    assert_eq!(a.fleet_target().as_deref(), Some("db-1"));
    assert_eq!(a.snap.host.hostname, "db-1");
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Dashboard, "it opens the host it chose");
    assert!(a.status_text().is_some_and(|s| s.contains("db-1")), "{:?}", a.status_text());
}

/// Charts are per-machine. Carrying one host's CPU history onto another's
/// dashboard would draw a line that never happened anywhere.
#[test]
fn choosing_a_different_host_clears_the_history_rather_than_splicing_it() {
    let mut a = fleet_app(&[("web-1", 10.0), ("db-1", 90.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.set_fleet_page(10, 2);
    for _ in 0..4 {
        a.tick();
    }
    assert!(!a.cpu_hist.is_empty(), "the first host should have some history");

    a.on_key(key('j'));
    a.on_key(code(KeyCode::Enter));
    assert!(a.cpu_hist.is_empty(), "the new host starts with no history of its own");
    assert_eq!(a.selected, 0);
}

#[test]
fn the_fleet_cursor_cannot_be_walked_off_either_end() {
    let mut a = fleet_app(&[("a", 1.0), ("b", 2.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.set_fleet_page(10, 2);

    a.on_key(code(KeyCode::Home));
    assert_eq!(a.fleet_selected, 0);
    for _ in 0..20 {
        a.on_key(key('j'));
    }
    assert_eq!(a.fleet_selected, 1, "the cursor stops on the last host");
    for _ in 0..20 {
        a.on_key(key('k'));
    }
    assert_eq!(a.fleet_selected, 0);
    a.on_key(code(KeyCode::End));
    assert_eq!(a.fleet_selected, 1);
}

#[test]
fn w_toggles_the_fleet_table_and_says_so_when_there_is_no_fleet() {
    let mut a = fleet_app(&[("a", 1.0), ("b", 2.0)]);
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Dashboard);
    a.on_key(key('W'));
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Fleet);
    a.on_key(key('W'));
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Dashboard);

    // On one machine it is not a silent no-op.
    let mut a = app();
    a.on_key(key('W'));
    assert_eq!(a.cfg.layout, crabmon::ui::Layout::Dashboard);
    assert!(a.status_text().is_some_and(|s| s.contains("--remote")), "{:?}", a.status_text());
}

/// Every host is sampled on every tick, so the table shows the machine that is
/// in trouble before anyone has selected it.
#[test]
fn the_fleet_table_is_live_for_hosts_that_are_not_selected() {
    let mut a = fleet_app(&[("web-1", 10.0), ("db-1", 90.0)]);
    a.tick();
    let hosts = a.fleet();
    assert_eq!(hosts.len(), 2);
    assert_eq!(hosts[1].snapshot.cpu.avg(), 90.0);
    assert!(hosts.iter().all(|h| h.is_live()));
}

#[test]
fn marks_do_not_transfer_to_a_pid_reused_between_samples() {
    for same_second in [false, true] {
        let mut first = snapshot();
        first.procs[0].start_time_ticks = Some(100);
        let mut second = first.clone();
        second.procs[0].start_time_ticks = Some(101);
        if !same_second {
            second.procs[0].start_time_unix += 1;
        }
        let pid = first.procs[0].pid;
        let mut a =
            crabmon::App::new(common::config(), Box::new(FakeSource::new(vec![first, second])));
        a.tagged.insert(pid);
        a.pinned.insert(pid);
        a.collapsed.insert(pid);
        a.tick();
        assert!(!a.tagged.contains(&pid));
        assert!(!a.pinned.contains(&pid));
        assert!(!a.collapsed.contains(&pid));
    }
}

#[test]
fn switching_fleet_hosts_keeps_alerts_and_trends_on_their_own_host() {
    use crabmon::metrics::MetricSource;
    let mut hot = snapshot();
    hot.taken_at_unix = 1000;
    hot.cpu.per_core = vec![99.];
    let mut cold = hot.clone();
    cold.cpu.per_core = vec![0.];
    let sources: Vec<(String, Box<dyn MetricSource>)> = vec![
        ("hot".into(), Box::new(FakeSource::single(hot))),
        ("cold".into(), Box::new(FakeSource::single(cold))),
    ];
    let mut cfg = common::config();
    cfg.layout = crabmon::ui::Layout::Fleet;
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=90", 0).unwrap()];
    cfg.alerts[0].command_clear = "must-stay-on-hot".into();
    let mut a = crabmon::App::new(cfg, Box::new(crabmon::fleet::FleetSource::new(sources)));
    a.tick();
    assert_eq!(a.active_alerts.len(), 1);
    let mut later = a.snap.clone();
    later.taken_at_unix += 150;
    later.mem.used += 123;
    a.alerts.evaluate(&later, 1);
    assert_eq!(a.alerts.trends().machine_growth("mem", 300), Some((123, 150)));
    a.alerts.take_fired();
    a.fleet_selected = 1;
    a.on_key(code(KeyCode::Enter));
    assert!(a.active_alerts.is_empty());
    a.tick();
    assert!(a.alerts.take_commands().is_empty(), "cold cannot recover hot's alert");
    assert_eq!(a.alerts.history_len(), 0);
    assert_eq!(a.alerts.trends().machine_growth("mem", 300), None);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.fleet_selected = 0;
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.active_alerts.len(), 1);
    assert_eq!(a.alerts.history_len(), 1);
    assert_eq!(a.alerts.trends().machine_growth("mem", 300), Some((123, 150)));
    a.tick();
    assert!(a.alerts.take_fired().is_empty(), "returning must not refire hot");
}

#[test]
fn replay_discards_hooks_and_does_not_feed_the_flight_recorder() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=0", 0).unwrap()];
    cfg.alerts[0].command = "must-not-run".into();
    let frames = vec![snapshot(), snapshot()];
    let mut a = crabmon::App::new(
        cfg,
        Box::new(crabmon::record::ReplaySource::from_frames(frames, "incident")),
    );
    a.tick();
    assert!(!a.active_alerts.is_empty(), "historical alert display still works");
    let mut flight =
        crabmon::record::FlightRecorder::new(&std::env::temp_dir(), 2, 1, Default::default())
            .unwrap();
    assert!(a.drain_alert_side_effects(Some(&mut flight)).is_empty());
    assert!(a.alerts.take_commands().is_empty());
    assert!(a.alerts.take_fired().is_empty());
    assert_eq!(flight.buffered(), 0);
    assert!(!flight.is_dumping());
}

/// `(` and `)` jump between the places a recording is worth reading, and
/// `:` goes to a frame or a time.
#[test]
fn a_replay_jumps_between_markers_and_seeks_by_time() {
    use crabmon::record::{Marker, MarkerKind, ReplaySource, Timeline};
    let frames: Vec<_> = (0..20)
        .map(|n| {
            let mut s = snapshot();
            s.taken_at_unix = 1_000 + n * 10;
            s
        })
        .collect();
    let mut a =
        crabmon::App::new(common::config(), Box::new(ReplaySource::from_frames(frames, "rec")));
    a.tick();

    a.on_key(key(')'));
    assert!(a.status_text().is_some_and(|s| s.contains("scanning") || s.contains("could not")));

    let marker = |position, kind, label: &str| Marker { position, kind, label: label.into() };
    a.set_replay_timeline(Timeline {
        gaps: Vec::new(),
        at_unix: (0..20).map(|n| 1_000 + n * 10).collect(),
        markers: vec![
            marker(5, MarkerKind::Alert, "hot"),
            marker(12, MarkerKind::Kernel, "oom java"),
        ],
    });
    a.on_key(key(')'));
    assert_eq!(a.timeline(), Some((5, 20)));
    assert!(a.status_text().is_some_and(|s| s.contains("alert hot")), "{:?}", a.status_text());
    a.on_key(key(')'));
    assert_eq!(a.timeline(), Some((12, 20)));
    a.on_key(key(')'));
    assert_eq!(a.timeline(), Some((12, 20)), "nothing later: stay put");
    a.on_key(key('('));
    assert_eq!(a.timeline(), Some((5, 20)));

    a.on_key(key(':'));
    assert_eq!(a.mode, Mode::Seek);
    for c in "nonsense".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Seek, "a bad seek keeps the prompt open");
    assert!(a.input_error.is_some());
    a.input.clear();
    for c in "+1m".chars() {
        a.on_key(key(c));
    }
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Normal);
    assert_eq!(a.timeline(), Some((11, 20)), "frame 5 is at 1050s; a minute on is frame 11");
}

#[test]
fn seek_is_refused_on_a_live_source() {
    let mut a = app();
    a.on_key(key(':'));
    assert_eq!(a.mode, Mode::Normal);
}

/// The first re-sort has to keep the cursor on its host too, not only one
/// that had been moved first: on a real fleet it was left on row 0, which
/// the sort had just given to another machine.
#[test]
fn the_fleet_cursor_follows_its_host_on_the_very_first_sort() {
    let mut a = fleet_app(&[("web-1", 10.0), ("db-1", 90.0)]);
    a.cfg.layout = crabmon::ui::Layout::Fleet;
    a.tick();
    a.set_fleet_page(10, 2);
    assert_eq!(a.fleet()[a.fleet_selected].target, "web-1");
    a.on_key(key('>'));
    a.on_key(key('>')); // cpu, busiest first: db-1 moves to the top
    let hosts = a.fleet();
    a.follow_fleet_cursor(&hosts);
    assert_eq!(hosts[0].target, "db-1");
    assert_eq!(hosts[a.fleet_selected].target, "web-1", "the cursor stayed on row 0");
}

// -------------------------------------------------------------------- units

use std::sync::Mutex;
static UNIT_CALLS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn fake_control(
    verb: crabmon::metrics::units::UnitVerb,
    unit: &str,
    user: bool,
) -> Result<(), String> {
    let scope = if user { "--user " } else { "" };
    UNIT_CALLS.lock().unwrap().push(format!("{scope}{} {unit}", verb.name()));
    match unit {
        "denied.service" => Err("Access denied".into()),
        _ => Ok(()),
    }
}

fn fake_journal(unit: &str, n: usize, user: bool) -> Vec<String> {
    let scope = if user { " (user)" } else { "" };
    vec![format!("{unit}{scope}: read {n} lines locally")]
}

/// Tests run no `systemctl`: a unit the snapshot does not carry is a system
/// unit unless the test says otherwise.
fn system_scope(_: &str) -> bool {
    false
}

fn unit_app(units: Vec<crabmon::metrics::units::UnitHealth>) -> crabmon::App {
    let mut snap = common::snapshot();
    snap.units = units;
    snap.units_unreadable = None;
    for p in &mut snap.procs {
        p.service = Some("api.service".into());
    }
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.unit_control = fake_control;
    a.unit_journal = fake_journal;
    a.unit_scope = system_scope;
    a.tick();
    a
}

/// `u` on a failed service shows why — the journal it carried — and a
/// restart goes through a confirmation, runs, and is logged.
#[test]
fn a_unit_is_explained_restarted_and_logged() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let path = std::env::temp_dir().join(format!("crabmon-unit-audit-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let failed = UnitHealth {
        name: "api.service".into(),
        state: UnitState::Failed,
        log_tail: vec!["api[7]: bind: address already in use".into()],
        ..Default::default()
    };
    let mut a = unit_app(vec![failed]);
    a.audit_path = Some(path.clone());

    a.on_key(key('u'));
    assert_eq!(a.mode, Mode::Unit);
    assert_eq!(a.unit_name, "api.service");
    assert_eq!(
        a.unit_log,
        ["api[7]: bind: address already in use"],
        "the carried tail, not a re-read"
    );

    a.on_key(key('r'));
    assert!(a.unit_confirm.is_some(), "a restart asks first");
    a.on_key(key('n'));
    assert!(a.unit_confirm.is_none());
    assert!(
        !UNIT_CALLS.lock().unwrap().iter().any(|c| c.contains("api.service")),
        "n does nothing"
    );

    a.on_key(key('r'));
    a.on_key(key('y'));
    assert!(UNIT_CALLS.lock().unwrap().contains(&"restart api.service".to_string()));
    a.on_key(key('x'));
    a.on_key(key('y'));
    assert!(UNIT_CALLS.lock().unwrap().contains(&"reset-failed api.service".to_string()));
    let log = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(log.contains("systemctl restart\tpid=0\tname=api.service\tok"), "{log}");
    assert!(log.contains("systemctl reset-failed"), "{log}");
    let _ = std::fs::remove_file(&path);

    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

/// A healthy unit carries no journal in the snapshot; on this machine it is
/// read when the popup opens. A refusal from systemctl is said, not hidden.
#[test]
fn a_healthy_unit_reads_its_journal_and_a_refusal_is_reported() {
    let mut a = unit_app(Vec::new());
    a.on_key(key('u'));
    assert_eq!(a.unit_log, ["api.service: read 40 lines locally"]);
    a.unit_name = "denied.service".into();
    a.on_key(key('r'));
    a.on_key(key('y'));
    assert!(a.status_text().is_some_and(|s| s.contains("Access denied")), "{:?}", a.status_text());
}

/// Another machine's unit — a fleet host, a recording — is never restarted
/// on this one, though its carried journal is still shown.
#[test]
fn a_unit_that_is_not_this_machines_is_read_only() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let mut snap = common::snapshot();
    snap.units = vec![UnitHealth {
        name: "api.service".into(),
        state: UnitState::CrashLoop,
        log_tail: vec!["carried from the far end".into()],
        ..Default::default()
    }];
    for p in &mut snap.procs {
        p.service = Some("api.service".into());
    }
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(crabmon::record::ReplaySource::from_frames(vec![snap], "rec")),
    );
    a.unit_control = fake_control;
    a.unit_journal = |_: &str, _: usize, _: bool| panic!("must not read this machine's journal");
    a.unit_scope = |_: &str| panic!("must not ask this machine's systemd");
    a.tick();
    a.on_key(key('u'));
    assert_eq!(a.unit_log, ["carried from the far end"]);
    a.on_key(key('r'));
    assert!(a.unit_confirm.is_none());
    assert!(a.status_text().is_some_and(|s| s.contains("not on this machine")));
}

#[test]
fn u_without_a_unit_says_so() {
    let mut snap = common::snapshot();
    for p in &mut snap.procs {
        p.service = None;
    }
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.tick();
    a.on_key(key('u'));
    assert_eq!(a.mode, Mode::Normal);
    assert!(a.status_text().is_some_and(|s| s.contains("no systemd unit")));
}

// ------------------------------------------------------------------ silences

/// `S` silences every rule for the typed duration: the alert still shows,
/// marked, but no hook runs; `off` lifts it and the held page goes out.
#[test]
fn s_silences_rules_and_off_lifts_them_releasing_the_held_page() {
    let mut cfg = common::config();
    let mut rule = crabmon::watch::parse_rule("cpu>=0", 0).unwrap();
    rule.name = "always".into();
    cfg.alerts = vec![rule];
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(common::snapshot())));

    a.on_key(key('S'));
    assert_eq!(a.mode, Mode::Silence);
    assert_eq!(a.input, "1h", "an hour for every rule is the default");
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Normal);
    assert!(a.status_text().is_some_and(|s| s.contains("silenced every rule until")));

    a.tick();
    assert!(a.active_alerts[0].silenced.is_some(), "still firing, marked silenced");
    assert!(a.alerts.take_notices().is_empty(), "and paging nobody");

    // A rule that does not exist is refused in the prompt, not silently.
    a.on_key(key('S'));
    a.input = "30m nope".into();
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Silence);
    assert!(a.input_error.as_deref().is_some_and(|e| e.contains("no rule named")));
    a.input = "off".into();
    a.on_key(code(KeyCode::Enter));
    assert!(a.muted.is_empty());

    a.tick();
    assert!(a.active_alerts[0].silenced.is_none());
    let pages = a.alerts.take_notices();
    assert_eq!(pages.len(), 1, "the page held by the silence goes out once it is lifted");
    assert!(pages[0].firing);
}

/// The fleet's ALERT column counts what pages somebody; a muted rule does
/// not make a host look like it needs attention.
#[test]
fn silenced_rules_are_not_counted_in_the_fleet_alert_column() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=90", 0).unwrap()];
    let mut a = fleet_app_with(cfg, &[("web-1", 10.0), ("db-1", 95.0)]);
    a.tick();
    let count = |a: &crabmon::App| {
        let hosts = a.fleet();
        a.fleet_alert_count(hosts.iter().find(|h| h.target == "db-1").unwrap())
    };
    assert_eq!(count(&a), 1);
    a.apply_silence(crabmon::silence::SilenceRequest::For { secs: 600, rule: None });
    assert_eq!(count(&a), 0, "at once, not at the parked host's next frame");
    a.apply_silence(crabmon::silence::SilenceRequest::Lift { rule: None });
    assert_eq!(count(&a), 1);
}

/// A journal read on the spot for the `u` popup is redacted like the ones
/// carried in snapshots, unless `[units] redact_logs` is off.
#[test]
fn a_journal_read_for_the_popup_is_redacted_unless_switched_off() {
    let leaky = |_: &str, _: usize, _: bool| vec!["api: db password=hunter2 rejected".to_string()];
    let mut a = unit_app(Vec::new());
    a.unit_journal = leaky;
    a.on_key(key('u'));
    assert_eq!(a.unit_log, ["api: db password=[REDACTED] rejected"]);

    let mut a = unit_app(Vec::new());
    a.cfg.units.redact_logs = false;
    a.unit_journal = leaky;
    a.on_key(key('u'));
    assert_eq!(a.unit_log, ["api: db password=hunter2 rejected"], "asked for raw lines");
}

// ------------------------------------------------------------------ events

/// The timeline is built from consecutive snapshots: a unit that fails and
/// recovers is two events, and a rule that fires is one, each once.
#[test]
fn the_events_timeline_follows_units_and_rules_across_ticks() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let failed = UnitHealth {
        name: "db.service".into(),
        active: "failed".into(),
        result: "exit-code".into(),
        state: UnitState::Failed,
        ..Default::default()
    };
    let mut quiet = snapshot();
    quiet.units_unreadable = None;
    quiet.units = vec![];
    let mut broken = quiet.clone();
    broken.units = vec![failed];
    broken.taken_at_unix += 1;
    let mut fixed = quiet.clone();
    fixed.taken_at_unix += 2;

    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("unit:failed>=1", 0).unwrap()];
    // `App::new` takes the first frame itself.
    let frames = vec![quiet.clone(), quiet, broken, fixed];
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::new(frames)));
    a.tick();
    assert!(a.events.is_empty(), "{:?}", a.events.newest_first().collect::<Vec<_>>());
    a.tick();
    let sources: Vec<_> = a.events.newest_first().map(|e| e.source.label()).collect();
    assert!(sources.contains(&"unit") && sources.contains(&"alert"), "{sources:?}");
    let n = a.events.len();
    a.tick();
    let texts: Vec<_> = a.events.newest_first().map(|e| e.text.clone()).collect();
    assert!(texts.iter().any(|t| t == "db.service ok"), "{texts:?}");
    assert!(texts.iter().any(|t| t.contains("cleared")), "{texts:?}");
    assert_eq!(a.events.len(), n + 2, "{texts:?}");

    a.on_key(key('E'));
    assert_eq!(a.mode, Mode::Events);
    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

/// A host that is down from the start is the first thing a fleet's timeline
/// should say. It used to be skipped as "still connecting" for ever, because
/// it had never answered. Found against a real fleet with a bad hostname.
#[test]
fn a_fleet_host_down_from_the_start_is_in_the_timeline() {
    use crabmon::fleet::FleetSource;
    use crabmon::metrics::{MetricSource, Snapshot};
    use std::time::Duration;

    struct Down;
    impl MetricSource for Down {
        fn snapshot(&mut self, _dt: Duration) -> Snapshot {
            Snapshot::default()
        }
        fn error(&self) -> Option<String> {
            Some("ssh: Could not resolve hostname nohost.invalid".into())
        }
    }
    let up: Box<dyn MetricSource> = Box::new(FakeSource::single(snapshot()));
    let down: Box<dyn MetricSource> = Box::new(Down);
    let mut a = crabmon::App::new(
        common::config(),
        Box::new(FleetSource::new(vec![("web-1".into(), up), ("nohost.invalid".into(), down)])),
    );
    a.tick();
    a.tick();
    let events: Vec<_> = a.events.newest_first().filter(|e| e.host == "nohost.invalid").collect();
    assert_eq!(events.len(), 1, "once, not every tick: {events:?}");
    assert!(events[0].text.starts_with("not answering: ssh: Could not resolve"), "{events:?}");
    assert!(
        !a.events.newest_first().any(|e| e.host == "web-1" && e.source.label() == "host"),
        "a host that answers is not news"
    );
}

/// Stepping through an incident with `]` is watching it: the timeline keeps
/// what it saw. A jump starts again from the frame landed on, which is
/// observed at once rather than leaving the timeline empty until play
/// resumes. Found on a real recording.
#[test]
fn stepping_a_replay_keeps_the_timeline_and_a_jump_restarts_it() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let failed = UnitHealth {
        name: "db.service".into(),
        active: "failed".into(),
        state: UnitState::Failed,
        ..Default::default()
    };
    let frame = |at: u64, units: Vec<UnitHealth>| {
        let mut s = snapshot();
        s.taken_at_unix = at;
        s.units_unreadable = None;
        s.units = units;
        s
    };
    let frames = vec![
        frame(100, vec![]),
        frame(101, vec![]),
        frame(102, vec![failed.clone()]),
        frame(103, vec![]),
    ];
    let source = crabmon::record::ReplaySource::from_frames(frames, "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    let texts =
        |a: &crabmon::App| a.events.newest_first().map(|e| e.text.clone()).collect::<Vec<_>>();

    // Ten back, clamped to the first frame: a jump.
    a.on_key(key('{'));
    assert_eq!(a.snap.taken_at_unix, 100);
    assert!(a.events.is_empty(), "{:?}", texts(&a));
    a.on_key(key(']'));
    a.on_key(key(']'));
    assert_eq!(a.snap.taken_at_unix, 102);
    assert_eq!(texts(&a), ["db.service failed"], "a step is watched, not a jump");
    a.on_key(key(']'));
    assert_eq!(texts(&a), ["db.service ok", "db.service failed"]);

    // Back one frame is a jump: the timeline starts again from there, with
    // what is already wrong said as such.
    a.on_key(key('['));
    assert_eq!(texts(&a), ["db.service failed (at start)"]);
}

fn chord(c: char, mods: KeyModifiers) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), mods)
}

/// Found on a real host: Ctrl-U typed into the filter prompt inserted a `u`,
/// turning `sleep` into `usleep` and an empty table. Terminals deliver a chord
/// as its letter plus a modifier, and the handlers matched on the letter.
#[test]
fn a_control_chord_is_not_typed_into_the_filter() {
    let mut a = app();
    a.on_key(key('/'));
    for c in "fire".chars() {
        a.on_key(key(c));
    }
    a.on_key(chord('u', KeyModifiers::CONTROL));
    assert_eq!(a.filter_text, "", "Ctrl-U clears the line, as in a shell");
    for c in "bash zsh".chars() {
        a.on_key(key(c));
    }
    a.on_key(chord('w', KeyModifiers::CONTROL));
    assert_eq!(a.filter_text, "bash ", "Ctrl-W deletes the last word");
    // Anything else is ignored, not inserted.
    a.on_key(chord('x', KeyModifiers::CONTROL));
    a.on_key(chord('b', KeyModifiers::ALT));
    assert_eq!(a.filter_text, "bash ");
    assert_eq!(a.mode, Mode::Filter, "a chord must not leave the prompt");
}

/// ...and in the table a chord must not fire the plain letter's command:
/// Ctrl-T opened the signal menu, Ctrl-U the unit pane.
#[test]
fn a_control_chord_does_not_trigger_the_plain_letters_command() {
    let mut a = app();
    a.tick();
    for c in ['t', 'u', 'r', 'k', 'o', 'f', 'q'] {
        let action = a.on_key(chord(c, KeyModifiers::CONTROL));
        assert_eq!(action, Action::None, "Ctrl-{c}");
        assert_eq!(a.mode, Mode::Normal, "Ctrl-{c} opened something");
    }
    let before = a.cfg.sort_by;
    a.on_key(chord('m', KeyModifiers::ALT));
    assert_eq!(a.cfg.sort_by, before, "Alt-m sorted by memory");
}

/// AltGr is how some layouts type `@` and backslash, and reports as Ctrl+Alt:
/// it is a character, not a chord.
#[test]
fn altgr_still_types_a_character() {
    let mut a = app();
    a.on_key(key('/'));
    a.on_key(chord('@', KeyModifiers::CONTROL | KeyModifiers::ALT));
    assert_eq!(a.filter_text, "@");
}

/// Frames are replayed one per refresh whatever interval they were recorded
/// at, so a hold time has to be measured on the recording's clock. Timed by
/// the wall clock, a 30-second hold over frames ten seconds apart fired after
/// 30 seconds of watching rather than at the frame the timeline marks, or —
/// stepping quickly — not at all.
#[test]
fn a_replay_times_hold_times_on_the_recordings_own_clock() {
    let mut cfg = common::config();
    cfg.alerts = vec![crabmon::watch::parse_rule("cpu>=0", 30).unwrap()];
    let frames: Vec<_> = (0..6)
        .map(|i| {
            let mut s = snapshot();
            s.taken_at_unix = 1_000 + i * 10;
            s
        })
        .collect();
    let mut a =
        crabmon::App::new(cfg, Box::new(crabmon::record::ReplaySource::from_frames(frames, "rec")));
    let mut origin = None;
    for _ in 0..6 {
        a.tick();
        let at = a.snap.taken_at_unix;
        let first = *origin.get_or_insert(at);
        let held = at - first;
        assert_eq!(
            !a.active_alerts.is_empty(),
            held >= 30,
            "frame at +{held}s of recorded time, within a second of wall time"
        );
    }
    assert!(!a.active_alerts.is_empty(), "the rule fired during the replay");
}

/// A user unit is restarted, and its journal read, through the user's own
/// service manager — `systemctl --user` — never the system's unit of that
/// name. A healthy one, which the snapshot does not carry, is asked about.
#[test]
fn a_user_unit_is_controlled_through_the_user_manager() {
    use crabmon::metrics::units::{UnitHealth, UnitState};
    let failed = UnitHealth {
        name: "api.service".into(),
        active: "failed".into(),
        state: UnitState::Failed,
        user: true,
        ..Default::default()
    };
    let mut a = unit_app(vec![failed]);
    a.on_key(key('u'));
    assert!(a.unit_user, "the snapshot says whose unit it is");
    a.on_key(key('l'));
    assert_eq!(a.unit_log, ["api.service (user): read 40 lines locally"]);
    a.on_key(key('r'));
    a.on_key(key('y'));
    assert!(
        UNIT_CALLS.lock().unwrap().iter().any(|c| c == "--user restart api.service"),
        "{:?}",
        UNIT_CALLS.lock().unwrap()
    );
    assert!(a.status_text().is_some_and(|s| s.contains("systemctl --user restart")));

    // Healthy, so not in the snapshot: systemd is asked which manager has it.
    let mut a = unit_app(Vec::new());
    a.unit_scope = |name: &str| name == "api.service";
    a.on_key(key('u'));
    assert!(a.unit_user);
    assert_eq!(a.unit_log, ["api.service (user): read 40 lines locally"]);

    // ...unless user units are switched off.
    let mut a = unit_app(Vec::new());
    a.cfg.units.user = false;
    a.unit_scope = |_: &str| panic!("must not ask when [units] user is off");
    a.on_key(key('u'));
    assert!(!a.unit_user);
}

/// `o` folds the process under the cursor. The tree is drawn in a different
/// order from the snapshot's, and the check for children used to look a row
/// up by its place *before* tree ordering — so on a parent it inspected some
/// other process, found no children, and refused to fold.
#[test]
fn folding_checks_the_process_under_the_cursor_for_children() {
    let mut snap = snapshot();
    snap.procs = vec![
        common::proc_row(20, Some(10), "child", 5.0, 1),
        common::proc_row(30, Some(1), "leaf", 1.0, 1),
        common::proc_row(10, Some(1), "parent", 50.0, 1),
    ];
    for p in &mut snap.procs {
        p.threads = Some(1);
    }
    let mut cfg = common::config();
    cfg.tree = true;
    cfg.sort_by = crabmon::sort::SortBy::Cpu;
    cfg.sort_desc = true;
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snap)));
    a.tick();
    let order: Vec<u32> = a.rows().iter().map(|r| r.pid).collect();
    assert_eq!(order, [10, 20, 30], "tree order, not the snapshot's");
    assert_eq!(a.selected_row().map(|r| r.pid), Some(10));
    a.on_key(key('o'));
    assert!(a.collapsed.contains(&10), "{:?}", a.status_text());
    let order: Vec<u32> = a.rows().iter().map(|r| r.pid).collect();
    assert_eq!(order, [10, 30], "the child is folded away");
}

// ------------------------------------------------- events and alerts popups

fn event(
    source: crabmon::events::Source,
    level: crabmon::events::Level,
    host: &str,
    text: &str,
    subject: Option<crabmon::events::Subject>,
) -> crabmon::events::Event {
    crabmon::events::Event {
        // After every process in the fixtures started.
        at_unix: 1_700_100_000,
        source,
        level,
        host: host.into(),
        text: text.into(),
        subject,
        kernel: None,
    }
}

fn fake_profile(pid: u32, _: std::time::Duration) -> Result<crabmon::profile::Profile, String> {
    let function = |name: &str, percent| crabmon::profile::Function {
        symbol: Some(name.into()),
        module: "api".into(),
        kernel: false,
        percent,
        samples: 10,
    };
    Ok(crabmon::profile::Profile {
        pid,
        samples: 20,
        functions: vec![function("json::parse", 75.0), function("memcpy", 25.0)],
        ..Default::default()
    })
}

fn finish_profile(a: &mut crabmon::App) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while matches!(
        a.profile.as_ref().map(|p| &p.state),
        Some(crabmon::app::ProfileState::Running { .. })
    ) {
        assert!(std::time::Instant::now() < until, "the profile never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
        a.poll_profile();
    }
}

#[test]
fn p_in_the_detail_pane_profiles_the_selected_process() {
    use crabmon::app::ProfileState;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snapshot())));
    a.tick();
    a.profiler = fake_profile;
    let pid = a.selected_row().unwrap().pid;
    a.on_key(code(KeyCode::Enter));
    a.on_key(key('p'));
    assert_eq!(a.mode, Mode::Profile);
    finish_profile(&mut a);
    assert_eq!(a.profile.as_ref().unwrap().pid, pid);
    assert_eq!(a.popup_lines(), 2);

    a.profiler = |_, _| Err("not permitted".into());
    a.on_key(key('p'));
    finish_profile(&mut a);
    assert!(matches!(&a.profile.as_ref().unwrap().state,
        ProfileState::Failed(why) if why == "not permitted"));
    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

/// A replayed pid names some other program on this machine, or none.
#[test]
fn a_replayed_process_cannot_be_profiled() {
    let source = crabmon::record::ReplaySource::from_frames(vec![snapshot()], "run.jsonl");
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    a.profiler = |_, _| panic!("sampled a local process");
    a.on_key(code(KeyCode::Enter));
    a.on_key(key('p'));
    assert_eq!(a.mode, Mode::Detail);
    assert!(a.profile.is_none());
}

/// Events are kept for longer than processes live.
#[test]
fn an_old_event_does_not_lead_to_a_process_that_took_its_pid() {
    let mut s = snapshot();
    let pid = s.procs[0].pid;
    s.procs[0].start_time_unix = 1_700_200_000;
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(s)));
    a.tick();
    a.events.push(event(
        crabmon::events::Source::Kernel,
        crabmon::events::Level::Crit,
        "",
        "segfault",
        Some(crabmon::events::Subject::Process(pid)),
    ));
    a.on_key(key('E'));
    type_keys(&mut a, "/segfault");
    a.on_key(code(KeyCode::Enter));
    a.on_key(code(KeyCode::Enter));
    let said = a.status.as_ref().map(|s| format!("{s:?}")).unwrap_or_default();
    assert!(said.contains("different process now"), "{said}");
}

fn type_keys(a: &mut crabmon::App, text: &str) {
    for c in text.chars() {
        a.on_key(key(c));
    }
}

/// `/` searches the events popup, `s` narrows it to one source and `w` to
/// the worse levels; each narrowing puts the cursor back at the top.
#[test]
fn the_events_popup_searches_and_narrows() {
    use crabmon::events::{Level, Source, Subject};
    let mut a = common::app();
    a.tick();
    a.events.push(event(Source::Kernel, Level::Crit, "", "OOM: python3 (42)", None));
    a.events.push(event(Source::Unit, Level::Warn, "", "api.service restarting", None));
    a.events.push(event(
        Source::Action,
        Level::Info,
        "",
        "SIGTERM nginx (7)",
        Some(Subject::Process(7)),
    ));
    a.on_key(key('E'));
    let shown =
        |a: &crabmon::App| a.visible_events().iter().map(|e| e.text.clone()).collect::<Vec<_>>();
    assert_eq!(shown(&a).len(), 3);

    a.on_key(key('/'));
    type_keys(&mut a, "OOM");
    assert!(a.popup_typing);
    assert_eq!(shown(&a), ["OOM: python3 (42)"], "case-insensitive");
    a.on_key(code(KeyCode::Enter));
    assert!(!a.popup_typing && a.mode == Mode::Events, "Enter ends the search, not the popup");
    a.on_key(code(KeyCode::Esc));
    assert_eq!(shown(&a).len(), 3, "Esc clears a set search first");
    assert_eq!(a.mode, Mode::Events);

    a.on_key(key('s'));
    assert_eq!(a.event_source, Some(Source::Alert));
    a.on_key(key('s'));
    assert_eq!(shown(&a), ["OOM: python3 (42)"], "kernel only");
    for _ in 2..Source::ALL.len() {
        a.on_key(key('s'));
    }
    assert_eq!(a.event_source, Some(Source::Note), "the last source");
    a.on_key(key('s'));
    assert_eq!(a.event_source, None, "and round to every source again");

    a.on_key(key('w'));
    assert_eq!(shown(&a).len(), 2, "warn and worse");
    a.on_key(key('w'));
    assert_eq!(shown(&a), ["OOM: python3 (42)"], "crit only");
    a.on_key(key('w'));
    assert_eq!(shown(&a).len(), 3);

    a.on_key(code(KeyCode::Esc));
    assert_eq!(a.mode, Mode::Normal);
}

/// Enter goes to what an event was about: the process, or the unit's own
/// popup, or the rule in the alerts popup.
#[test]
fn enter_in_the_events_popup_goes_to_the_events_subject() {
    use crabmon::events::{Level, Source, Subject};
    let mut a = common::app();
    a.unit_scope = system_scope;
    a.unit_journal = fake_journal;
    a.tick();
    let pid = a.rows().last().unwrap().pid;
    a.events.push(event(Source::Action, Level::Info, "", "renice", Some(Subject::Process(pid))));
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Normal);
    assert_eq!(a.selected_row().map(|r| r.pid), Some(pid), "the cursor is on it");

    // A process the filter hides is filtered to.
    a.on_key(key('/'));
    type_keys(&mut a, "nothing-is-called-this");
    a.on_key(code(KeyCode::Enter));
    assert!(a.rows().is_empty());
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.selected_row().map(|r| r.pid), Some(pid));
    assert_eq!(a.filter_text, format!("pid:{pid}"));

    // One that has exited says so.
    a.events.push(event(Source::Kernel, Level::Crit, "", "OOM", Some(Subject::Process(999_999))));
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert!(a.status_text().is_some_and(|s| s.contains("no longer running")));

    let unit = Subject::Unit { name: "api.service".into(), user: true };
    a.events.push(event(Source::Unit, Level::Crit, "", "api.service (user) failed", Some(unit)));
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Unit);
    assert_eq!(a.unit_name, "api.service");
    assert!(a.unit_user, "the event said whose unit it is");
    a.on_key(code(KeyCode::Esc));

    a.events.push(event(
        Source::Alert,
        Level::Crit,
        "",
        "Busy fired",
        Some(Subject::Rule("Busy".into())),
    ));
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Alerts);
    assert_eq!(a.popup_query, "busy", "the alerts popup opens searching for the rule");
}

/// In a fleet, Enter on another host's event switches to that host first.
#[test]
fn enter_on_another_hosts_event_switches_to_it() {
    use crabmon::events::{Level, Source};
    let mut a = fleet_app(&[("web-1", 10.0), ("db-1", 20.0)]);
    a.tick();
    a.events.push(event(Source::Host, Level::Crit, "db-1", "not answering", None));
    a.on_key(key('E'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.fleet_target().as_deref(), Some("db-1"));
}

/// `f` shows only what is firing, and Enter on a rule about processes
/// filters the table to them.
#[test]
fn the_alerts_popup_narrows_to_what_is_firing_and_shows_its_processes() {
    let mut cfg = common::config();
    cfg.alerts = vec![
        crabmon::watch::parse_rule("cpu>=0", 0).unwrap(),
        crabmon::watch::parse_rule("mem>=101", 0).unwrap(),
        crabmon::watch::parse_rule("proc:firefox>=1", 0).unwrap(),
    ];
    cfg.alerts[0].name = "always".into();
    cfg.alerts[1].name = "never".into();
    cfg.alerts[2].name = "browser".into();
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.tick();
    a.on_key(key('!'));
    let rules = |a: &crabmon::App| {
        a.visible_alert_rows()
            .iter()
            .filter_map(|r| match r {
                crabmon::app::AlertRow::Rule(r) => Some(r.name.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(rules(&a), ["always", "never", "browser"]);
    a.on_key(key('f'));
    assert!(!rules(&a).contains(&"never".to_string()), "{:?}", rules(&a));
    a.on_key(key('f'));
    a.on_key(key('/'));
    type_keys(&mut a, "brow");
    a.on_key(code(KeyCode::Enter));
    assert_eq!(rules(&a), ["browser"]);
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Normal);
    assert_eq!(a.filter_text, "firefox");
    assert!(a.rows().iter().all(|r| r.name.contains("firefox")));

    // A rule about the machine has no processes to go to.
    a.on_key(key('!'));
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Alerts);
    assert!(a.status_text().is_some_and(|s| s.contains("not about processes")));
}

#[test]
fn m_maximises_each_panel_in_turn_and_then_gives_the_layout_back() {
    let mut a = app();
    let panels = crabmon::ui::maximizable(&a);
    assert_eq!(&panels[..3], ["cpu", "mem", "procs"], "{panels:?}");
    for want in &panels {
        a.on_key(key('M'));
        assert_eq!(a.maximized, Some(*want));
    }
    a.on_key(key('M'));
    assert_eq!(a.maximized, None, "after the last panel, the layout again");

    a.on_key(key('M'));
    assert!(a.maximized.is_some());
    a.on_key(code(KeyCode::Tab));
    assert_eq!(a.maximized, None, "changing layout leaves the maximised panel");
}

#[test]
fn percent_shows_process_cpu_as_a_share_of_the_whole_machine() {
    let mut a = app();
    let firefox = a.rows().iter().find(|r| r.pid == 300).unwrap().clone();
    assert_eq!(a.proc_cpu(&firefox), 87.5);
    a.on_key(key('%'));
    // Four logical cores in the fixture.
    assert!((a.proc_cpu(&firefox) - 21.875).abs() < 1e-4);

    // `cpu>` compares the figure on screen, so 50% of the machine is more
    // than firefox's 87.5% of one core.
    a.on_key(key('/'));
    for c in "cpu>50".chars() {
        a.on_key(key(c));
    }
    assert!(a.rows().is_empty(), "{:?}", a.rows().iter().map(|r| r.pid).collect::<Vec<_>>());
    a.on_key(code(KeyCode::Enter));
    a.on_key(key('%'));
    assert_eq!(a.rows().iter().map(|r| r.pid).collect::<Vec<_>>(), vec![300]);
}

#[test]
fn keys_remap_in_the_main_view_but_not_while_typing() {
    let mut cfg = common::config();
    cfg.keys = [("x".to_string(), "?".to_string()), ("?".to_string(), String::new())].into();
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    a.on_key(key('?'));
    assert_eq!(a.mode, Mode::Normal, "? was unbound");
    a.on_key(key('x'));
    assert_eq!(a.mode, Mode::Help, "x acts as ?");
    a.on_key(code(KeyCode::Esc));

    a.on_key(key('/'));
    a.on_key(key('x'));
    assert_eq!(a.filter_text, "x", "a prompt takes the letter typed");
}

#[test]
fn a_bad_key_remap_is_reported_and_the_rest_still_apply() {
    let mut cfg = common::config();
    cfg.keys =
        [("x".to_string(), "?".to_string()), ("Hyper-q".to_string(), "q".to_string())].into();
    let mut a = crabmon::App::new(cfg, Box::new(FakeSource::single(snapshot())));
    assert!(a.status_text().is_some_and(|s| s.contains("[keys] ignored")));
    a.on_key(key('x'));
    assert_eq!(a.mode, Mode::Help);
}

#[test]
fn n_notes_the_moment_on_the_timeline_and_in_the_next_sample() {
    use crabmon::events::Source;
    let mut a = app();
    a.on_key(key('N'));
    assert_eq!(a.mode, Mode::Note);
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Note, "an empty note is refused");
    assert!(a.input_error.is_some());
    type_keys(&mut a, "deployed v2.3");
    a.on_key(code(KeyCode::Enter));
    assert_eq!(a.mode, Mode::Normal);
    let notes: Vec<_> = a.events.newest_first().filter(|e| e.source == Source::Note).collect();
    assert_eq!(notes.len(), 1, "on the timeline at once");
    assert_eq!(notes[0].text, "note: deployed v2.3");

    a.tick();
    assert_eq!(a.snap.notes.len(), 1, "carried by the sample, and so recorded");
    assert_eq!(a.snap.notes[0].text, "deployed v2.3");
    let listed = a.events.newest_first().filter(|e| e.source == Source::Note).count();
    assert_eq!(listed, 1, "and still listed once");
    a.tick();
    assert!(a.snap.notes.is_empty(), "in one frame only");
}

#[test]
fn waiting_processes_can_be_filtered_and_sorted() {
    let mut snap = snapshot();
    for p in &mut snap.procs {
        p.cpu_wait = Some(0.0);
    }
    snap.procs.iter_mut().find(|p| p.pid == 200).unwrap().cpu_wait = Some(64.0);
    snap.procs.iter_mut().find(|p| p.pid == 300).unwrap().io_wait = Some(12.5);
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    a.on_key(key('/'));
    type_keys(&mut a, "wait>50");
    assert_eq!(a.rows().iter().map(|r| r.pid).collect::<Vec<_>>(), vec![200]);
    a.on_key(code(KeyCode::Esc));
    a.on_key(key('/'));
    type_keys(&mut a, "iowait>10");
    assert_eq!(
        a.rows().iter().map(|r| r.pid).collect::<Vec<_>>(),
        vec![300],
        "unmeasured never matches"
    );
    a.on_key(code(KeyCode::Esc));

    a.cfg.sort_by = SortBy::Wait;
    a.cfg.sort_desc = true;
    a.rebuild_view();
    assert_eq!(a.rows()[0].pid, 200);
}

#[test]
fn a_note_in_the_first_frame_is_on_the_timeline() {
    use crabmon::events::Source;
    let mut snap = snapshot();
    snap.notes.push(crabmon::notes::Note { at_unix: snap.taken_at_unix, text: "deployed".into() });
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    let notes =
        |a: &crabmon::App| a.events.newest_first().filter(|e| e.source == Source::Note).count();
    assert_eq!(notes(&a), 1, "a replay that starts on a note shows it");
    a.tick();
    assert_eq!(notes(&a), 1, "and once, though the next frame carries it too");
}

#[test]
fn gpu_use_can_be_filtered_and_sorted() {
    let mut snap = snapshot();
    let set = |snap: &mut crabmon::Snapshot, pid, gpu, mem| {
        let p = snap.procs.iter_mut().find(|p| p.pid == pid).unwrap();
        (p.gpu, p.gpu_mem) = (gpu, mem);
    };
    set(&mut snap, 200, Some(64.0), Some(1 << 20));
    set(&mut snap, 300, Some(0.0), Some(2 << 30));
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snap)));
    let pids = |a: &crabmon::App| a.rows().iter().map(|r| r.pid).collect::<Vec<_>>();
    for (query, found) in [("gpu>50", 200), ("gpumem>1G", 300), ("gpu<1", 300)] {
        a.on_key(key('/'));
        type_keys(&mut a, query);
        assert_eq!(pids(&a), [found], "{query}: unmeasured never matches");
        a.on_key(code(KeyCode::Esc));
    }
    a.cfg.sort_desc = true;
    a.cfg.sort_by = SortBy::Gpu;
    a.rebuild_view();
    assert_eq!(pids(&a)[..2], [200, 300], "idle sorts above unknown");
    a.cfg.sort_by = SortBy::GpuMem;
    a.rebuild_view();
    assert_eq!(pids(&a)[0], 300);
}

/// A source with timings to give, as the live one has.
struct Timed(FakeSource, std::sync::Arc<crabmon::health::Timings>);

impl crabmon::MetricSource for Timed {
    fn snapshot(&mut self, dt: std::time::Duration) -> crabmon::Snapshot {
        if self.1.is_watched() {
            let ms = std::time::Duration::from_millis;
            self.1.add([("processes", ms(9)), (crabmon::health::TOTAL, ms(10))]);
        }
        self.0.snapshot(dt)
    }

    fn timings(&self) -> Option<std::sync::Arc<crabmon::health::Timings>> {
        Some(self.1.clone())
    }
}

#[test]
fn sampling_is_timed_only_while_the_cost_popup_is_open() {
    let timings = std::sync::Arc::new(crabmon::health::Timings::default());
    let source = Timed(FakeSource::single(snapshot()), timings.clone());
    let mut a = crabmon::App::new(common::config(), Box::new(source));
    let before = a.cfg.clone();
    a.tick();
    assert!(!timings.is_watched());
    a.on_key(key('D'));
    assert_eq!(a.mode, Mode::Cost);
    a.tick();
    assert_eq!(timings.spent().samples, 1);
    assert_eq!(a.popup_lines(), 2, "the part, and what lies between");
    a.on_key(code(KeyCode::Esc));
    a.tick();
    assert!(!timings.is_watched() && timings.spent().samples == 0);
    assert_eq!(a.cfg, before, "looking changes no setting");

    // A recording, or another host: there is nothing here to time.
    let mut a = crabmon::App::new(common::config(), Box::new(FakeSource::single(snapshot())));
    a.on_key(key('D'));
    assert_eq!(a.mode, Mode::Normal);
}
