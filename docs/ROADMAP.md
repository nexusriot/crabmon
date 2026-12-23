# crabmon roadmap

What to build next, in an order where each tier can ship on its own. Written
against `7bbdc4b` (0.19.0, unreleased) on 2026-12-23.

- [Where the project stands](#where-the-project-stands)
- [How to work through this](#how-to-work-through-this)
- [Tier 0: trustworthy baseline](#tier-0-trustworthy-baseline)
- [Tier 1: alerting that can be left alone](#tier-1-alerting-that-can-be-left-alone)
- [Tier 2: failures nothing shows yet](#tier-2-failures-nothing-shows-yet)
- [Tier 3: recordings and investigation](#tier-3-recordings-and-investigation)
- [Tier 4: fleets at scale](#tier-4-fleets-at-scale)
- [Tier 5: measuring what crabmon does not know about](#tier-5-measuring-what-crabmon-does-not-know-about)
- [Not recommended](#not-recommended)
- [Decisions needed](#decisions-needed)

| Tier | Outcome | Steps | Needs |
| --- | --- | --- | --- |
| 0 | A typo in the config is reported; CI catches cost and toolchain regressions | 6 | none |
| 1 | Alerts fire without a scraper, name every culprit, and survive a restart | 6 | 0 |
| 2 | Read-only filesystems, full accept queues, PID limits, ECC errors are visible | 8 | 0; 1.2 for per-item alerts |
| 3 | A rotating directory replays as one timeline; rules can be tested on the past | 5 | 0 |
| 4 | Large fleets cost a fraction of today's bandwidth | 4 | 0 |
| 5 | Users' own checks sit beside crabmon's | 5 | 1.2, 1.3 |

**Status:** the code, tests and documents of Tiers 0 to 5 are written, except 5.4
(OpenTelemetry), which was left out by decision. An open box below says what is
still to be checked, and by whom where it matters.

Tiers 2, 3 and 4 do not depend on each other. If only one thing gets built,
build Tier 1: crabmon already measures more than most monitors, and the weak
point is whether anyone hears about it.

## Where the project stands

### Architecture

```
 SysinfoSource  RemoteSource  ReplaySource  FleetSource      implement MetricSource
        \            |             |            /
         ThreadedSource (worker thread; replay is not wrapped)
                         |
                      Snapshot            one plain, serialisable value per sample
        _________________|____________________________
       |            |            |          |         |
   App + ui/   AlertEngine   Recordings   serve    export / diff / report
                    |         + flight   (Prom.)
              Supervisor -> hooks, [[notify]], events log
```

Properties worth protecting, because every step below relies on them:

1. **One `Snapshot`, many consumers.** A metric added there reaches the UI,
   JSON, recordings, replay and `--remote` with no further work.
2. **Unknown is never zero.** Something unreadable is `None` or carries a
   reason, a rule about it stays quiet, and `--doctor` explains it.
3. **Slow work has its own thread.** Units, SMART and the deleted-file scan
   publish their latest result, and the sample only picks it up.
4. **No daemon, no eBPF, no linked HTTP or TLS stack.** Outside programs
   (`curl`, `ss`, `smartctl`, `systemctl`) do that work.
5. **Documentation is tested.** `tests/docs.rs` fails when a flag, key, column,
   alert kind or config field is undocumented.

### Baseline measured for this document

| Check | Result |
| --- | --- |
| `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` | clean |
| `cargo test --all-targets --no-fail-fast` | 1,299 passed, 1 failed (step 0.1). The 18 `e2e_docker` tests count as passes but skip themselves unless `CRABMON_E2E=1` |
| One `--stream` frame, desktop with 1,757 tasks | 1,060,020 bytes, 94% of it the process list |

`make e2e`, the SSH suite and the benchmarks were not run.

### Gaps confirmed by running the code

| Finding | How it was confirmed | Step |
| --- | --- | --- |
| Misspelled config keys are ignored in silence. An `[[alert]]` with `targett = "/nope"` became an untargeted rule, and `--doctor` said "all 1 rules can measure something here" | ran the binary with such a file | 0.2 |
| An untargeted rule reports one event for all its subjects. `/` filled and paged; `/home` then filled and nobody was told; `/` recovered and nothing was said | drove `AlertEngine` with two disks | 1.2 |
| Restarting or reloading while a rule fires pages again. If it recovered in between, the recovery is never sent | rebuilt the engine mid-alert | 1.5 |
| Local `--serve --alerts` samples and evaluates only when scraped, so if Prometheus stops, so do the alerts | read `serve_metrics` in `src/main.rs` | 1.1 |
| `--doctor --remote HOST` ignores the host and reports on this machine without saying so | ran it with a host that does not exist | 0.6 |
| `--replay DIR` and `--report DIR` fail with "Is a directory", though `--record-rotate` writes a directory | ran both | 3.1 |
| `statvfs` runs inside the sample, so one wedged NFS mount stops every panel updating (the keyboard still works) | read `collect_disks` and `inode_usage` | 2.1 |

## How to work through this

Do the steps in order inside a tier. One step is one pull request. Size is
relative: **S** touches a module or two, **M** a collector or feature through
every layer, **L** changes a protocol or a core type.

### Definition of done, for every step

- [ ] `make ci` passes, and so does `make e2e-local` when a CLI mode, the
      exporter, remote or recording changes.
- [ ] New parsing is tested against captured kernel or tool output, including
      a truncated and an empty input.
- [ ] Unavailable data reads as unavailable in the UI, JSON, exporter and
      rules, with a test for each, and `--doctor` gives the reason.
- [ ] A frame recorded by the previous release still loads, and an older
      crabmon can still read the new frame.
- [ ] README, man page, completions, CHANGELOG and DESIGN agree with the code.
- [ ] Credentials cannot reach a frame, log, recording, notification or argv.

### What a new metric touches

`src/metrics/<name>.rs` for parsing and sampling, then `Snapshot` and
`Snapshot::with_procs`, `sysinfo_source.rs`, `ui/`, `serve.rs`, `doctor.rs`,
and `events.rs` if it changes state. For an alert kind, also `alerts.rs`
(`AlertKind`, `ALL_ALERT_KINDS`, `key_name`, `measure`) and `watch.rs`.

### Tier gate

A tier is finished when all of these hold. Each tier adds its own.

1. Every step's acceptance criteria are met by an automated test, or by a
   recorded manual run where hardware is needed.
2. `make ci`, `make e2e` and `make e2e-local` pass on the merge commit.
3. The cost gate from step 0.5 passes with default settings.
4. The build has run for 24 hours on a real host with no panic, no growth in
   RSS after the first hour beyond 5%, and no unexplained log lines.
5. CHANGELOG has an entry, and anything that changes behaviour is under
   "Changed" with how to get the old behaviour back.

If a gate fails, fix or revert the step. Do not start a dependent tier on top.

---

## Tier 0: trustworthy baseline

**Goal:** later tiers can be judged, and a config means what its author thinks.

### 0.1 Make the deleted-files test self-contained (S)

`a_deleted_file_is_found_while_it_is_held_and_not_after` writes to
`<checkout>/target` and fails if that is missing, as it is with
`CARGO_TARGET_DIR` set. Create a private directory on a disk-backed
filesystem instead (`/tmp` may be tmpfs, which the scanner ignores).

**Accept when**
- [x] The suite passes with `CARGO_TARGET_DIR` outside the checkout and no
      `target/` present, and leaves nothing behind.

### 0.2 Report unknown config keys (M)

Collect unknown keys at every level, including inside `[[alert]]`,
`[[notify]]`, `[[silence]]` and `[[fleet]]`, and name the closest known key.

**Accept when**
- [x] `targett = "/var"` prints the file, the key's path and "did you mean
      `target`?" on stderr at start, in every mode.
- [x] `--doctor` exits 1 for it; a normal start warns and carries on, so an
      upgrade or downgrade never stops a monitor.
- [x] `Ctrl-R` shows the same warning in the status line.
- [x] A config written by crabmon itself produces no warnings.

### 0.3 Bring two documents back in line (S)

`docs/DESIGN.md` says "User units are not read", but they are
(`[units] user`). `docs/PERFORMANCE.md` still holds a list of next steps, now
steps 3.2, 4.2 and 5.5 here.

**Accept when**
- [x] Both are corrected, and DESIGN's layout section and PERFORMANCE link here.

### 0.4 Close the CI gaps (S)

CI tests the stable toolchain only, type-checks two cross targets, and does not
audit dependencies. The crate claims `rust-version = "1.95"` and ships armhf,
riscv64 and static builds.

**Accept when**
- [ ] A job builds with exactly the declared minimum Rust version.
      *The job is written and has not run yet.*
- [x] armhf, riscv64 and musl are type-checked.
- [ ] Known advisories fail a scheduled job, not unrelated pull requests.
      *The job is written and has not run yet.*
- [x] Tests run with `--no-fail-fast`, so one failure cannot hide others.

### 0.5 Add a cost gate (M)

`examples/resource_bench.rs` and `scripts/cost-probe.sh` measure cost, but
nothing compares two builds and gives a verdict. Add a script that runs both
against a base and a candidate, alternating them on one host.

**Accept when**
- [x] It exits non-zero past the budget: proposed at 5% more system calls or
      CPU per sample, or 5% more frame bytes, with default settings.
- [x] Comparing a build with itself passes ten times in a row.
- [x] A deliberate extra read per process makes it fail.

### 0.6 Refuse `--doctor --remote` (S)

It answers for the wrong machine, which `--once`, `--watch` and `--stream`
already refuse to do. Step 4.3 makes it work properly.

**Accept when**
- [x] It exits 2 with the message the other modes give. *Until 4.3, which
      made it ask the other machine.*
- [x] `--events --remote` is refused too, or documented as reading this
      machine's log.

### Tier 0 gate

- [ ] The common tier gate, with the first cost baseline committed.
      *Not run: 24 hours on a real host, and the merge commit.*
- [x] A config with one typo in each table reports every one of them.

---

## Tier 1: alerting that can be left alone

**Goal:** `crabmon --serve --alerts` under systemd is something to rely on.

### 1.1 Evaluate rules on crabmon's own clock (M)

With `--alerts`, sample every `refresh_ms` and evaluate each new frame; a
scrape then returns the latest. `ThreadedSource::free_running` already does the
sampling half for `--serve --remote`, whose rules are also evaluated only on a
scrape. Without `--alerts`, keep sampling on scrape: it costs nothing when idle.

**Accept when**
- [x] With no scraper at all, a rule fires, its hook runs and a flight dump is
      written, for local and remote sources.
- [x] `for_secs` is right to within one refresh, whatever the scrape interval.
- [x] Two scrapers at different intervals see the same rates.
- [x] Recording cadence is documented for both modes, since under `--alerts`
      it becomes one frame per refresh.

### 1.2 One alert per subject (L)

Add `each = true`: the rule keeps separate state per mount, sensor, container,
unit, interface or process, and names it. The default stays as it is.

**Accept when**
- [x] The two-disk case above sends two firings and two recoveries, each
      naming its mount.
- [x] A subject that disappears is resolved as "gone", not left firing.
- [x] Hold time, hysteresis and silences apply per subject, and a silence can
      name one.
- [x] Subjects per rule are capped, and reaching the cap is reported.
- [x] `crabmon_alert_active` gains a `target` label only for `each` rules, so
      existing dashboards keep working.
- [x] `each` on a kind with only one subject, such as `load`, is refused.

### 1.3 Severity and routing (S)

Add `severity = "info" | "warning" | "critical"` to rules (default `warning`)
and `min_severity` to `[[notify]]`.

**Accept when**
- [x] A `critical`-only target receives no warnings, and still receives the
      recovery of anything it was told about.
- [x] Hooks get `CRABMON_SEVERITY`, and webhooks get the same field.
- [x] The `!` popup and header sort and colour by severity.

### 1.4 Reminders and grouping (M)

Add `repeat_secs` to a rule, and a short grouping window to a `[[notify]]`
target so a host in trouble sends one message rather than fifteen.

**Accept when**
- [x] A rule still firing is repeated at the interval, marked as a reminder
      with how long it has been firing, and never during a silence.
- [x] Ten rules firing together produce one message listing all ten.
- [x] A recovery is never dropped by grouping.
- [x] Both are off by default.
- [x] A failed post is retried a bounded number of times, then reported.

### 1.5 Remember what was announced (M)

Persist each rule's fired and announced state beside the events log, keyed by a
fingerprint of the rule plus host and subject. A changed rule starts afresh.

**Accept when**
- [x] A restart while firing sends nothing new; a recovery that happened while
      crabmon was down is sent once.
- [x] `Ctrl-R` keeps the state of rules that did not change.
- [x] A corrupt or missing state file starts clean with one warning.
- [x] An interrupted write leaves the old file or the new one, never a mix.
- [x] The interface and an exporter on one host do not overwrite each other.

### 1.6 Reload without a restart (S)

Headless modes reload on `SIGHUP`. The interface keeps treating it as a lost
terminal.

**Accept when**
- [x] `systemctl reload` applies new rules, silences and targets with no gap in
      counters or recordings.
- [x] A broken file is refused with the reason and the old config stays active.
- [x] A sample unit file ships with the packages, not enabled.

### Tier 1 gate

- [ ] The common tier gate.
      *Not run: 24 hours on a real host, and the merge commit.*
- [x] One end-to-end test, no terminal and no scraper: two disks fill, both
      page, the process restarts, one recovers while it is down and the other
      after. Exactly four notifications arrive: two firings, two recoveries.
- [x] A 0.19 config gives the same notifications as before.

---

## Tier 2: failures nothing shows yet

**Goal:** show common outages that crabmon misses today, from files the kernel
already keeps. Step 2.1 comes first because it protects the others.

### 2.1 Keep one wedged mount from stopping everything (M)

Move `statvfs` onto its own worker with a deadline per mount.

**Accept when**
- [x] With one mount blocked, every other panel updates on schedule and the
      blocked one says "not responding" with the age of its last figures.
- [x] It is an event and an alert, and it recovers by itself.
- [x] Blocked threads are bounded: one per wedged mount, never one per sample.

### 2.2 Filesystems that turned read-only (S)

ext4 and others remount read-only after an error, and writes start failing
while the usage gauge looks normal. Mount options are already parsed for the
deleted-file scan.

**Accept when**
- [x] A mount going from `rw` to `ro` is an event, an alert and a red gauge.
- [x] One that was read-only at start, such as an ISO or snap, is not trouble.

### 2.3 System-wide limits (S)

File handles (`/proc/sys/fs/file-nr`), PIDs (`pid_max`) and threads
(`threads-max`). Reaching one gives "Resource temporarily unavailable" on a
machine that looks idle.

**Accept when**
- [x] `limits:pids>80`, `limits:files>80` and `limits:threads>80` work as rules
      and in `--watch-rule`.
- [x] The header mentions one only from 80%.

### 2.4 Which listener is dropping connections (M)

crabmon counts drops for the whole machine. For listening sockets, `ss -ltn`
also gives the current and maximum accept queue.

**Accept when**
- [x] The network panel names the fullest listener: `:5432 postgres 128/128`.
- [x] `listen>80` alerts and names the port and process.
- [x] It runs at most every five seconds, off the sample path.
- [x] A test fills a real backlog and sees it reported.

### 2.5 Loss outside TCP (M)

UDP receive-buffer errors (`/proc/net/snmp`), packets dropped before the stack
(`/proc/net/softnet_stat`), and link speed so throughput can be shown as a
share of it.

**Accept when**
- [x] UDP errors and softnet drops appear when non-zero, as TCP's do.
- [x] An interface shows its share of link speed; an unknown speed, normal for
      virtual interfaces, shows none.
- [x] A link renegotiating to a lower speed is an event.

### 2.6 The rest of a container's limits (M)

Add `pids.current`/`pids.max`, throttling at `memory.high`, disk IO from
`io.stat`, and cache against anonymous memory from `memory.stat`.

**Accept when**
- [x] A container at 95% of its PID limit alerts on an otherwise idle host.
- [x] Memory near the limit that is mostly cache is told apart from memory that
      cannot be reclaimed.
- [x] It adds at most three reads per group, inside `MAX_CGROUPS`.

### 2.7 Hardware warnings (M)

ECC errors (`/sys/devices/system/edac`), CPU thermal throttling
(`thermal_throttle`), fan speeds from hwmon, and more kernel messages: hung
tasks, soft lockups, machine checks and links going down.

**Accept when**
- [x] A corrected ECC error is a warning naming the DIMM; an uncorrected one is
      critical.
- [x] Throttling counts only what happens while watching, not since boot.
- [x] A fan at zero alerts only if it was seen turning.
- [x] Each new kernel pattern is tested on a real message and on a near miss.

### 2.8 Timers that did not run (S)

A backup timer that stopped firing leaves no failed unit behind.

**Accept when**
- [x] A timer past its next run by more than a grace period is reported, with
      when it last ran.
- [x] Disabled timers and those that never had a next run are left out.

### Tier 2 gate

- [ ] The common tier gate.
      *Not run: 24 hours on a real host, and the merge commit.*
- [x] With all of Tier 2 on, a sample costs at most 10% more CPU than at the
      Tier 1 gate.
- [ ] Every new source is absent rather than zero on FreeBSD, macOS, Windows
      and inside an unprivileged container.
      *Checked in the container only.*
- [ ] 2.1, 2.2 and 2.4 have been provoked for real: a stopped NFS server, a
      forced remount and a full backlog.
      *2.1 with a stopped sshfs server and 2.4 with a full
      backlog. Not yet: a stopped NFS server, a forced remount.*

---

## Tier 3: recordings and investigation

**Goal:** answer "what happened last night, and would we have been told?"

### 3.1 Treat a directory as one recording (M)

`--replay`, `--report` and `--diff` accept the directory that
`--record-rotate` writes. Add `--from` and `--to` to pick part of it.

**Accept when**
- [x] Four segments replay as one timeline, with time seeks and markers
      crossing boundaries.
- [x] Flight dumps in the same directory are not mixed in.
- [x] A gap where crabmon was not running is drawn as a gap.
- [x] A segment rotated away while open is skipped with a message.
- [x] A fleet's parent directory is refused with a list of its hosts.

### 3.2 Index closed segments (M)

Keep a small versioned index beside each closed segment, so opening a long
recording does not read all of it.

**Accept when**
- [x] Opening and seeking to the middle of a 240 MiB recording a second time is
      at least ten times faster than the first.
- [x] A truncated, replaced or edited segment is noticed and re-indexed.
- [x] A read-only directory works, just without the speed-up.
- [x] Rotation deletes the index with its segment.

### 3.3 Try rules on the past (M)

`crabmon --test-rules RECORDING` runs the current config's rules over a
recording and prints when each would have fired, for how long, and how close
the quiet ones came. The replay's timeline scan already does the hard part.

**Accept when**
- [x] Its firings match the marks a replay of the same file shows.
- [x] It runs no hook, sends no notification and writes no dump.
- [x] A rule the recording cannot answer, such as `fd` without descriptors, is
      "not measured", never "would not have fired".
- [x] `--format json` works, and the exit status tells whether any rule fired.

### 3.4 Call stacks in `--profile` (L)

`--profile` says which function is busy, not who called it. Add stacks where
frame pointers allow, as a tree in the pane and as folded stacks for flame
graph tools.

**Accept when**
- [x] For a test program with known callers, the busiest path is right.
- [x] The share of samples whose stack was cut short is stated, so a program
      built without frame pointers is not misread.
- [x] The current flat output is unchanged by default.
- [x] Profiling adds at most 2% of a core to a busy four-thread process.

### 3.5 Who is talking to whom (M)

A popup of the machine's connections grouped by process and peer, with
counts, state, throughput and round-trip time. Today that is visible for one
process at a time.

**Accept when**
- [x] 10,000 sockets are grouped without delaying a frame or a key press.
- [x] Sockets whose owner cannot be read are counted as "other users".
- [x] It scans only while open, and peer addresses stay out of recordings
      unless asked for.

### Tier 3 gate

- [ ] The common tier gate.
      *Not run: 24 hours on a real host, and the merge commit.*
- [ ] From an 8-hour rotating directory, someone new to the project finds a
      planted incident and produces a report using only the README.
      *Needs someone new to the project.*
- [x] Every recording fixture from earlier releases still opens.

---

## Tier 4: fleets at scale

**Goal:** watch fifty hosts from a laptop on an ordinary connection.

### 4.1 Say what each end speaks (M)

Frames carry no version, so an old far end is recognised only by failing. Add a
first line to a new stream mode with the version, protocol and capabilities.

**Accept when**
- [x] Every pairing of this release with 0.18 and 0.19 works in both
      directions, tested with stored binaries or fixtures.
- [x] The fleet table shows a host's crabmon version and what it cannot send.
- [x] Plain `--stream` output does not change, since scripts read it.

### 4.2 Summaries until a host is opened (L)

Hosts not on screen send a summary; opening one asks for full frames. In the
frame measured above, everything but the process list was 65 KB of 1,060 KB.

**Accept when**
- [x] An unselected host sends at least 90% fewer bytes on a 1,000-task host.
- [x] Opening a host shows its processes within two refresh intervals.
- [x] Hosts whose rules read processes (`proc`, `fd`, `trend` with a query),
      or that are being recorded, keep getting what those need.
- [x] An older far end falls back to full frames and the table says so.
- [x] Switching between hosts leaves no extra `ssh` process.

### 4.3 One-shot commands on another host (M)

Allow `--remote` with `--once`, `--watch`, `--watch-rule`, `--doctor` and
`--events`, reading the far machine. The first three are refused today because
they once answered for the wrong machine, so output must name the host.

**Accept when**
- [x] `--once --remote db-1` prints db-1's data and names it in every format.
- [x] A connection failure has its own exit status, distinct from a match.
- [x] Several hosts print one labelled result each, and one being down does
      not hide the rest.

### 4.4 Ask the whole fleet (M)

A filter that searches processes on every host, and a mark on the host that
differs from its peers.

**Accept when**
- [x] `name:postgres mem>1G` lists matches with their hosts, and says which
      hosts have not answered.
- [x] Outliers are judged within a `[[fleet]]` group and need at least four
      live hosts.
- [x] It asks for process data only while a search is open.

### Tier 4 gate

- [ ] The common tier gate, plus `scripts/e2e-ssh.py` on a real host.
      *Not run: 24 hours on a real host, and the merge commit.*
- [ ] A 50-host simulated fleet for one hour: under 25% of the Tier 3 build's
      bandwidth, and RSS growth under 5% after warm-up.
      *So far with replayed frames: 16.7% over 40
      seconds, and RSS +0.3% over 3,000 samples a host in 10 minutes.*
- [x] Ten hosts lost at once and restored: none stuck, no reconnect storm.

---

## Tier 5: measuring what crabmon does not know about

**Goal:** a user's own numbers get the same rules, charts and recordings.

### 5.1 Your own metrics (L)

`[[metric]]` runs a command on an interval and reads numbers from its output.

**Accept when**
- [x] Values appear in a panel, rules (`custom:queue_depth>1000`), JSON,
      recordings, the report and the exporter.
- [x] A command that fails, hangs or prints nonsense shows as unavailable with
      the reason, and never delays a sample.
- [x] Runtime, output size and number of series are capped.
- [x] Commands come only from the local config, never from a remote frame or a
      recording.

### 5.2 Is it answering? (M)

`[[probe]]` checks a TCP port or an HTTP address, the latter through `curl`,
with latency, status and certificate expiry where the installed `curl` reports
it.

**Accept when**
- [x] A service that accepts connections and never answers is told apart from
      one that refuses them.
- [x] `probe:api<1` alerts, and certificate days left can be a rule.
- [x] No credential or query string appears in argv, frames or labels.

### 5.3 GPU use per process (M)

From DRM `fdinfo` for AMD and Intel, and `nvidia-smi` for NVIDIA.

**Accept when**
- [x] GPU% and GPU memory are optional columns, sort keys and filters.
- [x] A client counted through several descriptors is counted once.
- [x] Checked on at least one real AMD or Intel GPU and one NVIDIA GPU.
      (Intel `i915` and one NVIDIA card; no AMD card was at hand, and `amdgpu`
      and `xe` are covered by samples of their files only.)

### 5.4 Push to OpenTelemetry (M)

OTLP over HTTP with JSON, sent through `curl` like `[[notify]]`, for hosts
nothing can scrape.

**Skipped**, by decision on 2026-12-23. Nothing else here depends on it.

**Accept when**
- [ ] A real collector accepts it, with the same values as a scrape.
- [ ] While the collector is down the queue is bounded, and drops are counted.
- [ ] The token never appears in argv.

### 5.5 What crabmon itself costs (S)

A view of time per collector and what a longer interval would save, from the
timings `[serve] collector_metrics` already takes.

**Accept when**
- [x] It starts no extra collection and changes no setting by itself.
- [x] The listed parts add up to within 10% of the measured total.

### Tier 5 gate

- [ ] The common tier gate.
      *Not run: 24 hours on a real host, and the merge commit.*
- [x] A security review of 5.1 and 5.2: injection, credentials, resource
      limits, and what a hostile remote host or recording can cause.
      (Ten findings; nine fixed. Left as a known limit: a slow name server
      can hold a `tcp` probe past its time limit. 5.4 was skipped.)
- [x] With none of it configured, cost matches the Tier 4 gate within 2%.
      (See [PERFORMANCE.md](PERFORMANCE.md).)

---

## Not recommended

| Idea | Why not |
| --- | --- |
| eBPF collectors | Needs privileges and a toolchain the design avoids; `ss`, taskstats and `perf_event_open` cover most of it |
| Signals and restarts on remote hosts | Turns a read-only SSH viewer into remote control. The current refusal is a safety property |
| A built-in time-series database | Prometheus does it; recordings cover the incident window |
| A web interface | A second UI to keep in step. The HTML report covers sharing |
| Rewriting the argument parser or alert engine first | Both work and are well tested. Split `alerts.rs` when 1.2 needs it |

## Decisions needed

Each has a recommendation, so work can start without waiting.

1. **Should an unknown config key stop crabmon?** Recommended: no, warn and
   fail `--doctor`. (0.2)
2. **Should `each = true` become the default?** Recommended: not before 1.0,
   since it changes how many pages existing configs send. (1.2)
3. **Is a 5% cost budget right?** Recommended: start there and adjust once
   step 0.5 shows how noisy the measurement is.
4. **Release 0.19.0 before Tier 1?** Recommended: yes, after Tier 0. The
   changelog lists most versions as unreleased, and Tier 1 changes alerting.
