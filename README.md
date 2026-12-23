# crabmon 🦀

A fast, keyboard-driven terminal system monitor written in Rust, built on
[`ratatui`](https://github.com/ratatui-org/ratatui) and
[`sysinfo`](https://github.com/GuillaumeGomez/sysinfo).

crabmon shows per-core CPU history, memory and swap, a sortable/filterable
process table with a tree view and per-process disk IO, network throughput,
per-mount disk usage and IO, temperature sensors, GPU load and cgroup limits —
and it can print all of it as JSON or CSV for scripts.

![crabmon, the mascot](docs/crabmon.png)

This is what it looks like, captured from a one-core VPS with
`make snapshot` — which drives a real pty through tmux, so this is the
interface as drawn rather than a description of it. The hostname, and any
MAC or IP address or container id, is masked at its own width before the
capture is written here:

<!-- snapshot:begin -->
```text
┌ crabmon ─────────────────────────────────────────────────────────────────────────────────────────┐
│demo-host   1 unit failed  Linux (Ubuntu 26.04)         1 cpu  load 2.93 2.35 1.94  up 5d 05:49:48│
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
┌ CPU  97.5%  2.10 GHz  usr 57.5 sys 38.8 io 2.5 irq 1.2 ──┐┌ Network [phys]  ↓ 140.3 KiB/s  ↑ 120.┐
│100│⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠉⠉⠉⠉⠉⠉⠉││Iface     ↓ rate    ↑ rate   total    │
│   │                                                      ││eth0      140.3 KiB 120.5 Ki 190.4 GiB│
│   │                                                      ││                                      │
│   │                                                      ││tcp 4995 est 273 tw 3830 cw · retr 3.2│
│0  │                                                      │└──────────────────────────────────────┘
│█                                                         │┌ Pressure ────────────────────────────┐
└──────────────────────────────────────────────────────────┘│     some    full    10s              │
┌ Memory ──────────────────────────────────────────────────┐│cpu   60.5%    0.0%  ██████████░░░░░░ │
│ 48.7%  800.8 MiB / 1.6 GiB  (842.0 MiB avail, 928.3 MiB c││mem    6.2%    2.1%  █░░░░░░░░░░░░░░░ │
└──────────────────────────────────────────────────────────┘│io     5.6%    0.6%  █░░░░░░░░░░░░░░░ │
┌ Swap ────────────────────────────────────────────────────┐└──────────────────────────────────────┘
│ 99.9%  511.4 MiB / 512.0 MiB  in 572.9 KiB/s out 0 B/s  1│┌ Kernel ──────────────────────────────┐
└──────────────────────────────────────────────────────────┘│OOM  python3 (881486)       29:02 ago │
┌─ Processes ──────────────────────────────────────────────┐│OOM  python3 (809336)       47:10 ago │
│  PID↑    USER      S CPU%   MEM     DISK      COMMAND    ││OOM  python3 (738242)       01:12:06 a│
│  1       root      S   5.0   10.3M      513K  systemd    │└──────────────────────────────────────┘
│  2       root      S   0.0      0B          - kthreadd   │┌ Sensors (°C) ────────────────────────┐
│  3       root      S   0.0      0B          - pool_workq…││no temperature sensors                │
│  4       root      I   0.0      0B          - kworker/R-…││                                      │
│  5       root      I   0.0      0B          - kworker/R-…││                                      │
│  6       root      I   0.0      0B          - kworker/R-…│└──────────────────────────────────────┘
│  7       root      I   0.0      0B          - kworker/R-…│┌ Disks  R 1.1 MiB/s  W 3.4 MiB/s ─────┐
│  8       root      I   0.0      0B          - kworker/R-…││/  15.2 GiB / 38.9 GiB  R 1.1 MiB/s  W│
│  13      root      I   0.0      0B          - kworker/R-…││█████/boot  316.8 MiB / 973.4 MiB     │
└──────────────────────────────────────────────────────────┘└──────────────────────────────────────┘
 198 shown of 476 tasks · sort PID↑ · 800 ms · [?] help
```
<!-- snapshot:end -->

## Features

- **CPU** — average-usage history chart plus a per-core strip, and a dedicated
  full-screen layout with one bar per core and live clock speeds. The panel
  title says where the busy time went — `usr 3.1 sys 1.2 io 0.4 st 7.2` — from
  `/proc/stat`, because a busy percentage cannot tell you that a VPS is losing
  a third of its time to the hypervisor (*steal*), or that a machine feeling
  frozen with an idle CPU graph is waiting on its disks (*iowait*). Modes that
  are idle are left out, so the one that is not stands out.
  Under the cores, the CPU layout shows **where interrupts land**: one strip
  each for hardware and soft interrupts, a character per CPU scaled to the
  busiest, and the busiest sources with the CPU that takes most of each —
  `NET_RX (soft)  30k  cpu3 94%`. A machine-wide `si` of 6% can be one core
  at 100% with fifteen idle, which caps a NIC's throughput and shows on no
  average; a source over 1000/s with 80% or more on one CPU is coloured, as
  one that wants `irqbalance`, RPS or an `smp_affinity` mask. From
  `/proc/interrupts` and `/proc/softirqs` (Linux), read at most every five
  seconds where the file is over 256 KiB, and exported as
  `crabmon_interrupts_per_second{cpu,kind}`.
- **Memory & swap** — usage gauges colour-coded green → yellow → red, with the
  reclaimable buffers/cache share spelled out so a scary "used" figure has its
  context. Per process, `[procs] pss` adds **PSS** — the process's private
  pages plus its share of every page it shares — because RSS counts a page
  shared by eight Chromium processes eight times, so adding up a tree's RSS
  can exceed the memory the machine has. On this machine the two differ by
  almost half. A **GROWTH** column sorts by what each process has gained over
  the window the trend charts cover, so a leak is found by pressing a key
  rather than by writing a rule and waiting. A **MAJFLT** column (name it in
  `[procs] columns`, or sort with `-s majflt`) is each process's major page
  faults per second — which process the paging is hurting — taken from the
  `/proc/<pid>/stat` read the sampler already makes. The swap gauge carries the
  *paging rate* — `in 0 B/s out 0 B/s` — and major faults per second, from
  `/proc/vmstat`: 800 MB of swap holding pages untouched since boot and a
  machine thrashing at 50 MB/s read the same on a usage gauge, and only the
  rate tells them apart.
- **Processes** — PID, user, state, CPU%, a CPU sparkline, RSS, virtual size,
  thread count, nice, disk IO, run time, listening ports and command, sortable on
  every column (keyboard or by clicking the header), with a tree view, a query
  language, and a detail pane on `Enter` showing the process's open sockets and
  the files it is holding open — "which log is filling the disk" without
  leaving crabmon for `lsof` and losing the process you were looking at. The
  same pane carries its OOM score and the `oom_score_adj` anybody has put on
  the scale, its IO priority, the cgroup it is really in, and the environment
  it was started with — with the values of variables that look like
  credentials withheld, because a monitor is a thing people screenshot into
  tickets and project onto a wall during an incident.
  For a process that is stuck, the pane says **where in the kernel**: its
  wait channel, the system call it is blocked in — with the file behind the
  descriptor, `read on fd 7 → /mnt/nfs/data.db` — and the kernel stack under
  it, plus a count of what every thread is waiting in (`38
  futex_wait_queue · 2 ep_poll`). WAIT% says a process is blocked; this says
  on what, which is the difference between "the disk is slow" and "the NFS
  server is gone". When one thread is in `D` state it is the one shown, not
  the main thread idling in `epoll_wait` beside it. The wait channel needs
  only your own process; the syscall needs root where
  `kernel.yama.ptrace_scope` is 1, and the stack needs root everywhere — the
  pane says which, rather than showing a blank. Linux only.
  Threads are hidden by default (`H` shows them), so the list reflects processes
  rather than every kernel task. While hidden they are not read at all, which
  on a machine with many threads is most of what a sample costs. `o` folds a
  subtree away — a browser with two hundred children otherwise buries
  everything else, which is the opposite of what a tree view is for. Tag several with `Space` to signal, renice or
  pin them at once, and `f` keeps one process at the top of the table however the
  rest churns. The column set can be fixed in the config instead of fitting the
  terminal width.
- **Process control** — signal menu, renice, CPU affinity and IO priority.
  CPU priority does nothing for a process that is saturating a disk, which is
  the one anybody actually wants to turn down, so `I` sets the IO scheduling
  class and level the way `ionice` spells them — `be 4`, `idle`, `rt 0`.
  Signals take a two-step confirmation, and all four refuse to act if the PID
  was recycled while the prompt was open — or if the processes on screen are
  not this machine's at all, which is what `--remote` and `--replay` put
  there.
- **Network** — per-interface rates and totals with an RX/TX history chart.
  Loopback, bridges, veth pairs and VPN tunnels are excluded from the aggregate
  by default so the same bytes are not counted twice. Under the table, a line
  of **TCP health** — `tcp 87 est 40 tw 3 cw · retr 2.5% · drop 4.0/s ·
  rst 0.5/s` — from the kernel's own counters: established, TIME_WAIT and
  CLOSE_WAIT sockets, the share of segments retransmitted, connections
  dropped at a full accept queue, and resets. Throughput cannot show any of
  them, and a listener dropping connections looks, on a bandwidth chart,
  exactly like a quiet afternoon. Rates appear once they are non-zero.
  Where `nf_conntrack` is loaded the line ends with the **conntrack table
  fill**, `ct 12%`: a full table drops new connections of every protocol and
  logs one kernel line, while established flows and every chart look fine.
  From 80% it is coloured and moved up beside the counts, so a narrow panel
  cuts something else. A `tcp` rule's `conntrack` target alerts on it, and
  `crabmon_conntrack_entries` and `crabmon_conntrack_max` are exported.
  Per-interface packet drops sit beside errors in the IO layout.
  What is lost outside TCP is on the same line when there is any: `udp lost`
  (datagrams that found their socket's buffer full) and `cpu drop` (packets
  dropped before any protocol saw them). `loss:udp>10` and `loss:softnet>=1`
  alert.
- **Which listener is full** — the kernel counts dropped connections for the
  whole machine and does not say whose they were. From half full the network
  panel names the fullest listener, `:5432 postgres 128/128`: connections
  waiting to be accepted, and how many may. `listen>80` alerts on the fullest,
  `listen:5432>80` or `listen:postgres>80` on one. Read with `ss` every five
  seconds on a thread of its own (`[listen]`). Naming another user's process
  needs root. Linux.
- **Link speed** — the interface table shows each link's speed and the share
  of it in use, and the events timeline records a link that comes back slower,
  as a bad cable makes it. Virtual interfaces and most Wi-Fi drivers report no
  speed, and show none. Linux.
- **Mounts that stop working** — a network filesystem whose server has gone
  makes everything that touches it wait. Each mount is measured with a time
  limit, so the rest of the dashboard carries on and that one says
  `not responding`, with the age of its last figures. A filesystem that turned
  read-only, as ext4 does after an error, looks normal by how full it is while
  every write fails: its gauge turns red. One that was read-only from the
  start, such as an ISO or a snap, is left alone. `mount>=1` alerts on either,
  and both are events, as is recovery. NFS and CIFS mounts are listed like any
  other disk. Linux.
- **Machine-wide limits** — open files, process ids and threads against the
  kernel's ceilings, in the header from 80%. At the ceiling every program gets
  "Resource temporarily unavailable" on a machine that looks idle.
  `limits>80` alerts on the nearest, `limits:pids>80` on one. Linux.
- **Hardware faults** — memory errors counted by ECC, by module
  (`DIMM_A1: 4 corrected`), CPUs slowing down for their temperature, and fans.
  A corrected memory error is a warning in the events timeline, an uncorrected one
  is critical. Fan speeds are listed under the temperatures, and one that stops
  after being seen turning is named in the panel's title. `hardware>=1` alerts
  on any of them. Linux.
- **Per-container accounting** — each container's and unit's own cgroup is
  read directly (`memory.current`, `memory.max`, `cpu.stat`, `cpu.max`)
  rather than summed from its processes. A sum misses kernel memory, page
  cache and anything charged to the group rather than a task, and it cannot
  see the *limit* at all — so the grouped view carries a LIMIT column, and
  `crabmon_cgroup_memory_bytes` and friends are exported. A **THROTL** column
  is the share of CPU-quota periods the group ran out of quota in: a
  container at 40% of its quota on average can still be stalled in a third
  of its quota periods (a tenth of a second each, by default), which is latency no average shows. An **OOM** column
  appears once any group has had a process OOM-killed inside it — the
  container killed at its own limit on a host with memory to spare. A **PIDS**
  column appears once a group is over half of its limit on processes and
  threads (`pidlimit>90` alerts). LIMIT reads `94%c` when most of that memory is
  file cache the kernel can take back, so it is in no danger; THROTL reads
  `mem` while a group is held back for going over `memory.high`; and DISK is
  the group's own count, which needs no root. Each
  group's own pressure stall is exported too.
- **Container names** — the grouped view, the detail pane and the filter
  language say `postgres` rather than `3f9a1c2b4d5e`. Names come from the
  files each runtime already writes — Docker's `config.v2.json` (root, or
  rootless Docker under `$HOME`), Podman's `containers.json` (rootless
  Podman's is your own, so it always resolves), and the kubelet's
  `/var/log/containers` links, which are world-readable and give
  `pod/container` — and, when those cannot be read, from one read-only
  `GET /containers/json` on the Docker or Podman API socket. That is the
  ordinary `docker` group member's case: `docker ps` works and
  `/var/lib/docker` does not, and the socket needs exactly the access
  `docker ps` already has. An id nothing names stays an id.
  The id remains the identity — grouping, alert targets and exporter labels
  key on it — and `crabmon_container_info` joins the two in Prometheus.
- **Per-container network** — the kernel accounts bytes to a network
  namespace rather than to a PID, and every process in a container shares one,
  so the grouped view carries each container's throughput and `--serve`
  exports it. Per-*process* bytes would need eBPF or packet capture, and so
  privileges crabmon does not ask for; this is the honest figure underneath
  the question people are usually asking.
- **Disks** — one usage gauge per mount with live read/write throughput, and
  a **time to full** for any filesystem that is filling, because 95% of a
  4 TB array is days of warning and 95% of a 20 GB root is twenty minutes,
  including LVM and LUKS volumes, and a warning when a filesystem is running
  out of inodes rather than bytes. Busy devices are labelled with their
  utilisation and mean request latency: an NVMe serving small random reads is
  pinned at a few MB/s, and a throughput figure draws that as very nearly idle.
- **Storage health** — md RAID arrays, ZFS pools and btrfs filesystems lead
  the Disks panel, worst first: `md0 raid1 rebuilding [2/1] [U_] recovery
  12.6%`. A mirror that has lost a disk keeps serving every read and write,
  so nothing else on the dashboard changes until the second disk goes — any
  array that is degraded, rebuilding or failed is therefore also named in
  the panel title, where a short panel cannot cut it off. Read from
  `/proc/mdstat`, ZFS's per-pool `state` and btrfs's per-device
  `error_stats` and `missing`, none of which needs root. A routine check or
  scrub of a complete array is shown as progress, not trouble. Block-layer IO
  errors are in the kernel panel.
- **Space held by deleted files** — the reason `df` says a disk is full and `du`
  cannot find what is on it: a log was deleted while a process still had it
  open, and its space comes back only when that process closes it or restarts.
  The gauge says so — `/var 38 GiB / 40 GiB  21 GiB deleted but open` — and the
  IO layout, or the Disks panel under `M`, lists the files with the process
  holding each. Files that are only mapped count too, and one inside a container
  is charged to the disk that has the container's files. `deleted:/var>5G`
  alerts, and `crabmon_deleted_open_bytes{mount}` exports it. Scanned every
  minute on a thread of its own (`[deleted]`). Linux; without root, only your
  own processes can be looked at, and crabmon says how many it could not.
- **Clock health** — a clock nobody is keeping breaks TLS, tokens and the order
  of two machines' logs, and none of those errors mention it. The header says
  `clock unsynced`, `clock>=1` alerts, `clock:error>0.5` alerts on how many
  seconds wrong it could be, and the events timeline records synchronisation
  being lost and found, and the clock being set while crabmon was watching
  (`clock set by -01:00:00`). `crabmon_clock_synchronized`,
  `crabmon_clock_max_error_seconds` and `crabmon_clock_offset_seconds` export
  it. Any time daemon will do. Linux.
- **NUMA nodes** — on a machine with more than one, the CPU layout and the
  maximised memory panel give each node its own CPU and memory use, and how much
  memory was wanted there but had to be allocated on another. The machine's
  gauges average the nodes, so one can be full while the total looks fine.
  `numa>90` alerts on the fullest, `numa:mem.1>90` on node 1, `numa:cpu` and
  `numa:spill` likewise, and `crabmon_numa_memory_used_bytes{node}` and its
  neighbours export them. Linux.
- **Disk health (SMART)** — the earlier warning: a disk remapping sectors,
  with sectors pending a rewrite or uncorrectable, an NVMe with media errors,
  a critical warning, spare capacity under its threshold or its rated
  endurance used up, and any disk whose own self-assessment says FAILING.
  `[smart] enabled` reads every disk `smartctl --scan` finds (or
  `devices`) every ten minutes on a thread of its own, with `-n standby` so a
  spun-down disk is left asleep and keeps its last reading. Each disk joins
  the storage rows as kind `smart` — `sdb WDC WD40EFRX degraded 8 reallocated
  38°C` — so a failing disk is in the Disks title, fires `kind = "storage"`
  rules, travels over `--remote` and into recordings, and is exported as
  `crabmon_storage_degraded{kind="smart"}` beside `crabmon_smart_temperature_celsius`,
  `crabmon_smart_wear_percent`, `crabmon_smart_reallocated_sectors` and the
  rest. Healthy disks fill whatever room the Disks panel has left. SMART
  needs root (or `command = "sudo -n smartctl"` with a sudoers rule for that
  binary), so it is opt-in, and a disk that cannot be opened is reported as
  unreadable — by `--doctor` and in JSON as `smart_unreadable` — never as
  healthy. So is a disk with no SMART to give: a virtual disk, or one behind a
  USB bridge, which smartctl answers for with a placeholder 0°C.
- **Events timeline** — `E` lists what happened, newest first, in one place:
  rules firing and clearing, kernel events (OOM kills, segfaults, IO errors),
  units failing, restarting and recovering, arrays and disks changing state,
  fleet hosts that stop and start answering, and every signal, renice, unit
  restart and silence set from the interface — with the time in UTC, how long
  before the frame on screen, and in a fleet the host. A unit or disk already
  in trouble when crabmon starts is listed "(at start)". It is worked out from
  the samples crabmon already takes, so a replay rebuilds it from the
  recording and a fleet's hosts need nothing new; the last 500 are kept.
- **Crash-looping services** — a service with `Restart=on-failure` that
  dies on startup lives a second at a time, so at almost every sample there
  is nothing running under it: no row in the grouped view, and a
  `proc:api<1` rule that flickers rather than holds. systemd counts the
  restarts itself (`NRestarts`), and crabmon reads that count with
  `systemctl show` every five seconds on a thread of its own — no root, and
  nothing in front of the sample. Three automatic restarts within ten minutes
  is a **crash loop** (`[units] crash_loop`, `window_secs`); a unit in
  `ActiveState=failed` is **failed**, with why — `failed (exit 2)`,
  `failed (start-limit-hit)`. Either is named in the header on every layout
  (`1 unit failed, 1 crash-looping`) and in the fleet table's STATUS column,
  and the service grouping gives such units a row of their own, first, with
  a UNIT column, even when no process of theirs is running. A `unit` alert
  kind and `crabmon_systemd_*` series make it pageable. A restart count
  crabmon finds already high when it starts is history, not a loop: only
  restarts it sees happen count. The session's user units
  (`systemctl --user`) are read beside the system's and marked `(user)`;
  `[units] user = false` leaves them out.

  A unit in trouble also brings its own account of why: its last twelve
  journal lines, read with `journalctl --unit=` on the unit's own machine
  (for the five worst units at a time, and again only when the unit restarts
  or changes state) and with credential values redacted there (see
  "Freshness, alert hysteresis and credential redaction"), so they arrive
  over `--remote`, land in recordings and flight-dump summaries, and ride
  along in a `unit` alert's notification. `u` opens a unit — the selected group when grouping by
  service, or the selected process's unit otherwise — with what systemd
  says about it, its journal (read on the spot for any local unit that did not bring one),
  and `r` to restart it or `x` to `reset-failed` it. Both ask `y`/`n` first,
  are written to the action log, and run `systemctl --no-ask-password`, so
  without the privilege they fail and say so instead of prompting for a
  password inside the interface; a restart is queued (`--no-block`) rather
  than waited on, and the units are read again at once so its effect shows
  within a second rather than at the next five-second reading. A unit on another machine — a fleet host, a recording —
  is read-only. Reading other units' journals needs root or the
  `systemd-journal` group.
- **Late timers** — a systemd timer that stops running leaves no failed unit
  behind, so nobody notices the missing backup. One past its next run by more
  than fifteen minutes (`[units] timer_grace_secs`) is counted in the header
  and is an event that says when it last ran. `timer>=1` alerts on any,
  `timer:backup>=1` on one. Disabled timers and those with no next run are
  left out. Linux, systemd 249 or later.
- **Your own numbers** — `[[metric]]` runs a command every so often and reads
  the numbers it prints. They get a panel, rules (`custom:queue_depth>1000`),
  a place in recordings and charts in the report, like anything crabmon
  measures itself. See [Your own metrics and probes](#your-own-metrics-and-probes).
- **Is it answering?** — `[[probe]]` connects to a TCP port or asks for an
  HTTP address, and says how long it took, with which status, and how many days
  its certificate has left. A service that takes connections and then says
  nothing is told apart from one that refuses them. `probe:api<1` alerts.
- **GPU use per process** — GPU% and GPUMEM columns with `[procs] gpu`, from
  the kernel for AMD and Intel and from `nvidia-smi` for NVIDIA, with
  `gpu>20` and `gpumem>1G` as filters and `-s gpu` to sort. *(Linux)*
- **What crabmon itself costs** — `D` times each part of a sample, says what
  sampling half as often would save, and names the setting that turns a part
  down.
- **Kernel events** — OOM kills, segfaults, kernel oopses, block-IO errors,
  hung tasks, CPU lockups, machine checks and network links going down, read from `/dev/kmsg`. The dashboard shows memory *now*, and the
  process the OOM killer chose is by definition no longer in the table, so
  "what got killed, and when" was the one question nothing on screen could
  answer. Opening the device replays the ring, so a kill from twenty minutes
  ago is visible the moment crabmon starts. Where `kernel.dmesg_restrict=1`
  makes the device root-only the panel says so rather than showing an
  empty list, which would read as "nothing has gone wrong".
- **Sensors** — temperatures grouped by driver, so a 22-core `coretemp` flood
  does not push the NVMe and chassis sensors off the panel.
- **GPU** — utilisation, VRAM and temperature from `/sys/class/drm`, with
  optional `nvidia-smi` support. On ARM boards, where the GPU is a platform
  device the DRM scan finds and drops as empty: **Mali** (Panfrost, Lima, the
  vendor driver) and other SoC GPUs are read from devfreq — clock, ceiling, a
  load figure where the driver has one — with their own thermal zone where the
  board has one, and a Raspberry Pi's **VideoCore** from the firmware's
  `vcgencmd`: its clock and the memory reserved for it. A VideoCore has no
  load figure available without debugfs, so its row shows the clock rather than
  a zero, and the memory reads "reserved" because that is what the firmware
  reports, not how much is in use.
- **cgroups** — when the process is confined, an extra panel with the cgroup's
  own memory usage against its limit and its CPU quota, neither of which the
  host totals reflect.
- **Pressure** — PSI stall time (`some` and `full`) for CPU, memory and IO: the
  number that explains a machine that feels frozen while the CPU graph looks
  idle.
- **Power** — battery charge, charge/discharge watts, time remaining, cell
  health, mains state, and CPU package draw from RAPL where it is readable.
  The panel also shows each battery's health against its design capacity and
  its charge cycles, and on a Raspberry Pi, a uConsole or another board with
  the Pi firmware, the board's own state: the clock against its ceiling, the
  governor, and the firmware's throttle word — undervoltage, a frequency cap,
  throttling, the soft temperature limit — separating a condition *now* from
  one that happened since boot. An undervolted Pi does not crash, it slows
  down, and CPU use and temperature both look fine while it does.
  The screen **backlight** level is on the panel too, and in the compact
  dashboard beside the battery: on a laptop or a handheld it is the biggest
  single draw there is, and it explains a battery that drains faster at noon
  than at midnight. `b` and `B` brighten and dim it by a tenth of its range,
  never to black. Reading needs nothing; writing needs the `video` group or a
  udev rule on most distributions, and the key says so rather than failing
  quietly. It only acts on the machine crabmon is running on, never on a
  `--remote` host or a recording.
- **Small screens** — below 100×30 the dashboard collapses to a box of vitals
  (CPU, memory, swap, load, network, disk, hottest sensor, each battery with
  its time left and draw, and the board's throttle warning when there is one)
  over a full-width process table, instead of leaving the table a sliver
  beside a column of panels. `compact` is `auto`, `on` or `off`, and `C`
  cycles it; the other layouts are unchanged.
- **Per-process swap and network** — `[procs] pss` also reads each process's
  swapped memory, which adds a **SWAP** column and `-s swap`: the machine's
  swap gauge says how much is used and never by what, and RSS excludes it, so
  a process can be enormous and nearly invisible in the memory column.
  `[procs] net` adds **NET/s**, each process's TCP bytes per second in both
  directions, from the counters on each socket as `ss` reports them — the
  kernel counts bytes per interface, not per process, and this is the only
  per-process figure available without eBPF. It is TCP only (UDP and QUIC read
  as quiet), counts only sockets that were open during the interval, and
  needs root for other users' processes. The detail pane shows both.
- **Anomaly alerts** — `kind = "anomaly"` fires on a series straying from its
  own recent normal, in standard deviations, so a machine that idles at 3% and
  runs a job at 60% every night needs no threshold tuned for either; see
  Alerts.
- **Grouping** — aggregate the process table by systemd unit, container or user,
  totalling CPU, memory and disk IO per group, and `Enter` to open a group into
  the processes behind it.
- **Alerts** — configurable thresholds with a hold time, command hooks for both
  firing and recovering, and a log of every transition. Rules can watch CPU,
  memory, swap, load, disk capacity or saturation, temperature, GPU, pressure
  stall, network throughput, file descriptors — or the number of processes
  matching a filter query, which with `below` is how you get paged when
  something *stops*, and `kind = "trend"` on growth rather than level — the
  process leaking 200 MB every ten minutes, or whose disk rate or CPU has been
  climbing since Tuesday, which no threshold catches until it is too late to
  act on — or a systemd service that has failed or is restarting in a loop
  (`kind = "unit"`). `--serve --alerts` and `--stream --alerts` run the same
  rules with no terminal at all, exporting each one firing or not — which is
  what puts pressure stall, device saturation and descriptor exhaustion within
  reach of a pager. `[[notify]]` posts every transition outside a silence to Slack, Discord,
  ntfy or any JSON webhook without a script, and the `!` popup keeps what
  delivering them said.
- **File descriptors** — an optional FD column with each process's count
  against its own `RLIMIT_NOFILE`, plus `fd>` and `fd%>` filters and an alert
  kind. Descriptor exhaustion is to a process what inode exhaustion is to a
  filesystem: the resource that runs out while every other gauge looks fine.
- **Export** — write a snapshot as JSON, CSV or a plain aligned table from the
  TUI, or run `crabmon --once` headless. `--format text` is the `top -b -n1`
  shape, laid out by the same column planner the interface uses, for when the
  question is "what is this box doing" over SSH and `jq` is not the answer.
  Like the interface, the text table and a `--top` limit leave threads out
  (`show_threads = true` keeps them); a whole JSON or CSV dump keeps every
  task, threads marked by an empty thread count.
  A `units` line names any service that has failed or is crash-looping, and
  a `storage` line any array or disk that is degraded, rebuilding or failed.
- **Record & replay** — `--record` writes every sample to a JSONL file (trimmed
  to keep it a sane size) and `--replay` drives the whole UI from one, so "send
  me a recording of the slowdown" is a workable bug report. `--record-rotate`
  keeps a bounded window of it on disk at all times, and both work headlessly
  under `--stream`, `--serve` and `--watch` — so the always-on recorder is a
  systemd unit rather than something that needs a terminal in front of it. A
  replay marks where alert rules fire and kernel events appear on a bar in the
  status line, `(` and `)` jump between them, and `:` goes to a frame or a
  time.
- **Flight recorder** — `[record] flight` keeps the last N frames in memory and
  writes them out, with the aftermath, whenever an alert fires. The recording
  of an incident then exists because the incident happened, rather than because
  someone thought to start recording first.
- **Diff** — `--diff before.json after.json` reduces two snapshots to what
  actually changed: what started, what exited, what grew.
- **HTML report** — `--report rec.jsonl > incident.html` turns a recording
  into one page to attach to a ticket: a timeline of alerts, kernel events
  and notes, charts over the whole capture with each marked on them, the
  processes that peaked and the services that failed. See
  [Reporting on a recording](#reporting-on-a-recording).
- **Watch** — `--watch 'state:D'` blocks until processes match and exits
  non-zero, so a shell script can wait on a condition; `--watch-rule 'cpu>=90'`
  waits on any measurement an alert can, including `proc:nginx<1` for "it has
  stopped". Both are alert rules underneath, so a condition means the same
  thing in a script, in the config file and in the exporter.
- **Prometheus** — `--serve :9100` runs headless and exposes CPU (including
  time per mode, `crabmon_cpu_mode_percent{mode="steal"}`), memory, swap and
  its paging rate, the kernel's OOM-kill counter, TCP health, storage
  health (`crabmon_storage_degraded`), systemd unit failures and crash
  loops (`crabmon_systemd_units_failed`, `crabmon_systemd_units_crashlooping`,
  and per unit `crabmon_systemd_unit_restarts_total` and
  `crabmon_systemd_unit_state`), per-container
  throttling, OOM kills and pressure, load, disks, interfaces, sensors, pressure, power and GPU, plus the busiest
  processes (capped, and configurable), including per-device utilisation and
  request latency and, where `[procs] fds` is on, per-process descriptor counts
  against their limits. A scrape names the busiest processes and their PIDs
  (never their arguments), so `[serve] token` (or `CRABMON_SERVE_TOKEN`) can require an
  `Authorization: Bearer` header before crabmon will answer with any of it;
  `/healthz` stays open, because a liveness probe that needs a credential is a
  liveness probe that gets switched off. `--serve unix:/run/crabmon.sock`
  skips the network altogether and lets filesystem permissions do the work.
- **Remote** — `--remote host` monitors another machine over SSH, with no
  daemon and no open port, over one long-lived session rather than a process
  per sample. `--remote web-1,web-2,db-1` opens a fleet table instead: one row
  per host, sampled concurrently, so the machine in trouble is visible before
  you have picked one and an unreachable host costs the others nothing. Every
  host's alert rules run, an ALERT column counts them, the table sorts by any
  figure or by ALERT (hosts not answering first), and `[[fleet]]` names a host
  list for `--remote @db`. Hosts nobody has opened send a summary, a fraction
  of a full frame. `/` finds a process on every host, and a host that differs
  from its group is marked. `--once`, `--watch`, `--doctor` and `--events` take
  `--remote` too; see [Watching several machines](#watching-several-machines).
- **Never blocks** — sampling runs on its own thread, so a slow `nvidia-smi`, a
  wedged NFS mount or a stalled SSH link leaves the interface responsive instead
  of freezing it.
- **Live config reload** — `Ctrl-R` re-reads the config file and applies it
  without restarting: thresholds, colours, panels, columns and `[[alert]]`
  rules. The filter, tags, pins, selection, layout and sort are session state
  and survive. Editing a config mid-incident is exactly when restarting costs
  the most.
- **Action log** — every signal, renice, affinity and IO-priority change, and
  every unit restart or `reset-failed`, is recorded to a local file, viewable
  in the TUI with `L`.
- **Who is waiting, not only who is busy** — WAIT% is the time each
  process spent runnable but queued for a CPU, from the scheduler's own
  `/proc/<tid>/schedstat` (`[procs] wait`), and IOW% the time it spent blocked
  on disk, from the kernel's delay accounting (`sysctl
  kernel.task_delayacct=1`). Both are summed over the threads, since a
  process's own files describe only its main thread, and both filter and sort
  (`wait>20`, `-s iowait`). The machine's iowait and CPU pressure say *that*
  something is waiting; these say what.
- **Process churn** — the kernel's count of tasks created per second, which
  sees the ones that start and exit between two samples and so are never in
  the table. Over 100/s the header says so, with the parent of most of the new
  processes it caught: `spawning 820/s (make)`. A `vm` rule's `forks` series
  alerts on it, and `crabmon_forks_per_second` exports it.
- **Short-lived processes** — `X` counts every process that exited in the last
  minute and lists the fifteen commands that exited most: how many, how many
  lived under a second, how many failed
  and how (`exit 1`, `SIGSEGV`), the CPU they used between them, how long they
  lived, and the parent that started most of them. A shell loop running `git`
  3,000 times a minute uses a core and never appears in a table sampled once a
  second; this is where it shows, and the header then names it:
  `spawning 820/s (git from make, X)`. From the kernel's own per-exit
  accounting (taskstats), so every exit is counted exactly, threads folded into
  their process. Linux, as root, outside containers (`[procs] exits`); elsewhere
  `X` says why. `kind = "exits"` alerts on exits, short-lived exits or failures
  per second (`exits:failed>1` is a crash loop outside systemd), and
  `crabmon_process_exits_total{kind}` and
  `crabmon_process_exit_cpu_seconds_total` export them.
- **Who is talking to whom** — `w` groups this machine's connections by process
  and peer: how many, in which state, how fast, and the slowest round trip.
  `→ 10.0.0.9:5432` is a connection made, `← 10.0.0.7 on :443` one accepted.
  Sockets whose owner cannot be read are counted as `(other users)`; root sees
  them all. It looks only while open, and peer addresses are never recorded,
  exported or streamed. Needs `ss`; Linux.
- **What a process is burning CPU on** — `p` in the detail pane samples the
  process for five seconds and lists the functions its CPU time went to, native
  and kernel, with C++ and Rust names readable; `crabmon --profile PID` does it
  headlessly. Nothing is attached and the process is never stopped. Each figure
  is time in the function itself, not in what it called. `t` in that popup turns
  it into a tree of who called what; `--stacks tree` prints one and
  `--stacks folded` writes what flame graph tools read. Calls are followed by
  frame pointers, which many programs are built without: the share of samples
  whose callers were lost is always stated, and the tree says
  `(callers unknown)` there. A stripped program
  shows `(no symbols)` unless its debug package is installed. An interpreted one
  shows its interpreter's functions, unless the runtime writes a
  `/tmp/perf-PID.map` (`node --perf-basic-prof`, `python -X perf`). Linux; needs
  root, or `kernel.perf_event_paranoid` at 2 or less for your own processes, and
  then without kernel functions.
- **Where memory went** — `M` on the memory panel splits all of RAM into parts
  that add up: processes, cache, shared, slab, page tables, kernel stacks, huge
  pages, zram and zswap, and what the kernel gave out without counting, which
  is usually a driver. This is for the box that is out of memory while no
  process is using it. `mem:slab>20` alerts when unreclaimable kernel memory
  passes 20% of RAM, `trend:slab>200M/1h` when it is leaking; `pagetables`,
  `hugepages` and `kernel` (everything the kernel holds and cannot give back)
  work the same way, and `crabmon_memory_breakdown_bytes{kind}` exports the
  table. Linux.
- **Events that survive a restart** — the `E` timeline is kept on disk, so it
  opens with what earlier sessions saw. A headless `--serve --alerts` or
  `--stream --alerts` writes to it too, so `crabmon --events --since 12h`
  answers "what happened overnight". See `[events]`.
- **Notes** — `N`, or `crabmon --annotate TEXT` from a deploy script, pins a
  line of text to the moment, on the timeline and in the recording.
- **Self-check** — `crabmon --doctor` says what this machine will and will not
  let crabmon see, and exits non-zero when the config asks for something that
  cannot work here. crabmon never reports zero for a thing it could not read,
  which is right and leaves "is that nothing, or something I am not allowed to
  see?" as a question only this answers.
- **Themes and layouts** — five colour themes, five layouts, and a config file
  that covers every panel, threshold and colour.

## Install

### From source

```sh
make bin
./bin/crabmon
```

Requires Rust 1.95 or newer (edition 2024; the floor is `sysinfo`'s, not the
edition's). `make` on its own lists
every target. To put the binary, the man page and the shell completions on the
system:

```sh
sudo make install                    # under /usr/local
make install PREFIX="$HOME/.local"   # ...or somewhere that needs no root
```

`make uninstall` takes the same variables and removes exactly those files.

### Debian package

```sh
make deb
```

The result is `target/debian/crabmon_<version>_<arch>.deb`, which installs the
binary, the man page and shell completions:

```sh
sudo dpkg -i target/debian/crabmon_*.deb
```

### RPM package

```sh
make rpm
```

The result is `target/generate-rpm/crabmon-<version>-1.<arch>.rpm`, with the
same files as the deb (zsh completions go to `site-functions`, where Fedora and
openSUSE look). It is built by `cargo-generate-rpm`, which is installed on
first use and needs neither `rpmbuild` nor the `rpm` package.

### Other architectures

Every platform has the same three targets, `bin-X`, `deb-X` and `rpm-X`, which
cross-compile and then package. `bin-X` leaves `bin/crabmon-X`.

| `X` | Rust target | Linker | Notes |
|-----|-------------|--------|-------|
| `arm64` | `aarch64-unknown-linux-musl` | `aarch64-linux-gnu-gcc` | static; a uConsole, a Raspberry Pi on a 64-bit OS |
| `armhf` | `armv7-unknown-linux-gnueabihf` | `arm-linux-gnueabihf-gcc` | 32-bit ARM, dynamic against glibc |
| `riscv64` | `riscv64gc-unknown-linux-musl` | `riscv64-linux-gnu-gcc` | static |
| `static` | `x86_64-unknown-linux-musl` | the default `cc` | static; runs on any x86-64 Linux |

The musl targets are fully static, so the binary does not care which glibc the
machine ships — and the deb and rpm declare no library dependencies. Each
target needs `rustup target add <rust target>` and, except `static`, the gcc in
the table (`gcc-aarch64-linux-gnu`, `gcc-arm-linux-gnueabihf` or
`gcc-riscv64-linux-gnu` on Debian and Ubuntu); the script says which is
missing before it starts compiling. Override with `ARM64_TARGET`,
`ARM64_LINKER`, `ARMHF_…`, `RISCV64_…` or `STATIC_…`, for example
`make deb-arm64 ARM64_TARGET=aarch64-unknown-linux-gnu`. The rpm is marked
with the architecture name rpm itself uses — `aarch64`, `armv7hl`, `riscv64`,
`x86_64` — rather than the first part of the Rust target, so `dnf` and
`zypper` accept it. The `static` deb is
named `_amd64.deb` like the dynamic one, so it is also left under
`target/x86_64-unknown-linux-musl/debian/` where the two cannot collide.

### FreeBSD

```sh
make bin-freebsd     # bin/crabmon-freebsd
make pkg-freebsd     # dist/crabmon-<version>-freebsd-amd64.pkg
```

Both are built **in a container, from Linux**: they need Docker and nothing
else — no FreeBSD machine, no Rust, no cross linker. The image
(`scripts/freebsd/Dockerfile`) carries rustc, clang and lld, and links against
FreeBSD's own libc taken from the release's `base.txz`, pinned by SHA-256. The
first build downloads that (about 165 MB) and compiles the dependencies; later
ones reuse both. The package is assembled by `scripts/freebsd/mkpkg.sh` — a
pkg(8) archive is a tar of two manifests and the files — and installs with:

```sh
pkg add crabmon-<version>-freebsd-amd64.pkg      # files go under /usr/local
```

It is linked against FreeBSD 15.0 and stamped `FreeBSD:15:amd64`, so it
installs on 15.x. `FREEBSD_RELEASE` (and `FREEBSD_ABI`) select another release
once its `base.txz` checksum is added to `scripts/build.sh`.

### Everything at once

```sh
make all
```

builds every binary and package above for every platform: `native` (this
machine's own binary, deb, rpm and tarball), `arm64`, `armhf`, `riscv64` and
`static` (each a binary, deb, rpm and tarball) and `freebsd` (binary and pkg).
Binaries land in `bin/`; every package and tarball is gathered into `dist/`, so
a release is one directory. The `static` deb and rpm would share the native
ones' file names, so in `dist/` they carry a `-static` suffix.

Before compiling anything it checks what each platform needs (the Rust targets,
the cross linkers, a running Docker for FreeBSD) and lists everything missing
at once. To build only some platforms:

```sh
make all ALL_PLATFORMS="native static freebsd"
```

## Usage

Run `crabmon`. It draws into the alternate screen and restores your terminal on
exit, including after a panic.

```
crabmon                              # dashboard
crabmon -s mem -l processes          # full-width process table, sorted by memory
crabmon -f 'user:root cpu>5' -t      # filtered, tree view
crabmon --once --top 20              # top 20 processes as JSON, then exit
crabmon --once --format csv          # ...or as CSV
crabmon --record run.jsonl           # record this session
crabmon --replay run.jsonl           # ...and replay it later
crabmon --remote build-server        # another machine, over SSH
crabmon --serve :9100                # headless Prometheus exporter
crabmon -g service                   # aggregate by systemd unit
crabmon --diff before.json after.json # what changed between two snapshots
crabmon --diff run.jsonl             # ...or between the ends of one recording
crabmon --watch 'state:D' --watch-for 30   # block until something is stuck
crabmon --stream > frames.jsonl      # one JSON snapshot per line, forever
```

Signals, renice and affinity apply to every tagged process when there are any,
so `/`-filter, `Space` a few rows, then `t` is the fast path for cleaning up a
run of stuck workers.

### Options

| Option | Meaning |
| --- | --- |
| `-r`, `--refresh <MS>` | Refresh interval, 200–10000 ms |
| `-s`, `--sort <KEY>` | `pid`, `name`, `cpu`, `mem`, `virt`, `disk`, `time`, `user`, `state`, `threads`, `nice`, `fds`, `pss`, `growth`, `majflt`, `swap`, `net`, `wait`, `iowait`, `gpu`, `gpumem` |
| `-a`, `--ascending` | Sort ascending |
| `-d`, `--descending` | Sort descending (the default) |
| `-f`, `--filter <QUERY>` | Initial process filter |
| `-t`, `--tree` | Start in process-tree view |
| `-l`, `--layout <NAME>` | `dashboard`, `processes`, `cpu`, `io`, `fleet` |
| `--theme <NAME>` | `default`, `mono`, `nord`, `solarized`, `gruvbox` |
| `--no-color` | Disable colour (same as `--theme mono`) |
| `--no-mouse` | Do not capture mouse events |
| `-1`, `--once` | Print one snapshot and exit (this host only) |
| `--format <FMT>` | `json` (default), `csv` or `text` for `--once` and `--watch`; `--diff` renders `json`, `csv` or text; `--doctor` takes `json` |
| `-n`, `--top <N>` | Limit `--once` and `P` snapshot output to the top N processes |
| `-c`, `--config <PATH>` | Use an alternate config file |
| `-g`, `--group <BY>` | Group processes: `none`, `service`, `container`, `user` |
| `--columns <LIST>` | Process-table columns, e.g. `pid,user,cpu,mem,name` |
| `--record <PATH>` | Record every sample to a JSONL file, replacing it if it exists, gzipped if the name ends in `.gz`; works headless too |
| `--record-rotate <DIR>` | Keep a rotating recording in DIR (made if missing; not a directory is an error at start): `[record] rotate_keep` segments of `rotate_frames` frames (1800 if unset), oldest deleted; works headless too |
| `--replay <PATH>` | Replay a recording instead of sampling this host |
| `--remote <TARGET>` | Monitor TARGET over SSH; comma-separated for a fleet, `@name` for a `[[fleet]]` group |
| `--remote-command <C>` | Command to run on the remote host, e.g. `/opt/crabmon/bin/crabmon --feed`; one containing `--feed` or `--stream` is read as a stream, anything else must print one frame and exit |
| `--ssh-option <OPT>` | Pass `-o OPT` to `ssh` for `--remote`, e.g. `Port=2222`; repeatable; overrides `[remote] ssh_options`, `~/.ssh/config` and the default `ConnectTimeout=5`, but not `BatchMode=yes` |
| `--serve <ADDR>` | Serve Prometheus metrics on ADDR (`:9100` or `unix:/path.sock`), headless; with `--remote`, a whole fleet |
| `--stream` | Print one JSON snapshot per line forever (this host only) |
| `--feed` | The same for another crabmon's `--remote`: a first line that says its version, and requests taken on stdin |
| `--alerts` | With `--serve`/`--stream`: evaluate alert rules headlessly |
| `--diff <A> [B]` | Compare two snapshots, or one recording end to end |
| `--doctor` | Report what this host, or each `--remote` one, lets crabmon measure, and exit |
| `--annotate <TEXT>` | Note TEXT on the timeline and in the recordings of every crabmon sampling this host, and exit |
| `--events` | Print the events timeline, this session's and earlier ones', oldest first, and exit; `--format json` for one object per line; with `--remote`, those hosts' own and what this one saw of them |
| `--since <AGE>` | ...only the last AGE of it: `90m`, `2h`, `1d` |
| `--profile <PID>` | Sample what PID spends its CPU time on for 5 s, print the functions, and exit *(Linux)*; `--format json` too |
| `--stacks <FORM>` | ...with who called what: `tree`, or `folded` for flame graph tools |
| `--watch <QUERY>` | Block until processes match QUERY, then exit 1 |
| `--watch-rule <EXPR>` | ...or until a measurement does: `cpu>=90`, `proc:nginx<1` |
| `--watch-for <SECS>` | ...only once the match has held this long |
| `--watch-timeout <SECS>` | ...giving up after this long; 0 waits forever |
| `-h`, `--help` / `-V`, `--version` | Help / version |

### Key bindings

| Key | Action |
| --- | --- |
| `q`, `Ctrl-C` | Quit |
| `↑`/`k`, `↓`/`j` | Move selection |
| `PgUp`, `PgDn` | Move a page |
| `Home`, `End` | First / last process |
| `Enter` | Process detail pane, or open the selected group |
| `p` in the detail pane | Profile it: which functions use its CPU *(Linux)* |
| `/` | Filter processes (`Ctrl-U` clears the line, `Ctrl-W` deletes a word) |
| `Esc` | Clear the filter |
| `c` `m` `p` `n` `d` | Sort by CPU / memory / PID / name / disk IO |
| `<`, `>` (or `,` `.`) | Previous / next sort column; in the fleet table, the hosts' |
| `s` | Reverse the sort order; in the fleet table, the hosts' |
| click a header | Sort by that column |
| `T` | Toggle the process tree |
| `o`, `O` | Fold / unfold a subtree (tree view) |
| `H` | Show or hide individual threads |
| `G` | Group by service, container or user |
| `W` | Show the fleet table (several `--remote` hosts) |
| `Space` | Tag a process for a bulk action |
| `U` | Untag everything |
| `f` | Pin a process to the top of the table |
| `F` | Unpin everything |
| `z` | Pause and resume sampling |
| `[`, `]` | Step a recording back or forward |
| `{`, `}` | Step a recording ten frames |
| `(`, `)` | Jump to the previous / next alert or kernel event in a recording |
| `:` | Go to a frame (`#120`) or time (`5m`, `+30s`, `-2m`) in a recording |
| `1`–`9` | Apply a saved filter |
| `0` | Clear the filter |
| `y` | Copy the command line to the clipboard |
| `L` | Action log |
| `w` | Who is talking to whom: connections by process and peer, `/` to search *(Linux)* |
| `D` | What crabmon itself costs: time per part of a sample |
| `X` | Processes that exited in the last minute, by command *(Linux, root)* |
| `Tab`, `Shift-Tab` | Next / previous layout |
| `M` | Maximise one panel over the whole layout; again for the next panel, and after the last, the layout back |
| `%` | Process CPU% as a share of one core (the default) or of the whole machine |
| `v` | Count virtual interfaces in the network total |
| `g` | Group or expand sensors |
| `C` | Cycle the compact layout: auto, on, off |
| `b`, `B` | Screen brighter / dimmer (needs write access to the backlight) |
| `+`, `-` (or `=` `_`) | Refresh faster / slower |
| `t` | Signal menu *(Unix)* |
| `r` | Renice *(Unix)* |
| `A` | CPU affinity *(Linux)* |
| `I` | IO priority (ionice) *(Linux)* |
| `P` | Export a snapshot |
| `u` | A systemd unit: its state and journal; `r` restart, `x` reset-failed, `l` re-read the journal |
| `S` | Silence alert rules for a while: `1h`, `30m <rule>`, `off` (also in the `!` popup) |
| `!` | Active alerts and the rules behind them |
| `E` | Events timeline: alerts, kernel events, unit and disk changes, hosts, actions and notes, newest first |
| `N` | Note: pin a line of text to this moment, on the timeline and in the recording |
| `Ctrl-R` | Reload the config file, keeping the session |
| `?`, `F1` | Show all key bindings |
| mouse wheel | Scroll the process list |
| mouse click | Select a process |
| `j`/`k`, PgUp/PgDn in a popup | Scroll it |
| `/`, `Enter` in the `!` and `E` popups | Search them; go to the row's process, unit, host or rule |

Pressing the key of the column you are already sorting by reverses the order.

**Filter mode** (`/`) filters as you type. `Enter` returns to navigation keeping
the filter, `Esc` clears it. A malformed query is shown in red rather than
silently matching nothing.

**IO priority** (`I`) takes what `ionice(1)` takes: a class — `none`, `rt`,
`be` or `idle` — and, for `rt` and `be`, a level from 0 (highest) to 7. `be`
on its own means the middle of its range. A level on `idle` or `none` is
refused rather than quietly ignored. `rt` needs `CAP_SYS_ADMIN`.

**Signal menu** (`t`) offers SIGTERM, SIGKILL, SIGINT, SIGHUP, SIGQUIT, SIGSTOP,
SIGCONT, SIGUSR1 and SIGUSR2. A confirmation prompt asks `y`/`n` before anything
is sent, and the signal is refused if the PID was recycled while the prompt was
open.

**Folding** (`o`) hides the subtree under the cursor and marks the row with
how many rows it is standing in for — `+40 chrome`. A browser or a build with
two hundred children otherwise buries everything else, which is the opposite
of what the tree view is for. `O` unfolds everything. Folds are kept by PID,
so they survive a refresh and vanish with the process.

**Reload** (`Ctrl-R`) re-reads the config file and applies it without
restarting: thresholds, colours, panels, columns and — the reason it exists —
`[[alert]]` rules. A rule you did not change keeps its state, so a reload does
not page again. The filter you typed, what is tagged, pinned and selected,
the layout and the sort are session state and are kept. A file that does not
parse changes nothing and says so in the status line. Editing a config
mid-incident is exactly when restarting costs the most.

**Events and alerts** (`E`, `!`) are searchable: `/` narrows either to the
rows that mention what you type, and `Esc` clears the search before it closes
the popup. In the events timeline `s` cycles the source (alerts, kernel,
units, storage, hosts, actions) and `w` the least severity shown; `Enter` goes
to the event's subject — its host in a fleet, then the process (filtering to
`pid:` if it is hidden), the unit, or the rule in the alerts popup. In the
alerts popup `f` shows only what is firing, and `Enter` on a process rule
filters the table to its query.

**Notes** (`N`) pin a line of text — "deployed v2.3", "restarted the cache
by hand" — to the moment. A note goes on the events timeline at once and
into the next sample, so it is in the recording, the flight recorder's dump
and its incident summary, and in every replay of them. From a script,
`crabmon --annotate "deployed v2.3"` leaves the note for every crabmon
sampling this machine — a `--serve --record` running as a service, or the
`--stream` behind a fleet's `--remote` — which picks it up at its next
sample. The inbox is `$XDG_STATE_HOME/crabmon/notes`.

**Maximise** (`M`) draws one panel over the whole layout: CPU (per-core),
memory, processes, then the side column in `panel_order`, with the network
panel in its per-interface form. `Tab` returns to the layouts.

**Remapping keys.** A `[keys]` table rebinds the main view, each entry naming
the key pressed and the built-in key it acts as; an empty target unbinds:

```toml
[keys]
"x" = "t"        # x opens the signal menu
"F9" = "t"       # and so does F9
"t" = ""         # while t does nothing
"Ctrl-f" = "/"   # filter
```

Keys are one character, or `Enter`, `Tab`, `S-Tab`, `Esc`, `Space`,
`Backspace`, `Delete`, `Insert`, arrows, `PgUp`, `PgDn`, `Home`, `End` and
`F1`–`F12`, optionally after `Ctrl-` or `Alt-`. Prompts and popups are not
remapped — they take typed text. The help (`?`) lists the remaps after the
built-in keys, and one that does not parse is named in the status line.

**Saved filters** (`1`–`9`) come from `[[filter_preset]]`. A fresh config ships
five: `busy` (`cpu>5`), `hungry` (`mem>500M`), `mine` (`user:$USER`), `io`
(`io>100K`) and `stuck` (`state:D`). `0` clears the filter again.

### Filter language

Terms are separated by whitespace and combined with AND; `!` negates a term or
a group. A standalone `|` is OR and binds looser than the implicit AND, so
`a b | c` means `(a AND b) OR c`; parentheses group, so `(nginx | apache)
cpu>5` means what it reads as, and `!(user:root | user:daemon)` excludes both.
A comma is OR within one field: `user:root,daemon`, `pid:1,2,3`,
`port:80,443`, and `state:RD` matches either letter.

```
firefox            name contains "firefox" (name:firefox says the same)
!kworker           name does not contain "kworker"
nginx | apache     either one
user:vlad          user name contains "vlad"
pid:1234           exact PID          ppid:1  exact parent PID
state:R            process state letter
service:sshd       systemd unit; service:- means "no unit"
container:abc123   container id or name; container:- means "not in one"
cmd:--headless     substring of the full command line
re:^chrom(e|ium)$  regular expression over the process name
cmd~--port=\d+     regular expression over a field: name~ cmd~ user~
                   service~ container~
port:8080          listens on that port (the interface and --once only)
cpu>5              CPU comparison, with > >= < <= =
mem>100M           resident memory, with K/M/G/T suffixes
virt>2G            virtual size, same suffixes
io>1M              disk IO rate
thr>50             thread count
nice<0             scheduling priority
time>2h            run time, in s/m/h/d; a bare number is seconds
fd>1000            open file descriptors (needs `[procs] fds`)
fd%>90             ...as a percentage of the process's own limit
pss>500M           proportional set size (needs `[procs] pss`)
uss>100M           unique set size — what killing it would free
swap>100M          memory pushed to swap (needs `[procs] pss`)
net>1M             TCP bytes per second, both ways (needs `[procs] net`)
rx>1M  tx>1M       ...received, or sent
majflt>10          major page faults per second
wait>20            % of a CPU spent queued for one (needs `[procs] wait`)
iowait>20          % of a CPU spent blocked on disk (needs delay accounting)
gpu>20             % of the busiest GPU engine (needs `[procs] gpu`)
gpumem>1G          GPU memory held (needs `[procs] gpu`)
```

Only a `|` with whitespace on both sides is an operator, and a parenthesis
that is balanced within a word belongs to it, so `re:^chrom(e|ium)$` is still
one regular expression and `(sd-pam)` still a name. An unclosed or stray
parenthesis is an error. `port:` needs a look at every process's sockets, so
`--watch` and alert rules, which run without a screen, refuse it.

`cpu>` compares the figure the table shows, so with `%` set to the whole
machine, `cpu>50` means half of every core. A `word:value` term whose word is not one of the fields above is an
error naming them, rather than a search for a process called `nmae:x`; a name
that merely contains a colon (`kworker/u8:2`, `sshd:`) is still a name.

A process that does not report a value never satisfies a comparison on it: a
thread has no thread count, and another user's process reports no descriptors.
Reading either as zero would sweep every one of them into `thr<2` and `fd<100`,
so `!thr>2` is how you find them instead.

## Recordings

`--record` writes one JSON object per sample. An existing file at that path is
replaced, not appended to. Frames are trimmed to the busiest 100 processes
with argv truncated to 200 characters, which is roughly 55 KiB a frame — about
240 MiB for an hour at the default interval. `[record]` controls all three
limits.

A name ending in `.gz` is written compressed, about an eighth of the size —
some 30 MiB for that hour, for about a millisecond of CPU a frame:

```sh
crabmon --record slowdown.jsonl.gz
```

The files crabmon names itself, rotating segments and flight dumps, are
`.jsonl.gz` unless `[record] compress = false` asks for plain ones. `--replay`,
`--diff`, `--report` and `--doctor` read either kind and tell them apart by
content, not name. Every frame is a gzip member of its own, so a compressed
recording survives a kill and seeks like a plain one, and `zcat` turns it back
into JSON Lines. One compressed afterwards with `gzip run.jsonl` opens too, but
it is a single member: stepping forward is as quick, while a jump backwards in
a long one decompresses from the start.

`--record-rotate DIR` is the version meant to be left on. It keeps
`[record] rotate_keep` segments of `rotate_frames` frames each in `DIR`,
deleting the oldest as it goes, so a replay of the last hour or two is always
available — without having predicted the incident, and without an alert rule
having described it first. Segments are named `crabmon-<unix>.jsonl.gz` and
replay like any other recording; rotation only ever deletes files of its own
naming, so pointing it at a directory with other things in it is safe.

```sh
crabmon --record-rotate /var/log/crabmon    # ...and later:
crabmon --replay /var/log/crabmon
```

The directory replays as one recording, however many segments it holds, and so
do `--report`, `--diff` and `--test-rules`. Flight dumps in the same directory
are left out: they are copies of moments the segments already have. With a
fleet there is a directory per host; name one of them.

`--from` and `--to` pick part of a recording, whether a directory or one file.
Times are UTC, like every time crabmon prints:

```sh
crabmon --replay /var/log/crabmon --from 02:00 --to 04:30      # last night
crabmon --report /var/log/crabmon --from '2026-12-21 23:00' --to 01:00 > incident.html
crabmon --diff /var/log/crabmon --from 2h                      # its last two hours
```

A time of day is the last one before the recording ends, and an age is counted
back from its end too, so an old recording needs no arithmetic.

Where crabmon was stopped, or the machine was off or asleep, the charts break
and the bar on the status line shows `┊`. No alert rule counts that time as
time spent over its threshold.

A finished segment gets a small index beside it, `*.idx`, the first time it is
read, and opens many times faster after that. Indexes hold only offsets and
times. They are remade if the segment changes, deleted with it, and can be
deleted by hand.

`--replay` opens a recording and drives every panel from it. Sampling is paused
by default while scrubbing: `[` and `]` step a frame, `{` and `}` step ten, and
`z` plays on. A recording over 8 MiB (1 MiB compressed) is *indexed* rather than loaded: crabmon
scans it once for line offsets, which touches no JSON at all, and parses one
frame at a time as you scrub. Smaller ones are read whole, where holding them
costs less than indexing them.

An hour of frames is a lot to scrub through for the two minutes that matter,
so the status line carries the recording as a bar — `──●─────k──────!───` —
with a mark wherever something happened. `!` is a frame where one of your
`[[alert]]` rules fires, run over the recording on the recording's own clock
(a 30-second hold time means 30 recorded seconds, however fast the scan
runs), so a rule written *after* the incident still finds it. `k` is a kernel
event — an OOM kill, a segfault, an IO error — where it first appears; the
ones the recorder started with happened before the recording and are not
marked. `(` and `)` jump to the previous and next mark.

`:` goes somewhere specific: `#120` is a frame, `5m` is five minutes from the
start, and `+30s` or `-2m` move from the current frame. The marks come from one
pass over the file on a thread of its own, so a long recording is usable from
its first frame while the scan finishes.

The bar stays on the status line whatever else is going on: an alert firing
in the replay, or the answer to a key just pressed, is drawn beside it. A
jump is a gap in time, so the rules start again from the frame jumped to
rather than carrying the alerts of the one left behind.

### Recording without a terminal

Both flags work in every mode that samples on a loop, not only the interface:
`--stream`, `--serve` and `--watch` record what they measured. That is what
makes an always-on recorder deployable — the one place it belongs is a unit
file, which is the one place an event loop is not:

```sh
crabmon --stream --record-rotate /var/log/crabmon > /dev/null   # a black box
crabmon --serve :9100 --alerts --record-rotate /var/log/crabmon # ...or with metrics
crabmon --watch 'state:D' --watch-for 30 --record-rotate /var/log/crabmon
```

Under `--stream` the frame on stdout keeps the full inventory a collector
needs while the one on disk is trimmed by `[record]`, so a long-running stream
does not fill the disk to say what it has already said.

Under `--serve` a frame is recorded per **scrape**, not per `refresh_ms`,
because a scrape is when a sample is actually taken. Size `rotate_frames`
against the scrape interval rather than the refresh: 1800 frames is about
twenty-four minutes at the default 800 ms refresh and about seven hours at a
fifteen-second scrape, which is the same setting meaning very different
amounts of disk.

A fleet records a timeline per host. `--record run.jsonl` becomes
`run-web-1.jsonl`, `run-db-2.jsonl` and so on, and `--record-rotate DIR` gives
each host a directory of its own under `DIR` — a directory rather than a name
because a segment is `crabmon-<unix>.jsonl.gz` while a flight dump is
`crabmon-<rule>-<unix>.jsonl.gz`, so putting the host in the name would make the
two indistinguishable and rotation would prune the evidence sitting beside it.
Only frames that actually arrived are recorded, so a host that has gone quiet
leaves a gap rather than a flat line of its last good sample.

The host part of those names is the target reduced to something a filesystem
will take, and that reduction can collide: `deploy@db-2` and `deploy-db-2`
both come out as `deploy-db-2`, and a target with no usable character left has
nothing to come out as. Names are therefore chosen over the whole fleet rather
than one target at a time — one that is already free is kept, so an ordinary
fleet gets the names you would expect, and the rest become `deploy-db-2-2` or
`host-1`. Without that the two hosts would share a recording, and a recorder
truncates what it opens.

A recording that cannot be written is reported once, and again if it starts
working: a read-only directory or a full disk does not improve by itself, and
`--serve` would otherwise log an identical line on every scrape for as long as
it ran. It is never fatal — a gap in a recording is better than an exporter
that stopped answering.

`--once` and `--diff` refuse both flags: they take a single sample, and there
is no sequence for a recording to be of.

## The flight recorder

`--record` only helps if you started it before the thing went wrong, which is
the one thing nobody does. Set `[record] flight` and crabmon keeps that many
recent frames in memory at all times; when an alert fires it writes them out,
plus the next `flight_after` frames, as an ordinary recording:

```toml
[record]
flight = 750        # ten minutes at the default 800 ms refresh, ~40 MB
flight_after = 150  # ...and two minutes of aftermath
flight_dir = "/var/log/crabmon"
```

The result is `crabmon-<rule>-<unix>.jsonl.gz`, which `--replay` and `--diff` read
like any other recording. Frames are trimmed by the same `[record]` limits on
the way *into* the ring, so the window costs what a recording of it would, not
what an untrimmed one would. A rule that flaps extends the dump in progress
instead of leaving a file per refresh.

Beside it crabmon writes `crabmon-<rule>-<unix>.md`: what fired and by how
much, the machine at that moment, what the kernel said, the busiest processes,
and what had changed over the minutes before it — the same comparison `--diff`
makes. A JSONL dump is evidence nobody can read without crabmon in front of
it; the summary is what makes "send me a recording of the slowdown" land as a
ticket somebody opens.

## Comparing snapshots

```sh
crabmon --once > before.json
# ...the thing happens...
crabmon --once > after.json
crabmon --diff before.json after.json
```

The report is what changed: CPU, load, memory, swap and per-filesystem usage,
then the processes that started, exited and moved, biggest mover first. Passing
one path instead of two diffs a recording's first frame against its last.
`--format json` emits the same thing for something other than a human, and
`--format csv` emits it in long form — one row per change,
`section,pid,name,metric,before,after,delta`, with every process rather than
the dozen the text report shows, and an empty field for the side a process
that started or exited does not have.

Processes are matched on PID *and* start time, so a recycled PID reads as one
process exiting and another starting rather than as a process that grew by
four gigabytes.

## Reporting on a recording

```sh
crabmon --report /var/lib/crabmon/flight/2026-12-17T14-05-12-high-load.jsonl.gz > incident.html
```

A recording needs crabmon and a terminal to read, and someone willing to
scrub through it; a ticket needs something anybody can open. `--report`
reads the recording once and writes one HTML page to standard output:

- **Timeline** — the alerts today's `[[alert]]` rules would have fired, run
  over the recording on its own clock exactly as a replay's `(`/`)` markers
  are, the kernel events that appeared during it, and the notes taken.
- **Charts** — CPU (busy, iowait, steal), memory and swap, load, pressure
  stall, network, disk IO, TCP retransmits and conntrack fill, and
  interrupts, then your own probes and metrics, each with every timeline entry drawn as a dashed line you can
  hover. A chart the recording has no data for is left out. A long
  recording is drawn at up to 720 points a line, each keeping the *peak* of
  the stretch it covers, because averaging is how a spike disappears.
- **Processes that peaked** — the ten highest CPU and RSS any single process
  of each name reached, and when.
- **Services in trouble** and **kernel events** — every unit seen failed or
  restarting, and every kernel event in the recording, including those
  already in the ring when it began, at the kernel's own time.

The page runs no scripts and loads nothing, so it opens offline and keeps
working after crabmon has gone from the machine. It follows the browser's
light or dark setting. Everything taken from the recording is escaped, and
command lines and environments are left out entirely, because a report is
made to be passed around and those are where credentials live.

## Trying rules on the past

```sh
crabmon --test-rules /var/log/crabmon --from 24h
```

Runs the config's `[[alert]]` rules over a recording and prints when each would
have fired, for how long, and how near the others came:

```
disk-full  (disk ≥ 90.0%)
  FIRED 1 time, 00:41:12 in all
  2026-12-22 03:12:04 UTC  for 00:41:12  disk-full 93.0% ≥ 90.0%

cpu-saturated  (cpu ≥ 90.0% for 00:00:30)
  quiet: at most 97.0% at 2026-12-22 03:20:41 UTC, past the threshold for 00:00:12 of the 00:00:30 it needs

descriptors  (fd ≥ 80.0%)
  not measured: the recording has no figures for it
```

The firings are the `!` marks a replay of the same recording shows. No hook
runs and nothing is posted. "Not measured" means nobody can say whether it
would have fired: `fd`, for one, needs `[procs] fds = true` while recording. A
recording keeps only its busiest `[record]` processes, so a rule that counts
quiet ones, such as `proc` with `below`, can fire here and not have fired live.

It exits 1 if any rule fired, 0 if none did, and 2 if the recording could not
be read. `--format json` prints the same with every firing.

## Waiting for something

```sh
crabmon --watch 'state:D' --watch-for 30 --watch-timeout 600 || notify-send 'stuck IO'
```

`--watch` samples headlessly until the query matches, leaving itself,
whatever it runs and whatever started it (the `sudo`, `timeout` or `bash -c`
above it) out of the count — their command lines carry the query too.
Matches are counted in processes, never threads. It exits **1** when it
does, printing the matching processes, **0** if `--watch-timeout` elapses
first, and **2** if the watch cannot run at all — a malformed query or rule, a
mount crabmon does not measure, a `unit` or `kernel` source it cannot read —
so a typo is never mistaken for a match by `||`. A match is the *non-zero* exit, so it is `||` that runs on a match and
`&&` that runs on a clean run — the shell's convention, where zero means
nothing went wrong. `--watch-for` requires the match to hold that many
*consecutive* seconds, so a condition that flickers once a minute does not
count.

`--watch-rule` waits for a measurement instead of a process list, using the
same vocabulary as an `[[alert]]`:

```sh
crabmon --watch-rule 'psi:io>20' --watch-for 60 --watch-timeout 900 || page-oncall
crabmon --watch-rule 'proc:nginx<1' --watch-timeout 0 && echo 'nginx came back'
```

`EXPR` is `kind[:target]op value`, where `kind` is any alert kind — `cpu`,
`mem`, `swap`, `load`, `disk`, `temp`, `gpu`, `psi`, `io`, `net`, `fd`, `proc`,
`trend`, `fillin`, `cgroup`, `kernel`, `cputime`, `vm`, `throttle`, `oomkill`,
`tcp`, `storage`, `unit`, `battery`, `soc`, `anomaly`, `exits`, `deleted`,
`clock`, `numa`, `mount`, `limits`, `listen`, `loss`, `pidlimit`, `hardware`,
`timer`, `custom`, `probe`, `latency`, `cert`.
`>` and `>=` both mean at-or-over and `<` means strictly under, matching the
way an `[[alert]]` compares; `<=` is refused rather than quietly read as `<`.
The operator is taken from the right, so a `proc` query may contain one of its
own: `proc:cpu>5<1` is "fewer than one process over 5% CPU".

The threshold is read in the kind's own units: `net`, `vm`, `trend`, `deleted`
and `numa:spill` take
the filter language's size suffixes (`net>=1M`, `trend:postgres>200M`), `fillin`
takes durations (`fillin:/var<3h`), and everything else is a plain number — a
percentage, a temperature, a load average or a count. `mem` alone is all memory
in use; `mem:slab`, `mem:pagetables`, `mem:hugepages` and `mem:kernel` are the
parts no process is charged with, as a percentage of RAM.

Both forms *are* alert rules — `--watch nginx` is `proc:nginx>=1` — so a
condition behaves identically here, in the config file, and under
`--serve --alerts`.

## Watching several machines

```sh
crabmon --remote web-1,web-2,db-1
```

More than one `--remote` target opens the **fleet** table: one row per host
with CPU, memory, swap, load, disk utilisation, network and process count, so
the machine in trouble is visible before you have picked one. `Enter` points
the rest of the interface at the host under the cursor and `W` goes back.

Hosts are sampled concurrently, each on its own worker, so one unreachable
machine costs the others nothing — it becomes one row saying why, next to the
last numbers it reported, rather than a blank dashboard. A single target
behaves exactly as it always has: no fleet table, and no extra stop in the
`Tab` cycle.

Every host's `[[alert]]` rules run, not only the selected one's: the ALERT
column counts the rules firing on each machine, and their hooks and
notifications fire with `CRABMON_HOST` naming the host. The flight recorder
stays with the selected host, whose frames are the ones it holds. In the
fleet table `<` and `>` sort the hosts by a column — the heading shows which,
and which way — and `s` reverses it; `alerts` puts the machines that are not
answering first, then the most rules firing, which is "where do I look" as one
sort. The cursor stays on its host as rows move.

**Summaries.** The process list is most of a frame, and only the host you have
opened needs one. The others send everything else, which is under a tenth of it,
until you open them. If an alert rule reads processes (`proc`, `fd`, or `trend`
with a `query`), every host sends them all. The status column says which crabmon
each host runs; one older than 0.19 cannot be asked for less and
`always sends everything`.

**Searching.** `/` in the fleet table takes the same filter as in the process
table (all but `port:`) and asks every host for the processes that match:
`name:postgres mem>1G`. Matches are listed with their hosts, with a line for
the hosts that have not answered. `⏎` opens the host at that process. Processes
are asked for only while the search is open.

**The odd one out.** Hosts of one `[[fleet]]` group usually do one job. One whose
CPU, memory, swap, load per CPU or disk is far from the rest of its group is
marked `≠ cpu 92% against 11% in @db`. It takes at least four hosts that answer,
and a difference worth looking at: 25 points of CPU, 20 of the others, 0.75 of
load per CPU.

A fleet you watch often can be named once:

```toml
[[fleet]]
name = "db"
hosts = ["db-1", "db-2", "deploy@db-3.internal"]

[[fleet]]
name = "web"
hosts = ["web-1", "web-2"]
```

```sh
crabmon --remote @db               # the three database hosts
crabmon --remote @db,@web,cache-1  # groups and plain targets mix
crabmon --serve :9100 --remote @db --alerts
```

`@` cannot begin an SSH target, so a group never shadows a machine. A host
named twice — directly and through a group, or by two groups — is watched
once, and an unknown group is an error naming the ones that exist.

### One question, several machines

```sh
crabmon --once --remote db-1 --format text
crabmon --doctor --remote @db
crabmon --events --remote web-1,web-2 --since 2h
crabmon --remote @db --watch-rule 'disk:/>=95' --watch-timeout 600
```

Every result names its host: a `remote` field in JSON, a last column in CSV, a
`== db-1 ==` heading in text. Several hosts give one result each, in the order
they were named, and one that is down does not hide the rest. A watch ends at
the first host on which the condition holds.

A host that could not be asked makes the exit status **3**, so a script can tell
"no" from "nobody answered". A watch gives a host 8 seconds if connecting fails,
20 if it only stays silent, and 30 seconds of silence once it has answered. It ends with 3 when no host is left, or at the
timeout if one was missing by then; a match is still 1. `--events` adds what this
machine has logged about those hosts, such as when they did not answer.

## Alerts without a terminal

```sh
crabmon --serve :9100 --alerts
```

The `[[alert]]` rules, their hooks and the flight recorder used to run only in
the full-screen interface — which made the flight recorder, whose whole point
is to have a recording of an incident nobody predicted, depend on someone
watching at the moment it happened. `--alerts` runs them under `--serve` and
`--stream` instead. Standard error says when a rule starts firing, when its
silence begins or ends, and when it recovers — once each, not on every sample
in between, so a rule firing for a day does not write thousands of identical
lines into the journal.

With `--alerts` crabmon samples every `refresh_ms` by itself, whether or not
anything scrapes it: a Prometheus that is down is a likely part of the incident
the rules are for. A scrape returns the latest of those samples, so two
scrapers see the same rates, and `crabmon_sample_age_seconds` says how old it
is. Recordings then hold one frame per refresh. Without `--alerts`, sampling
and recording happen on the scrape, and an exporter nobody asks costs nothing.

**Restarts.** What has been announced is remembered in
`~/.local/state/crabmon/alerts-*.json`, so a restart does not page again about
what is still firing, and something that recovered while crabmon was down is
said to have, once. An edited rule starts afresh. The interface and an exporter
keep separate files. `[events] remember_alerts = false` turns it off.

**Reloading.** `SIGHUP` applies the config's rules, silences and notification
targets without a restart; everything else waits for one. A file a start would
refuse is refused, with the reason, and the old config stays in force. Started
from a terminal, `SIGHUP` still means the terminal is gone.

[`contrib/crabmon.service`](contrib/crabmon.service) is a systemd unit to start
from. The packages put it in `/usr/share/doc/crabmon/examples/` and enable
nothing.

Under `--serve` each rule is also exported, firing or not:

```text
crabmon_alert_active{rule="cpu-saturated",kind="cpu"} 1
crabmon_alert_value{rule="cpu-saturated",kind="cpu"} 97.5
crabmon_alert_silenced{rule="cpu-saturated",kind="cpu"} 0
crabmon_alert_threshold{rule="cpu-saturated",kind="cpu"} 90
```

`crabmon_alert_silenced` is 1 inside a silence (see "Silencing" below), so
`crabmon_alert_active == 1 and crabmon_alert_silenced == 0` is what pages.

That is what makes crabmon's own measurements — pressure stall, the busiest
device's utilisation, how close a process is to *its own* descriptor limit —
reachable from a pager. A rule that is not firing still gets a series, because
a gauge that only appears once something is wrong cannot be alerted on.

`--serve` also takes `--remote`, which turns crabmon into an agentless
monitoring tier: one process scrapes several machines over SSH and exports all
of them, every series carrying `host="..."`.

```sh
crabmon --serve :9100 --remote web-1,web-2,db-1 --alerts
```

```text
crabmon_cpu_usage_percent{host="web-1"} 12.5
crabmon_cpu_usage_percent{host="db-1"} 94.0
crabmon_alert_active{host="db-1",rule="cpu-saturated",kind="cpu"} 1
```

Each remote worker keeps one pending snapshot. When several arrive between
scrapes, the next scrape uses the latest measurement and the longest gap
between measurements. The worker carries forward up to 1,024 recent notes.
Older notes can be dropped if a scraper stops for an extended period.

For expensive Linux scans, set `[procs]` options `fds_interval_ms` and
`pss_interval_ms` independently. Each enabled scan runs on the first sample
at or after its deadline. New processes wait for the next scan. JSON fields
`fds_age_ms` and `pss_age_ms` are zero on fresh samples and positive on reuse.
Alerts using cached fields keep their previous state until all required scans
are fresh together. Use matching intervals for rules combining both scans.

Set `collector_metrics = true` under `[serve]` to expose collector health.
The following series use a fixed `collector` label and the fleet's existing
`host` label when applicable.

| Series | Meaning |
| --- | --- |
| `crabmon_collector_scan_age_seconds` | Age of the enabled FD or PSS scan at sample time |
| `crabmon_collector_available` | 1 when available, 0 otherwise |
| `crabmon_collector_duration_seconds` | Time spent in the last collection attempt |
| `crabmon_collector_last_success_timestamp_seconds` | Last successful Unix timestamp, absent until the first success |
| `crabmon_collector_skipped_frames_total` | Superseded measurements and oversized frames rejected since startup |
| `crabmon_collector_dropped_notes_total` | Notes lost to inbox or pending-note limits since startup |

`--doctor --format json` includes timings and outcomes for its own checks.
Use `crabmon --doctor --replay capture.jsonl` to check a recording's frame
budget. The top-level `max_frame_bytes` defaults to 32 MiB and is clamped
to 1 byte through 1 GiB. Oversized JSON Lines records are skipped in SSH
streams, replay and diff. A one-shot SSH response must fit in full.
See the [resource review and benchmark instructions](docs/PERFORMANCE.md).

Each host gets its own alert engine, because a rule is about *a* machine: one
engine fed three hosts' snapshots in turn would share a single "already
fired" flag between them and page about whichever host sampled last. Flight
dumps are named `crabmon-<host>-<rule>-<unix>.jsonl.gz` for the same reason, and
hooks and notes say which machine they are about. A host that is down costs a
scrape nothing but its own missing series.

Binding the exporter off loopback exposes host metrics and the names and PIDs
of the busiest processes. Prometheus series do not contain command arguments. `[serve] token = "…"`, or `CRABMON_SERVE_TOKEN` in the environment,
makes a scrape present it first:

```sh
CRABMON_SERVE_TOKEN=$(cat /etc/crabmon.token) crabmon --serve :9100
```

```yaml
# prometheus.yml
scrape_configs:
  - job_name: crabmon
    bearer_token_file: /etc/crabmon.token
    static_configs: [{ targets: ['host:9100'] }]
```

Anything without the header gets `401` and no metrics at all. The token is
compared in constant time, and `/healthz` is exempt.

Or skip the network entirely: `--serve unix:/run/crabmon.sock` binds a Unix
socket, where the filesystem does the access control and nothing is listening
on a port at all. The socket is created mode `0660` rather than at the mercy
of the umask, and a stale socket left by a killed exporter is replaced on the
next start — but one that something is still listening on is never stolen.

```yaml
scrape_configs:
  - job_name: crabmon
    static_configs: [{ targets: ['crabmon'] }]
    # with a scraper that can dial a socket, or socat in front of it
```

## Streaming

`--stream` prints one complete JSON snapshot per line, forever. Recording
limits do not trim transport frames: remote filters and alerts need every
process. Command lines follow `[export] redact_commands` (true by default);
remote `cmd:` filters therefore see redacted arguments unless that setting is
disabled on the remote host. It works on its own as a collector:

```sh
crabmon --stream --refresh 5000 | while read -r frame; do ... ; done
```

`--remote` runs `--feed` on the far end, which is the same with a first line that
says its version and with requests taken on stdin. It falls back to `--stream` on
an older crabmon. Scripts should keep to `--stream`, whose output has no such
line.

## Configuration

Settings live at `$XDG_CONFIG_HOME/crabmon/config.toml`, typically
`~/.config/crabmon/config.toml`. The file is written when the refresh interval
changes and on exit, and the options given on the command line of an
interactive session (`-r`, `-s`, `--theme`/`--no-color`, `--columns`, `-l`,
`-t`, `-g`, …) are saved with it — except for the active filter, which is
session state and is never written back, so a query typed at `/` cannot
silently narrow later runs, and the layout of a fleet session, which keeps
the layout the file had (the fleet table itself is never saved). A file that
did not parse is never written over. Missing or malformed files fall back to defaults, and out-of-range values
are clamped rather than rejected — except `[[notify]]` and `[[silence]]` entries
that cannot work, which stop crabmon at start (and fail `--doctor`).

```toml
max_frame_bytes = 33554432  # incoming SSH and recording frames (32 MiB)
refresh_ms = 800            # clamped to 200..=10000
sort_by = "cpu"             # pid|name|cpu|mem|virt|disk|time|user|state|threads|nice|fds|pss|growth|majflt|swap|net|wait|iowait|gpu|gpumem
sort_desc = true
filter = ""                 # initial filter query
tree = false
show_threads = false        # Linux reports every task; threads are hidden by default
group_by = "none"           # none|service|container|user
layout = "dashboard"        # dashboard|processes|cpu|io|fleet
compact = "auto"            # auto|on|off: the small-screen dashboard, a few
                            # lines of vitals over a full-width process
                            # table. auto means a terminal under 100x30.
theme = "default"           # default|mono|nord|solarized|gruvbox
group_sensors = true
show_virtual_ifaces = false
# interface-name prefixes treated as virtual:
virtual_iface_prefixes = ["lo", "docker", "br-", "veth", "virbr", "tun", "tap",
                          "wg", "vmnet", "zt", "cni", "flannel", "kube", "utun"]
history_len = 240           # samples kept per chart, clamped to 16..=4096
panel_order = ["net", "checks", "psi", "kernel", "sensors", "disks", "power", "gpu",
               "cgroup"]

[thresholds]
warn = 0.7                  # gauges turn yellow here
crit = 0.9                  # ...and red here
temp_warn = 0.75            # fraction of a sensor's critical temperature
temp_crit = 0.9

[panels]                    # every panel can be switched off
header = true
cpu = true
mem = true
procs = true
net = true
sensors = true
disks = true
gpu = true
cgroup = true
psi = true
power = true
checks = true               # your own probes and metrics, when there are any
kernel = true               # OOM kills, segfaults, oopses, block-IO errors,
                            # hung tasks, lockups, machine checks and links
                            # going down; drawn only when there is something to
                            # report or a reason there is not

[procs]
# Fixed column order; empty means fit as many as the terminal is wide enough
# for. Names: mark pid user state cpu trend wait iowait gpu gpumem mem pss swap growth majflt net virt
# thr ni fd disk time ports name. COMMAND is always drawn last, and unknown names are ignored.
columns = []
# Minimum time between enabled scans. Zero scans on every sample.
pss_interval_ms = 0
fds_interval_ms = 0
pss = false                 # read /proc/<pid>/smaps_rollup for proportional
                            # and unique memory: adds the PSS column and the
                            # pss> and uss> filters, and a SWAP column. One
                            # read per process per
                            # sample, so it is opt-in like fds.
net = false                 # per-process TCP bytes per second, from `ss`: adds
                            # the NET column and `-s net`. TCP only (UDP and
                            # QUIC read as quiet), live sockets only, and other
                            # users' processes need root. One `ss` per sample.
ports = false               # add the PORTS column and look up ports for the
                            # rows on screen (one fd-table walk per visible row)
fds = false                 # count every process's open descriptors and read
                            # its limit: adds the FD column and makes fd>,
                            # fd%> and kind = "fd" alerts work. Sampled for
                            # every process, not just the rows on screen, so
                            # on a 2800-process machine it roughly doubles
                            # crabmon's own CPU use (~10% → ~20% of a core).
pin_marker = true           # show the ▸ pinned / • tagged marker column
wait = false                # read every thread's run-queue wait from
                            # /proc/<tid>/schedstat: adds the WAIT% column,
                            # `wait>` and `-s wait`. One small read per thread
                            # per sample, so opt-in like fds. IOW% needs no
                            # option, only `sysctl kernel.task_delayacct=1`.
gpu = false                 # each process's use of the GPU: adds GPU% and
                            # GPUMEM, and gpu> filters. Looks at every open
                            # descriptor every 2 s, on its own thread. NVIDIA
                            # needs [gpu] nvidia_smi too. Linux.
exits = true                # hear every process exit from the kernel, for X,
                            # `kind = "exits"` and the exporter. Linux, root,
                            # outside containers. About 25 µs an exit: 2% of
                            # a core while 750 a second exit, nothing idle.
cpu_scale = "core"          # process CPU% of one core, as top shows it, or
                            # "machine": of every core together, so the
                            # column adds up to the CPU gauge. `%` toggles it.

[units]
# systemd services: failures and restart loops, from `systemctl show` every
# five seconds on a thread of its own.
enabled = true
crash_loop = 3              # automatic restarts within window_secs that make a loop
window_secs = 600
redact_logs = true          # hide credential values in units' journal lines
user = true                 # also read the session's own units, systemctl
                            # --user; marked "(user)" and controlled there
timer_grace_secs = 900      # a timer this long past its next run is late;
                            # 0 stops watching timers

[listen]
# How full each listening socket's queue is, from `ss` on a thread of its own.
enabled = true
interval_secs = 5           # at least 5

[keys]
# Rebind the main view's keys: "pressed" = "acts as"; "" unbinds. See
# "Remapping keys" above. Empty by default.

[smart]
# Disk health from SMART, through smartctl (smartmontools 7.0+) on a thread of
# its own. Off by default: reading SMART needs root, or a sudoers rule.
enabled = false
command = "smartctl"        # or "sudo -n smartctl"; split on whitespace
devices = []                # e.g. ["/dev/sda", "/dev/nvme0"]; empty = smartctl --scan
interval_secs = 600         # at least 60; a disk in standby is not woken

[deleted]
# Deleted files that a process still has open, and the disk space they hold.
enabled = true
interval_secs = 60          # at least 5; each scan reads every open descriptor

[remote]
# Hold one SSH session open and read a stream of frames instead of starting a
# process per sample. Falls back automatically if the far end is too old.
stream = true
# ssh_config options passed as `-o` on every connection. ssh keeps the first
# value it is given, so --ssh-option overrides these, and these override
# ~/.ssh/config and crabmon's own ConnectTimeout=5. BatchMode=yes cannot be
# overridden: a password prompt would land in the middle of the interface.
ssh_options = []            # e.g. ["Port=2222", "IdentityFile=~/.ssh/ops"]

[gpu]
enabled = true
nvidia_smi = false          # run nvidia-smi each refresh, off the sampling thread

[export]
redact_commands = true      # hide credentials in exported command lines
dir = ""                    # empty means the working directory
format = "json"             # json|csv|text
top_n = 0                   # 0 keeps every process

[record]
top_n = 100                 # processes kept per frame; 0 keeps all (~1.5 MB/frame)
omit_paths = false          # drop command lines, exe and cwd entirely
redact_commands = true      # hide credential arguments before truncating
max_cmd_len = 200           # truncate argv; Chromium's runs to kilobytes
compress = true             # gzip rotating segments and flight dumps, about an
                            # eighth of the size. --record goes by its name:
                            # run.jsonl.gz is compressed, run.jsonl is not
flight = 0                  # flight recorder: frames of context held in memory (max 5000)
                            # and written out when an alert fires. 0 is off.
                            # At 800 ms, 750 frames is 10 minutes / ~40 MB.
flight_after = 30           # ...and frames written after the alert
flight_dir = ""             # empty means the working directory
rotate_frames = 0           # rotating recording: frames per segment file.
                            # 0 is off (1800 with --record-rotate); non-zero
                            # turns rotation on by itself. At 800 ms, 1800
                            # frames is ~24 min. Capped at 1,000,000.
rotate_keep = 4             # segments kept, including the one being written (1-64)
rotate_dir = ""             # empty means flight_dir, then the working dir

[serve]
token = ""                  # require `Authorization: Bearer <token>` on
                            # /metrics. CRABMON_SERVE_TOKEN overrides this,
                            # which keeps the secret out of a file in git.
collector_metrics = false   # include crabmon_collector_* health series
top_procs = 20              # per-process series exported by --serve, busiest
                            # first; 0 disables

[audit]
enabled = true
path = ""                   # empty means the platform state directory
max_bytes = 1048576         # then moved to <path>.1 and started again; 0 never

[events]
persist = true              # keep the E timeline across restarts
path = ""                   # empty means events.jsonl beside the action log
max_bytes = 1048576         # then moved to <path>.1 and started again; 0 never
remember_alerts = true      # a restart neither pages again nor loses a recovery

# Named host lists for --remote @name; see "Watching several machines".
# [[fleet]]
# name = "db"
# hosts = ["db-1", "db-2"]

# Maintenance windows in which rules page nobody; see "Silencing".
# [[silence]]
# comment = "nightly backup"
# daily = "02:00-03:30"      # UTC

# Commands of your own that print numbers, and services to check; see "Your
# own metrics and probes".
# [[metric]]
# name = "queue_depth"
# command = "redis-cli llen jobs"
# interval_secs = 30         # from the end of one run to the next
# timeout_secs = 10          # killed after this, with all it started
# unit = "jobs"              # shown after the number; B and % are formatted
# [[probe]]
# name = "api"
# url = "https://api.example.com/health"
# status = 0                 # the status that is up; 0 is any of 200-399
# interval_secs = 30
# timeout_secs = 5
# [[probe]]
# name = "mail"
# tcp = "mail.internal:25"
# greets = true              # wait for it to speak first, as SMTP and SSH do

# Where alert transitions are posted; see "Notifications without a script".
# [[notify]]
# kind = "ntfy"
# url = "https://ntfy.sh/my-servers"

# Queries bound to the number keys, in order. $USER is expanded.
# Declaring any preset replaces the built-in five rather than adding to them.
[[filter_preset]]
name = "busy"
query = "cpu>5"

[[filter_preset]]
name = "mine"
query = "user:$USER"

[colors]                    # override any theme colour by name:
# ok warn crit accent border title text dim sel_fg sel_bg
# values may be names ("red"), hex ("#ff8800") or 256-colour indexes ("33")
crit = "#ff5555"

[[alert]]
name = "cpu-saturated"
kind = "cpu"                # cpu mem swap load disk temp gpu psi io net fd proc trend fillin cgroup kernel cputime vm throttle oomkill tcp storage unit battery soc anomaly exits deleted clock numa mount limits listen loss pidlimit hardware timer custom probe latency cert
threshold = 90.0            # % for most kinds; °C for temp, B/s for net and
                            # vm (faults/s for vm:majfault), a count for proc,
                            # kernel, oomkill, storage and unit; seconds for
                            # fillin; bytes for trend; the figure's own unit
                            # for tcp; absolute for load
hysteresis = 0.0            # recovery margin in the measurement's unit
for_secs = 30               # must hold this long before firing
over_secs = 0               # trend, fillin, oomkill and anomaly: the window
                            # they measure over, in seconds. 0 means 300.
below = false               # fire when strictly *under* the threshold instead
target = ""                 # mount point, sensor prefix, GPU or interface
                            # name, psi resource (cpu|mem|io[.full]), a
                            # kernel event (oom|segfault|io-error|oops|
                            # hung-task|lockup|machine-check|link-down), a
                            # cpu mode for cputime (user|system|iowait|steal|
                            # irq|softirq|nice|idle; empty = not idle), a vm
                            # series (swap|swapin|swapout|majfault|forks), a
                            # container (id or name) or unit for cgroup,
                            # throttle and oomkill, a tcp figure (retrans|
                            # listendrops|resets|failed|closewait|timewait|
                            # estab|conntrack), an array or pool for storage, a
                            # battery figure (percent|health|remaining|draw|
                            # cycles|temp), a board figure for soc (throttled|
                            # undervoltage|sinceboot|clock), a series for
                            # anomaly (cpu|mem|swap|load|io|net|temp), a
                            # series for exits (all|short|failed), a
                            # process name for fd rules, or — for a trend
                            # rule with a query — which series of those
                            # processes to follow: rss (default)|cpu|io
query = ""                  # the filter query a proc rule counts matches of
each = false                # keep every mount, container, unit… apart, instead
                            # of only the worst; see "One alert per disk"
severity = "warning"        # info | warning | critical
repeat_secs = 0             # say it again this often while it fires; 0 never
command = ""                # run once when the alert activates
command_clear = ""          # ...and once when it recovers
```

`kind = "io"` is device *utilisation*, not capacity — the figure that says a
disk is the bottleneck while it serves small random reads at a few MB/s and
both its throughput and its free space look fine. `kind = "proc"` with `below`
is how you say "page me when this stops":

```toml
[[alert]]
name = "nginx-down"
kind = "proc"
query = "nginx"
threshold = 1               # strictly below 1, i.e. none left
below = true
for_secs = 10               # ...and it stayed gone, rather than restarting
command = "notify-send 'nginx is gone'"
command_clear = "notify-send 'nginx is back'"
```

`kind = "cputime"` and `kind = "vm"` watch what `cpu` and `swap` cannot: the
share of time in one CPU mode, and the paging *rate*. The first pair below is
the VPS whose provider is overselling it; the second is a machine that is
thrashing rather than merely holding swap:

```toml
[[alert]]
name = "noisy-neighbour"
kind = "cputime"
target = "steal"
threshold = 20.0            # % of all CPU time handed to other guests
for_secs = 120

[[alert]]
name = "thrashing"
kind = "vm"
target = "swapin"           # or swapout, swap (both), majfault or forks (per second)
threshold = 1.0e7           # bytes per second read back from swap
for_secs = 30
```

`kind = "battery"`, `kind = "soc"` and `kind = "anomaly"` are the questions
for a machine on a battery, a single-board computer, and one whose "normal"
nobody wrote down. `battery` reads the lowest charge by default — write it
with `below = true`, `threshold = 15` — or `health`, `remaining` (seconds,
counting only batteries that are running down: a charging battery's time is
time to *full*), `draw`, `cycles` or `temp`. `soc` reads the Raspberry Pi
firmware's throttle word: `throttled` counts the conditions in effect now —
undervoltage, a frequency cap, throttling, the soft temperature limit —
`undervoltage` is 1 while the supply is sagging, `sinceboot` counts any that
have happened since boot, and `clock` is the CPU clock as a percentage of its
ceiling (use `below`). An undervolted Pi does not crash, it slows down, and
nothing else crabmon measures says why. Both are quiet where there is nothing
to read. `anomaly` is how many standard deviations a series — `cpu`, `mem`,
`swap`, `load`, `io`, `net` or `temp` — is from its own recent past, over the
rule's `over_secs` window: `anomaly:cpu>3/30m` asks "is this unusual *for this
machine*", which needs no threshold tuned per host, where 80% CPU is routine
at three in the morning and an incident at noon. A drop is `below = true` with
a negative threshold. There is no verdict until the window has half filled
and twenty samples are in, so a restart does not page on noise, and a spread
floor keeps a perfectly flat series from reading every wobble as infinite.

`kind = "exits"` is processes exiting per second, averaged over the last
minute: `all` (the default), `short` for those that lived under a second, or
`failed` for those that exited non-zero or on a signal. `exits:failed>1` is a
program crash-looping under a supervisor that is not systemd, or a cron job
failing every minute, which no `unit` rule sees and no sampled table shows.
It needs `[procs] exits` and root on Linux, and is quiet where exits cannot be
counted (`--doctor` names such a rule as inert).

`kind = "throttle"`, `kind = "oomkill"` and `kind = "tcp"` are the
container and network questions: a service stalled by its own CPU quota, a
container killed at its own memory limit, and a listener refusing
connections. `oomkill` counts kills inside its `over_secs` window, so it
fires on a kill and clears once the window has passed it; with no target it
counts the whole machine from the kernel's counter, which, unlike
`kind = "kernel"`, needs no root. A service killed at its own `MemoryMax`
usually dies between two samples, and systemd removes its cgroup when the
unit fails, so a named target whose cgroup is gone is counted from what is
left: the kernel's kill line, which names the cgroup, and systemd keeping
the unit failed with `Result=oom-kill`:

```toml
[[alert]]
name = "api-throttled"
kind = "throttle"
target = "payments-api"     # container name or id, or a unit; empty = worst
threshold = 25.0            # % of quota periods spent throttled
for_secs = 60

[[alert]]
name = "api-oom"
kind = "oomkill"
target = "payments-api"
threshold = 1
over_secs = 600             # any kill in the last ten minutes

[[alert]]
name = "accept-queue-full"
kind = "tcp"
target = "listendrops"      # connections dropped at a listener, per second
threshold = 1
```

`kind = "storage"` counts md arrays, ZFS pools, btrfs filesystems and, with
`[smart]` on, disks that are degraded, rebuilding or failed — the one failure
that leaves every other gauge looking fine. Its message names them, reasons
and all — `raid-degraded 1 ≥ 1 (sdb degraded 8 reallocated)` — and so does
the recovery:

```toml
[[alert]]
name = "raid-degraded"
kind = "storage"
target = ""                 # md0, a pool, a btrfs label or a disk (sdb); empty = any
threshold = 1
command = "page-oncall"
```

`kind = "unit"` is the crash-looping service. `target` is the figure —
`crashloop` (units restarting in a loop; the default), `failed`, or
`restarts` (the most automatic restarts any unit has had within
`[units] window_secs`) — and `query` names a unit, `api` or `api.service`;
empty means every unit:

```toml
[[alert]]
name = "api-crash-loop"
kind = "unit"
target = "restarts"
query = "api"
threshold = 3               # three restarts within the window
command = "page-oncall"
```

From a shell the unit follows the figure: `--watch-rule 'unit:failed>=1'`,
`'unit:restarts:api>=3'`. Where systemd cannot be read the rule measures
nothing rather than reporting no failures.

`kind = "trend"` measures a *slope* rather than a level, which is the shape a
threshold cannot express. Every other rule catches a machine that is already
in trouble; this one catches the process whose RSS has gone up 200 MB every
ten minutes since Tuesday and will take the box out on Friday:

```toml
[[alert]]
name = "something-is-leaking"
kind = "trend"
query = "postgres"          # the processes measured; the worst one wins.
                            # Omit it and target = "mem" or "swap" measures
                            # the machine instead.
threshold = 2.0e8           # bytes of growth — about 200 MiB
over_secs = 600             # ...measured over ten minutes
for_secs = 120              # ...and still true two minutes later
```

`target` says which of the matched processes' series to follow: `rss` (the
default), `cpu` or `io`. RSS is how a leak is usually spelled, but it is not
the only thing that climbs — a process whose disk rate has risen all week, or
whose CPU has crept up since a deploy, is the same shape of problem and no
threshold catches either until it is too late:

```toml
[[alert]]
name = "io-creep"
kind = "trend"
target = "io"               # rss (default) | cpu | io
query = "postgres"
threshold = 1.0e7           # bytes per second of growth — about 10 MB/s
over_secs = 600
```

Thresholds are read in the series' own unit: bytes for `rss`, bytes per second
for `io`, percentage points for `cpu`. From a shell the series goes in front of
the query — `crabmon --watch-rule 'trend:io:postgres>10M'`,
`'trend:cpu:postgres>20'` — and a bare `trend:postgres` still means RSS. A
`target` naming no series measures nothing rather than quietly reporting RSS
under another name.

`over_secs` is the window the growth is measured over; `for_secs` is how long
the answer has to hold before the rule fires, and a leak alert usually wants
both. A series reports nothing until it actually spans half its window, so a
rule cannot fire on two samples a second apart, and a recycled PID starts a
new series rather than charting two programs as one. `below` with a negative
threshold is the same rule pointed the other way — memory being *released* —
which is a cache being dropped or a service restarting. From a shell:

```sh
crabmon --watch-rule 'trend:postgres>200M/10m' --watch-timeout 3600 || page-oncall
```

The `/10m` is the window — the `over_secs` of an `[[alert]]` — and the kinds
that measure over one (`trend`, `fillin`, `oomkill`) take it the same way:
`fillin:/var<3h/30m`, `oomkill>=1/1h`. Without it they measure over the
five-minute default. Any other kind refuses a window rather than ignoring it.

A `disk` or `fillin` rule naming a mount crabmon does not measure is refused
with the list of mounts it does, rather than waiting out its timeout and
exiting 0 as if the disk had never filled. The disk list leaves out tmpfs and
the other memory filesystems. A `unit` rule where systemd is not read
(`[units] enabled = false`, or no systemd) and a `kernel` rule where
`/dev/kmsg` is not readable are refused the same way, with the reason.

Per-process series are only kept when a `trend` rule has a `query`, only for
the series some rule actually names, and for at most a few thousand processes
— so a machine that forks constantly cannot turn the leak detector into a
leak, and asking about IO does not silently start keeping CPU and RSS too.

A `target` that names data rather than a fixed vocabulary — a mount, a
container, a unit, a sensor prefix — is not checked against what exists now,
because waiting for something to *appear* is a legitimate thing to ask for.
A rule naming something that never appears measures nothing and so never
fires, which with `--watch` is an exit 0 after the timeout.

`kind = "cgroup"` measures a container or unit against *its own* limit, which
the host's gauges cannot see: a container at 98% of a 512 MB limit is about to
be OOM-killed on a machine reporting 30% memory used. `target` names a
container id or a unit, and an empty target watches whichever group is closest
to its limit.

`kind = "fillin"` answers the disk question a percentage cannot ask. 95% of a
4 TB array is 200 GB of headroom and days of warning; 95% of a 20 GB root is
twenty minutes. Time to full is the same number on both:

```toml
[[alert]]
name = "var-filling"
kind = "fillin"
target = "/var"             # empty means whichever mount fills first
threshold = 10800           # three hours...
below = true                # ...and *less* is the alarming direction
```

The same figure appears in the disks panel — `/var  18.1 GiB / 20.0 GiB  full
in 02:41:00` — for any mount that will fill within a week, so it is there
before anyone writes a rule. A filesystem that is not filling has no "when"
and reports nothing rather than a very large number. From a shell:

```sh
crabmon --watch-rule 'fillin:/var<3h' --watch-timeout 0 && echo 'act now'
```

`kind = "kernel"` is the other rule nothing else could express. Every other
kind measures a level, and "a process was OOM-killed twenty minutes ago"
leaves no level behind to measure — memory is back to normal by the time anyone looks,
which is exactly why the kill went unexplained:

```toml
[[alert]]
name = "something-was-oom-killed"
kind = "kernel"
target = "oom"              # or segfault, io-error, oops, hung-task, lockup,
                            # machine-check, link-down; empty means any
threshold = 1               # at least one in the kernel's recent events
command = "page-oncall 'the OOM killer has been busy'"
```

On a host where `/dev/kmsg` needs root the rule reports *nothing* rather than
zero, so it neither fires nor claims the machine is healthy.

### One alert per disk

A rule with no `target` watches the worst of what it covers. That is one page
for one kind of trouble, and it says nothing when a second disk fills while
the first is still full. `each = true` keeps them apart:

```toml
[[alert]]
name = "disk-full"
kind = "disk"
threshold = 90
each = true                 # /home and /var fire and recover on their own
severity = "critical"
repeat_secs = 14400         # remind every four hours until it is dealt with
```

Every subject has its own hold time, hysteresis and messages, which name it:
`disk-full: /var 93.0% ≥ 90.0%`. One that disappears, such as an unmounted disk
or a stopped container, is resolved as gone. It works for `disk`, `fillin`,
`deleted`, `temp`, `gpu`, `io`, `net`, `fd`, `cgroup`, `throttle`, `oomkill`,
`storage`, `unit`, `battery`, `numa`, `mount`, `limits`, `listen`, `pidlimit`,
`hardware`, `timer`, `custom`, `probe`, `latency`, `cert`, and `trend` with a `query`; any other kind
has one thing to measure, and crabmon refuses to start. At most 100 subjects of
one rule are kept apart at once, and going over that is said. The exported
series of these rules, and only these, carry a `target` label.

A silence can name one of them: `S`, then `2h disk-full:/var`, or
`rules = ["disk-full:/var"]` in `[[silence]]`.

`severity` decides the colour in the interface, what sorts first, and which
`[[notify]]` targets hear about it. A reminder runs `command` again with
`CRABMON_REMINDER` set, and never comes during a silence.

### What a hook is told

A hook is run as `sh -c <command>` with the context in its environment, so one
script serves every rule instead of each rule carrying its own message:

| Variable | |
| --- | --- |
| `CRABMON_RULE` | the rule's name |
| `CRABMON_KIND` | `cpu`, `trend`, `kernel`… |
| `CRABMON_STATE` | `firing` or `cleared` |
| `CRABMON_VALUE` | what was measured |
| `CRABMON_THRESHOLD` | what it was compared against |
| `CRABMON_MESSAGE` | the line the status bar shows |
| `CRABMON_HOST` | the fleet target, or this machine's name |
| `CRABMON_AT` | the sample's Unix time |
| `CRABMON_DUMP` | the flight recording this firing opened, if any |
| `CRABMON_SUMMARY` | the readable summary beside it |
| `CRABMON_DETAIL` | for a `unit` rule, the failing unit's last journal lines |
| `CRABMON_SEVERITY` | `info`, `warning` or `critical` |
| `CRABMON_SUBJECT` | for an `each` rule, which mount, container or process |
| `CRABMON_REMINDER` | for a reminder, how many seconds it has been firing |

Every one is always set, empty where it does not apply, so a hook written with
`set -u` does not have to guess which exist.

A hook is not waited on, but it is not left running for ever either: one still
going after 60 seconds — a `curl` with no timeout against an endpoint that
never answers — is killed along with everything it started, and the status
line and the `!` popup (or stderr, headless) say so. A hook that genuinely needs longer has to
detach itself.

```toml
[[alert]]
name = "cpu-saturated"
kind = "cpu"
threshold = 90.0
command = "page-oncall"
command_clear = "page-oncall"
```

```sh
#!/bin/sh
# page-oncall — the same script for every rule.
set -eu
case "$CRABMON_STATE" in
  firing)  text="🔥 $CRABMON_HOST: $CRABMON_MESSAGE" ;;
  cleared) text="✅ $CRABMON_HOST: $CRABMON_MESSAGE" ;;
esac
[ -n "$CRABMON_SUMMARY" ] && text="$text (evidence: $CRABMON_SUMMARY)"
curl -sS -X POST -d "$text" "$WEBHOOK"
```

`!` lists the rules, which are firing, and a log of every transition — an alert
that fires at 03:12 and clears at 03:14 says both — followed by the last fifty
things delivering them said: a notification that failed and why, a hook killed
for running too long, a flight recording written. Those also flash on the
status line, ahead of the ALERT banner, which otherwise owns the line for as
long as the alert holds (or, when every firing rule is silenced, the quieter
list of silenced rules).

### Silencing

A deploy that crash-loops a service for ten minutes on purpose should page
nobody, and one that leaves it broken should page the moment it is over. A
silence does exactly that: the rule is still evaluated, drawn and recorded —
the flight recorder keeps its evidence — but its hooks and notifications are
held back, and the summary written beside a flight dump says nobody was
paged, and why. When the silence ends, crabmon catches up: a rule still firing
pages then, one that fired and recovered unseen says nothing, and one that
had paged before the silence and recovered during it says it recovered.

`S` (in the interface, or in the `!` popup) silences for a while: `1h` every
rule, `30m cpu-saturated` one rule; `off` lifts every silence set with `S`
(the config's windows stay), and `off cpu-saturated` lifts one set on that
rule — an every-rule silence still covers it. A silence covers every host of
a fleet. The
status line keeps the red banner for rules paging somebody and lists the
silenced ones after it, quietly; the `!` popup marks them `MUTED`, and their
transitions `·m`; the fleet's ALERT column stops counting them.

Scheduled maintenance goes in the config, in UTC like every time crabmon
writes, and applies headlessly too:

```toml
[[silence]]
comment = "nightly backup"  # said wherever the silence is
rules = ["disk-busy"]       # empty means every rule
hosts = ["db-1"]            # fleet target or hostname; empty means every host
daily = "02:00-03:30"       # every day, UTC; may cross midnight

[[silence]]
comment = "kernel upgrade"
start = "2026-11-20T02:00Z" # a one-off window, UTC
end = "2026-11-20T04:00Z"
```

A window that could never open — a typo in a time, an end before its start,
both `daily` and `start` — stops crabmon at start and fails `--doctor`, and a
reload with `Ctrl-R` keeps the old ones, rather than letting the pager go off in the middle of the
maintenance it was written for.

### Notifications without a script

That script is what nearly everybody writes, so crabmon has it built in.
Each `[[notify]]` posts every transition — of every rule, with or without a
`command`, and outside a silence (see Silencing) — to one destination:

```toml
[[notify]]
name = "ops-chat"
kind = "slack"             # webhook | slack | discord | ntfy
url = "https://hooks.slack.com/services/T000/B000/XXXX"

[[notify]]
name = "phone"
kind = "ntfy"
url = "https://ntfy.sh/my-servers"
token = ""                 # sent as Authorization: Bearer, when set
rules = ["disk-fill", "something-was-oom-killed"]   # empty means every rule
cleared = false            # firings only; true (the default) adds recoveries
min_severity = "critical"  # rules of at least this severity; default "info", all
group_secs = 30            # collect for this long and send one message; default 0
```

With `group_secs`, a host in trouble sends one message listing everything that
fired and recovered in that time, instead of fifteen. Nothing is left out: what
does not fit goes in a second message. A grouped `webhook` body has
`"state": "group"` and the usual objects in an `alerts` array.

`slack` and `discord` post `[FIRING] web-1: cpu-saturated 93% ≥ 90%` as a
chat message, which Mattermost and Rocket.Chat's Slack-compatible hooks take
too. `ntfy` sends the message with a title, a priority (high when firing) and
a tag. `webhook` posts JSON carrying everything a hook is told — `rule`,
`kind`, `state`, `value`, `threshold`, `message`, `host`, `at`, `dump`,
`summary`, `detail`, `severity`, `subject`, `reminder` — for anything else to
route. A `unit` rule's firing
carries the failing unit's last journal lines as `detail`: a code block
under the chat message, the body's second paragraph for ntfy.

The post is made by `curl`, which has to be installed. Nothing about it is on
a command line: the URL — which for Slack and Discord *is* the credential —
the token and the body reach `curl` on its standard input, so `ps` shows
`curl --config -` and nothing more. A post that fails is tried again after 5
and then 30 seconds. If it still has not arrived that is said, with why — `timed out`,
`could not connect`, `the server answered with an HTTP error` — on the status
line and in the `!` popup (or on stderr, headless), and one still waiting
after 15 seconds is given up. A target with an unknown `kind` or a URL that is not `http(s)://` stops
crabmon at start, naming the target, rather than failing at the alert it was
for. Notifications run wherever rules do — the interface, `--serve --alerts`
and `--stream --alerts` — and not while replaying a recording.

## Your own metrics and probes

crabmon knows about the machine and not about what it is for. A `[[metric]]` is
a command that prints a number; a `[[probe]]` is a service that should answer.

```toml
[[metric]]
name = "queue_depth"
command = "redis-cli llen jobs"
unit = "jobs"

[[probe]]
name = "api"
url = "https://api.example.com/health"

[[alert]]
name = "queue-backed-up"
kind = "custom"
target = "queue_depth"
threshold = 1000

[[alert]]
name = "api-down"
kind = "probe"
target = "api"
threshold = 1
below = true

[[alert]]
name = "certificate"
kind = "cert"               # days left, of every https probe
threshold = 14
below = true
```

**Metrics.** The command runs through `sh -c` and prints one number, or lines of
`name value`, `name=value` or `name: value`. A rule names one of several as
`queue_depth/high`; `queue_depth` alone is the highest of them, or with `below`
the lowest. Anything else it prints is an error, shown as such: a command that
fails, hangs or prints nonsense is *unavailable*, with the last line of its
standard error, and never a zero. Rules on it wait, neither firing nor
recovering.

Each command has its own thread, so a slow one delays neither a sample nor the
others. One run may take `timeout_secs` (10, at most 300) and print 64 KiB; at
the end of it everything it started is killed. What cannot be killed, such as a
program waiting on a dead file server, is said to be so, and the command is not
started again until it has gone. 32 values are kept of each, and
there can be 32 commands. A daemon it should leave behind has no place here.

**Probes.** `tcp` connects and hangs up. The kernel accepts connections for a
program that hangs, so for services that speak first (SSH, SMTP, MySQL) add
`greets = true` to wait for the first byte. `url` is fetched by `curl`, which has
to be installed, without following redirects; looking a name up has the system
resolver's time limits and not `timeout_secs`, for `tcp`; `status` says which answer is
right, for one that should be a 401. What can come of it:

| Outcome | Meaning |
| --- | --- |
| up | It answered as it should |
| connection refused | Nothing is listening |
| no answer | It took the connection and then said nothing in time |
| unreachable | No such host, no route, or no reply at all |
| bad status | It answered with another status |
| failed | It hung up, or its certificate does not verify |

`probe` rules see 1 for up and 0 for the rest, `latency` milliseconds to the
first byte (to the connection, for `tcp`), and `cert` days until the
certificate runs out, also for one that has. Certificates need curl 7.88 or
later. Going down and coming back are events.

**What leaves the machine.** Commands and addresses stay in the config. A
snapshot, and so a recording, the exporter or another crabmon watching this one,
gets the names, numbers and reasons. An address reaches `curl` on its standard
input, not its command line, and passwords in what a command complains about
are hidden. Nothing in a recording or from another host is ever run: over
`--remote` the far end runs what its own config says. The config decides what
runs, as whoever runs crabmon; crabmon keeps the file's permissions when it
saves it, and makes a new one private. Every crabmon on the machine that samples it runs
them, so three people watching a host over `--remote` are three more of each. For a crabmon run as root the config should be
writable by root only.

`--doctor` runs each once and says what came of it. The exporter has
`crabmon_custom{name,value}`, `crabmon_custom_available{name}`,
`crabmon_probe_up{probe}`, `crabmon_probe_latency_seconds`,
`crabmon_probe_http_status` and
`crabmon_probe_certificate_expiry_timestamp_seconds`. A change to these tables
takes effect at the next start, not at a reload.

## Asking what this host can measure

```sh
crabmon --doctor
```

crabmon never reports zero for something it could not read: an unreadable fd
table is unknown rather than none, a root-only `/dev/kmsg` says so rather than
showing an empty list, and a rule with nothing to measure is skipped rather
than firing. That is the right behaviour, and it leaves one question the
interface cannot answer — *is that nothing, or something I am not allowed to
see?* `--doctor` asks all of them at once:

```text
+ platform       linux on x86_64
~ privileges     running as uid 1000; other users' processes report less
+ pressure       /proc/pressure is readable
+ kernel-events  /dev/kmsg is readable; OOM kills, segfaults and IO errors are reported
~ package-power  RAPL counters exist but are not readable; package watts are omitted
                 → root-only on most kernels since CVE-2020-8694; run as root to read them
```

`+` works, `~` works but reports less here, `-` reports nothing at all, and a
`→` line is what to do about it.

It is a check as well as a report. It exits **1** when something the config
actually asks for cannot work on this host, and **0** otherwise — so it
belongs in a deploy, not only in a terminal:

```sh
crabmon --config ./crabmon.toml --doctor || exit 1
```

A missing GPU is not a failure; a `kind = "fd"` rule on a host whose fd tables
are unreadable is, because that rule will never fire and a rule that never
fires looks exactly like a quiet machine. The report is about the config
actually in force, so `--config` is honoured. `--format json` emits the same
thing for something other than a person.

## Platform notes

- Sending signals and renice are **Unix-only**; systemd unit detection, the
  unit popup and `kind = "unit"` are **Linux-only**.
- Process control acts on a local PID, so it is refused outright under
  `--remote` and `--replay`: the PIDs on screen belong to another machine or
  another time, and a local process holding the same number is a different
  program. The detail pane's sockets, open files, listening ports and kernel
  wait say "not on this host" there for the same reason.
- CPU affinity, IO priority (`ioprio_set`), per-disk IO rates and saturation (`/proc/diskstats`), GPU
  statistics (`/sys/class/drm`), cgroup limits and the file-descriptor count
  (`/proc/<pid>/fd`, `/proc/<pid>/limits`) are **Linux-only**. Those panels and
  columns are simply absent elsewhere, and `fd>` filters and `kind = "fd"`
  alerts have nothing to measure.
- Per-process disk IO needs permission to read `/proc/<pid>/io`, so other
  users' processes read as zero unless crabmon runs as root. Their fd tables
  are unreadable for the same reason, and report as *unknown* rather than zero.
- PSI needs Linux 4.20+ with `CONFIG_PSI=y`; the panel is hidden otherwise.
- CPU package power needs readable RAPL counters, which are root-only on most
  kernels since CVE-2020-8694. Battery figures need no privileges.
- On FreeBSD (tested on 15.0), the core dashboard works: CPU with its clock and
  model, memory with buffers and reclaimable cache, per-disk IO (from
  `iostat -x -I`'s cumulative counters, differenced into the same interval rates
  as Linux), network, the process table and tree, a process's listening ports,
  sockets, open files and environment (from `sockstat` and `procstat`), alerts,
  recording, `--serve`, `--remote` and the fleet. What has no FreeBSD source is
  absent: thread counts, cgroups and systemd units, kernel events, pressure
  stall, GPU, sensors, batteries, per-process swap and network, and descriptor
  counts, and `--doctor` says so.
- `--serve --remote` exports a fleet with a `host` label on every series;
  `--stream`, `--feed` and `--profile` sample the host they run on and refuse
  `--remote` rather than quietly reporting the wrong machine.
- `--remote` needs crabmon installed on the far end and non-interactive SSH
  (`BatchMode=yes`). It holds one session open and reads a stream of frames,
  falling back to `--stream`, and then to a process per sample, on a far end
  that predates each; a
  fetch that does not answer within 15 s is killed rather than left to hang.
  It applies to the TUI, to `--serve`, which exports a fleet, and to `--once`,
  `--watch`, `--doctor` and `--events`.
- Temperature sensors depend on the OS exposing them; if none are available the
  panel says so.
- Alert rules are evaluated in the TUI and, with `--alerts`, under `--serve`
  and `--stream` as well; `--watch` is a rule by construction. `--once` and
  `--diff` take a single sample, so a hold time has nothing to hold against
  and they never fire one.

## Freshness, alert hysteresis and credential redaction

Fleet exporters publish `crabmon_sample_age_seconds{host="..."}` using the
collector's monotonic clock, so remote clock skew cannot change sample age.
It is omitted until the first frame arrives. `crabmon_sample_stale{host="..."}`
is 1 while connecting, after an error, or after no new frame for the larger
of five seconds and three refresh intervals. It returns to 0 on a new frame.

Set `hysteresis = 5.0` on an `[[alert]]` to give recovery a margin in the
measurement's own unit. An above rule with `threshold = 90` fires at 90 and
recovers strictly below 85; a below rule with threshold 10 recovers at 15.
The default is 0; values must be finite and nonnegative. The margin applies
after firing; `for_secs` still measures
continuous time beyond the original threshold. Hooks run once per announced
transition — inside a silence, not at all until it ends (see Silencing).

`[export] redact_commands = true` and `[record] redact_commands = true` are
the defaults. They hide common credential arguments (`--password`, `--token`,
API/access keys and secret assignments), bearer tokens and URL credentials.
Redaction happens before recording truncation and covers JSON/CSV/text exports,
stream output, plain and rotating recordings, and flight dumps and summaries.
Local live data and filters keep the original command; remote views receive
the remote host's exported, possibly redacted command. Unquoted credential
values conservatively hide the remainder of the command because joined argv
cannot distinguish spaces inside a secret from argument boundaries. Set either
setting to `false` to retain raw commands for that output. Positional secrets
and unrecognized credential names still require `[record] omit_paths = true`
or care before sharing exports; this is not a general secret scanner.

Journal lines are redacted where they are read — on the unit's own machine,
before they reach a snapshot — so they travel into `--remote`, recordings,
incident summaries, `unit` notifications and the `u` popup already
redacted. The rules are narrower than for command lines, because a journal
line is the reason a unit is down: only a *value* goes, the one after a
credential-looking `key=`, `key:` or `"key": ` (up to the next space, comma,
semicolon or `&`), the credential after an `Authorization:` header's scheme,
a bearer token, and a URL's user and password. `password=hunter2 rejected`
becomes `password=[REDACTED] rejected`, while `failed to read token file
/etc/api.key` keeps every word. A secret logged with no key in front of it
is not recognisable and is not hidden. `[units] redact_logs = false` carries
the lines as they are.

## Development

For opt-in end-to-end checks over real SSH, build the release binary and run
`python3 scripts/e2e-ssh.py --target user@host --binary target/release/crabmon`.
On a disposable test server with root access, add `--units` to check systemd
failures, journal routing and redaction, crash loops and recovery. This starts
transient units, including one that deliberately exceeds its own 30 MiB memory
limit. The harness stops and resets its units afterwards. Journal entries remain.
The harness requires Linux on both ends, Python 3, noninteractive SSH access,
and a release binary compatible with the remote architecture and libc. It
uploads into a private remote `/tmp` directory, starts temporary workloads,
checks exports, changing FD limits, independent FD and PSS scans, SMART fixtures,
hysteresis hooks, recording/rotation/flight evidence, then
checks collector sample age, stalls, failures and recovery. It cleans up its
test processes and files; it does not install a system binary. `--features`
adds the kernel-wait detail pane (blocked, stopped, zombie, kernel thread and
an unprivileged view), interrupts, conntrack in a fresh network namespace,
`--report` on good, hostile, truncated and long recordings, the new
`--doctor` checks, thread rows appearing only once `H` is pressed, and, as
root, exits counted exactly (failures, parents, a threaded process counted
once, the `X` popup, and the reason given to an unprivileged user); it needs
tmux on the target.

To see what a sample costs on a host, run `scripts/cost-probe.sh BINARY
[SAMPLES] [REFRESH_MS]` there as root: it prints system calls by kind, process
spawns, CPU time per sample and frame size as one JSON object, measured over a
steady window after start-up, so two builds can be compared by running it
twice. `MODE=tui` measures the interactive interface instead of `--stream`.

```sh
make test         # unit, behaviour, rendering, CLI and doc tests
make test-unit    # the in-crate unit tests alone
make e2e          # the end-to-end suite, toolchain and all, in containers
make e2e-local    # the same tests, using the toolchain on this machine
make lint         # clippy, warnings denied
make fmt          # reformat the tree
make ci           # everything CI enforces: fmt-check, lint, test
make clean        # cargo clean, plus ./bin and ./dist
```

Every target is one line of [`scripts/build.sh`](scripts/build.sh), which takes
the same commands and needs no make:

```sh
./scripts/build.sh test
./scripts/build.sh help
```

`make dist` builds a release tarball — the binary, the man page, the
completions and the prose (`README.md`, `docs/CHANGELOG.md`, `docs/DESIGN.md`,
`LICENSE`) — for the platforms the Debian package does not cover. `make
install` places the first three under `PREFIX`; the documentation has no agreed
home there, so it is left in the tarball.

The application logic lives in a library crate with the binary as a thin shell,
so the whole program is testable headlessly:

- `tests/app_behaviour.rs` drives the input handling against a fixture metric
  source.
- `tests/render.rs` renders the real panels onto a `TestBackend` and asserts on
  the resulting screen.
- `tests/cli.rs` exercises the built binary, including `--once` output.
- `tests/proc_control.rs` checks that renice, affinity and signals actually take
  effect, against real spawned processes.
- `tests/docs.rs` checks that this README, the man page and the shell
  completions still describe what the code does.
- `tests/build_script.rs` checks that the `Makefile` and `scripts/build.sh`
  still agree on what each command does.
- `tests/e2e_docker.rs` builds the binary into a container and runs it there,
  so that "pid 1 is reported", "a process that starts between two samples
  shows up as started" and "a process that `exec`s is reported as what it
  became" are assertions about a known machine rather than about whatever the
  developer's own `/proc` happens to hold. Each container gets an empty network
  namespace, a read-only image and a tmpfs for scratch, and the base images are
  pinned by digest — so a run cannot reach the network, see the host, or find
  anything an earlier test left behind. Two of the tests assert that sandbox
  rather than assuming it. It is opt-in, because it costs minutes on a cold
  cache: `make e2e`, or `CRABMON_E2E=1 cargo test --test e2e_docker`. Without
  that it skips itself and passes, so `cargo test` on a machine with no Docker
  stays green.

  `make e2e` needs **Docker and nothing else, not even Rust**. The harness is
  itself a `cargo test` suite, so a toolchain has to exist somewhere; this one
  comes from a container as well, with the checkout mounted read-only and
  cargo's output on named volumes, so a run leaves nothing behind in your tree.
  It does hand that container the host's Docker socket, which is
  root-equivalent access to the machine — the usual arrangement for a build
  agent, and the reason the other target exists.

  `make e2e-local` runs the same tests with the toolchain already on this
  machine: no runner container, nothing handed the socket, and the output in
  the ordinary `target/`. It is the faster one to iterate in. Both need a
  Docker daemon, because containers are what they test against.

See [docs/DESIGN.md](docs/DESIGN.md).

## Changelog

See [docs/CHANGELOG.md](docs/CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
