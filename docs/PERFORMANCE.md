# Resource review and implementation plan

Reviewed against `36451e3` on Linux. The review followed live sampling, remote streams, fleet scrapes, watch mode, exports and recordings. The main recurring costs are per-task kernel reads, copying process tables and running external collectors. The highest-impact failure was in the handoff between a remote worker and its scraper.

## Findings addressed

| Priority | Finding | Change and observable effect |
| --- | --- | --- |
| High | A free-running worker queued an entire snapshot every interval until a scrape. At one sample per second an hour without scrapes could queue 3,600 snapshots per host. | `sampler.rs` keeps one pending update per worker. Replacements preserve the longest measurement gap and the latest 1,024 pending notes. Cached deliveries do not advance the measurement clock. |
| High | A second drain between reading a snapshot and inspecting its ID could mark an unseen measurement as processed. | `main.rs` borrows one view of the frame, ID, arrival, reachability and gap for the whole scrape. This also avoids copying the table on every scrape. |
| High | Recovery after a failed `ss` call divided several intervals of traffic by one interval. PID reuse could inherit disk counters or leave a stale cgroup visible to a later lookup. | Network rates include missed time. Disk baselines check the reported start time. Failed cgroup refreshes evict the previous entry. Start times for these caches have second precision, so same-second reuse remains a limitation. Linux control checks still use ticks. |
| Medium | Each Linux task had a separate name lookup and periodic priority syscall. Device lists refreshed twice on relist ticks. | The post-refresh stat read now supplies comm, nice, start ticks, faults and IO delay. The pre-refresh tick check remains independent. Lists refresh once per tick. |
| Medium | Runtime discovery read unrelated Docker configs and queried every socket even after all names were known. | Only live IDs enter the cache. Docker, Podman and Kubernetes files take precedence over socket responses. Each remaining runtime gets at most one bulk list request per scan, and the first complete result ends the scan. |
| Medium | Recordings cloned and redacted entire tables before trimming. The flight ring retained capacity for discarded rows. | Rank references, select the top rows, then copy and redact those rows before shortening command text. Plain and rotating outputs with identical limits share one serialized line. Prometheus also sorts only its selected prefix. |
| Medium | Watch, export and process churn tracking created transient copies per sample. | Watch filters its owned frame after recording. Stream and one-shot output redact in place. Interactive exports copy only selected rows. Churn tracking builds one current PID map and resolves only the top parents. |

## Evidence

Paired debug runs of `crabmon --once --format json` on the same live Linux machine gave the following syscall counts. Each run includes startup and sampling. Process populations varied slightly.

| Operation | Baseline | Updated |
| --- | ---: | ---: |
| Opens of numeric PID comm files | 3,735 | 0 |
| getpriority calls | 1,884 | 3 |
| Opens of numeric PID stat files | 7,461 | 7,476 |

These counts establish which calls disappeared. They do not measure CPU, wall time or peak memory. The priority fallback remains available when the stat field cannot be read. To reproduce on a development host, run under the same account and workload for both builds.

```sh
cargo build --locked
strace -f -qq -e trace=openat,getpriority target/debug/crabmon --once --format json 2>&1 >/dev/null |
  awk '/getpriority\(/{n++} /\/proc\/[0-9]+\/comm"/{c++} /\/proc\/[0-9]+\/stat"/{s++} END{print "comm",c+0,"priority",n+0,"stat",s+0}'
```

The ordinary test suite includes mock runtime sockets, a 1,027-delivery coalescing test, counter recovery, recording redaction and local fleet tests. Docker end-to-end tests require a separate `make e2e` run. No production fleet or cross-platform measurements were made.

## Where batching helps

- `procnet.rs` already runs a single `ss` for the table. `units.rs` already queries all services together per system or user manager. Namespace counters are read per namespace. Keep these boundaries.
- `remote.rs` normally reuses a streaming SSH session per host. The SSH reader already has a bounded channel. The queue fixed here was downstream of that reader.
- Journal tails are limited to five affected units and twelve lines each. A single global line limit could let one noisy unit hide all others. Preserve the per-unit guarantee when batching.
- Per-task PSS, descriptor listings and scheduler wait data come from separate kernel files. A lower sampling cadence can reduce this work. Using an old value as a new measurement would distort alerts.

## Tier 1 implemented

### Repeatable Linux benchmarks

Run `cargo run --release --locked --example resource_bench` to emit CSV. To isolate one case, append `-- fleet20 10000`. Each case runs in a new process. Fixtures cycle through 1, 2, 4 and 9 threads per process with command paths of 256 or 2,048 bytes. CPU time uses the process clock across threads. Peak RSS uses Linux VmHWM and includes fixture storage. p95 is elapsed time for one operation after three warm-up iterations. The timed path excludes live collection, network round trips and durable disk writes.

| Workload at 10,000 tasks per host | CPU ms per operation | p95 ms | Peak RSS KiB |
| --- | ---: | ---: | ---: |
| Full JSON export with redaction | 18.999 | 20.092 | 39,012 |
| Record top 100 to /dev/null | 0.259 | 0.280 | 17,448 |
| Render and merge 20 distinct host inventories | 2.134 | 2.351 | 248,180 |
| Worker without scrapes, 2 ms target cadence | 3.116 | 4.780 | 63,980 |

[All 12 measurements](resource-benchmark.csv) are a single local baseline. Compare repeated runs on the same host and build profile before drawing performance conclusions. The fleet benchmark retains 20 independent inventories and renders 20 process series per host for each process metric.

The stalled case observes 24 warm-up deliveries and 100 further producer intervals before polling the worker. Its p95 includes pacing. It compares median RSS across the first and second halves of the measurement window and fails above 4 MiB growth. Observed growth was 4, 8 and 4 KiB at 100, 1,000 and 10,000 tasks. This short check catches a reintroduced queue of full snapshots. A long-running soak test would detect smaller leaks.

### Frame budget

A live inventory of 2,075 tasks measured 1,956,031 bytes as exported and approximately 1,559,380 bytes when compacted. The default 32 MiB leaves room for larger inventories. Set top-level `max_frame_bytes` between 1 and 1,073,741,824. The limit applies per serialized frame before decoding. It excludes a final LF or CRLF. Decoded objects, file indexes and buffered frames consume additional memory.

SSH streams, replay, timeline and diff drain oversized JSON Lines records through the newline. The next valid record remains readable. One-shot SSH and pretty JSON inputs have one budget for the entire response. SSH stderr retains an 8 KiB prefix and drains the rest. A rejected recording line is counted at open. The timeline uses the same offsets after skips.

### Diagnostics

`--doctor --format json` reports process-local probe timings, last success and loss counts. Use `--doctor --replay FILE` to inspect recording limits without starting playback. A fresh doctor process has no historical state from another running exporter.

Enable `[serve] collector_metrics = true` for runtime counters. Local timings cover refresh, processes, optional process network, TCP, groups, interfaces, disks, sensors, GPU and the complete snapshot. Process timing includes process network. Per-device timings cover reading the current data and exclude any independent worker's background poll. The remote scope times a worker poll, including retrieval of cached data. Cached polls never advance the last successful measurement. Superseded measurements and rejected oversized frames count as skips. Repeated copies of the same frame do not. The note counter covers local inbox overflow or remote pending-note overflow.

## Tier 2 implemented

4. **Independent process scans.** Enable `fds` or `pss` as usual. Their respective
   `[procs]` intervals default to zero, preserving per-sample collection. Linux
   caches readings by PID and start ticks. A missing identity cannot reuse a
   reading. Scan ages in JSON and optional collector metrics describe the sweep,
   not success for an individual PID. Rates still use actual elapsed time.
   Cached alert inputs preserve state until a fresh observation. Align intervals
   for rules requiring both gauges.
5. **Journal batches.** The watcher groups changed units by manager. With two
   system units and two user units the mock collector makes two calls on the
   first pass and zero on the unchanged pass. Each manager gets a two-second
   budget including retries. Each invocation accepts up to 1 MiB of payload.
   A saturated batch retries only incomplete tails. A failed batch can require
   individual reads for all units within the remaining budget.
6. **Shared snapshots.** Remote last-good storage, sampler, fleet and UI share
   read-only frames. Mutating a shared frame copies it first. In the
   [release benchmark](resource-benchmark-tier2.csv), three deep copies of a
   10,000-task frame took 5.20 ms of CPU per iteration versus 0.000061 ms for
   three shared handles. This isolates copying and excludes transport, parsing,
   rendering and copy-on-write edits.

### Linux file opens per minute

Two concurrent release `--stream` runs used `refresh_ms = 3000`, units disabled,
and both scans enabled. Counts come from `strace -f -e trace=openat` over 60
seconds, matching numeric PID paths. Process counts can change during a run.

| Path under /proc/PID | Every sample | fds_interval_ms = 10000, pss_interval_ms = 15000 | Reduction |
| --- | ---: | ---: | ---: |
| smaps_rollup | 9,735 | 2,146 | 78% |
| fd | 33,807 | 9,359 | 72% |
| stat (control) | 72,979 | 72,947 | < 0.1% |

These are open attempts, including failures. A deadline falls on the next
sample, so actual spacing can exceed the configured minimum.

## Cost of a sample

Measured with `scripts/cost-gate.py` on a 20-thread desktop with about 2,000
tasks, default settings, release builds side by side. Each row compares two
builds in one run; the machine's own load differs between rows.

| Compared | CPU per sample | System calls | Frame |
| --- | --- | --- | --- |
| Tier 1 against Tier 0 | 85.5 → 86.1 ms (+0.7%) | 67,656 → 67,611 | 2.04 → 2.04 MB |
| Tier 4 against Tier 2 | 92.5 → 92.5 ms (0.0%) | 68,445 → 68,389 | 2.05 → 2.05 MB |
| Tier 5, nothing of it configured, against Tier 4 | 84.3 → 84.9 ms (+0.7%) | 62,926 → 62,951 | 1.86 → 1.86 MB |

Tier 2 against Tier 1 was within budget too: CPU −9%, system calls −1%.
`[procs] gpu`, off by default, took 65.9 → 68.2 ms a sample on that machine, in one
30-second run of both.

A host in a fleet that nobody has opened sent 79 KB instead of 1,884 KB. Fifty
such hosts, replaying captured frames for 40 seconds, sent 330 MB instead of
1,978 MB, one of them open and the first frame of each in full.

## Next steps

They are part of the [roadmap](ROADMAP.md): of the three once listed here, the
compact fleet overview (4.2) and the recording index (3.2) are done, and the
resource budget view is step 5.5. To compare the
cost of two commits, run `make cost-gate BASE=<ref>`.
