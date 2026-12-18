#!/bin/sh
# Per-sample cost of `crabmon --stream`: syscalls, file opens, process
# spawns, CPU time and frame size, averaged over a fixed number of samples.
#
#   scripts/cost-probe.sh BINARY [SAMPLES] [REFRESH_MS]
#   MODE=tui scripts/cost-probe.sh BINARY [SAMPLES] [REFRESH_MS]
#
# MODE=stream (the default) measures `--stream`, which samples everything a
# remote viewer might ask for. MODE=tui measures the interactive interface
# with its default settings, in a private tmux session (needs tmux): what a
# person running `crabmon` costs. Frame size is only measured for a stream.
#
# Run on the host being measured, as the user crabmon will run as. Needs
# strace (and permission to attach to the process: root, or ptrace_scope 0). Prints one JSON object, so two binaries can be compared by diffing
# the output. Start-up is excluded: both figures are taken over a steady
# window of SAMPLES refreshes, after a few seconds of warm-up.
set -eu
bin=$1
samples=${2:-20}
refresh=${3:-1000}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

secs=$((samples * refresh / 1000))
hz=$(getconf CLK_TCK)
warmup=4
trace=openat,read,statx,newfstatat,readlinkat,getdents64,execve,clone,clone3,vfork,wait4

# Start it, let start-up pass, then measure a steady window: CPU from the
# process's own counters, syscalls by attaching strace to every thread it
# has (and, with -f, every helper it spawns). Start-up is a one-off and
# would otherwise dominate a short window.
if [ "${MODE:-stream}" = tui ]; then
  # The socket lives in the temporary directory, so the trap removes it
  # too: `kill-server` leaves the file behind.
  sock="$dir/tmux.sock"
  tmux -S "$sock" new-session -d -x 200 -y 50 "exec $bin --refresh $refresh --no-mouse"
  pid=$(tmux -S "$sock" list-panes -F '#{pane_pid}')
  stop() { tmux -S "$sock" kill-server 2>/dev/null || true; }
else
  "$bin" --stream --refresh "$refresh" > "$dir/frames" 2>/dev/null &
  pid=$!
  stop() { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null || true; }
fi
sleep "$warmup"
before=$(awk '{print $14 + $15}' "/proc/$pid/stat")
lines_before=$( [ -f "$dir/frames" ] && wc -l < "$dir/frames" || echo 0)
sleep "$secs"
ticks=$(( $(awk '{print $14 + $15}' "/proc/$pid/stat") - before ))
lines_after=$( [ -f "$dir/frames" ] && wc -l < "$dir/frames" || echo 0)
bytes=0
if [ "$lines_after" -gt "$lines_before" ]; then
  bytes=$(( $(tail -n +"$((lines_before + 1))" "$dir/frames" | head -n "$((lines_after - lines_before))" | wc -c) * samples / (lines_after - lines_before) ))
fi
tids=$(ls "/proc/$pid/task" | paste -sd, -)
# Counted as they happen rather than with `strace -c`, so the window can be
# divided by the samples actually taken in it: on a loaded host a 20-second
# window holds fewer than 20, and a cheaper build fits more of them in.
# Every build opens /proc/pressure/io exactly once per sample.
cat > "$dir/count.awk" <<'AWK'
{ sub(/^[0-9]+ +/, "") }
/^<\.\.\./ { next }
match($0, /^[a-z_0-9]+\(/) { n[substr($0, 1, RLENGTH - 1)]++ }
/"\/proc\/pressure\/io"/ { m++ }
END { for (k in n) print k, n[k]; print "@samples", m + 0 }
AWK
# The counter sits outside `timeout`, which signals its whole process group.
{ timeout -s INT "$secs" strace -f -qq -e trace="$trace" -p "$tids" -o /dev/fd/3 \
    3>&1 1>/dev/null 2>/dev/null || true; } | awk -f "$dir/count.awk" > "$dir/summary"
stop
sleep 1
[ -s "$dir/summary" ] || echo "cost-probe: strace could not attach; syscalls not counted (needs root or ptrace_scope 0)" >&2
cpu_samples=$samples
[ "${MODE:-stream}" = tui ] || cpu_samples=$((lines_after - lines_before))

python3 - "$dir/summary" "$cpu_samples" "$ticks" "$hz" "$bytes" "$samples" <<'EOF'
import json, sys
path, cpu_samples, ticks, hz, size, samples = sys.argv[1:]
calls, traced = {}, 0
for line in open(path):
    name, count = line.split()
    if name == "@samples":
        traced = int(count)
    else:
        calls[name] = int(count)
traced = max(traced, 1)
cpu_samples = max(int(cpu_samples), 1)
print(json.dumps({
    "traced_samples": traced,
    "syscalls_per_sample": {k: round(v / traced, 1) for k, v in sorted(calls.items())},
    "total_per_sample": round(sum(calls.values()) / traced, 1),
    "execve_per_sample": round(calls.get("execve", 0) / traced, 2),
    # For a stream, divided by the frames written in the window. The
    # interface's samples cannot be counted from outside, so there it
    # assumes the window held SAMPLES of them, which understates the cost
    # per sample on a host too loaded to keep up.
    "cpu_ms_per_sample": round(int(ticks) * 1000 / int(hz) / cpu_samples, 2),
    "frame_bytes_avg": int(int(size) / int(samples)),
}))
EOF
