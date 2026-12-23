#!/usr/bin/env python3
"""Fail if one crabmon build costs noticeably more per sample than another.

    scripts/cost-gate.py BASE CANDIDATE [--samples N] [--budget PERCENT]
                         [--syscall-budget PERCENT] [--rounds N]

Both builds stream side by side with default settings, so they see the same
machine doing the same things. Compared per sample: CPU time, system calls
and frame bytes. System calls have a tighter budget of their own, because
they barely vary between runs and one extra read per process is under 5% of
them. A figure over the budget is measured again, up to ROUNDS
times, and fails only if the median of all rounds is over: a build machine is
never quiet, and one burst of work elsewhere is not a regression.

Exits 0 within budget, 1 over it, 2 if it could not measure. System calls need
strace, and are left out with a warning without it. Linux only.
"""
import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

WARMUP = 3


def cpu_ns(pid):
    """CPU of every thread, plus helpers already reaped."""
    total = 0
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            with open(f"/proc/{pid}/task/{tid}/schedstat") as f:
                total += int(f.read().split()[0])
        except OSError:
            pass
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    ticks = int(fields[13]) + int(fields[14])
    return total + ticks * 1_000_000_000 // os.sysconf("SC_CLK_TCK")


class Stream:
    """One build streaming, with the length of each frame it has printed."""

    def __init__(self, cmd, env):
        # A process group of its own: `strace -o` blocks SIGTERM, so stopping
        # it means killing it and what it started together.
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, start_new_session=True
        )
        self.frames = []
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            self.frames.append(len(line))

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait()


def wait_for(streams, count, limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if all(len(s.frames) >= count for s in streams):
            return
        time.sleep(0.02)
    sys.exit("cost-gate: a build stopped producing frames")


def run_pair(bins, samples, home, traced):
    """Per-build figures from both running at once."""
    env = dict(os.environ, HOME=home, XDG_CONFIG_HOME=home, XDG_STATE_HOME=home)
    traces = [os.path.join(home, f"trace-{i}") for i in range(len(bins))]
    streams = []
    try:
        for binary, trace in zip(bins, traces):
            cmd = [binary, "--stream", "--refresh", "1000"]
            if traced:
                cmd = ["strace", "-f", "-qq", "-o", trace] + cmd
            streams.append(Stream(cmd, env))
        wait_for(streams, WARMUP, 30)
        first = [len(s.frames) for s in streams]
        cpu = [0 if traced else cpu_ns(s.proc.pid) for s in streams]
        wait_for(streams, WARMUP + samples, 30 + samples * 3)
        used = [0 if traced else cpu_ns(s.proc.pid) for s in streams]
        got = [s.frames[n:] for s, n in zip(streams, first)]
    finally:
        for s in streams:
            s.stop()
    if traced:
        return [{"syscalls": count_calls(t)} for t in traces]
    return [
        {"cpu_ms": (u - c) / len(g) / 1e6, "frame_bytes": sum(g) / len(g)}
        for u, c, g in zip(used, cpu, got)
    ]


def count_calls(path):
    """Mean calls between consecutive samples. Every build opens
    /proc/pressure/io exactly once in each."""
    per, n = [], None
    with open(path, errors="replace") as f:
        for line in f:
            if '"/proc/pressure/io"' in line:
                if n is not None:
                    per.append(n)
                n = 0
            elif n is not None and re.match(r"\d+ +[a-z_0-9]+\(", line):
                n += 1
    if len(per) <= WARMUP:
        sys.exit("cost-gate: no samples traced (needs /proc/pressure)")
    # A mean, because work done every fifth sample is still work.
    return statistics.mean(per[WARMUP - 1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--syscall-budget", type=float, default=2.0)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    for b in (args.base, args.candidate):
        if not os.access(b, os.X_OK):
            sys.exit(f"cost-gate: {b} is not an executable")
    bins = [os.path.abspath(args.base), os.path.abspath(args.candidate)]
    modes = [False]
    if shutil.which("strace"):
        modes.append(True)
    else:
        print("cost-gate: no strace; system calls not compared", file=sys.stderr)

    budget = {"cpu_ms": args.budget, "frame_bytes": args.budget, "syscalls": args.syscall_budget}
    seen, over = {}, []
    for round_no in range(args.rounds):
        for traced in modes:
            # Start order alternates, so whatever it is worth cancels out.
            order = [0, 1] if round_no % 2 == 0 else [1, 0]
            with tempfile.TemporaryDirectory() as home:
                got = run_pair([bins[i] for i in order], args.samples, home, traced)
            base, cand = got[order.index(0)], got[order.index(1)]
            for key in base:
                seen.setdefault(key, []).append((base[key], cand[key]))
        change = {
            k: statistics.median(100 * (c - b) / b for b, c in v if b > 0) for k, v in seen.items()
        }
        over = [k for k, v in change.items() if v > budget[k]]
        if not over:
            break
    report = {
        k: {
            "base": round(statistics.median(b for b, _ in v), 2),
            "candidate": round(statistics.median(c for _, c in v), 2),
            "change_percent": round(change[k], 2),
        }
        for k, v in seen.items()
    }
    print(json.dumps({"budget_percent": budget, "over": over, "per_sample": report}, indent=2))
    return 1 if over else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            sys.exit(2)
        raise
