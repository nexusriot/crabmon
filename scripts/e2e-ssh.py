#!/usr/bin/env python3
"""Opt-in real-host checks. Run with --target user@host and --binary path.
Only creates a private remote /tmp directory and temporary test processes.
SMART is checked through a stand-in smartctl in that directory, so it needs
neither root nor smartmontools; a real smartctl, where installed, is also run
read-only to check that a disk it cannot judge is never reported healthy.
--units additionally needs root on the target: it starts transient systemd
units (stopped and reset afterwards) to check failure and crash-loop
detection end to end.
"""
import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
import tempfile
import time
import urllib.request

REMOTE_TEST = r'''
import gzip, json, pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
binary = str(root / "crabmon")
marker = "crabmon-e2e-workload"
secret = "test-credential-e2e-7d96"
children = []
stream = None

def wait_for(check, message):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if check(): return
        time.sleep(.1)
    raise AssertionError(message)

def hooks():
    p = root / "hooks"
    return p.read_text().splitlines() if p.exists() else []

try:
    for _ in range(3):
        children.append(subprocess.Popen(["python3", "-c", "import time; time.sleep(120)", marker, "--password=" + secret]))
    cfg = root / "config.toml"
    cfg.write_text('refresh_ms=200\n[record]\ntop_n=0\nmax_cmd_len=2000\nflight=2\nflight_after=1\nflight_dir=' + json.dumps(str(root)) + '\nrotate_frames=2\nrotate_keep=2\nrotate_dir=' + json.dumps(str(root / "rotate")) + '\n[[alert]]\nname="workloads"\nkind="proc"\nquery="cmd:' + marker + '"\nthreshold=3\nhysteresis=2\ncommand=' + json.dumps('echo "$CRABMON_STATE" >> ' + str(root / "hooks")) + '\ncommand_clear=' + json.dumps('echo "$CRABMON_STATE" >> ' + str(root / "hooks")) + '\n')
    for fmt in ["json", "csv", "text"]:
        out = subprocess.check_output([binary, "--once", "--refresh", "200", "--filter", "cmd:" + marker + " !crabmon", "--format", fmt, "--config", str(cfg)], text=True)
        assert secret not in out, "credential leaked in " + fmt
        if fmt == "json":
            rows = json.loads(out)["procs"]
            assert len(rows) == 3 and all("[REDACTED]" in p["cmd"] for p in rows), "expected three redacted workload rows; got " + str(len(rows))
    raw = root / "raw.toml"
    raw.write_text('[export]\nredact_commands=false\n')
    out = subprocess.check_output([binary, "--once", "--refresh", "200", "--filter", "cmd:" + marker + " !crabmon", "--config", str(raw)], text=True)
    assert secret in out, "opt-out did not retain the raw command"
    with (root / "stdout.jsonl").open("w") as output, (root / "stderr.log").open("w") as errors:
        stream = subprocess.Popen([binary, "--stream", "--alerts", "--record", str(root / "record.jsonl"), "--config", str(cfg)], stdout=output, stderr=errors)
        wait_for(lambda: hooks() == ["firing"], "alert never fired")
        for child in children[:2]:
            child.terminate(); child.wait(timeout=5)
            time.sleep(.7)
            assert hooks() == ["firing"], "hysteresis cleared inside margin"
        children[-1].terminate(); children[-1].wait(timeout=5)
        wait_for(lambda: hooks() == ["firing", "cleared"], "recovery hook never ran")
        time.sleep(.5)
        stream.terminate(); stream.wait(timeout=5); stream = None
    files = list(root.glob("*.jsonl")) + list((root / "rotate").glob("*.jsonl.gz")) + list(root.glob("*.jsonl.gz")) + list(root.glob("*.md"))
    assert len(files) >= 5, "recording/rotation/flight evidence missing"
    for path in files:
        text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
        assert secret not in text, "credential leaked to " + path.name
    frames = [json.loads(line) for line in (root / "record.jsonl").read_text().splitlines()]
    assert any(p["pid"] in [c.pid for c in children] and "[REDACTED]" in p["cmd"] for frame in frames for p in frame["procs"])
    # A private wrapper lets the collector exercise failures without disrupting SSH.
    cfg = root / "sample.toml"
    cfg.write_text("[units]\nenabled=false\n")
    wrapper = root / "sample.sh"
    wrapper.write_text('#!/bin/sh\n[ ! -e ' + str(root / "failed") + ' ] || exit 1\nif [ -e ' + str(root / "stalled") + ' ]; then sleep 7; fi\nexec ' + binary + ' --once --refresh 200 --config ' + str(cfg) + '\n')
    print(json.dumps({"remote": "passed", "checks": ["exports", "redaction-opt-out", "hysteresis-hooks", "stream", "recording", "rotation", "flight-evidence"]}))
finally:
    if stream is not None:
        stream.terminate(); stream.wait(timeout=5)
    for child in children:
        if child.poll() is None:
            child.terminate(); child.wait(timeout=5)
'''


SCAN_TEST = r'''
import json, os, pathlib, resource, subprocess, sys
root = pathlib.Path(sys.argv[1])
binary = str(root / "crabmon")
cfg = root / "scan.toml"
cfg.write_text("refresh_ms=200\n[units]\nenabled=false\n[procs]\nfds=true\npss=true\nfds_interval_ms=800\npss_interval_ms=1600\n")
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
initial = min(512, hard) if hard != resource.RLIM_INFINITY else 512
resource.setrlimit(resource.RLIMIT_NOFILE, (initial, hard))
stream = subprocess.Popen([binary, "--stream", "--config", str(cfg)], stdout=subprocess.PIPE)
try:
    def sample():
        frame = json.loads(stream.stdout.readline())
        row = next(p for p in frame["procs"] if p["pid"] == os.getpid())
        return frame["fds_age_ms"], frame["pss_age_ms"], row
    fd, pss, first = sample()
    assert (fd, pss) == (0, 0) and first["pss"] > 0 and first["fd_limit"] == initial
    with open(os.devnull):
        resource.setrlimit(resource.RLIMIT_NOFILE, (initial - 1, hard))
        cached = updated = independent = False
        for _ in range(25):
            fd, pss, row = sample()
            if not updated and fd:
                assert row["fds"] == first["fds"] and row["fd_limit"] == initial
                cached = True
            if pss:
                assert row["pss"] == first["pss"]
            if not fd and pss:
                independent = True
            if not fd and not updated:
                assert row["fds"] == first["fds"] + 1
                assert row["fd_limit"] == initial - 1, ("stale soft limit", row["fd_limit"])
                updated = True
            if updated and not pss:
                break
        assert cached and independent and updated and not pss
    print(json.dumps({"scans":"passed","checks":["warmup","cache","descriptor-change","limit-change","pss-refresh"]}))
finally:
    stream.terminate()
    stream.wait(timeout=5)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
'''


UNITS_TEST = r'''
import json, pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
binary = str(root / "crabmon")
tag = sys.argv[2]
loop, fail = "cm-e2e-loop-" + tag, "cm-e2e-fail-" + tag

def run(*args, **kw):
    return subprocess.run(list(args), check=True, text=True, capture_output=True, **kw).stdout

try:
    run("systemd-run", "--quiet", "--unit=" + loop, "-p", "Restart=always", "-p", "RestartSec=1",
        "-p", "StartLimitIntervalSec=0", "/bin/sh", "-c", "sleep 0.2; exit 1")
    run("systemd-run", "--quiet", "--unit=" + fail, "/bin/sh", "-c", "echo quiet-fixture password=journal-fixture-value; exit 3")
    time.sleep(2)
    # The loop runs for 0.2 s of every 1.2 s cycle, and one sample taken in
    # that window rightly says "ok": a single --once cannot know the restarts
    # were recent. Sample until one lands in the restart, as a person would.
    end = time.monotonic() + 15
    while True:
        units = {u["name"]: u for u in json.loads(run(binary, "--once"))["units"]}
        if units[loop + ".service"]["state"] in ("restarting", "crashloop") or time.monotonic() > end:
            break
        time.sleep(.3)
    assert units[fail + ".service"]["state"] == "failed", units
    assert units[fail + ".service"]["exit_status"] == 3, units
    assert units[loop + ".service"]["state"] in ("restarting", "crashloop"), units
    tail = "\n".join(units[fail + ".service"]["log_tail"])
    assert "quiet-fixture" in tail and "[REDACTED]" in tail, "missing redacted journal entry"
    assert "journal-fixture-value" not in tail, "test password visible in the journal"
    assert "quiet-fixture" not in "\n".join(units[loop + ".service"]["log_tail"]), "misrouted journal"
    # The loop is promoted once crabmon has watched it restart three times.
    out = subprocess.run([binary, "--watch-rule", "unit:crashloop:" + loop + ">=1",
                          "--watch-timeout", "60", "--format", "text"],
                         text=True, capture_output=True, timeout=90)
    assert out.returncode == 1, "crash loop never detected: " + out.stdout + out.stderr
    # A unit alert names the units it is about, and recovers when they do.
    hooks = root / "unit-hooks"
    cfg = root / "units.toml"
    cfg.write_text('refresh_ms=500\n[[alert]]\nname="failed"\nkind="unit"\ntarget="failed"\nquery=' + json.dumps(fail)
        + '\nthreshold=1\ncommand=' + json.dumps('echo "$CRABMON_STATE|$CRABMON_MESSAGE" >> ' + str(hooks))
        + '\ncommand_clear=' + json.dumps('echo "$CRABMON_STATE|$CRABMON_MESSAGE" >> ' + str(hooks)) + '\n')
    stream = subprocess.Popen([binary, "--stream", "--alerts", "--config", str(cfg)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end and not (hooks.exists() and "firing" in hooks.read_text()):
            time.sleep(.2)
        assert fail in hooks.read_text(), "the firing hook does not name the unit"
        run("systemctl", "reset-failed", fail + ".service")
        end = time.monotonic() + 30
        while time.monotonic() < end and "cleared" not in hooks.read_text():
            time.sleep(.2)
        assert "cleared" in hooks.read_text(), "no recovery once the unit was reset"
    finally:
        stream.terminate(); stream.wait(timeout=5)
    # An OOM kill at a unit's own MemoryMax: the unit is failed with the
    # reason, `oomkill:<unit>` counts it although the cgroup is gone by the
    # next sample, and the kernel log yields one kill, not a kill and an oops.
    oom = "cm-e2e-oom-" + tag
    seqs = {e["seq"] for e in json.loads(run(binary, "--once"))["kernel"]}
    run("systemd-run", "--quiet", "--unit=" + oom, "-p", "MemoryMax=30M", "-p", "MemorySwapMax=0",
        "python3", "-c", "a = bytearray(200 << 20)")
    end = time.monotonic() + 20
    while time.monotonic() < end and "failed" not in run("systemctl", "show", "-p", "ActiveState", oom + ".service"):
        time.sleep(.2)
    snap = json.loads(run(binary, "--once"))
    unit = next(u for u in snap["units"] if u["name"] == oom + ".service")
    assert (unit["state"], unit["result"]) == ("failed", "oom-kill"), unit
    out = subprocess.run([binary, "--watch-rule", "oomkill:" + oom + ">=1", "--watch-timeout", "10"],
                         text=True, capture_output=True, timeout=30)
    assert out.returncode == 1, "oomkill:<unit> missed the kill: " + out.stdout + out.stderr
    if snap.get("kernel_unreadable") is None:
        new = [e for e in snap["kernel"] if e["seq"] not in seqs]
        assert [e["kind"] for e in new] == ["oomkill"], new
    print(json.dumps({"units": "passed", "checks": ["failed", "exit-status", "journal-routing", "journal-redaction", "crash-loop", "named-in-alert", "recovery", "oom-kill"]}))
finally:
    for unit in (loop, fail, "cm-e2e-oom-" + tag):
        subprocess.run(["systemctl", "stop", unit + ".service"], capture_output=True)
        subprocess.run(["systemctl", "reset-failed", unit + ".service"], capture_output=True)
'''


SMART_TEST = r'''
import json, pathlib, shutil, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
binary = str(root / "crabmon")
disk = root / "disk.json"
fake = root / "fake-smartctl"
fake.write_text("#!/bin/sh\ncase \" $* \" in *\" --scan \"*) echo '{\"devices\":[{\"name\":\"/dev/sdz\",\"type\":\"sat\"}]}'; exit 0;; esac\ncat " + str(disk) + "\n")
fake.chmod(0o700)

def attrs(realloc):
    return json.dumps({"smartctl": {"exit_status": 0}, "model_name": "WDC WD40EFRX",
        "smart_support": {"available": True, "enabled": True}, "smart_status": {"passed": True},
        "temperature": {"current": 38}, "power_on_time": {"hours": 31337},
        "ata_smart_attributes": {"table": [{"id": 5, "raw": {"value": realloc}}, {"id": 197, "raw": {"value": 0}}]}})

def config(name, command, extra=""):
    path = root / name
    path.write_text("refresh_ms=300\n[smart]\nenabled=true\ninterval_secs=60\ncommand=" + json.dumps(command) + "\n" + extra)
    return str(path)

def once(cfg, fmt="json"):
    return subprocess.run([binary, "--once", "--config", cfg, "--format", fmt], text=True, capture_output=True, timeout=60).stdout

disk.write_text(attrs(0))
cfg = config("smart.toml", str(fake))
snap = json.loads(once(cfg))
row = next(r for r in snap["storage"] if r["kind"] == "smart")
assert (row["name"], row["state"], row["smart"]["power_on_hours"]) == ("sdz", "healthy", 31337), row
doctor = subprocess.run([binary, "--doctor", "--config", cfg], text=True, capture_output=True)
assert doctor.returncode == 0 and "SMART read for 1 disk;" in doctor.stdout, doctor.stdout

disk.write_text(attrs(8))
snap = json.loads(once(cfg))
assert [r["state"] for r in snap["storage"] if r["kind"] == "smart"] == ["degraded"], snap["storage"]
assert "storage  sdz degraded 8 reallocated" in once(cfg, "text"), "the text report hides a failing disk"
watch = subprocess.run([binary, "--watch-rule", "storage>=1", "--watch-timeout", "30", "--config", cfg],
                       text=True, capture_output=True, timeout=60)
assert watch.returncode == 1, "storage rule never matched a degraded disk: " + watch.stderr

# Headless alerts: the hook names the disk, and stderr says it once, not per frame.
hooks = root / "smart-hooks"
alert = config("smart-alert.toml", str(fake), '[[alert]]\nname="disks"\nkind="storage"\nthreshold=1\ncommand='
               + json.dumps('echo "$CRABMON_MESSAGE" >> ' + str(hooks)) + "\n")
with (root / "smart-stream.err").open("w") as err:
    stream = subprocess.Popen([binary, "--stream", "--alerts", "--config", alert], stdout=subprocess.DEVNULL, stderr=err)
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end and not hooks.exists():
            time.sleep(.2)
        time.sleep(3)
    finally:
        stream.terminate(); stream.wait(timeout=5)
assert "(sdz degraded 8 reallocated)" in hooks.read_text(), hooks.read_text()
said = [l for l in (root / "smart-stream.err").read_text().splitlines() if "disks " in l]
assert len(said) == 1, "a firing rule was printed per frame: " + repr(said)

# A disk crabmon may not open is unreadable, never healthy.
denied = root / "denied-smartctl"
denied.write_text("#!/bin/sh\ncase \" $* \" in *\" --scan \"*) echo '{\"devices\":[{\"name\":\"/dev/sdz\"}]}'; exit 0;; esac\n"
                  "echo '{\"smartctl\":{\"exit_status\":2,\"messages\":[{\"string\":\"Smartctl open device: /dev/sdz failed: Permission denied\",\"severity\":\"error\"}]}}'\n")
denied.chmod(0o700)
cfg = config("denied.toml", str(denied))
snap = json.loads(once(cfg))
assert snap["storage"] == [] and "Permission denied" in snap["smart_unreadable"], snap.get("smart_unreadable")
doctor = subprocess.run([binary, "--doctor", "--config", cfg], text=True, capture_output=True)
assert doctor.returncode == 1 and "needs root" in doctor.stdout, doctor.stdout

checks = ["healthy", "degraded", "text-report", "watch-rule", "alert-names-disk", "said-once", "unreadable", "doctor"]
real = shutil.which("smartctl")
if real:
    snap = json.loads(once(config("real.toml", real)))
    for r in snap["storage"]:
        if r["kind"] == "smart":
            assert r.get("smart", {}).get("temp_c") != 0, "a placeholder 0 C was drawn as a reading: " + repr(r)
    assert snap["storage"] or snap.get("smart_unreadable"), "real smartctl: neither disks nor a reason"
    checks.append("real-smartctl")
print(json.dumps({"smart": "passed", "checks": checks}))
'''


FEATURES_TEST = r'''
# Kernel waits, interrupts, conntrack and --report, on a real host. The TUI
# parts drive crabmon in a private tmux server; root-only checks are skipped
# for other users and say so.
import html.parser, json, os, pathlib, shutil, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
binary = str(root / "crabmon")
tag = sys.argv[2]
sock = "crabmon-e2e-" + tag
is_root = os.geteuid() == 0
checks, skipped = [], []
children = []
env = dict(os.environ, XDG_STATE_HOME=str(root / "state"), XDG_CONFIG_HOME=str(root / "cfg"), TERM="xterm-256color")

def run(*args, **kw):
    return subprocess.run(list(args), check=True, text=True, capture_output=True, env=env, **kw).stdout

def once():
    return json.loads(run(binary, "--once", "--refresh", "300"))

def tmux(*args):
    return subprocess.run(["tmux", "-L", sock, *args], text=True, capture_output=True, env=env).stdout

def drawn(timeout=20):
    # A loaded host can take seconds to start the interface: wait for the
    # status line rather than a fixed time, so a slow start is not a failure.
    deadline = time.time() + timeout
    while time.time() < deadline:
        if " tasks" in tmux("capture-pane", "-p"):
            return
        time.sleep(0.25)

def screen_for(pid, user=None, keys=("Enter",), layout="processes", settle=2.5):
    # Start the TUI filtered to one PID, press keys, return the screen.
    # `timeout` inside `runuser`, so even a view that escapes `kill-server`
    # (round 2 left four running as nobody, on a shared host) ends itself.
    # `--foreground`, or the interface is in a background process group and
    # the terminal stops it with SIGTTOU as it enters raw mode.
    cmd = ["timeout", "--foreground", "60", binary, "--layout", layout, "--filter", "pid:" + str(pid), "--refresh", "500", "--no-mouse"]
    if user:
        cmd = ["runuser", "-u", user, "--"] + cmd
    tmux("kill-server")
    tmux("new-session", "-d", "-x", "170", "-y", "70", " ".join(cmd))
    drawn()
    time.sleep(settle)
    for k in keys:
        tmux("send-keys", k)
        time.sleep(1.0)
    out = tmux("capture-pane", "-p")
    tmux("kill-server")
    return out

def wait_state(pid, letters, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        st = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        if st in letters:
            return st
        time.sleep(.1)
    raise AssertionError(f"pid {pid} never reached state {letters}")

try:
    # --- conntrack -------------------------------------------------------
    ct = pathlib.Path("/proc/sys/net/netfilter/nf_conntrack_count")
    snap = once()
    if ct.exists():
        tcp = snap["tcp"]
        kernel = int(ct.read_text())
        assert tcp["conntrack_max"] == int(pathlib.Path("/proc/sys/net/netfilter/nf_conntrack_max").read_text()), tcp
        assert abs(tcp["conntrack"] - kernel) <= max(50, kernel // 5), (tcp["conntrack"], kernel)
        out = subprocess.run([binary, "--watch-rule", "tcp:conntrack>=0", "--watch-timeout", "15"],
                             capture_output=True, text=True, env=env, timeout=30)
        assert out.returncode == 1, "tcp:conntrack>=0 never matched: " + out.stdout + out.stderr
        out = subprocess.run([binary, "--watch-rule", "tcp:conntrack>100", "--watch-timeout", "3"],
                             capture_output=True, text=True, env=env, timeout=30)
        assert out.returncode == 0, "a table cannot be more than full: " + out.stdout + out.stderr
        checks += ["conntrack-matches-kernel", "conntrack-rule"]
    else:
        assert snap["tcp"] is None or snap["tcp"].get("conntrack") is None, snap["tcp"]
        checks.append("conntrack-absent")
    if is_root and shutil.which("unshare"):
        # A fresh network namespace has its own, empty, table and counters.
        fresh = json.loads(run("unshare", "-n", binary, "--once", "--refresh", "300"))
        if fresh["tcp"] is not None and fresh["tcp"].get("conntrack") is not None:
            assert fresh["tcp"]["conntrack"] <= 5, fresh["tcp"]
        checks.append("conntrack-fresh-netns")

    # --- interrupts --------------------------------------------------------
    irq = snap.get("irq")
    assert irq, "no interrupt sample on Linux"
    ncpu = os.cpu_count()
    assert len(irq["cpus"]) == ncpu and len(irq["hard_ps"]) == ncpu and len(irq["soft_ps"]) == ncpu, irq
    assert sum(irq["hard_ps"]) > 0 and irq["sources"], irq
    for src in irq["sources"]:
        assert src["rate"] > 0 and 0 < src["busiest_share"] <= 1.0 + 1e-9 and src["busiest_cpu"] in irq["cpus"], src
        if ncpu == 1:
            assert abs(src["busiest_share"] - 1.0) < 1e-9, src
    rates = [s["rate"] for s in irq["sources"]]
    assert rates == sorted(rates, reverse=True), "sources are not busiest first"
    screen = screen_for(1, keys=(), layout="cpu")
    assert "Interrupts" in screen and "MOSTLY ON" in screen, screen
    checks += ["irq-per-cpu", "irq-sources-sorted", "irq-cpu-layout"]

    # --- kernel waits in the detail pane ----------------------------------
    # A process whose main thread is blocked reading a pipe, with three
    # sleeping threads beside it.
    blocked = subprocess.Popen(["python3", "-c",
        "import os, threading, time\n"
        "r, w = os.pipe()\n"
        "[threading.Thread(target=time.sleep, args=(600,), daemon=True).start() for _ in range(3)]\n"
        "os.read(r, 1)\n", "crabmon-e2e-kwait"])
    children.append(blocked)
    time.sleep(1)
    screen = screen_for(blocked.pid)
    assert "Wchan" in screen and "Syscall" in screen, screen
    assert "read on fd" in screen and "pipe:[" in screen, "the blocked read and its pipe are not named:\n" + screen
    assert "Thr waits" in screen and "4 threads" not in screen, screen
    if is_root:
        assert "frames, listed below" in screen and "stack" in screen, "root sees no kernel stack:\n" + screen
    checks += ["kwait-read-on-pipe", "kwait-threads"] + (["kwait-stack"] if is_root else [])

    # Stopped: in the kernel, but not in a system call it can report.
    blocked.send_signal(19)
    wait_state(blocked.pid, "tT")
    screen = screen_for(blocked.pid)
    assert "do_signal_stop" in screen or "not in a syscall" in screen or "read on fd" in screen, screen
    blocked.send_signal(18)
    checks.append("kwait-stopped")

    # A zombie has no wait channel, no stack and no syscall, and the pane
    # must still open.
    parent = subprocess.Popen(["python3", "-c",
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0: os._exit(0)\n"
        "print(pid, flush=True); time.sleep(600)\n"], stdout=subprocess.PIPE, text=True)
    children.append(parent)
    zombie = int(parent.stdout.readline())
    wait_state(zombie, "Z")
    screen = screen_for(zombie)
    assert "Wchan" in screen and "Kstack" in screen, "the pane did not open for a zombie:\n" + screen
    # Round 1 found it called "not readable" and "page fault?".
    assert "exited" in screen, "a zombie was not said to have exited:\n" + screen
    wchan_line = screen.split("Wchan", 1)[1].splitlines()[0]
    assert "page fault" not in screen and "not readable" not in wchan_line, screen
    checks.append("kwait-zombie")

    # A kernel thread: never in a system call, stack readable as root.
    # Round 1 found kthreadd "not readable" with syscall "read on fd 0".
    screen = screen_for(2)
    assert "Wchan" in screen and "Syscall" in screen, screen
    assert "kernel thread" in screen, "kthreadd's syscall was decoded from zeros:\n" + screen
    assert "read on fd 0" not in screen, screen
    if is_root:
        assert "kthreadd" in screen.split("Wchan", 1)[1].splitlines()[0], "kthreadd's wchan:\n" + screen
    checks.append("kwait-kernel-thread")

    # Another user's view of root's process: refused, and said so.
    if is_root:
        pub = pathlib.Path("/tmp/crabmon-e2e-pub-" + tag)
        pub.mkdir(mode=0o755, exist_ok=True)
        shutil.copy(binary, pub / "crabmon")
        os.chmod(pub / "crabmon", 0o755)
        try:
            saved = binary
            binary = str(pub / "crabmon")
            screen = screen_for(blocked.pid, user="nobody")
            binary = saved
            assert "not readable" in screen and "needs root" in screen, "an unprivileged view hid why:\n" + screen
            checks.append("kwait-unprivileged")
        finally:
            shutil.rmtree(pub, ignore_errors=True)
    else:
        skipped.append("kwait-unprivileged")

    # --- --report ----------------------------------------------------------
    cfg = root / "report.toml"
    cfg.write_text('refresh_ms=300\n[[alert]]\nname="always-busy"\nkind="cpu"\nthreshold=0\n')
    rec = root / "report.jsonl"
    stream = subprocess.Popen([binary, "--stream", "--config", str(cfg), "--record", str(rec)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    time.sleep(2)
    run(binary, "--annotate", "deploy <b>v2</b> & \"quotes\"")
    time.sleep(3)
    stream.terminate(); stream.wait(timeout=10)
    started = time.monotonic()
    page = run(binary, "--report", str(rec), "--config", str(cfg))
    elapsed = time.monotonic() - started
    class Strict(html.parser.HTMLParser):
        def __init__(self):
            super().__init__(); self.stack = []; self.tags = []
        def handle_starttag(self, tag, attrs):
            self.tags.append(tag)
            if tag not in ("meta", "br", "line", "polyline", "img"):
                self.stack.append(tag)
        def handle_endtag(self, tag):
            if tag in ("line", "polyline"):
                return
            assert self.stack and self.stack[-1] == tag, ("unbalanced", tag, self.stack[-5:])
            self.stack.pop()
    parser = Strict(); parser.feed(page); parser.close()
    assert "script" not in parser.tags and "b" not in parser.tags, "markup from the recording became markup"
    assert "deploy &lt;b&gt;v2&lt;/b&gt; &amp; &quot;quotes&quot;" in page, "the note is missing or unescaped"
    assert "always-busy" in page, "the alert that would have fired is not on the timeline"
    for title in ("CPU", "Memory", "Interrupts", "TCP and conntrack" if ct.exists() else "Network (physical)"):
        assert "<h3>" + title + "</h3>" in page, "missing chart " + title
    assert page.count("<svg") >= 5
    checks += ["report-parses", "report-escapes", "report-alert", "report-charts"]

    # Corner cases: a recording cut mid-line, an empty one, a missing one.
    cut = root / "cut.jsonl"
    data = rec.read_bytes()
    cut.write_bytes(data + data.splitlines(keepends=True)[-1][:200])
    assert "<svg" in run(binary, "--report", str(cut))
    empty = root / "empty.jsonl"; empty.write_text("")
    for path in (empty, root / "missing.jsonl"):
        out = subprocess.run([binary, "--report", str(path)], capture_output=True, text=True, env=env)
        assert out.returncode != 0 and out.stdout == "" and out.stderr.strip(), (path, out)
    checks += ["report-truncated", "report-empty", "report-missing"]

    # A long recording: 3000 frames must not need 3000 frames of memory.
    lines = data.splitlines()
    frame = json.loads(lines[-1])
    # On disk, not under the run's directory: /tmp is often tmpfs, and round
    # 2 found this file holding 324 MB of a 1.6 GB host's memory.
    big = pathlib.Path("/var/tmp/crabmon-e2e-big-" + tag + ".jsonl")
    with big.open("w") as out:
        for i in range(1500):
            frame["taken_at_unix"] += 1
            out.write(json.dumps(frame) + "\n")
    timed = subprocess.run(["/usr/bin/time", "-f", "%M %e", binary, "--report", str(big)],
                           capture_output=True, text=True, env=env)
    assert timed.returncode == 0, timed.stderr
    rss_kb, secs = timed.stderr.strip().splitlines()[-1].split()
    size_mb = big.stat().st_size / 1e6
    big.unlink()
    assert int(rss_kb) < 64 * 1024, "report held the recording in memory: " + rss_kb + " KiB"
    checks.append("report-long-recording")

    # Doctor covers the new readers, and no line carries a run of spaces
    # (round 1 found eighteen in the user-units sentence).
    doc = subprocess.run([binary, "--doctor"], capture_output=True, text=True, env=env).stdout
    for name in ("interrupts", "conntrack", "kernel-stacks"):
        assert any(l[2:].startswith(name) for l in doc.splitlines()), name + " missing:\n" + doc
    assert not any("   " in l.split("  [")[0][16:] for l in doc.splitlines() if l[:1] in "+~-"), doc
    checks.append("doctor-new-checks")

    # Threads are sampled only while H shows them, and arrive once it is
    # pressed. A process with four threads, found by a marker in its command.
    marker = "crabmon-e2e-thr-" + tag
    threaded = subprocess.Popen(["python3", "-c",
        "import threading, time  # " + marker + "\n"
        "[threading.Thread(target=time.sleep, args=(600,), daemon=True).start() for _ in range(3)]\n"
        "time.sleep(600)\n"])
    children.append(threaded)
    time.sleep(0.5)
    tmux("kill-server")
    tmux("new-session", "-d", "-x", "200", "-y", "40",
         " ".join([binary, "--layout", "processes", "--filter", "cmd:" + marker, "--refresh", "500", "--no-mouse"]))
    drawn()
    time.sleep(1.5)
    hidden = tmux("capture-pane", "-p")
    tmux("send-keys", "H")
    time.sleep(2.0)
    shown = tmux("capture-pane", "-p")
    tmux("kill-server")
    # By task id, not name: Python 3.14 names its threads "Thread-1 (...)",
    # which round 3 mistook for the rows going missing.
    tids = set(os.listdir("/proc/%d/task" % threaded.pid))
    rows = lambda screen: sum(1 for l in screen.splitlines()
                              if l.strip("│ ").split(" ", 1)[0] in tids)
    assert rows(hidden) == 1, "threads listed while hidden:\n" + hidden
    assert rows(shown) == 4, "H did not bring the thread rows back:\n" + shown
    checks.append("threads-on-demand")

    # Every exit, as the kernel reports it. Two programs under names of
    # their own, so the counts are exactly ours, each run 150 times. Copies
    # of sh: round 1 copied true and false, which on Ubuntu 26.04 are one
    # multi-call binary that refuses to run under a name it does not know.
    doc = subprocess.run([binary, "--doctor"], capture_output=True, text=True, env=env).stdout
    assert any(l[2:].startswith("process-exits") for l in doc.splitlines()), doc
    if is_root:
        bins = root / "blips"
        bins.mkdir(exist_ok=True)
        ok_name, bad_name = "okb" + tag[-8:], "badb" + tag[-8:]
        shutil.copy(os.path.realpath(shutil.which("sh")), bins / ok_name)
        shutil.copy(os.path.realpath(shutil.which("sh")), bins / bad_name)
        ok_cmd, bad_cmd = "%s -c :" % (bins / ok_name), "%s -c 'exit 1'" % (bins / bad_name)
        stream = subprocess.Popen([binary, "--stream", "--refresh", "500"], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        children.append(stream)
        stream.stdout.readline(); stream.stdout.readline()
        loop = "for i in $(seq 150); do %s; %s; done" % (ok_cmd, bad_cmd)
        subprocess.run(["sh", "-c", loop])
        # A process whose threads exit before it: one exit, not four.
        thr_name = "thr" + tag[-8:]
        subprocess.run(["python3", "-c",
            "import threading\n"
            "open('/proc/self/comm', 'w').write(%r)\n"
            "ts = [threading.Thread(target=sum, args=(range(10**6),)) for _ in range(3)]\n"
            "[t.start() for t in ts]; [t.join() for t in ts]\n" % thr_name])
        # Frames queue in the pipe while the loop runs: read on to one taken
        # a second after the last spawn ended.
        done = time.time()
        frame = json.loads(stream.stdout.readline())
        while frame["taken_at_unix"] < done + 1:
            frame = json.loads(stream.stdout.readline())
        stream.kill(); stream.wait()
        e = frame.get("exits")
        assert e and not frame.get("exits_unavailable"), frame.get("exits_unavailable")
        by = {g["name"]: g for g in e["groups"]}
        assert e["overflows"] == 0, e
        ok, bad = by[ok_name], by[bad_name]
        assert ok["exited"] == 150 and ok["failed"] == 0 and ok["short_lived"] == 150, ok
        assert bad["exited"] == 150 and bad["failed"] == 150 and bad["last_failure"] == 256, bad
        # The loop's shell has exited by now: its name was kept from the
        # moment its children exited (round 1 found it blank).
        assert ok["parent_name"] == "sh" and ok["parent_pid"], ok
        assert by[thr_name]["exited"] == 1 and by[thr_name]["cpu_secs"] > 0.01, by.get(thr_name)
        assert e["totals"]["exited"] >= 301 and e["exited"] >= 301, e
        checks += ["exits-counted-exactly", "exits-failures", "exits-parent", "exits-threads-once"]

        # X in the interface lists them.
        tmux("kill-server")
        tmux("new-session", "-d", "-x", "200", "-y", "40",
             " ".join([binary, "--refresh", "500", "--no-mouse"]))
        drawn()
        subprocess.run(["sh", "-c", "for i in $(seq 40); do %s; done" % bad_cmd])
        time.sleep(1.5)
        tmux("send-keys", "X")
        time.sleep(1.0)
        screen = tmux("capture-pane", "-p")
        tmux("kill-server")
        assert "Exited processes" in screen and bad_name in screen and "exit 1" in screen, screen
        checks.append("exits-popup")

        # Not root: said so, rather than a machine where nothing exits.
        pub = pathlib.Path("/tmp/crabmon-e2e-pub-" + tag)
        pub.mkdir(mode=0o755, exist_ok=True)
        shutil.copy(binary, pub / "crabmon")
        os.chmod(pub / "crabmon", 0o755)
        try:
            snap = json.loads(subprocess.run(["runuser", "-u", "nobody", "--", str(pub / "crabmon"),
                                              "--once", "--refresh", "300"], check=True,
                                             capture_output=True, text=True).stdout)
            assert "exits" not in snap and "needs root" in snap.get("exits_unavailable", ""), snap.get("exits_unavailable")
            checks.append("exits-unprivileged")
        finally:
            shutil.rmtree(pub, ignore_errors=True)
    else:
        skipped.append("exits (root only)")
    print(json.dumps({"features": "passed", "checks": checks, "skipped": skipped,
                      "report": {"small_secs": round(elapsed, 2), "big_frames": 1500,
                                 "big_mb": round(size_mb, 1), "big_secs": float(secs),
                                 "big_rss_kb": int(rss_kb), "page_kb": len(page) // 1024}}))
finally:
    tmux("kill-server")
    # Anything still running from this run's binaries, the unprivileged copy
    # included, by executable path rather than a pattern that could match
    # someone else's command.
    mine = {os.path.realpath(binary), "/tmp/crabmon-e2e-pub-" + tag + "/crabmon"}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                if os.readlink("/proc/" + entry + "/exe") in mine:
                    os.kill(int(entry), 15)
            except OSError:
                pass
    shutil.rmtree("/tmp/crabmon-e2e-pub-" + tag, ignore_errors=True)
    pathlib.Path("/var/tmp/crabmon-e2e-big-" + tag + ".jsonl").unlink(missing_ok=True)
    for c in children:
        if c.poll() is None:
            c.send_signal(18)
            c.kill(); c.wait(timeout=5)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/crabmon"))
    parser.add_argument("--units", action="store_true",
                        help="also check systemd unit detection (needs root on the target)")
    parser.add_argument("--features", action="store_true",
                        help="also check kernel waits, interrupts, conntrack and --report "
                             "(needs tmux on the target; root for the privileged parts)")
    parser.add_argument("--only-features", action="store_true",
                        help="run only the --features checks")
    args = parser.parse_args()
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", args.target]

    def remote(command, data=None):
        # The feature checks start the interface a dozen times; on a slow
        # shared host that takes minutes, not seconds.
        result = subprocess.run(ssh + [command], input=data, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=600)
        if result.returncode:
            raise RuntimeError("remote check failed: " + result.stderr.decode(errors="replace"))
        return result.stdout

    root = remote("mktemp -d /tmp/crabmon-e2e.XXXXXXXX").decode().strip()
    exporter = None
    try:
        binary = shlex.quote(root + "/crabmon")
        remote(f"cat > {binary} && chmod 700 {binary}", args.binary.read_bytes())
        # Send each script over stdin so only the binary needs staging.
        def check(script, *extra):
            command = shlex.join(["python3", "-", root, *extra])
            print(remote(command, script.encode()).decode().strip())
        if args.features or args.only_features:
            check(FEATURES_TEST, root.rsplit(".", 1)[-1].lower())
        if args.only_features:
            return
        check(REMOTE_TEST)
        check(SCAN_TEST)
        check(SMART_TEST)
        if args.units:
            check(UNITS_TEST, root.rsplit(".", 1)[-1].lower())
        with tempfile.TemporaryDirectory(prefix="crabmon-ssh-") as local:
            cfg = Path(local) / "config.toml"
            cfg.write_text('refresh_ms=200\n')
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            addr = "127.0.0.1:" + str(port)
            with (Path(local) / "exporter.log").open("w") as log:
                exporter = subprocess.Popen([str(args.binary.resolve()), "--serve", addr,
                    "--remote", args.target, "--remote-command", "sh " + shlex.quote(root + "/sample.sh"),
                    "--config", str(cfg)], stdout=subprocess.DEVNULL, stderr=log)
                def scrape():
                    try:
                        with urllib.request.urlopen("http://" + addr + "/metrics", timeout=3) as response:
                            return response.read().decode()
                    except OSError:
                        return ""
                label = '{host="' + args.target + '"}'
                def value(body, name):
                    prefix = "crabmon_" + name + label + " "
                    return next((float(line[len(prefix):]) for line in body.splitlines() if line.startswith(prefix)), None)
                def wait_metric(name, expected, seconds=25):
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        body = scrape()
                        if value(body, name) == expected:
                            return body
                        assert exporter.poll() is None, "exporter exited"
                        time.sleep(.2)
                    raise AssertionError(name + " did not become " + str(expected))
                wait_metric("sample_stale", 0)
                remote("touch " + shlex.quote(root + "/stalled"))
                body = wait_metric("sample_stale", 1)
                assert value(body, "sample_age_seconds") >= 5
                assert value(body, "up") == 0
                remote("rm " + shlex.quote(root + "/stalled"))
                wait_metric("sample_stale", 0)
                remote("touch " + shlex.quote(root + "/failed"))
                body = wait_metric("up", 0)
                assert value(body, "sample_stale") == 1
                remote("rm " + shlex.quote(root + "/failed"))
                wait_metric("up", 1)
                print(json.dumps({"ssh_collector": "passed", "checks": ["custom-command", "sample-age", "stalled-host", "failed-host", "recovery"]}))

            # A host that has never answered exports that it is not up, and
            # no zeros dressed as measurements: it once claimed no memory, no
            # load and no failed services.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            addr = "127.0.0.1:" + str(port)
            never = subprocess.Popen([str(args.binary.resolve()), "--serve", addr,
                "--remote", args.target, "--remote-command", "false", "--config", str(cfg)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                time.sleep(6)
                body = scrape()
                series = sorted({line.split("{")[0] for line in body.splitlines()
                                 if line.startswith("crabmon_")})
                assert series == ["crabmon_sample_stale", "crabmon_up"], series
                assert value(body, "up") == 0, body
            finally:
                never.terminate(); never.wait(timeout=10)
            print(json.dumps({"never_sampled": "passed", "checks": ["up-only"]}))

            # An explicit --remote-command that streams is read as a stream.
            # Run as a one-shot it waited 15 s for an exit that never comes,
            # on every sample, and the host never came up.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            addr = "127.0.0.1:" + str(port)
            streaming = subprocess.Popen([str(args.binary.resolve()), "--serve", addr, "--remote", args.target,
                "--remote-command", shlex.quote(root + "/crabmon") + " --stream --refresh 500",
                "--config", str(cfg)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                end = time.monotonic() + 12
                while time.monotonic() < end and value(scrape(), "up") != 1:
                    time.sleep(.5)
                assert value(scrape(), "up") == 1, "a streaming --remote-command never came up"
            finally:
                streaming.terminate(); streaming.wait(timeout=10)
            print(json.dumps({"stream_command": "passed", "checks": ["explicit-stream"]}))
    finally:
        if exporter is not None:
            exporter.terminate()
            try:
                exporter.wait(timeout=10)
            except subprocess.TimeoutExpired:
                exporter.kill(); exporter.wait()
        remote("rm -rf -- " + shlex.quote(root))


if __name__ == "__main__":
    main()
