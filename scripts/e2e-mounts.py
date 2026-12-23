#!/usr/bin/env python3
"""Break a real mount and watch crabmon notice.

A filesystem served by this script (over /dev/fuse, in a mount namespace of
its own, so no root and nothing left behind) is made to stop answering, as an
NFS mount does when its server goes away, then to answer again, and is then
remounted read-only, as ext4 does to itself after an error.

    scripts/e2e-mounts.py target/debug/crabmon

Exits 0 when crabmon saw all three, 77 where the kernel does not allow this
without root, and 1 otherwise. Takes about eight seconds.
"""

import ctypes
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

SKIP = 77
MS_RDONLY, MS_REMOUNT = 1, 32


def serve(fd):
    """Answer INIT and STATFS, and refuse everything else."""
    while True:
        try:
            request = os.read(fd, 1 << 20)
        except OSError:
            return
        _, opcode, unique = struct.unpack_from("=IIQ", request)
        error, body = -38, b""
        if opcode == 26:
            error, body = 0, struct.pack("=IIIIHHIIHHI28x", 7, 31, 0, 0, 12, 9, 4096, 1, 0, 0, 0)
        elif opcode == 17:
            error, body = 0, struct.pack("=QQQQQIIII24x", 1000, 600, 600, 100, 50, 4096, 255, 4096, 0)
        elif opcode in (2, 42):  # FORGET has no answer
            continue
        os.write(fd, struct.pack("=IiQ", 16 + len(body), error, unique) + body)


def inside(crabmon):
    libc = ctypes.CDLL(None, use_errno=True)
    where = tempfile.mkdtemp(prefix="crabmon-mount-")
    try:
        fd = os.open("/dev/fuse", os.O_RDWR)
    except OSError:
        return SKIP
    options = f"fd={fd},rootmode=40000,user_id=0,group_id=0".encode()
    if libc.mount(b"broken", where.encode(), b"fuse.test", 0, options) != 0:
        return SKIP
    server = os.fork()
    if server == 0:
        serve(fd)
        os._exit(0)
    os.close(fd)

    home = tempfile.mkdtemp(prefix="crabmon-home-")
    config = os.path.join(home, "config.toml")
    with open(config, "w") as f:
        f.write('refresh_ms = 250\n[[alert]]\nname = "mounts"\nkind = "mount"\nthreshold = 1\n')
    env = dict(os.environ, XDG_STATE_HOME=home, HOME=home)
    watcher = subprocess.Popen(
        [crabmon, "--config", config, "--stream", "--alerts"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    frames, notices = [], []

    def read_frames():
        for line in watcher.stdout:
            disks = json.loads(line)["disks"]
            row = next((d for d in disks if d["mount"] == where), None)
            frames.append((time.monotonic(), row, len(disks)))

    for target in (read_frames, lambda: notices.extend(watcher.stderr)):
        threading.Thread(target=target, daemon=True).start()

    def wait_for(what, test, seconds=10):
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            if frames and test(frames[-1][1]):
                print(f"ok: {what} ({time.monotonic() - start:.1f}s)")
                return
            time.sleep(0.05)
        last = frames[-1] if frames else "no frame at all"
        raise SystemExit(f"never happened: {what}\nlast: {last}\n{''.join(notices)}")

    try:
        wait_for("the mount is measured", lambda d: d and d["used"] == 400 * 4096)
        others = frames[-1][2] - 1
        os.kill(server, signal.SIGSTOP)
        stopped = time.monotonic()
        wait_for("it is said not to respond", lambda d: d and d.get("stale_secs") is not None)
        time.sleep(1)
        times = [t for t, _, _ in frames if t > stopped]
        gap = max(b - a for a, b in zip(times, times[1:]))
        threads = os.listdir(f"/proc/{watcher.pid}/task")
        names = [open(f"/proc/{watcher.pid}/task/{t}/comm").read().strip() for t in threads]
        stuck = names.count("crabmon-mounts")
        print(f"    longest gap between samples {gap:.2f}s, {stuck} mount threads")
        assert gap < 1.0, "the stuck mount held up the samples"
        assert stuck <= 2, "a thread was left behind for every sample"
        assert frames[-1][2] - 1 == others, "other mounts went missing"
        assert frames[-1][1]["used"] == 400 * 4096, "its last figures were lost"
        os.kill(server, signal.SIGCONT)
        wait_for("it recovers by itself", lambda d: d and d.get("stale_secs") is None)
        flags = MS_REMOUNT | MS_RDONLY
        assert libc.mount(b"broken", where.encode(), b"fuse.test", flags, None) == 0
        wait_for("turning read-only is noticed", lambda d: d and d.get("turned_read_only"))
        time.sleep(0.5)
        said = "".join(notices)
        assert said.count("not responding") >= 1 and "turned read-only" in said, said
        print("ok: the rule fired for both")
        return 0
    finally:
        watcher.kill()
        os.kill(server, signal.SIGCONT)
        os.kill(server, signal.SIGKILL)
        libc.umount2(where.encode(), 2)
        os.rmdir(where)
        subprocess.run(["rm", "-rf", home], check=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--inside":
        sys.exit(inside(sys.argv[2]))
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    binary = os.path.abspath(sys.argv[1])
    unshare = ["unshare", "--user", "--map-root-user", "--mount"]
    try:
        allowed = subprocess.run(unshare + ["true"], capture_output=True).returncode == 0
    except FileNotFoundError:
        allowed = False
    if not allowed:
        print("skipped: no mount namespace without root here")
        sys.exit(SKIP)
    sys.exit(subprocess.run(unshare + [sys.executable, __file__, "--inside", binary]).returncode)
