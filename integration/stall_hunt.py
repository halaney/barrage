# SPDX-License-Identifier: MIT

"""Boot VMs until one hangs in the firmware, and collect what QEMU and swtpm are doing.

EXPERIMENT, not meant to be merged. Half of the VMs get an unused network backend, which is
said to avoid the hang. The logs and core dumps in OUT end up in a public CI artifact, so
the environment is dropped before anything is started.
"""

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from barrage.vmspawn import VM

# A VM that has not printed this much is still in the firmware.
CONSOLE_MIN = 2000


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError as e:
        return f"<{e.strerror}>"


def processes(vm: VM) -> dict[str, int]:
    """The pids of the VM's qemu and swtpm, which both have its name on their command line."""
    found: dict[str, int] = {}
    for proc in Path("/proc").glob("[0-9]*"):
        comm = read(f"{proc}/comm")
        if comm.startswith(("qemu", "swtpm")) and vm.name in read(f"{proc}/cmdline"):
            found["qemu" if comm.startswith("qemu") else "swtpm"] = int(proc.name)
    return found


def look(pid: int) -> str:
    """What /proc knows about a process. This does not disturb it, unlike a debugger."""
    lines = [read(f"/proc/{pid}/status")]
    for _ in range(2):
        lines.append(f"--- threads at {time.monotonic():.2f}: comm, wchan, syscall, stat")
        for task in sorted(Path(f"/proc/{pid}/task").iterdir()):
            what = [read(f"{task}/{name}") for name in ("comm", "wchan", "syscall", "stat")]
            lines.append(f"{task.name}: " + " | ".join(what))
        time.sleep(1)
    lines.append("--- fds")
    for fd in sorted(Path(f"/proc/{pid}/fd").iterdir(), key=lambda p: int(p.name)):
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        info = read(f"/proc/{pid}/fdinfo/{fd.name}") if "anon_inode" in target else ""
        lines.append(f"{fd.name} -> {target} {info!r}")
    return "\n".join(lines)


def dump(pid: int, name: str, out: Path) -> None:
    core = out / f"{name}.core"
    argv = ["gdb", "-nx", "-batch", "-p", str(pid)]
    for command in ("info threads", "thread apply all bt", "info sharedlibrary", f"gcore {core}"):
        argv += ["-ex", command]
    with (out / f"{name}.gdb.txt").open("w") as f:
        subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=f, timeout=120)
    if core.exists():
        subprocess.run(["zstd", "-q", "-T0", "--rm", str(core)], timeout=120)


async def poke(vm: VM, monitor: Path, out: Path) -> None:
    """Connect to QEMU's monitor, which wakes its main loop, and see if the VM moves on.

    This has to be the human monitor. A QMP one is served by a thread of its own.
    """
    before = vm.console_path.stat().st_size
    start = time.monotonic()
    lines = [f"console before: {before}"]
    try:
        reader, writer = await asyncio.open_unix_connection(str(monitor))
        await asyncio.wait_for(reader.readuntil(b"(qemu) "), 10)
        lines.append(f"main loop answered after {time.monotonic() - start:.3f}s")
        moved = False
        while time.monotonic() - start < 15 and not moved:
            await asyncio.sleep(0.25)
            moved = vm.console_path.stat().st_size > before
        lines.append(f"moved on: {moved}, after {time.monotonic() - start:.1f}s")
        for command in ("info status", "info registers -a", "info tpm", "info chardev"):
            writer.write(command.encode() + b"\n")
            reply = await asyncio.wait_for(reader.readuntil(b"\n(qemu) "), 10)
            lines.append(reply.decode(errors="replace"))
        writer.close()
    except (OSError, TimeoutError, asyncio.IncompleteReadError) as e:
        lines.append(f"failed after {time.monotonic() - start:.1f}s: {e!r}")
    log(f"{vm.label}: poked qemu, {'; '.join(lines[1:3])}")
    (out / "poke.txt").write_text("\n".join(lines))


async def collect(vm: VM, monitor: Path, out: Path) -> None:
    out.mkdir(parents=True)
    pids = processes(vm)
    log(f"{vm.label}: hangs in the firmware, collecting {pids}")
    for name, pid in pids.items():
        (out / f"{name}.proc.txt").write_text(await asyncio.to_thread(look, pid))
    for name, pid in pids.items():
        await asyncio.to_thread(dump, pid, name, out)
    # The debugger stops and continues qemu, so check that this alone did not get it going.
    await asyncio.sleep(5)
    size = vm.console_path.stat().st_size
    log(f"{vm.label}: console has {size} bytes after the dump")
    if size < CONSOLE_MIN:
        await poke(vm, monitor, out)
    (out / "console.txt").write_bytes(vm.console_path.read_bytes())


async def freeze_swtpm(vm: VM) -> None:
    """Fake the hang: a TPM that stops answering once qemu runs, before the firmware uses it."""
    while not (vm.console_path.exists() and b"attached" in vm.console_path.read_bytes()):
        await asyncio.sleep(0.01)
    os.kill(processes(vm)["swtpm"], signal.SIGSTOP)


class Hunt:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.start = time.monotonic()
        self.count: Counter[str] = Counter()
        self.hangs = 0

    async def boot(self, kind: str, n: int) -> None:
        label = f"{kind}-{n}"
        with tempfile.TemporaryDirectory(prefix="hunt-") as tmp:
            monitor = Path(tmp) / "monitor"
            qemu_args = ["-monitor", f"unix:{monitor},server=on,wait=off"]
            if kind == "netdev":
                qemu_args += ["-netdev", "user,id=stallhunt0"]
            vm = VM(
                self.args.image,
                label=label,
                qemu_args=qemu_args,
                boot_timeout=self.args.boot_timeout,
                stop_timeout=5,
                logdir=Path(tmp),
            )
            start = time.monotonic()
            watcher = asyncio.create_task(self.watch(vm, monitor, kind))
            try:
                async with vm:
                    outcome = f"ready after {time.monotonic() - start:.1f}s"
                    # It may have recovered while we were still looking at it.
                    await watcher
                    # Stopping a VM right after it booted runs into a different hang.
                    await asyncio.sleep(1)
                    vm.terminate()
            except* Exception as e:
                outcome = f"failed after {time.monotonic() - start:.1f}s: {e.exceptions[0]!r}"
            await watcher
        self.count[f"{kind} boots"] += 1
        log(f"{label}: {outcome}")

    async def watch(self, vm: VM, monitor: Path, kind: str) -> None:
        if self.args.simulate and kind == "plain":
            await freeze_swtpm(vm)
        for _ in range(self.args.hang_after):
            await asyncio.sleep(1)
            if vm.console_path.exists() and vm.console_path.stat().st_size >= CONSOLE_MIN:
                return
        self.count[f"{kind} hangs"] += 1
        self.hangs += 1
        if self.hangs <= self.args.max_dumps:
            assert vm.label
            await collect(vm, monitor, self.args.out / vm.label)
        if self.args.simulate and kind == "plain":
            os.kill(processes(vm)["swtpm"], signal.SIGCONT)

    async def run(self) -> None:
        n = 0
        while time.monotonic() - self.start < self.args.seconds:
            # Both kinds at the same time, so that they share whatever the runner is up to.
            kinds = ["plain", "netdev"] * self.args.pairs
            await asyncio.gather(*(self.boot(kind, n + i) for i, kind in enumerate(kinds)))
            n += len(kinds)
            if self.hangs >= self.args.max_dumps:
                break
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(self.count.items()))
        log(f"SUMMARY {summary}")
        (self.args.out / "summary.txt").write_text(summary + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, default=1200, help="start no new VMs after this")
    parser.add_argument("--pairs", type=int, default=3, help="VMs of each kind at a time")
    parser.add_argument("--hang-after", type=int, default=45)
    parser.add_argument("--boot-timeout", type=int, default=400)
    parser.add_argument("--max-dumps", type=int, default=2)
    parser.add_argument("--simulate", action="store_true", help="fake the hang")
    args = parser.parse_args()
    args.out = args.out.absolute()
    args.out.mkdir(parents=True, exist_ok=True)
    keep = {"PATH", "HOME", "USER", "LANG", "XDG_RUNTIME_DIR"}
    for name in os.environ.keys() - keep:
        del os.environ[name]
    asyncio.run(Hunt(args).run())


if __name__ == "__main__":
    main()
