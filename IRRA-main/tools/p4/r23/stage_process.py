"""Stage launch, logging, and read-only status for the R23 driver."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

STAGES = ("P0", "X1", "T0", "T1", "T2", "PACK")
STATUS_NAMES = ("P0", "X1", "T0", "T1", "T2", "PACK")
GATE = "R23_LAUNCH_FD"


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, data):
        self.terminal.write(data)
        self.log.write(data)
        return len(data)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def read_pid(path):
    if path.is_symlink():
        raise ValueError(f"PID path is redirected: {path}")
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except FileNotFoundError:
        return None
    if not 0 < pid < 2**31:
        raise ValueError(f"Invalid PID in {path}")
    return pid


def is_live(pid):
    if pid is None:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() == 5  # ACCESS_DENIED
        try:
            kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Linux retains a process table entry until its parent reaps it.
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except OSError:
        return True
    return state not in {"Z", "X"}


def claim(path, pid):
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n",
                                     dir=path.parent, prefix=".pid-", delete=False) as file:
        staged = Path(file.name)
        file.write(f"{pid}\n")
    try:
        os.link(staged, path)
    finally:
        staged.unlink()


def launch_child(stage, root, pid_file, log_file, launcher):
    if not all(shutil.which(command) for command in ("nohup", "setsid", "bash")):
        raise RuntimeError("Background mode requires nohup, setsid and bash")
    read_end, write_end = os.pipe()
    process = None
    claimed = False
    try:
        env = dict(os.environ, STAGE=stage, SKIP_CONDA="1", PYTHON=sys.executable,
                   P4_ROOT=str(root), P4_REPO=str(launcher.parents[4]))
        env.pop("R23_DETACH", None)
        env[GATE] = str(read_end)
        with log_file.open("ab") as log:
            process = subprocess.Popen(
                ["nohup", "setsid", "bash", str(launcher)], env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(read_end,),
            )
        # The child waits on this pipe until its PID file has been created.
        claim(pid_file, process.pid)
        claimed = True
        os.write(write_end, b"1")
    except BaseException:
        if claimed and read_pid(pid_file) == process.pid:
            pid_file.unlink()
        raise
    finally:
        os.close(read_end)
        os.close(write_end)
    print(f"{stage} PID={process.pid} log={log_file}", flush=True)
    return 0


def run_claimed(task, pid_file, log_file, background):
    result = 1
    original = {}

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            original[signum] = signal.signal(signum, interrupted)
        with ExitStack() as stack:
            if not background:
                log = stack.enter_context(log_file.open("a", encoding="utf-8", newline="\n", buffering=1))
                stack.enter_context(redirect_stdout(Tee(sys.stdout, log)))
                stack.enter_context(redirect_stderr(Tee(sys.stderr, log)))
            try:
                result = task()
            except SystemExit as error:
                if isinstance(error.code, int):
                    result = error.code
                elif error.code is None:
                    result = 0
                else:
                    print(error.code, file=sys.stderr, flush=True)
            except Exception as error:
                print(f"STOPPED: {error}", file=sys.stderr, flush=True)
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)
        try:
            if background:
                print(f"EXIT {result}", flush=True)
        finally:
            if read_pid(pid_file) == os.getpid():
                pid_file.unlink()
    return result


def dispatch(out, stage, task, exclusive, launcher):
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    pid_file, log_file = logs / f"{stage}.pid", logs / f"{stage}.log"
    background = os.environ.pop(GATE, None)
    if background is not None:
        fd = int(background)
        try:
            ready = os.read(fd, 1)
        finally:
            os.close(fd)
        if ready != b"1" or read_pid(pid_file) != os.getpid():
            raise RuntimeError(f"{stage}: background launcher did not claim this PID")
        return run_claimed(task, pid_file, log_file, background=True)

    with exclusive(logs / f".{stage}.launch.lock"):
        previous = read_pid(pid_file)
        if is_live(previous):
            raise RuntimeError(f"{stage}: already running (PID {previous}), log={log_file}")
        if previous is not None:
            message = f"{stage}: 上次异常结束 (PID {previous})"
            print(message, file=sys.stderr, flush=True)
            with log_file.open("a", encoding="utf-8", newline="\n") as log:
                log.write(message + "\n")
            pid_file.unlink()
        if os.environ.get("R23_DETACH") == "1":
            return launch_child(stage, out.parent, pid_file, log_file, launcher)
        claim(pid_file, os.getpid())
    return run_claimed(task, pid_file, log_file, background=False)


def status(root):
    out = root / "p4_r23_out"
    if out.resolve() != out:
        raise ValueError(f"R23 output path redirected: {out}")
    if (out / "logs").resolve() != out / "logs":
        raise ValueError(f"R23 log path redirected: {out / 'logs'}")
    files = {}
    for path in sorted(out.rglob("STATUS_*")):
        relative = path.relative_to(out)
        if relative.parts[0] != "_stale" and path.is_file() and path.resolve() == path:
            files.setdefault(path.name.removeprefix("STATUS_"), []).append(relative)
    print(f"Free space: {shutil.disk_usage(root).free} bytes at {root}")
    for stage in STATUS_NAMES:
        try:
            pid = read_pid(out / "logs" / f"{stage}.pid")
            process = f"running PID {pid}" if is_live(pid) else f"stale PID {pid}" if pid else "idle"
        except (OSError, ValueError) as error:
            process = str(error)
        print(f"=== {stage}: {process} ===")
        paths = files.get(stage, [])
        if not paths:
            print("  No status file.")
        for relative in paths:
            print(f"  {relative.as_posix()}")
            print((out / relative).read_text(encoding="utf-8", errors="replace").rstrip())
        log = out / "logs" / f"{stage}.log"
        if log.is_file() and log.resolve() == log:
            print(f"  {log.relative_to(out).as_posix()}, last 20 lines")
            with log.open(encoding="utf-8", errors="replace") as input_log:
                for line in deque(input_log, maxlen=20):
                    print(line.rstrip("\n"))
    return 0
