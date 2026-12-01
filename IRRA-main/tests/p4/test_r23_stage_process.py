"""Synthetic STATUS and POSIX background lifecycle tests."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from tools.p4.r23 import stage_process


CODE = Path(__file__).resolve().parents[2]
LAUNCHER = CODE / "tools/p4/r23/p4_r23.sh"
FAKE_DRIVER = """\
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import sys
import time

from tools.p4.r23 import stage_process

@contextmanager
def lock(path):
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def fake_stage():
    assert not os.environ.get("R23_DETACH")
    assert os.getpid() == os.getsid(0)
    print("FAKE started", flush=True)
    print("FAKE stderr", file=sys.stderr, flush=True)
    time.sleep(3)
    return int(os.environ["FAKE_EXIT"])

parser = ArgumentParser()
parser.add_argument("--stage")
parser.add_argument("--root", type=Path)
args = parser.parse_args()
if args.stage == "STATUS":
    raise SystemExit(stage_process.status(args.root))
out = args.root / "p4_r23_out"
out.mkdir(exist_ok=True)
try:
    raise SystemExit(stage_process.dispatch(
        out, args.stage, fake_stage, lock, Path(__file__).with_name("p4_r23.sh")))
except (OSError, RuntimeError, ValueError) as error:
    print(error, file=sys.stderr, flush=True)
    raise SystemExit(1)
"""


def inventory(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None
            for p in root.rglob("*")}


class StatusTests(unittest.TestCase):
    def test_empty_status_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            root = Path(tmp).resolve()
            self.assertEqual(stage_process.status(root), 0)
            self.assertEqual(inventory(root), {})
            self.assertIn("=== X1: idle ===", log.getvalue())
            self.assertIn("Free space:", log.getvalue())

    def test_status_reads_live_pid_status_and_last_twenty_lines(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            root = Path(tmp).resolve()
            out = root / "p4_r23_out"
            logs = out / "logs"
            logs.mkdir(parents=True)
            (out / "r10x").mkdir()
            (out / "r10x/STATUS_X1").write_text("COMPLETE\n", encoding="utf-8")
            stage_process.claim(logs / "X1.pid", os.getpid())
            (logs / "X1.log").write_text("".join(f"entry-{i:02d}\n" for i in range(25)), encoding="utf-8")
            before = inventory(root)
            self.assertEqual(stage_process.status(root), 0)
            text = log.getvalue()
            self.assertIn(f"=== X1: running PID {os.getpid()} ===", text)
            self.assertIn("r10x/STATUS_X1\nCOMPLETE", text)
            self.assertIn("entry-05", text)
            self.assertIn("entry-24", text)
            self.assertNotIn("entry-04", text)
            self.assertEqual(inventory(root), before)


@unittest.skipUnless(sys.platform.startswith("linux") and all(
    shutil.which(command) for command in ("bash", "setsid", "nohup")), "Requires Linux setsid and nohup")
class DetachedTests(unittest.TestCase):
    def test_launch_is_nonblocking_rejects_duplicate_and_cleans_up_on_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            launcher = root / "repo/IRRA-main/tools/p4/r23/p4_r23.sh"
            launcher.parent.mkdir(parents=True)
            launcher.write_bytes(LAUNCHER.read_bytes())
            launcher.with_name("driver.py").write_text(FAKE_DRIVER, encoding="utf-8", newline="\n")
            log = root / "p4_r23_out/logs/X1.log"
            pid = log.with_suffix(".pid")
            env = dict(os.environ, STAGE="X1", R23_DETACH="1", SKIP_CONDA="1",
                       P4_ROOT=str(root), P4_REPO=str(root / "repo"),
                       PYTHON=sys.executable, PYTHONPATH=str(CODE))
            env.pop(stage_process.GATE, None)

            def run(**updates):
                return subprocess.run(["bash", str(launcher)], env=dict(env, **updates),
                                      capture_output=True, text=True, encoding="utf-8", timeout=5)

            def wait_for(condition):
                for _ in range(100):
                    if condition():
                        return
                    time.sleep(.1)
                self.fail(f"Timed out waiting for fake stage. Log:\n{log.read_text(encoding='utf-8')}")

            started = run(FAKE_EXIT="0")
            self.assertEqual(started.returncode, 0, started.stderr)
            child = int(re.search(r"PID=(\d+)", started.stdout)[1])
            self.assertEqual(stage_process.read_pid(pid), child)
            wait_for(lambda: "FAKE started" in log.read_text(encoding="utf-8"))
            self.assertNotIn("EXIT", log.read_text(encoding="utf-8"))
            shown = run(STAGE="STATUS", FAKE_EXIT="0", R23_DETACH="0")
            self.assertEqual(shown.returncode, 0, shown.stderr)
            self.assertIn(f"X1: running PID {child}", shown.stdout)
            duplicate = run(FAKE_EXIT="0")
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn("already running", duplicate.stderr)
            wait_for(lambda: not pid.exists())
            self.assertTrue(log.read_text(encoding="utf-8").endswith("EXIT 0\n"))
            self.assertIn("FAKE stderr", log.read_text(encoding="utf-8"))

            stage_process.claim(pid, child)
            started = run(FAKE_EXIT="7")
            self.assertEqual(started.returncode, 0, started.stderr)
            self.assertIn("上次异常结束", started.stderr)
            wait_for(lambda: not pid.exists())
            self.assertTrue(log.read_text(encoding="utf-8").endswith("EXIT 7\n"))


if __name__ == "__main__":
    unittest.main()
