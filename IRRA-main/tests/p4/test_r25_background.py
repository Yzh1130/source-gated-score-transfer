"""Exercise the R25 Bash launcher with a short POSIX fixture phase."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

CODE = Path(__file__).resolve().parents[2]
FAKE_STAGE = """
from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time

from tools.p4.r25.launch import dispatch

@contextmanager
def exclusive(path):
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield

parser = ArgumentParser()
parser.add_argument("--stage")
parser.add_argument("--root", type=Path)
args = parser.parse_args()
out = args.root / "p4_r25_out"
out.mkdir(exist_ok=True)

def task():
    assert args.stage == "E" and os.getpid() == os.getsid(0)
    assert "R25_DETACH" not in os.environ and "R23_DETACH" not in os.environ
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    print("E started", flush=True)
    time.sleep(3)
    (out / "STATUS_E").write_text("COMPLETE", encoding="utf-8")
    return 0

raise SystemExit(dispatch(out, args.stage, task, exclusive, Path(__file__).with_name("p4_r25.sh")))
"""


@unittest.skipUnless(sys.platform.startswith("linux") and all(shutil.which(cmd) for cmd in ("bash", "setsid", "nohup")),
                     "Requires Linux setsid and nohup")
class BackgroundTests(unittest.TestCase):
    def test_real_launcher_uses_r25_detach_and_cleans_child_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            location = repo / "IRRA-main/tools/p4/r25"
            location.mkdir(parents=True)
            script = location / "p4_r25.sh"
            shutil.copyfile(CODE / "tools/p4/r25/p4_r25.sh", script)
            (location / "driver.py").write_text(FAKE_STAGE, encoding="utf-8")
            env = dict(os.environ, P4_ROOT=str(root), P4_REPO=str(repo), PYTHON=sys.executable,
                       STAGE="E", SKIP_CONDA="1", R25_DETACH="1", PYTHONPATH=str(CODE))
            env.pop("R23_LAUNCH_FD", None)

            def run():
                return subprocess.run(["bash", str(script)], env=env, text=True, encoding="utf-8",
                                      capture_output=True, timeout=5)

            started = run()
            self.assertEqual(started.returncode, 0, started.stderr)
            pid = re.search(r"PID=(\d+)", started.stdout)[1]
            out = root / "p4_r25_out"
            path = out / "logs/E.pid"
            self.assertEqual(path.read_text().strip(), pid)
            repeated = run()
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("already running", repeated.stderr)
            deadline = time.monotonic() + 10
            while path.exists() and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertFalse(path.exists())
            self.assertEqual((out / "STATUS_E").read_text(), "COMPLETE")
            self.assertIn("E started\nEXIT 0\n", (out / "logs/E.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
