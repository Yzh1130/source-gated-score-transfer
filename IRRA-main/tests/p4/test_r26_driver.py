"""Exercise stage checks, hashed reuse, and the real Bash launcher."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.p4.r26 import driver


class StageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = driver.output(self.root)
        self.terminal = io.StringIO()
        capture = contextlib.ExitStack()
        self.addCleanup(capture.close)
        capture.enter_context(contextlib.redirect_stdout(self.terminal))
        capture.enter_context(contextlib.redirect_stderr(self.terminal))

    def test_gates_and_preflight_input_list(self):
        with patch.object(driver, "code_state",
                          return_value={"commit": "test", "code": {str(driver.CODE / driver.EVALUATOR): "abc"}}):
            self.assertEqual(driver.run_stage(self.root, self.out, "E"), 1)
            self.assertIn("P0 must be COMPLETE", self.terminal.getvalue())
            self.assertEqual(driver.run_stage(self.root, self.out, "P0"), 1)
        state = json.loads((self.out / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(state["units"]), 18)
        self.assertEqual(sum(len(unit["archive_missing"]) for unit in state["units"]), 720)
        self.assertTrue(all(not unit["commands"] for unit in state["units"]))
        self.assertEqual({p.name for p in self.root.iterdir()}, {"p4_r26_out"})
        (self.out / "STATUS_P0").write_text("COMPLETE\n", encoding="utf-8")
        with patch.object(driver, "load_plan", return_value={"commit": "test", "code": {}}):
            self.assertEqual(driver.run_stage(self.root, self.out, "S"), 1)
            self.assertEqual(driver.run_stage(self.root, self.out, "PACK"), 1)
        self.assertIn("E must be COMPLETE", (self.out / "STATUS_S").read_text(encoding="utf-8"))
        self.assertIn("S must be COMPLETE", (self.out / "STATUS_PACK").read_text(encoding="utf-8"))

    def test_command_uses_rgbnt_hash_guard_and_distinct_seed_tags(self):
        specs = driver.r19.default_specs(self.root)["datasets"]
        for scope, seed in (("rgbt", 101), ("rgbnt", 102)):
            cfg = dict(specs[scope][str(seed)], selection=str(self.root / "choice.json"))
            label = f"r26-{scope}-s{seed}"
            cmd, inputs = driver.evaluation_command(cfg, seed, 7002, self.out / scope, label, "sha")
            self.assertEqual("--expect_sha" in cmd, scope == "rgbnt")
            if scope == "rgbnt":
                self.assertEqual(cmd[cmd.index("--expect_sha") + 1], "sha")
            self.assertIn(str(driver.CODE / driver.EVALUATOR), cmd)
            self.assertEqual(cmd[cmd.index("--methods") + 1:cmd.index("--grid_preset")], list(driver.METHODS))
            self.assertEqual(cmd[cmd.index("--test_seed") + 1], "7002")
            self.assertEqual(cmd[-7:], ["--r26_alloc", "gmean", "perm", "--r26_permutations",
                                       "5", "--r26_seed_tag", label])
            self.assertEqual(inputs[-1], cfg["selection"])

    def test_unit_reuse_and_preservation_after_tampering(self):
        archived = self.root / "prior"
        archived.write_bytes(b"original")
        directory = self.out / "e" / "rgbt" / "s101_f7001"
        cmd = [sys.executable, "-B", "-c",
               "import os,sys; from pathlib import Path; "
               "assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'; "
               "assert os.environ['OPENBLAS_NUM_THREADS'] == '1'; "
               "Path(sys.argv[1]).write_bytes(b'expected')", str(directory / "test-output")]
        state = {"commit": "test", "code": {}, "inputs": driver.r19.files_of([archived]),
                 "units": [{"scope": "rgbt", "seed": 101, "fit": 7001, "directory": str(directory),
                            "inputs": [str(archived)], "commands": [cmd]}]}
        for expected in ({"complete": 1, "reused": 0}, {"complete": 0, "reused": 1}):
            runner = driver.Runner(self.root, self.out, "E", state)
            driver.evaluate(runner, state)
            self.assertEqual(json.loads((self.out / "E_units.json").read_text(encoding="utf-8")), expected)
        (directory / "test-output").write_bytes(b"tampered")
        driver.evaluate(driver.Runner(self.root, self.out, "E", state), state)
        self.assertEqual((directory / "test-output").read_bytes(), b"expected")
        self.assertEqual([p.read_bytes() for p in (self.out / "_stale").rglob("test-output")], [b"tampered"])
        self.assertEqual(archived.read_bytes(), b"original")


FAKE_E = """\
import os
from pathlib import Path
import time

from tools.p4.r26 import driver

def task():
    assert os.getpid() == os.getsid(0)
    assert all(name not in os.environ for name in ("R23_DETACH", "R26_DETACH"))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    print("fake E started", flush=True)
    time.sleep(3)

driver.evaluate = lambda runner, state: task()
driver.load_plan = lambda root, out: {"code": {}, "commit": "test"}
driver.LAUNCHER = Path(__file__).with_name("p4_r26.sh")
raise SystemExit(driver.main())
"""


@unittest.skipUnless(sys.platform.startswith("linux") and all(shutil.which(cmd) for cmd in ("bash", "setsid", "nohup")),
                     "Requires Linux setsid and nohup")
class BackgroundTests(unittest.TestCase):
    def test_real_launcher_uses_detach_and_refuses_duplicate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            repo = root / "repo"
            location = repo / "IRRA-main/tools/p4/r26"
            location.mkdir(parents=True)
            shell = location / "p4_r26.sh"
            shutil.copyfile(driver.LAUNCHER, shell)
            (location / "driver.py").write_text(FAKE_E, encoding="utf-8")
            env = dict(os.environ, P4_ROOT=str(root), P4_REPO=str(repo), PYTHON=sys.executable,
                       STAGE="E", SKIP_CONDA="1", R26_DETACH="1", PYTHONPATH=str(driver.CODE))
            env.pop("R23_LAUNCH_FD", None)

            def run():
                return subprocess.run(["bash", str(shell)], env=env, capture_output=True,
                                      encoding="utf-8", timeout=10)

            start = run()
            self.assertEqual(start.returncode, 0, start.stderr)
            pid = re.search(r"PID=(\d+)", start.stdout)[1]
            out = root / "p4_r26_out"
            pid_file = out / "logs/E.pid"
            self.assertEqual(pid_file.read_text().strip(), pid)
            repeated = run()
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("already running", repeated.stderr)
            deadline = time.monotonic() + 10
            while pid_file.exists() and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertFalse(pid_file.exists())
            self.assertEqual((out / "STATUS_E").read_text().strip(), "COMPLETE")
            self.assertIn("fake E started\nEXIT 0\n", (out / "logs/E.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
