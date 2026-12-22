"""CPU-only regressions for recovery of a partially written R31 run."""
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest
from tools.p4.r31 import digest, driver as d, enc_judge

@pytest.mark.parametrize("script,error", [
    ("p.write_bytes(b'abc')", None), ("p.write_bytes(b'abc');sys.exit(7)", "Exit 7.*driver.log"),
    ("pass", "Missing data product.*payload"), ("p.touch()", "Empty data product.*payload")])
def test_exit_and_products(tmp_path, script, error):
    path = tmp_path / "unit"
    argv = [sys.executable, "-B", "-c", "import sys,pathlib;p=pathlib.Path(sys.argv[2]);" + script,
            "--output", str(path / "payload")]
    def call():
        return d.unit(tmp_path, dict(path=str(path), argv=argv), dict(inputs={}), "frozen", 0)
    if error:
        with pytest.raises((RuntimeError, FileNotFoundError, ValueError), match=error):
            call()
        assert not (path / "manifest.json").exists()
    else:
        assert not call()["reused"] and call()["reused"]
        assert (path / "driver.log").stat().st_size == 0
        (path / "driver.log").unlink()
        assert not call()["reused"]
