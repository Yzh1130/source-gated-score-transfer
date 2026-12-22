from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_r20_driver import make_fixture
from tools.p4.r29 import driver as d


def test_parity(tmp_path):
    make_fixture(tmp_path)
    for ds in d.old.DATASETS:
        cfg = d.base.default_spec(tmp_path)["datasets"][ds]["101"]
        with np.load(cfg["dev"]) as data:
            arrays = dict(data)
        for state in ("clean", "rgb_noise_010", "ir_noise_010", "rgb_blur_k7", "ir_blur_k7"):
            arrays[state + "/f_fused"] = sum(arrays.get(state + "/" + k, arrays["clean/" + k]).astype("d")
                                               for k in ("f_rgb", "f_ir"))
        np.savez(cfg["dev"], **arrays)
        dirs = []
        for mode in ("original", "plain", "fused", "missing"):
            out = tmp_path / ds / mode
            out.mkdir(parents=True)
            cmd, _ = d.old.command_for(SimpleNamespace(code=d.CODE), cfg, ds, 101, 2026, out,
                                        ["M4", "M4id"], [2026], None, p0=True, grid="dev")
            if mode != "original":
                d.replace_script(cmd)
            if mode in ("fused", "missing"):
                cmd.append("--fused_complete")
            if mode == "missing":
                arrays.pop("ir_blur_k7/f_fused")
                np.savez(cfg["dev"], **arrays)
            result = subprocess.run(cmd, cwd=d.CODE, capture_output=True)
            if mode == "missing":
                assert result.returncode and b"ir_blur_k7/f_fused" in result.stderr
                continue
            assert result.returncode == 0, result.stderr[-1500:]
            dirs.append(out)
        for folder in dirs[1:]:
            d.old.compare(dirs[0], folder, ds + "_s101_split2026", "exact")
