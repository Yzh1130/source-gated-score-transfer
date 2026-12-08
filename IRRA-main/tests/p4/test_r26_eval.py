"""Run the R26 evaluator on synthetic held-out archives and a hand-worked gallery."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from test_r17_archives import archive
from test_r25 import CLOCK, CODE, TRANSFER, rank_functions, read_files, run
from tools.p4.r19.r19_judge import extract_function
from tools.p4.r25.common import METHODS, METRICS, TOP, cell_name
from tools.p4.r25.record import write_cell
from tools.p4.r26.record import allocation_coefficients, append_allocation


RETAINED = ("QE-DBA", "QE+CtxOnly", "QE+M")
VARIANTS = ("gmean", "perm")
SCRIPT = TRANSFER / "r26_alloc.py"
FIT = 7001
ASSIGN = 7031
SEED_TAG = "rgbt-s101"
MIXTURES = ("M0", "M4", "oneIR", "allIR")
RECORDABLE_R25 = ("M4", "oneIR")


def read_record(directory, mix):
    with np.load(directory / cell_name(FIT, mix, ASSIGN), allow_pickle=False) as payload:
        return dict(payload)


class EvaluatorTests(unittest.TestCase):
    def test_real_evaluation_default_opt_in_and_three_method_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "legacy"
            np.savez(root / "dev.npz", **archive(2, 1000))
            held_out = archive(3, 2000)
            np.savez(root / "test.npz", **held_out)
            np.savez(root / "train.npz", f_ir=np.random.default_rng(4).normal(size=(36, 16)),
                     raw_pids=np.repeat(np.arange(3000, 3012), 3))
            selection = root / "selection.json"
            selection.write_text(json.dumps([dict(split=FIT, fold=0, method="QE-DBA", chosen="(2, 2, 0.3)")]),
                                 encoding="utf-8")
            assignments = root / "assignments.csv"
            with assignments.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("mixture", "seed", "gallery_index", "state"))
                for i in range(len(held_out["clean/img_pids"])):
                    writer.writerow(("oneIR", ASSIGN, i, "rgb_missing" if i == 0 else "clean"))
                    writer.writerow(("allIR", ASSIGN, i, "rgb_missing"))
            args = ["--b12", ".", "--feats", root, "--base", "dev", "--adapter", "dev", "--assign", assignments,
                    "--out", out, "--tag", "synthetic", "--assign_seeds", ASSIGN,
                    "--skip_joint", "--grid_preset", "v3", "--tie_break", "bstar", "--link_map", "train_lda",
                    "--train_ir_npz", root / "train.npz", "--test_npz", root / "test.npz", "--test_seed", FIT,
                    "--perq_ext", "--fixed_selection", selection, "--lam_curve"]

            def evaluate(script, extra=(), methods=METHODS, mixes=RECORDABLE_R25, cap=".999999", guarded=False):
                out.mkdir()
                wrapper = ([CODE / "tools/p4/r18/run_frozen.py", "--expect_sha",
                            hashlib.sha256(script.read_bytes()).hexdigest(), "--log", root / "guarded.json", "--"]
                           if guarded else [])
                result = run(["-c", CLOCK, *wrapper, script, *args, "--mixes", *mixes,
                              "--r_max", cap, "--methods", *methods, *extra])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                files = read_files(out)
                shutil.rmtree(out)
                return files

            old_script = TRANSFER / "r25_strata.py"
            old = evaluate(old_script)
            self.assertEqual(evaluate(SCRIPT), old)
            self.assertEqual(evaluate(old_script, ["--r25_out", root / "old"]), old)
            self.assertEqual(evaluate(SCRIPT, ["--r25_out", root / "r25_compat"]), old)
            allocation_args = ["--r26_alloc", *VARIANTS, "--r26_seed_tag", SEED_TAG]
            self.assertEqual(evaluate(SCRIPT, ["--r25_out", root / "new", *allocation_args], guarded=True), old)

            narrow_args = ["--r25_methods", *RETAINED, "--r25_fix", *allocation_args]
            evaluate(SCRIPT, ["--r25_out", root / "narrow", *narrow_args], methods=RETAINED, mixes=MIXTURES)
            evaluate(SCRIPT, ["--r25_out", root / "equal", *narrow_args], methods=RETAINED, mixes=MIXTURES, cap="0")
            for mix in RECORDABLE_R25:
                old_cell = read_record(root / "old", mix)
                compat = read_record(root / "r25_compat", mix)
                new = read_record(root / "new", mix)
                narrow = read_record(root / "narrow", mix)
                self.assertEqual(set(old_cell), set(compat))
                self.assertEqual(set(new) - set(old_cell), {
                    "r26_methods", "r26_J", "r26_r", "r26_ctx", "r26_pi", "r26_seeds",
                    *(f"r26_{metric}" for metric in METRICS),
                })
                for field, before in old_cell.items():
                    np.testing.assert_array_equal(compat[field], before)
                    np.testing.assert_array_equal(new[field], before)
                    if field in (*METRICS, *TOP, "methods"):
                        before = before[[METHODS.index(name) for name in RETAINED]]
                    np.testing.assert_array_equal(narrow[field], before)
                for field in set(new) - set(old_cell):
                    np.testing.assert_array_equal(narrow[field], new[field])
            for mix in MIXTURES:
                new = read_record(root / "narrow", mix)
                equal = read_record(root / "equal", mix)
                np.testing.assert_array_equal(new["r26_J"], np.flatnonzero(new["availability"] == 1))
                np.testing.assert_array_equal(new["r26_methods"],
                                              ["QE+M-gmean", *(f"QE+M-perm-{n}" for n in range(1, 6))])
                self.assertEqual(new["r26_pi"].shape, (5, len(new["r26_J"])))
                self.assertEqual(new["r26_seeds"].dtype, np.uint64)
                self.assertEqual(new["r26_r"].dtype, np.float64)
                self.assertEqual(new["r26_r"].shape, new["r26_ctx"].shape)
                self.assertEqual(len(set(new["r26_seeds"])), 5)
                for ordinal, (seed, permutation) in enumerate(zip(new["r26_seeds"], new["r26_pi"]), start=1):
                    key = f'["{SEED_TAG}",{FIT},"{mix}",{ASSIGN},{ordinal}]'.encode("utf-8")
                    self.assertEqual(int(seed), int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
                    np.testing.assert_array_equal(permutation, np.random.default_rng(seed).permutation(len(new["r26_J"])))
                    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(new["r26_J"])))
                for metric in METRICS:
                    actual = new[f"r26_{metric}"]
                    self.assertEqual(actual.dtype, new[metric].dtype)
                    self.assertEqual(actual.shape, (6, len(new["q"])))
                    if mix in ("M0", "oneIR", "allIR"):
                        np.testing.assert_array_equal(actual, np.tile(new[metric][RETAINED.index("QE+M")], (6, 1)))
                    np.testing.assert_array_equal(equal[f"r26_{metric}"], np.tile(equal[metric][RETAINED.index("QE+M")], (6, 1)))
                np.testing.assert_array_equal(equal["r26_r"], np.zeros_like(equal["r26_r"]))
                if mix == "M4":
                    self.assertEqual(len({tuple(row) for row in new["r26_pi"]}), 5)
                    self.assertGreater(np.ptp(new["r26_r"]), 0)
                elif mix == "M0":
                    self.assertEqual(new["r26_J"].size, 0)
                elif mix == "oneIR":
                    self.assertEqual(new["r26_J"].size, 1)
                else:
                    self.assertEqual(new["r26_J"].size, new["gallery"].size)
                    np.testing.assert_array_equal(new["r26_r"], np.zeros_like(new["r26_r"]))

    def test_new_options_require_test_and_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "records"
            required = ["--b12", ".", "--feats", ".", "--base", "dev", "--adapter", "dev", "--assign", "none",
                        "--out", ".", "--tag", "invalid"]
            for options in (["--r25_out", target], ["--test_npz", "test.npz"]):
                result = run([SCRIPT, *required, "--r26_alloc", "gmean", *options])
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("R26 options require --test_npz and --r25_out", result.stderr)
                self.assertFalse(target.exists())

    def test_hand_worked_gallery_uses_post_cap_mean_and_same_association(self):
        namespace = {"np": np, "args": SimpleNamespace(r_max=.6)}
        cap = extract_function(SCRIPT, "capped_transfer", namespace)
        post = extract_function(SCRIPT, "post_update", namespace)
        association = np.array([[.75, .25], [.25, .75]])
        base = np.array([[.8, .43, .2, .5], [.2, .9, .8, .3]])
        gid = np.array([1, 2, 1, 2])
        qid = np.array([1, 2])
        complete, j = np.array([0, 1]), np.array([2, 3])
        raw = np.array([.2, .8])[:, None] * association
        applied = post(base, j, complete, raw)
        gallery = {"J": j, "Fi": complete, "r26_association": association}
        scores = {"B*": (base, None), "QE-DBA": (base, None), "QE+M": (applied, raw),
                  "QE+CtxOnly": (base, .1 * association)}
        positives = qid[:, None] == gid
        key = (FIT, "M4", ASSIGN)
        batches = []

        def observe(*args, **kwargs):
            changed = post(*args, **kwargs)
            batches.append((kwargs["mass"], changed))
            return changed

        order, ap_r1, ext = rank_functions()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_cell(directory, key, scores, RETAINED, (), np.arange(2), qid, np.arange(4), gid,
                       np.array([0, 0, 1, 1]), positives, order, ap_r1, ext)
            append_allocation(directory, key, VARIANTS, 5, SEED_TAG, scores, gallery, positives, cap, observe, ap_r1, ext)
            cell = read_record(directory, "M4")
        np.testing.assert_allclose(cell["r26_r"], [.2, .6], rtol=0, atol=1e-15)
        np.testing.assert_allclose(batches[0][0], [.4, .4], rtol=0, atol=1e-15)
        np.testing.assert_allclose(batches[0][1], [[.8, .43, .403, .509], [.2, .9, .63, .47]], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(cell["r26_AP"][0], ap_r1(batches[0][1], positives, base)[0])
        for _, score in batches:
            np.testing.assert_array_equal(score[:, complete], base[:, complete])
        _, first, seeds = allocation_coefficients(cell["r26_r"], key, VARIANTS, 5, SEED_TAG)
        np.testing.assert_array_equal(cell["r26_pi"], first)
        np.testing.assert_array_equal(cell["r26_seeds"], np.asarray(seeds, dtype=np.uint64))
        identical = np.full(5, .123456789)
        versions, _, _ = allocation_coefficients(identical, key, VARIANTS, 5, SEED_TAG)
        for vector in versions.values():
            np.testing.assert_array_equal(vector, identical)


if __name__ == "__main__":
    unittest.main()
