"""R25 acceptance on synthetic archives and hand-computable rankings."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_r17_archives import archive
from tools.p4.r19 import driver as r19_driver
from tools.p4.r19 import r19_judge
from tools.p4.r25 import driver, record, strata_agg as agg
from tools.p4.r25.common import ASSIGN, FITS, FIXES, METHODS, METRICS, MIXES, SEEDS, TOP, cell_name

CODE = Path(__file__).resolve().parents[2]
TRANSFER = CODE / "tools/p4/transfer"
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"}
CLOCK = ("import numpy,sklearn,torch,runpy,sys,time;"
         "stamp=time.gmtime(1700000000.);strftime=time.strftime;"
         "time.strftime=lambda fmt,*args:strftime(fmt,*(args or (stamp,)));"
         "time.time=lambda:1700000000.;time.perf_counter=lambda:5.;"
         "sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')")


def run(args, timeout=240):
    return subprocess.run([sys.executable, "-B", *map(str, args)], cwd=CODE, env=ENV, encoding="utf-8",
                          capture_output=True, timeout=timeout)


def read_files(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


class RealEvaluatorTests(unittest.TestCase):
    def test_default_and_enabled_preserve_every_legacy_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "legacy"
            np.savez(root / "dev.npz", **archive(2, 1000))
            np.savez(root / "test.npz", **archive(3, 2000))
            np.savez(root / "train.npz", f_ir=np.random.default_rng(4).normal(size=(36, 16)),
                     raw_pids=np.repeat(np.arange(3000, 3012), 3))
            selection = root / "selection.json"
            selection.write_text(json.dumps([dict(split=7001, fold=0, method=method, chosen="(2, 2, 0.3)")
                                             for method in ("QE-DBA", "QEir")]), encoding="utf-8")
            args = ["--b12", ".", "--feats", root, "--base", "dev", "--adapter", "dev", "--assign", "none",
                    "--out", out, "--tag", "synthetic", "--assign_seeds", "7031", "--mixes", "M4", "M5e",
                    "--skip_joint", "--methods", *METHODS, "--grid_preset", "v3", "--tie_break", "bstar",
                    "--link_map", "train_lda", "--train_ir_npz", root / "train.npz", "--test_npz", root / "test.npz",
                    "--test_seed", "7001", "--perq_ext", "--fixed_selection", selection, "--lam_curve",
                    "--r_max", ".999999"]

            def evaluate(name, extra=(), options=args, guarded=False):
                out.mkdir()
                script = TRANSFER / name
                wrapper = ([CODE / "tools/p4/r18/run_frozen.py", "--expect_sha", hashlib.sha256(script.read_bytes()).hexdigest(),
                            "--log", root / "guarded.json", "--"] if guarded else [])
                result = run(["-c", CLOCK, *wrapper, script, *options, *extra])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                files = read_files(out)
                shutil.rmtree(out)
                return files

            old = evaluate("r19_variants.py")
            default = evaluate("r25_strata.py")
            opt_in = evaluate("r25_strata.py", ["--r25_out", root / "records"], guarded=True)
            self.assertTrue((root / "guarded.json").is_file())
            self.assertEqual(set(old), set(default))
            self.assertEqual(set(old), set(opt_in))
            for name, content in old.items():
                self.assertEqual(default[name], content, name)
                self.assertEqual(opt_in[name], content, name)
            query = pickle.loads(old["r17_synthetic_perq_ext.pkl"])["records"]
            for mix in ("M4", "M5e"):
                with np.load(root / "records" / cell_name(7001, mix, 7031), allow_pickle=False) as data:
                    self.assertEqual(tuple(data["methods"]), METHODS + FIXES)
                    self.assertTrue({"gallery", "gallery_id", "availability", "q", "qid"} <= set(data.files))
                    for method in agg.LEGACY:
                        idx = METHODS.index(method)
                        for field in (*METRICS, *TOP):
                            np.testing.assert_array_equal(data[field][idx], query[7001, "test", mix, 7031, method][field])
            expanded_args = [*args]
            expanded_args[expanded_args.index("--mixes") + 1:expanded_args.index("--skip_joint")] = r19_driver.MIXES
            expanded_args[expanded_args.index("--methods") + 1:expanded_args.index("--grid_preset")] = r19_driver.METHODS1
            expanded = pickle.loads(evaluate("r19_variants.py", options=expanded_args)["r17_synthetic_perq_ext.pkl"])["records"]
            for key, values in query.items():
                for name, before in values.items():
                    np.testing.assert_array_equal(expanded[key][name], before)
            incompatible = [*args]
            idx = incompatible.index("--test_npz")
            del incompatible[idx:idx + 2]
            result = run([TRANSFER / "r25_strata.py", *incompatible, "--r25_out", root / "not-created"])
            self.assertEqual(result.returncode, 2)
            self.assertIn("require --test_npz", result.stderr)
            self.assertFalse((root / "not-created").exists())


def matrices():
    gid = np.full(14, 99, dtype=np.int64)
    gid[[0, 12, 4, 2]] = [1, 1, 2, 3]
    av = np.zeros(14, dtype=np.int8)
    av[[4, 12]] = 1
    qid = np.arange(1, 4, dtype=np.int64)
    q = np.arange(20, 23, dtype=np.int32)
    ge = np.arange(30, 44, dtype=np.int32)
    pos = qid[:, None] == gid[None, :]
    ascending = np.broadcast_to(np.arange(14, 0, -1), pos.shape)
    descending = np.broadcast_to(np.arange(1, 15), pos.shape)
    scores = {method: (descending if method in ("QE+M", "A-2f-ctxn") else ascending, None)
              for method in METHODS}
    return scores, q, qid, ge, gid, av, pos


def rank_functions():
    path = TRANSFER / "r19_variants.py"
    namespace = {"np": np, "args": type("Options", (), {"tie_break": "bstar"})()}
    return tuple(r19_judge.extract_function(path, name, namespace) for name in ("order_rows", "ap_r1", "ext_metrics"))


def create_plan(root):
    records = root / "fixture_records"
    records.mkdir()
    funcs = rank_functions()
    rows, old = [], {}
    for fit, mix, assignment in itertools.product(FITS, MIXES, ASSIGN):
        record.write_cell(records, (fit, mix, assignment), matrices()[0], METHODS, FIXES,
                          *matrices()[1:], *funcs)
        path = records / cell_name(fit, mix, assignment)
        archive_rows = old.setdefault(fit, {})
        with np.load(path, allow_pickle=False) as payload:
            for index, method in enumerate(METHODS):
                r = {"q": payload["q"], "qid": payload["qid"]}
                for key in METRICS + TOP:
                    r[key] = payload[key][index]
                archive_rows[(fit, "test", mix, assignment, method)] = r
                rows.append(dict(split=fit, fold=0, evalset="test", mixture=mix, aseed=assignment,
                                 method=method, mAP=r["AP"].mean()))
    units = []
    for fit in FITS:
        arc = root / f"old_{fit}.pkl"
        with arc.open("wb") as stream:
            pickle.dump({"records": old[fit]}, stream)
        for seed in SEEDS:
            directory = root / f"s{seed}_f{fit}"
            dest = directory / "records"
            dest.mkdir(parents=True)
            for path in records.glob(f"f{fit}_*.npz"):
                shutil.copyfile(path, dest / path.name)
            with (directory / "r12_t_cells.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(row for row in rows if row["split"] == fit)
            units.append(dict(scope="rgbt", seed=seed, fit=fit, directory=str(directory), legacy=str(arc),
                              ctx=None if seed == 103 and fit == 7003 else str(arc)))
    plan = root / "plan.json"
    plan.write_text(json.dumps({"units": units}), encoding="utf-8")
    return plan, units


class AnalysisTests(unittest.TestCase):
    def test_hand_ranking_and_strata_via_real_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, units = create_plan(root)
            directory = units[0]["directory"]
            array = agg.read_cell(units[0], MIXES[0], ASSIGN[0])
            np.testing.assert_array_equal(agg.layers(array["qid"], array["gallery_id"], array["availability"]), [0, 1, 2])
            head, joined = METHODS.index("QE-DBA"), (METHODS + FIXES).index(FIXES[0])
            self.assertAlmostEqual(array["AP"][head, 0], 100 * (1 + 2 / 13) / 2)
            self.assertAlmostEqual(array["AP"][joined, 0], 100 * (1 + 2 / 12) / 2)
            for key in ("R1", "R5", "R10"):
                np.testing.assert_array_equal(array[key][head], array[key][joined])
            ir_hit = ((array["top10_av"][joined] == 1) & (array["top10_pos"][joined] == 1)).any(axis=1)
            np.testing.assert_array_equal(ir_hit, [False, True, False])
            destination = root / "summary"
            ok = run([CODE / "tools/p4/r25/strata_agg.py", "--plan", plan, "--out", destination])
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            verdict = json.loads((destination / "r25_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["ctx_unchecked"], ["rgbt/s103_f7003"])
            self.assertEqual(len([r for r in verdict["counts"] if r["mix"] == "A"]), 9)
            for r in verdict["counts"]:
                self.assertEqual(r["n_pairs"], 75 if r["mix"] == "A" else 15)
                self.assertEqual(r["n_id"], 1)
            self.assertLessEqual(len(ok.stdout.splitlines()), 120)
            path = Path(directory) / "records" / cell_name(FITS[0], MIXES[0], ASSIGN[0])
            array["AP"][head, 0] += 1e-6
            np.savez_compressed(path, **array)
            stopped = root / "should-remain-absent"
            bad = run([CODE / "tools/p4/r25/strata_agg.py", "--plan", plan, "--out", stopped])
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("cells.mAP", bad.stderr)
            self.assertFalse(stopped.exists())

    def test_ratio_bootstrap_and_locked_thresholds(self):
        nums, counts = np.array([2., -3., 6., 0.]), np.array([3, 2, 5, 0])
        draw = np.random.default_rng(7).integers(4, size=(4000, 4))
        valid = counts[draw].sum(1) > 0
        exact = (nums.sum() / counts.sum(),
                 *np.percentile(nums[draw[valid]].sum(1) / counts[draw[valid]].sum(1), [2.5, 97.5]))
        np.testing.assert_array_equal(agg.ratio_boot(nums, counts), exact)
        self.assertEqual(agg.v10([(.5, .01, .9)] * 3), "该层逐项门控有额外增益")
        self.assertEqual(agg.v10([(-.5, -.9, -.01)] * 3), "该层逐项门控有损失")
        self.assertEqual(agg.v10([(.5, 0., .9)] * 3), "该层未达到门槛")
        self.assertEqual(agg.v10([(None, None, None)] * 3), "无样本")
        self.assertEqual([agg.v11(x) for x in ([.5] * 3, [.49] * 3, [.51, .49, None])],
                         ["保留多数增益", "保留少数增益", "随种子而变"])
        self.assertIsNone(agg.retention(1., 0.))


class DriverTests(unittest.TestCase):
    def test_p0_checks_both_ranges_and_reports_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = driver.output(root)
            with patch.object(driver, "code_state", return_value={"commit": "fixture", "frozen_sha256": "fixture", "code": {}}):
                self.assertEqual(driver.run_stage(root, out, "P0"), 1)
            result = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["units"]), 18)
            self.assertTrue(result["issues"])
            self.assertEqual({u["scope"] for u in result["units"]}, {"rgbt", "rgbnt"})
            self.assertTrue(all(u["paths"]["legacy"]["exists"] is False for u in result["units"]))

    def test_plan_retains_s1_guards_and_packs_only_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = driver.output(root)
            specs = r19_driver.default_specs(root)
            for scope in ("rgbt", "rgbnt"):
                for seed in SEEDS:
                    config = specs["datasets"][scope][str(seed)]
                    for key in ("dev", "test", "train_ir"):
                        path = Path(config[key])
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b"fixture")
                    for fit in FITS:
                        leaf = f"s{seed}_f{fit}"
                        for path in (Path(config["selection_root"]) / leaf / "r12_fixture_selection.json",
                                     root / driver.HISTORICAL[scope][1] / leaf / "r17_fixture_perq_ext.pkl"):
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(b"fixture")
            signature = {"commit": "fixture", "frozen_sha256": "orig", "code": {str(CODE / driver.EVALUATOR): "new"}}
            with patch.object(driver, "code_state", return_value=signature):
                self.assertEqual(driver.run_stage(root, out, "P0"), 0)
                state = driver.load_plan(root, out)
            self.assertEqual(len(state["units"]), 18)
            for row in state["units"]:
                cmd = row["commands"][0]
                wrapped = row["scope"] == "rgbnt"
                self.assertEqual("--expect_sha" in cmd, wrapped)
                if wrapped:
                    self.assertEqual(cmd[cmd.index("--expect_sha") + 1], "new")
                self.assertTrue({"--fixed_selection", "--link_map", "--train_ir_npz", "--test_seed",
                                 "--lam_curve", "--perq_ext", "--r25_out"} <= set(cmd))
                self.assertFalse({"--nogate_rmax", "--item_cams"} & set(cmd))
            for stage in ("E", "S"):
                (out / f"STATUS_{stage}").write_text("COMPLETE\n", encoding="utf-8")
            fake = ["from pathlib import Path", "import sys",
                    "for name in sys.argv[1:]: Path(name).write_text('summary',encoding='utf-8')"]
            outputs = "counts.csv pooled_counts.csv strata.csv pairs.csv fixed.csv fixed_pairs.csv retention.csv r25_verdict.json r25_verdict.md DIGEST25.txt".split()
            summary = out / "reports"
            runner = driver.Runner(root, out, "PACK", state)
            planned_dirs = [Path(r["directory"]) for r in state["units"]]
            for directory in planned_dirs:
                directory.mkdir(parents=True)
                (directory / "unpackaged.npz").write_bytes(b"fixture")
            runner.unit("S", summary, [out / "plan.json", *planned_dirs],
                        [[sys.executable, "-B", "-c", "\n".join(fake), *(summary / name for name in outputs)]])
            driver.pack(runner, state)
            driver.pack(runner, state)
            bundle = next(out.glob("r25_small_*.tar.gz"))
            with tarfile.open(bundle, "r:gz") as stream:
                self.assertEqual(stream.getnames(), outputs)

    def test_phase_gates_and_hash_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = driver.output(root)
            self.assertEqual(driver.run_stage(root, out, "E"), 1)
            stage = out / "e/rgbt/s101_f7001"
            artifact = stage / "payload"
            input_path = root / "immutable"
            input_path.write_text("frozen", encoding="ascii")
            plan = dict(commit="fixture", code={}, frozen_sha256="fixture", issues=[],
                        inputs=driver.r19.files_of([input_path]),
                        units=[dict(directory=str(stage), scope="rgbt", seed=101, fit=7001, inputs=[str(input_path)],
                                    commands=[[sys.executable, "-B", "-c", "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('new')", str(artifact)]])])
            (out / "STATUS_P0").write_text("COMPLETE\n", encoding="utf-8")
            (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            with patch.object(driver, "plan", return_value={k: v for k, v in plan.items() if k != "inputs"}):
                self.assertEqual(driver.run_stage(root, out, "S"), 1)
                self.assertEqual(driver.run_stage(root, out, "PACK"), 1)
                self.assertEqual(driver.run_stage(root, out, "E"), 0)
                self.assertEqual(driver.run_stage(root, out, "E"), 0)
                self.assertEqual(json.loads((out / "E_units.json").read_text(encoding="utf-8"))["reused"], 1)
                artifact.write_text("tampered", encoding="ascii")
                self.assertEqual(driver.run_stage(root, out, "S"), 1)
                self.assertFalse((out / "reports").exists())
                self.assertEqual(driver.run_stage(root, out, "E"), 0)
                self.assertEqual(artifact.read_text(encoding="ascii"), "new")
                self.assertTrue(any((out / "_stale").rglob("payload")))
                input_path.write_text("changed", encoding="ascii")
                self.assertEqual(driver.run_stage(root, out, "E"), 1)


if __name__ == "__main__":
    unittest.main()
