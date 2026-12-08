"""Run the R26 aggregation CLI on paired synthetic archive cells."""

import json
import os
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tools.p4.r25.common import ASSIGN, FITS, METHODS as R25_METHODS, METRICS, MIXES, SCOPES, SEEDS, cell_name
from tools.p4.r26 import alloc_agg as agg


def fixture(scope, fit, mix, assignment, seed):
    q, qid = np.arange(4, dtype=np.int32), np.array([10, 20, 30, 30])
    gallery = np.arange(6, dtype=np.int32)
    gid = np.array([10, 10, 20, 40, 40, 30])
    av = np.array([0, 1, 1, 0, 1, 2], dtype=np.int8)
    shift = (fit - FITS[0]) + MIXES.index(mix) + (assignment - ASSIGN[0]) + (seed - SEEDS[0])
    db = np.array([10., 20., 30., 40.]) + shift
    ctx = db + 1
    qe = ctx + np.array([2., 4., 6., 8.])
    if scope == "rgbnt" and seed == 103:
        qe -= 5.
    base_ap = np.stack((db, ctx, qe))
    extra_ap = np.stack((ctx + 1, ctx, ctx + 4))
    hits = np.array([[0, 1, 0, 1], [1, 1, 0, 1], [1, 1, 1, 1]], dtype=np.uint8)
    common = dict(schema=1, fit=fit, mixture=mix, assignment=assignment, q=q, qid=qid, gallery=gallery,
                  gallery_id=gid, availability=av)
    payload = dict(common, methods=agg.BASE, AP=base_ap, R1=hits, R5=hits, R10=hits, mINP=base_ap / 2,
                   r26_methods=(agg.GMEAN, f"{agg.PERM}-1", f"{agg.PERM}-2"),
                   r26_AP=extra_ap, r26_R1=hits, r26_R5=hits, r26_R10=hits, r26_mINP=extra_ap / 2,
                   r26_J=np.array([1, 2, 4], dtype=np.int32),
                   r26_r=np.array([.2, .4, .9]), r26_ctx=np.full(3, .25),
                   r26_pi=np.array([[2, 0, 1], [1, 2, 0]]), r26_seeds=np.array([100, 101], dtype=np.uint64))
    old_rows = [payload[metric][agg.BASE.index(name)] if name in agg.BASE else np.zeros_like(payload[metric][0])
                for metric, name in product(METRICS, R25_METHODS)]
    archive = dict(common, methods=R25_METHODS, **dict(zip(METRICS, np.stack(old_rows).reshape(5, len(R25_METHODS), 4))))
    return payload, archive


class AggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.plan = cls.root / "plan.json"
        units = []
        for scope, seed, fit in product(SCOPES, SEEDS, FITS):
            key = Path(scope) / f"s{seed}_f{fit}"
            directory = cls.root / "R26" / key
            archive = cls.root / "R25" / key / "records"
            (directory / "records").mkdir(parents=True)
            archive.mkdir(parents=True)
            units.append(dict(scope=scope, seed=seed, fit=fit, directory=str(directory), archive=str(archive)))
            for mix, assignment in product(MIXES, ASSIGN):
                payload, previous = fixture(scope, fit, mix, assignment, seed)
                name = cell_name(fit, mix, assignment)
                np.savez_compressed(directory / "records" / name, **payload)
                np.savez_compressed(archive / name, **previous)
        cls.plan.write_text(json.dumps(dict(units=units)), encoding="utf-8")
        cls.first_archive = Path(units[0]["archive"]) / cell_name(FITS[0], MIXES[0], ASSIGN[0])

    def invoke(self, name):
        out = self.root / name
        run = subprocess.run(
            [sys.executable, "-B", str(Path(agg.__file__)), "--plan", str(self.plan), "--out", str(out)],
            encoding="utf-8",
            capture_output=True,
            timeout=120,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        return out, run

    def test_cli_tables_and_deterministic_intervals(self):
        out, run = self.invoke("summary")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(set(path.name for path in out.iterdir()), set(agg.REPORT_FILES))
        text = (out / "r26_verdict.md").read_text(encoding="utf-8")
        self.assertEqual(run.stdout, text)
        self.assertLessEqual(len(text.splitlines()), 100)
        report = json.loads((out / "r26_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["regression"]), set(SCOPES))
        self.assertTrue(all(value == 0 for scope in report["regression"].values() for value in scope.values()))
        self.assertEqual(report["permutations"], 2)
        for scope, seed, (group, metric) in product(SCOPES, SEEDS, agg.PAIR_METRICS):
            rows = {row["pair"]: row["point"] for row in report["pairs"]
                    if (row["scope"], row["seed"], row["group"], row["metric"]) == (scope, seed, group, metric)}
            self.assertAlmostEqual(rows["D0"], rows["D1"] + rows["D3"], places=9)
            if metric == "AP":
                gains = {"D1": -1., "D2": -2., "D3": 1., "D0": 0.} if scope == "rgbnt" and seed == 103 else {
                    "D1": 4., "D2": 3., "D3": 1., "D0": 5.}
                self.assertEqual(rows, gains)
        row = next(row for row in report["absolute"] if
                   (row["scope"], row["group"], row["method"], row["seed"]) == ("rgbt", "A", "QE-DBA", "mean"))
        self.assertEqual(row["mAP"], 31.)
        self.assertEqual(row["mAP_sd"], 1.)
        self.assertEqual({row["rho"] for row in report["shares"]}, {None, .8})
        self.assertIn("rgbnt,103,-1.0,0.0,无定义", (out / "shares.csv").read_text(encoding="utf-8"))
        self.assertIn("| A mAP ρ | 0.8000 | 0.8000 | 无定义 | — |", text)
        d1 = [row for row in report["strata_pairs"] if row["scope"] == "rgbt" and row["seed"] == 101
              and row["pair"] == "D1"]
        self.assertEqual([(row["layer"], row["point"]) for row in d1], list(zip(("有来源", "无来源", "其余"), (1., 3., 6.))))
        coefs = next(row for row in report["coefficients"] if row["scope"] == "rgbt" and row["seed"] == 101)
        np.testing.assert_allclose([coefs[k] for k in agg.COEFFICIENTS], [.5, np.std([.2, .4, .9]), .55, .4, .25])
        self.assertEqual([coefs[k + "_cells"] for k in agg.COEFFICIENTS], [15] * len(agg.COEFFICIENTS))
        self.assertEqual(report["verdict"]["V12-1 D1"]["label"], "图库内分配有贡献")
        self.assertEqual(report["verdict"]["V12-2"]["label"], "增益多数来自图库内分配")
        self.assertEqual(report["verdict"]["V12-3"]["label"], "逐项分配减轻了无来源层的损失")
        self.assertTrue(all(row["scope"] == "rgbt" for item in report["verdict"].values() for row in item["seeds"]))

        saved = (out / "DIGEST26.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum(line.startswith("input ") for line in saved), 1441)
        self.assertEqual(sum(line.startswith("output ") for line in saved), len(agg.REPORT_FILES) - 1)
        self.assertTrue(any(line.endswith(str(self.first_archive)) for line in saved))
        repeated, again = self.invoke("repeat")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(again.stdout, run.stdout)
        self.assertEqual((repeated / "r26_verdict.json").read_bytes(), (out / "r26_verdict.json").read_bytes())

    def test_corrupt_archive_stops_before_creating_tables(self):
        data = self.first_archive.read_bytes()
        self.addCleanup(self.first_archive.write_bytes, data)
        with np.load(self.first_archive, allow_pickle=False) as source:
            payload = {key: source[key] for key in source.files}
        payload["AP"][R25_METHODS.index("QE-DBA"), 0] += .01
        np.savez_compressed(self.first_archive, **payload)
        out, run = self.invoke("bad")
        self.assertEqual(run.returncode, 1)
        self.assertIn("QE-DBA.AP max difference", run.stderr)
        self.assertEqual(run.stdout, "")
        self.assertFalse(out.exists())

    def test_missing_archive_stops_before_creating_tables(self):
        backup = self.first_archive.with_suffix(".bak")
        self.first_archive.rename(backup)
        self.addCleanup(backup.rename, self.first_archive)
        out, run = self.invoke("missing")
        self.assertEqual(run.returncode, 1)
        self.assertIn(self.first_archive.name, run.stderr)
        self.assertFalse(out.exists())

    def test_verdict_boundaries(self):
        self.assertEqual(agg.allocation_label([(1, 2)] * 3), "图库内分配有贡献")
        self.assertEqual(agg.allocation_label([(-1, 0), (-1, 1), (0, 1)]), "未见图库内分配的贡献")
        self.assertEqual(agg.allocation_label([(-2, -1)] * 3), "未见图库内分配的贡献")
        self.assertEqual(agg.allocation_label([(-2, -1), (-1, 0), (1, 2)]), "随种子而变")
        self.assertEqual(agg.share_label([.5, .5, .6]), "增益多数来自图库内分配")
        self.assertEqual(agg.share_label([.1, .49, .49999]), "增益多数来自图库平均强度")
        self.assertEqual(agg.share_label([.4, .5, .6]), "随种子而变")
        self.assertEqual(agg.share_label([None, .5, .6]), "无定义")
        self.assertEqual(agg.r25.retention(1, 0), None)
        self.assertEqual(agg.r25.retention(1, -1), None)
        self.assertEqual(agg.no_source_label([(1, 2)] * 3), "逐项分配减轻了无来源层的损失")
        self.assertEqual(agg.no_source_label([(1, 2), (0, 1), (1, 2)]), "未证实")
        self.assertEqual(agg.no_source_label([(None, None), (1, 2), (1, 2)]), "未证实")


if __name__ == "__main__":
    unittest.main()
