"""Synthetic R10 exchange, archive agreement, and stage checks."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import pickle
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.p4.r19 import r19_judge as frozen
from tools.p4.r23 import r10_exchange as x
from tools.p4.r23 import driver


def fixture(root, source, mismatch=False, wrong_cells=False):
    root = Path(root).resolve()
    parent = root / x.SCOPES["rgbt"][x.SOURCES.index(source)]
    before = np.array([0, 0, 1, 1], dtype=np.uint8)
    swapped = np.array([1, 1, 0, 1], dtype=np.uint8)
    for seed in frozen.SEEDS:
        for fit in frozen.FITS:
            directory = parent / f"s{seed}_f{fit}"
            directory.mkdir(parents=True)
            records, rows = {}, []
            for mix in x.MIXES:
                for aseed in frozen.ASSIGN_SEEDS:
                    exchange = (mix == "M4" and aseed == 7031 and fit == 7001 and seed in (101, 103))
                    after = swapped if exchange and not mismatch else before
                    for method, hits in zip(x.QE_PAIR, (before, after)):
                        record = {"q": np.arange(4), "qid": np.array([10, 10, 20, 30])}
                        record.update({metric: hits for metric in x.METRICS})
                        if source == "legacy":
                            record["top10_pos"] = np.pad(hits[:, None], ((0, 0), (0, 9)))
                            del record["R10"]
                            # Legacy and current inputs may store a different query order.
                            record = {k: v[::-1] for k, v in record.items()}
                        records[fit, "test", mix, aseed, method] = record
                        r10 = 100 * hits.mean()
                        if wrong_cells and seed == 101 and fit == 7001 and method == "QE+M":
                            r10 += 1
                        rows.append(dict(split=fit, fold=0, evalset="test", mixture=mix,
                                         aseed=aseed, method=method, R10=r10))
            with (directory / "r17_synthetic_perq_ext.pkl").open("wb") as stream:
                pickle.dump({"records": records}, stream, protocol=pickle.HIGHEST_PROTOCOL)
            with (directory / "r12_synthetic_cells.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    return parent


def one(report, source="r22", seed=101, group="A", metric="R10"):
    rows = [r for r in report["rows"] if (r["source"], r["scope"], r["seed"], r["group"], r["metric"])
            == (source, "rgbt", seed, group, metric)]
    if len(rows) != 1:
        raise AssertionError(rows)
    return rows[0]


class R10ExchangeTests(unittest.TestCase):
    def test_outcomes_and_exact_identity(self):
        a = np.array([0, 0, 1, 1], dtype=bool)
        b = np.array([1, 1, 0, 1], dtype=bool)
        vals = x.outcomes(a, b).mean(axis=0)
        np.testing.assert_array_equal(vals, [0.5, 0.75, 0.5, 0.25, 0.25, 0.25, 0.0])
        x.check_net(vals, b.mean() - a.mean())
        vals[4] = 0
        with self.assertRaisesRegex(ValueError, "direct paired"):
            x.check_net(vals, b.mean() - a.mean())

    def test_equal_weights_known_counts_and_cluster_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22")
            fixture(root, "legacy")
            r = x.evaluate(root)
            self.assertEqual(r["units"], 18)
            self.assertEqual(len(r["missing_scopes"]), 4)
            self.assertEqual(r["cross_source_checks"], 24)
            self.assertEqual(len(r["inputs"]), 36)
            self.assertTrue(all({"sha256", "bytes"} == set(v) for v in r["inputs"].values()))
            row = one(r)
            self.assertEqual(row["n"], 4 * 15 * 5)
            self.assertAlmostEqual(row["up"], .5 / 75)
            self.assertAlmostEqual(row["down"], .25 / 75)
            self.assertAlmostEqual(row["net"], .25 / 75)
            self.assertAlmostEqual(one(r, seed="mean")["net"], 2 * .25 / (3 * 75))
            self.assertEqual(one(r, group="B")["net"], 0)
            self.assertEqual(one(r, metric="R5")["net"], row["net"])
            self.assertEqual(one(r, metric="R1")["net"], row["net"])
            ids = np.array([10, 10, 20, 30])
            expected = frozen.frozen_boot(np.array([1, 1, -1, 0]) / 75., ids)
            np.testing.assert_allclose(row["ci95"]["net"], expected[1:], rtol=0, atol=1e-14)
            self.assertEqual(row["ci95"], one(r, source="legacy")["ci95"])
            manual = np.random.default_rng(7)
            draws = manual.integers(0, 3, size=(4000, 3))
            ratios = np.array([2., -1., 0.])[draws].sum(1) / np.array([2., 1., 1.])[draws].sum(1)
            np.testing.assert_allclose(row["ci95"]["net"], np.percentile(ratios / 75., [2.5, 97.5]),
                                       rtol=0, atol=1e-14)

    def test_csv_net_and_cross_source_checks_are_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22", wrong_cells=True)
            with self.assertRaisesRegex(ValueError, "differs from cells.csv"):
                x.evaluate(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22")
            fixture(root, "legacy", mismatch=True)
            with self.assertRaisesRegex(ValueError, "r22/legacy disagreement"):
                x.evaluate(root)

    def test_direct_check_fails_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22")
            real = x.outcomes
            def broken(a, b):
                stats = real(a, b)
                stats[:, 4] = 1
                return stats
            with patch.object(x, "outcomes", broken), self.assertRaisesRegex(ValueError, "direct paired"):
                x.evaluate(root)

    def test_missing_scope_and_ambiguous_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            r = x.evaluate(root)
            self.assertEqual(r["rows"], [])
            self.assertEqual(len(r["missing_scopes"]), 6)
            parent = fixture(root, "r22")
            (parent / "s101_f7001/duplicate_perq_ext.pkl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Expected one"):
                x.discover(root)

    def test_x1_stage_resume_guard_and_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22")
            old = root / "r13_inputs"
            old.mkdir()
            sentinel = old / "marker.txt"
            sentinel.write_text("input", encoding="utf-8")
            self.assertEqual(driver.main(["--stage", "X1", "--root", str(root)]), 0)
            out = root / "p4_r23_out"
            stage = out / "r10x"
            self.assertEqual((stage / "STATUS_X1").read_text(encoding="utf-8").strip(), "COMPLETE")
            digest = hashlib.sha256((stage / "r10_exchange.csv").read_bytes()).hexdigest()
            self.assertEqual(driver.main(["--stage", "X1", "--root", str(root)]), 0)
            self.assertEqual(hashlib.sha256((stage / "r10_exchange.csv").read_bytes()).hexdigest(), digest)
            self.assertIn("reused verified output", (out / "logs/X1.log").read_text(encoding="utf-8"))
            for name in ("weights.pth", "feats.npz", "perq_ext.pkl", "tensor.pt", "STATUS_weights.pth"):
                (stage / name).write_bytes(b"excluded")
            small = ("reports/T2/r23_judge.md", "enc2/configs/s101.yaml", "logs/T1.log", "STATUS_T2")
            for path in small:
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("synthetic", encoding="utf-8")
            self.assertEqual(driver.main(["--stage", "PACK", "--root", str(root)]), 0)
            with tarfile.open(root / "r23_small.tar") as packed:
                names = packed.getnames()
            self.assertIn("p4_r23_out/r10x/r10_exchange.csv", names)
            self.assertTrue(set(f"p4_r23_out/{path}" for path in small).issubset(names))
            self.assertFalse(any(Path(n).suffix in (".pth", ".pt", ".npz", ".pkl") for n in names))
            self.assertEqual(driver.main(["--stage", "PACK", "--root", str(root)]), 1)
            sentinel.write_text("changed", encoding="utf-8")
            self.assertEqual(driver.main(["--stage", "X1", "--root", str(root)]), 1)
            self.assertIn("r13_inputs/marker.txt", (out / "logs/X1.log").read_text(encoding="utf-8"))

    def test_guard_detects_change_at_stage_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22")
            (root / "r13_inputs").mkdir()
            sentinel = root / "r13_inputs/marker.txt"
            sentinel.write_text("input", encoding="utf-8")
            accrue = x.accrue

            def modified_input(*args):
                result = accrue(*args)
                sentinel.write_text("changed", encoding="utf-8")
                return result

            with (
                patch.object(x, "accrue", side_effect=modified_input) as run_unit,
                patch.object(driver, "protected", wraps=driver.protected) as scans,
            ):
                self.assertEqual(driver.main(["--stage", "X1", "--root", str(root)]), 1)
            self.assertEqual(run_unit.call_count, 9)
            self.assertEqual(scans.call_count, 2)
            stage = root / "p4_r23_out/r10x"
            self.assertIn("r13_inputs/marker.txt", (stage / "STATUS_X1").read_text(encoding="utf-8"))
            self.assertFalse((stage / ".done").exists())

    def test_x1_stage_status_on_check_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root, "r22", wrong_cells=True)
            self.assertEqual(driver.main(["--stage", "X1", "--root", str(root)]), 1)
            stage = root / "p4_r23_out/r10x"
            self.assertIn("differs from cells.csv", (stage / "STATUS_X1").read_text(encoding="utf-8"))
            self.assertFalse((stage / ".done").exists())
            self.assertFalse((stage / "r10_exchange.json").exists())


if __name__ == "__main__":
    unittest.main()
