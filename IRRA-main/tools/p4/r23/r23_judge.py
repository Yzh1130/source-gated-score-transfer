"""R23 V9 evaluation using the frozen R19 per-query and bootstrap helpers."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tools.p4.r19 import r19_judge as r19
from tools.p4.r23.training import inside, write_json


RULES = {
    "V9-1": "A: every seed QE+M minus QE-DBA mAP >= +1.0 pp and CI low > 0.",
    "V9-2": "B: every seed QE+M minus QE-DBA mAP and R1 >= -0.3 pp.",
    "V9-3": "Each seed: (A mAP >= +0.5 pp with positive CI and B mAP >= -0.1 pp, B R1 >= -0.3 pp) or (B mAP >= +0.3 pp with positive CI and A mAP and R1 >= -0.3 pp), QE+M minus QE+Const.",
    "label": "重现 if V9-1 and V9-2. 有损失 if any significant negative A mAP or V9-2 fails. 未观察到增益 if V9-1 fails and all A CIs include zero or all A point estimates have absolute value < 1.0 pp. Otherwise 不一致.",
    "bootstrap": "R17/R19 frozen percentile identity-cluster bootstrap, 4000 samples, seed 7. Unrounded percentage points."
}
METHODS = ("B*", "A-2f-ctxn", "QE-DBA", "QE+Const", "QE+M")
PAIRS = (("QE+M", "QE-DBA"), ("QE+M", "QE+Const"), ("QE+M", "QE+CtxOnly"))
METRICS = ("mAP", "R1", "R5", "R10", "mINP")


def classify(pairs):
    if set(map(int, pairs)) != set(r19.SEEDS):
        raise ValueError("V9 requires exactly the three training seeds")
    checks, a_rows = {}, []
    for seed, row in pairs.items():
        m = row["QE+M - QE-DBA"]
        c = row["QE+M - QE+Const"]
        a, b = m["A"]["metrics"], m["B"]["metrics"]
        ca, cb = c["A"]["metrics"], c["B"]["metrics"]
        a_rows.append(a["AP"])
        checks[seed] = {
            "V9-1": a["AP"]["mean"] >= 1.0 and a["AP"]["lo"] > 0,
            "V9-2": min(b["AP"]["mean"], b["R1"]["mean"]) >= -.3,
            "V9-3": (ca["AP"]["mean"] >= .5 and ca["AP"]["lo"] > 0
                     and cb["AP"]["mean"] >= -.1 and cb["R1"]["mean"] >= -.3)
                    or (cb["AP"]["mean"] >= .3 and cb["AP"]["lo"] > 0
                        and min(ca["AP"]["mean"], ca["R1"]["mean"]) >= -.3),
        }
    overall = {key: all(row[key] for row in checks.values()) for key in ("V9-1", "V9-2", "V9-3")}
    if overall["V9-1"] and overall["V9-2"]:
        label = "重现"
    elif not overall["V9-2"] or any(a["mean"] < 0 and a["hi"] < 0 for a in a_rows):
        label = "有损失"
    elif not overall["V9-1"] and (all(a["lo"] <= 0 <= a["hi"] for a in a_rows)
                                  or all(abs(a["mean"]) < 1 for a in a_rows)):
        label = "未观察到增益"
    else:
        label = "不一致"
    return dict(overall, label=label, per_seed=checks)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def reference_m0(root, seed):
    rows, sources = [], {}
    for fit in r19.FITS:
        path = r19.one(root / f"s{seed}_f{fit}", "r12_*_cells.csv")
        subset = [row for row in read_rows(path) if (row["evalset"], row["mixture"], row["method"]) == ("test", "M0", "B*")]
        if sorted((int(row["split"]), int(row["fold"]), int(row["aseed"])) for row in subset) != [
                (fit, 0, assignment) for assignment in r19.ASSIGN_SEEDS]:
            raise ValueError(f"Incomplete original M0 B* for seed {seed}: {path}")
        rows.extend(subset)
        sources[str(path)] = r19.sha256(path)
    scores = {metric: sum(float(row[metric]) for row in rows) / len(rows) for metric in ("mAP", "R1")}
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError("Nonfinite original M0 metric")
    return scores, sources


def selection_and_sources(data, seed, units, inputs):
    sources = {}
    for group, mixes in r19.GROUPS.items():
        rows = [row for row in data.diagnostics if row["method"] == "QE+M"
                and row["mixture"] in mixes]
        expected = {(f, mix, a) for f in r19.FITS for mix in mixes for a in r19.ASSIGN_SEEDS}
        seen = [(int(row["fitting_seed"]), row["mixture"], int(row["aseed"])) for row in rows]
        if not set(seen) <= expected or len(set(seen)) != len(seen):
            raise ValueError(f"Bad source diagnostics for {seed}/{group}")
        masses = []
        for row in rows:
            fraction = float(row["frac_src"])
            right = fraction * float(row["coverage"]) if fraction > 0 else 0.
            wrong = float(row["wrong_mass"])
            if not math.isfinite(right + wrong):
                raise ValueError("Nonfinite source mass in QE+M diagnostics")
            masses.append((right, wrong))
        sources[group] = {
            "same_identity_mass": float(np.mean([x[0] for x in masses])) if masses else None,
            "other_identity_mass": float(np.mean([x[1] for x in masses])) if masses else None,
            "observed_cells": len(masses), "empty_migration_cells": len(expected) - len(masses),
        }
    nearest, fit_diagnostics = [], []
    for fit in r19.FITS:
        directory = units / f"s{seed}_f{fit}"
        map_file = r19.one(directory, "r12_*_maplog.csv")
        log = r19.one(directory, "r17_*_r17log.json")
        for path in (map_file, log):
            inputs[str(path)] = r19.sha256(path)
        nearest.extend(row for row in read_rows(map_file) if row["evalset"] == "test")
        fit_diagnostics.append({"fitting_seed": fit, "r17log": json.loads(log.read_text(encoding="utf-8"))["r17log"]})
    return {"group_migration": sources, "nearest": nearest, "fit_diagnostics": fit_diagnostics}


def collect(units, original):
    report = {"rules": RULES, "absolute": {}, "pairs": {}, "m0": {}, "selections": {},
              "sources": {}, "inputs": {}}
    data_by_seed = {}
    for seed in r19.SEEDS:
        data = r19.SeedData(units, seed)
        data_by_seed[str(seed)] = data
        key = str(seed)
        report["inputs"].update(data.inputs)
        report["absolute"][key] = {
            group: {method: {metric: data.absolute(method, group, "AP" if metric == "mAP" else metric)
                             for metric in METRICS} for method in METHODS} for group in r19.GROUPS}
        report["pairs"][key] = {f"{left} - {right}": {group: data.pair(left, right, group)
                                                      for group in r19.GROUPS} for left, right in PAIRS}
        baseline, sources = reference_m0(original, seed)
        report["inputs"].update(sources)
        report["m0"][key] = {"original": baseline, "dcalign_s1": {
            metric: data.absolute("B*", "M0", "AP" if metric == "mAP" else metric)
            for metric in ("mAP", "R1")}}
        report["selections"][key] = data.selections
        report["sources"][key] = selection_and_sources(data, seed, units, report["inputs"])
    report["verdict"] = classify(report["pairs"])
    by_seed = tuple(report["absolute"].values())
    report["absolute"]["mean"] = {group: {method: {
        metric: sum(row[group][method][metric] for row in by_seed) / len(by_seed)
        for metric in METRICS} for method in METHODS} for group in r19.GROUPS}
    report["m0"]["mean"] = {side: {metric: sum(report["m0"][str(seed)][side][metric]
                                              for seed in r19.SEEDS) / 3
                                       for metric in ("mAP", "R1")} for side in ("original", "dcalign_s1")}
    reference = data_by_seed[str(r19.SEEDS[0])]
    if any(not np.array_equal(item.q, reference.q) or not np.array_equal(item.qid, reference.qid)
           for item in data_by_seed.values()):
        raise ValueError("Training-seed queries differ while building V9 mean intervals")
    report["pairs"]["mean"] = {}
    for left, right in PAIRS:
        report["pairs"]["mean"][f"{left} - {right}"] = {}
        for group, mixes in r19.GROUPS.items():
            metrics = {}
            for metric in r19.METRICS:
                values = np.mean([item.means(left, mixes, metric) - item.means(right, mixes, metric)
                                  for item in data_by_seed.values()], axis=0)
                mean, lo, hi = r19.frozen_boot(values, reference.qid)
                metrics[metric] = dict(mean=mean, lo=lo, hi=hi)
            report["pairs"]["mean"][f"{left} - {right}"][group] = {"metrics": metrics}
    return report


def markdown(report):
    yield "# DCAlign-S1 · V9"
    yield ""
    for rule, description in RULES.items():
        yield f"- {rule} — {description}"
    yield ""
    result = report["verdict"]
    yield f"**{result['label']}** · V9-1={result['V9-1']} · V9-2={result['V9-2']} · V9-3={result['V9-3']}"
    yield ""
    yield "| Seed | Group | Method | mAP | R1 | R5 | R10 | mINP |"
    yield "|---|---|---|---|---|---|---|---|"
    for seed, groups in report["absolute"].items():
        for group, methods in groups.items():
            for method, values in methods.items():
                yield f"| {seed} | {group} | {method} | " + " | ".join(f"{values[k]:.4f}" for k in METRICS) + " |"
    yield ""
    yield "| Seed | Group | Contrast | Metric | Difference | 95% CI |"
    yield "|---|---|---|---|---|---|"
    for seed, pairs in report["pairs"].items():
        for pair, groups in pairs.items():
            for group, values in groups.items():
                for metric, s in values["metrics"].items():
                    yield f"| {seed} | {group} | {pair} | {metric} | {s['mean']:.4f} | [{s['lo']:.4f}, {s['hi']:.4f}] |"
    yield ""
    yield "| Seed | M0 original mAP | M0 original R1 | M0 DCAlign-S1 mAP | M0 DCAlign-S1 R1 |"
    yield "|---|---|---|---|---|"
    for seed, values in report["m0"].items():
        row = [values[side][metric] for side in ("original", "dcalign_s1") for metric in ("mAP", "R1")]
        yield f"| {seed} | " + " | ".join(f"{score:.4f}" for score in row) + " |"
    yield ""
    yield "The JSON includes frozen selection entries, nearest-neighbour accuracies and source masses."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    directory = inside(args.root, args.out)
    md, js = directory / "r23_judge.md", directory / "r23_judge.json"
    if md.exists() or js.exists():
        raise FileExistsError("V9 report exists")
    report = collect(args.units, args.original)
    write_json(js, report)
    with md.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(markdown(report)) + "\n")


if __name__ == "__main__":
    main()
