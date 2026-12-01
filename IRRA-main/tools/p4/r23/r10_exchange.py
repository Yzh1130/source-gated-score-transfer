"""Offline paired top-k exchange statistics for existing evaluation archives."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import pickle

import numpy as np

from tools.p4.r19 import r19_judge as frozen

PAIRS = (
    ("QE-DBA", "QE+M"), ("QE-DBA", "QE+Const"), ("QE+Const", "QE+M"),
    ("B*", "QE-DBA"), ("B*", "A-2f-ctxn"), ("QE+M-dH", "QE+M"),
)
METRICS = ("R1", "R5", "R10")
FIELDS = ("before", "after", "up", "down", "net", "both_hit", "both_miss")
SCOPES = {
    "rgbt": ("p4_r22_out/s1/rgbt", "p4_r17_out/const"),
    "rgbnt": ("p4_r22_out/s1/rgbnt", "p4_r18_out/const"),
    "rgbnt_subset": ("p4_r22_out/s1/rgbnt_subset", "p4_r18_out/subset/const"),
}
SOURCES = ("r22", "legacy")
MIXES = tuple(dict.fromkeys(x for group in frozen.GROUPS.values() for x in group))
QE_PAIR = ("QE-DBA", "QE+M")
RULES = {
    "unit": "Test records, exact q and qid alignment; binary hit indicators.",
    "weighting": "Equal weight for 15 fit/assignment cells per mixture, then equal mixture and training-seed weights.",
    "interval": "Paired identity-cluster percentile bootstrap; 4000 resamples, seed 7.",
    "tolerances": {"net": 1e-12, "cells_percentage_points": 1e-6, "cross_source": 1e-9},
}


@dataclass(frozen=True)
class Unit:
    source: str
    scope: str
    seed: int
    fit: int
    records: Path
    cells: tuple[Path, ...]

    @property
    def name(self):
        return f"{self.source}/{self.scope}/s{self.seed}_f{self.fit}"


class ArrayRecords(pickle.Unpickler):
    """Read local archive dictionaries and NumPy arrays, without arbitrary classes."""
    def find_class(self, module, name):
        numpy_core = "numpy._core" if hasattr(np, "_core") else "numpy.core"
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} \
                and name in {"_reconstruct", "scalar"}:
            return getattr(import_module(numpy_core + ".multiarray"), name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return getattr(import_module(numpy_core + ".numeric"), name)
        raise pickle.UnpicklingError(f"Unsupported archive object: {module}.{name}")


def discover(root):
    units, missing = [], []
    for scope, parents in SCOPES.items():
        for source, relative in zip(SOURCES, parents):
            parent = root / relative
            if not parent.exists():
                missing.append({"source": source, "scope": scope, "path": relative})
                continue
            if not parent.is_dir() or parent.resolve() != parent:
                raise ValueError(f"Invalid source directory: {parent}")
            for seed in frozen.SEEDS:
                for fit in frozen.FITS:
                    directory = parent / f"s{seed}_f{fit}"
                    pattern = "r17*perq_ext.pkl" if source == "legacy" else "*perq_ext.pkl"
                    records = sorted(directory.glob(pattern))
                    if len(records) != 1:
                        raise ValueError(f"Expected one {pattern} in {directory}, found {len(records)}")
                    cells = tuple(p for p in sorted(directory.glob("*_cells.csv"))
                                  if not p.name.endswith("_diag_cells.csv"))
                    for path in (*records, *cells):
                        if not path.is_file() or path.resolve() != path:
                            raise ValueError(f"Invalid input path: {path}")
                    units.append(Unit(source, scope, seed, fit, records[0], cells))
    return units, missing


def hit_vector(record, metric, source, length):
    def valid(value, shape):
        arr = np.asarray(value)
        if arr.shape != shape or not np.isin(arr, (0, 1)).all():
            raise ValueError(f"Invalid binary {metric} shape or values")
        return arr.astype(bool)

    direct = valid(record[metric], (length,)) if metric in record else None
    if source == "legacy" and metric == "R10" and "top10_pos" in record:
        shape = np.shape(record["top10_pos"])
        if len(shape) != 2 or shape[0] != length or not 1 <= shape[1] <= 10:
            raise ValueError("Invalid top10_pos shape")
        top = valid(record["top10_pos"], shape).any(axis=1)
        if direct is not None and not np.array_equal(top, direct):
            raise ValueError("Legacy top10_pos disagrees with R10")
        return top
    return direct


def read_unit(unit):
    with unit.records.open("rb") as stream:
        payload = ArrayRecords(stream).load()
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, dict):
        raise ValueError(f"{unit.name} has no records dictionary")
    found = {}
    for key, record in records.items():
        if not isinstance(key, tuple) or len(key) != 5:
            raise ValueError(f"{unit.name} record key must have five fields")
        fit, split, mix, assignment, method = key
        if split != "test" or mix not in MIXES or method not in {m for p in PAIRS for m in p}:
            continue
        if fit != unit.fit or assignment not in frozen.ASSIGN_SEEDS:
            raise ValueError(f"{unit.name} unexpected fit or assignment seed")
        q, qid = (np.asarray(record[k]) for k in ("q", "qid"))
        if (q.ndim != 1 or q.dtype.kind not in "iu" or qid.shape != q.shape or
                qid.dtype.kind not in "iuUS" or not len(q) or len(np.unique(q)) != len(q)):
            raise ValueError(f"{unit.name} invalid query identity metadata")
        order = np.argsort(q, kind="stable")
        vectors = {}
        for metric in METRICS:
            vector = hit_vector(record, metric, unit.source, len(q))
            if vector is not None:
                vectors[metric] = vector[order]
        found[mix, int(assignment), method] = (q[order], qid[order], vectors)
    return found


def aligned(first, second, label):
    if not all(np.array_equal(x, y) for x, y in zip(first, second)):
        raise ValueError(f"{label}: q or qid alignment differs")


def outcomes(left, right):
    up, down = ~left & right, left & ~right
    net = up.astype(np.int8) - down
    result = np.column_stack((left, right, up, down, net, left & right, ~left & ~right))
    return result.astype(np.int8, copy=False)


def check_net(point, direct):
    up, down, net = point[2:5]
    if abs(net - (up - down)) > 1e-12 or abs(net - direct) > 1e-12:
        raise ValueError("net != up - down or direct paired R10 difference")


def cell_scores(unit):
    if len(unit.cells) != 1:
        raise ValueError(f"{unit.name}: expected one matching cells.csv, found {len(unit.cells)}")
    values = {}
    with unit.cells[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evalset"] != "test" or row["method"] not in QE_PAIR:
                continue
            key = (row["mixture"], int(row["aseed"]), row["method"])
            if key in values or int(row["split"]) != unit.fit or int(row["fold"]) != 0:
                raise ValueError(f"{unit.name}: duplicated or misaligned cells.csv row")
            value = float(row["R10"])
            if not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"{unit.name}: invalid percentage R10")
            values[key] = value
    return values


@dataclass
class Aggregate:
    q: np.ndarray
    qid: np.ndarray
    total: np.ndarray
    cells: int = 0


def accrue(unit, accumulators, missing_cells):
    records = read_unit(unit)
    reference = None
    for mix in MIXES:
        for aseed in frozen.ASSIGN_SEEDS:
            for pair in PAIRS:
                key = (unit.source, unit.scope, unit.seed, mix, pair)
                left, right = [records.get((mix, aseed, m)) for m in pair]
                if left is None or right is None:
                    missing_cells[(key, "methods")] = missing_cells.get((key, "methods"), 0) + 1
                    continue
                aligned(left[:2], right[:2], f"{unit.name}/{mix}/{aseed}/{pair}")
                for metric in METRICS:
                    a, b = [r[2].get(metric) for r in (left, right)]
                    if a is None or b is None:
                        if metric == "R10":
                            raise ValueError(f"{unit.name}/{mix}/{aseed}/{pair} lacks R10")
                        missing_cells[(key, metric)] = missing_cells.get((key, metric), 0) + 1
                        continue
                    value = outcomes(a, b)
                    if metric == "R10":
                        try:
                            check_net(value.mean(axis=0), b.mean() - a.mean())
                        except ValueError as error:
                            raise ValueError(f"{unit.name}/{mix}/{aseed}/{pair}: {error}") from error
                        if pair == QE_PAIR:
                            if reference is None:
                                reference = cell_scores(unit)
                            expected = reference.get((mix, aseed, pair[0])), reference.get((mix, aseed, pair[1]))
                            if any(x is None for x in expected):
                                raise ValueError(f"{unit.name}/{mix}/{aseed}: missing QE pair in cells.csv")
                            if abs(100 * value[:, 4].mean() - (expected[1] - expected[0])) > 1e-6:
                                raise ValueError(f"{unit.name}/{mix}/{aseed}: R10 net differs from cells.csv")
                    full_key = (*key, metric)
                    if full_key not in accumulators:
                        accumulators[full_key] = Aggregate(*left[:2], np.zeros_like(value, dtype=np.int32))
                    agg = accumulators[full_key]
                    aligned((agg.q, agg.qid), left[:2], f"{unit.name}/{mix}/{aseed}/{pair}/{metric}")
                    agg.total += value
                    agg.cells += 1
    return reference is not None


def summary_row(source, scope, seed, group, pair, metric, qid, values, n):
    point = dict(zip(FIELDS, map(float, values.mean(axis=0))))
    intervals = {}
    for name in ("up", "down", "net"):
        mid, lo, hi = frozen.frozen_boot(values[:, FIELDS.index(name)], qid)
        if abs(mid - point[name]) > 1e-12:
            raise ValueError(f"{scope}/{seed}/{group}/{pair}/{metric}: bootstrap point differs")
        intervals[name] = [lo, hi]
    return dict(source=source, scope=scope, seed=seed, group=group, before_method=pair[0],
                after_method=pair[1], metric=metric, n=n, **point, ci95=intervals)


def check_cross_sources(rows):
    pairs = {}
    for row in rows:
        key = tuple(row[k] for k in ("scope", "seed", "group", "before_method", "after_method", "metric"))
        pairs.setdefault(key, {})[row["source"]] = row
    checks = 0
    for key, sources in pairs.items():
        if len(sources) < 2:
            continue
        a, b = (sources[x] for x in SOURCES)
        gap = [abs(a[k] - b[k]) for k in FIELDS]
        gap += [abs(x-y) for k in a["ci95"] for x,y in zip(a["ci95"][k], b["ci95"][k])]
        if a["n"] != b["n"] or max(gap) > 1e-9:
            raise ValueError(f"X1 r22/legacy disagreement for {key}; max difference={max(gap):.12g}")
        checks += 1
    return checks


def evaluate(root, after_unit=lambda: None):
    units, missing_scopes = discover(root)
    accumulators, missing_cells, missing_rows = {}, {}, []
    input_facts, rows = {}, []
    groups_present = {(u.source, u.scope) for u in units}
    try:
        for unit in units:
            try:
                used_cells = accrue(unit, accumulators, missing_cells)
            finally:
                after_unit()
            for path in (unit.records, *(unit.cells if used_cells else ())):
                label = path.relative_to(root).as_posix()
                input_facts[label] = {"sha256": frozen.sha256(path), "bytes": path.stat().st_size}
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid archive for {unit.name}: {error}") from error

    expected = len(frozen.FITS) * len(frozen.ASSIGN_SEEDS)
    for source, scope in sorted(groups_present):
        for pair in PAIRS:
            for metric in METRICS:
                for group, mixes in frozen.GROUPS.items():
                    seeds = {}
                    for seed in frozen.SEEDS:
                        entries = [accumulators.pop((source, scope, seed, mix, pair, metric), None)
                                   for mix in mixes]
                        incomplete = {m: 0 if v is None else v.cells for m, v in zip(mixes, entries)
                                      if v is None or v.cells != expected}
                        if incomplete:
                            missing_rows.append(dict(source=source, scope=scope, seed=seed, group=group,
                                                     pair=pair, metric=metric, cells_present=incomplete,
                                                     cells_expected_per_mixture=expected))
                            continue
                        first = entries[0]
                        for value in entries[1:]:
                            aligned((first.q, first.qid), (value.q, value.qid), f"{scope}/{seed}/{pair}/{metric}")
                        per_q = np.mean([v.total / v.cells for v in entries], axis=0)
                        n = len(first.q) * expected * len(mixes)
                        seeds[seed] = (first.q, first.qid, per_q, n)
                        rows.append(summary_row(source, scope, seed, group, pair, metric, first.qid, per_q, n))
                    if len(seeds) == len(frozen.SEEDS):
                        first = seeds[frozen.SEEDS[0]]
                        for value in seeds.values():
                            aligned(first[:2], value[:2], f"{scope}/three seeds/{pair}/{metric}")
                        per_q = np.mean([v[2] for v in seeds.values()], axis=0)
                        rows.append(summary_row(source, scope, "mean", group, pair, metric,
                                                first[1], per_q, sum(v[3] for v in seeds.values())))
    checks = check_cross_sources(rows)
    deficits = [{"source": key[0], "scope": key[1], "seed": key[2], "mixture": key[3],
                 "pair": key[4], "field": what, "missing_cells": count}
                for (key, what), count in missing_cells.items()]
    return dict(stage="X1", rules=RULES, inputs=input_facts, units=len(units), rows=rows,
                cross_source_checks=checks, missing_scopes=missing_scopes,
                unavailable_cells=deficits, incomplete_rows=missing_rows)


def write(directory, result):
    output = {
        "r10_exchange.csv",
        "r10_exchange.json",
        "r10_exchange.md",
    }
    if any((directory / name).exists() for name in output):
        raise FileExistsError("X1 will not overwrite an existing report")
    rows = result["rows"]
    idfields = ("source", "scope", "seed", "group", "before_method", "after_method", "metric", "n")
    interval_fields = tuple(f"{k}_{edge}" for k in ("up", "down", "net") for edge in ("lo", "hi"))
    with (directory / "r10_exchange.csv").open("x", encoding="utf-8", newline="") as stream:
        csv_rows = csv.DictWriter(stream, (*idfields, *FIELDS, *interval_fields), lineterminator="\n")
        csv_rows.writeheader()
        for row in rows:
            flat = {k: v for k, v in row.items() if k != "ci95"}
            flat.update({f"{k}_{edge}": v for k, ci in row["ci95"].items() for edge, v in zip(("lo", "hi"), ci)})
            csv_rows.writerow(flat)
    with (directory / "r10_exchange.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (directory / "r10_exchange.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("# R10 exchange\n\nEffects and intervals in percentage points; CSV and JSON use proportions.\n")
        for title, subset in (("Three-seed means", [r for r in rows if r["seed"] == "mean"]),
                              ("Per-seed results", [r for r in rows if r["seed"] != "mean"])):
            cols = (*idfields, *FIELDS, "up CI95", "down CI95", "net CI95")
            stream.write(f"\n## {title}\n\n| " + " | ".join(cols) + " |\n")
            stream.write("|" + "---|" * len(cols) + "\n")
            for r in subset:
                values = [str(r[k]) for k in idfields] + [f"{100*r[k]:.4f}" for k in FIELDS]
                values += ["[" + ", ".join(f"{100*v:.4f}" for v in r["ci95"][k]) + "]"
                           for k in ("up", "down", "net")]
                stream.write("| " + " | ".join(values) + " |\n")
        stream.write("\n## Availability\n\n")
        for item in result["missing_scopes"]:
            stream.write(f"- Missing range: {item['source']}/{item['scope']} ({item['path']}).\n")
        for item in result["incomplete_rows"]:
            stream.write(f"- Incomplete: {item['source']}/{item['scope']}/{item['seed']}/{item['group']}/"
                         f"{' to '.join(item['pair'])}/{item['metric']}; "
                         f"{item['cells_present']} of {item['cells_expected_per_mixture']} cells per mixture.\n")
        stream.write(f"- Cross-source comparisons checked: {result['cross_source_checks']}.\n")
