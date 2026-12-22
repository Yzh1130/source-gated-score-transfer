"""Descriptive seed tables and identity-cluster intervals using the R23 protocol."""
from decimal import Decimal, ROUND_HALF_UP
import pickle
import numpy as np

from tools.p4.r19 import r19_judge as base
from tools.p4.r20.calib import s2_statistic
from tools.p4.r23.r23_judge import classify
from tools.p4.r31 import replay, freeze

COMPARATORS = ("QE-DBA", "QE+Const", "QEir", "QE+EM", "QE+CtxOnly")
METRICS = ("AP", "R1", "R5", "R10", "mINP")
CURVES = ("QE+M@", "QE+Const@", "QE+EM@")


def rounded(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def describe(numbers):
    mean = sum(map(lambda n: Decimal(str(n)), numbers)) / len(numbers)
    sd = float(np.std(numbers, ddof=1))
    return dict(mean=float(mean), std_ddof1=sd, n=len(numbers),
                mean_2dp_HALF_UP=rounded(mean), std_2dp_HALF_UP=rounded(sd))


def interval(values, ids):
    point, lo, hi = base.frozen_boot(values, ids)
    return dict(mean=float(point), lo=float(lo), hi=float(hi))


def align(ref, data):
    if not np.array_equal(ref[0], data.q) or not np.array_equal(ref[1], data.qid):
        raise ValueError("Query order differs")


def points(data):
    # R19 deliberately skips curve records. Only R31 curve runs carry all three families.
    for fit in base.FITS:
        path = base.one(data.root / f"s{data.seed}_f{fit}", "r17_*_perq_ext.pkl")
        with path.open("rb") as stream:
            rows = pickle.load(stream)["records"]
        for (s, es, mix, a, name), row in rows.items():
            if es == "test" and name.startswith(CURVES):
                if s != fit or not np.array_equal(row["q"], data.q) or not np.array_equal(row["qid"], data.qid):
                    raise ValueError(f"Curve alignment differs {path}")
                data.units[fit][mix, a, name] = row
    return sorted({k[2] for k in data.units[base.FITS[0]] if k[2].startswith(CURVES)})


def frontier(rows):
    def xy(prefix):
        return [(max(0., -v["R10"]["delta"]["mean"]), v["AP"]["delta"]["mean"])
                for k, v in rows.items() if k.startswith(prefix)]
    return {other: s2_statistic(xy(CURVES[0]), xy(other)) for other in CURVES[1:]}


def aggregate(path, mode="table", baseline=None):
    result = dict(inputs={}, absolute={}, pairs={}, curves={}, frontier={})
    totals, diffs, raw, ref = {}, {}, {}, None
    for s in base.SEEDS:
        key = str(s)
        data = base.SeedData(path, s)
        if ref is None:
            ref = (data.q.copy(), data.qid.copy())
        align(ref, data)
        result["inputs"].update(data.inputs)
        stats = result["absolute"][key] = {}
        m0 = {k[2] for k in data.units[base.FITS[0]] if k[0] == "M0"}
        names = sorted(data.methods) if mode == "table" else replay.LINK
        for group in ("A", "B", "M0"):
            stats[group] = {}
            for name in names:
                metrics = ("AP", "R1") if group == "M0" else METRICS if mode == "table" else ("AP", "R10")
                entry = stats[group][name] = {}
                for metric in metrics:
                    # R18 m0m: pure transfer heads have no receiver in M0.
                    effective = "B*" if group == "M0" and name not in m0 else name
                    value = data.absolute(effective, group, metric)
                    tag = "mAP" if metric == "AP" else metric
                    entry[tag] = value
                    totals.setdefault((group, name, tag), []).append(value)
                    if baseline is not None:
                        delta = value - baseline["absolute"][key][group][name][tag]
                        entry["delta_" + tag] = delta
                        totals.setdefault((group, name, "delta_" + tag), []).append(delta)
        if mode == "table":
            paired = result["pairs"][key] = {}
            for other in COMPARATORS:
                pair = "QE+M - " + other
                paired[pair] = {}
                for group, mixes in base.GROUPS.items():
                    table = paired[pair][group] = {"metrics": {}}
                    for metric in ("AP", "R1", "R10") if group == "A" else ("AP", "R1"):
                        delta = data.means("QE+M", mixes, metric) - data.means(other, mixes, metric)
                        table["metrics"][metric] = interval(delta, ref[1])
                        diffs.setdefault((pair, group, metric), []).append(delta)
        elif mode == "curve":
            labels = points(data)
            if any(not any(k.startswith(p) for k in labels) for p in CURVES):
                raise ValueError("Missing curve")
            for group, mixes in base.GROUPS.items():
                for name in labels:
                    for metric in ("AP", "R1", "R10"):
                        values = data.means(name, mixes, metric)
                        delta = values - data.means("QE-DBA", mixes, metric)
                        raw.setdefault((group, name, metric), []).append((values, delta))
        del data
    means = result["absolute"]["mean"] = {}
    for (group, name, metric), values in totals.items():
        if len(values) != 3:
            raise ValueError("Incomplete training seeds")
        means.setdefault(group, {}).setdefault(name, {})[metric] = describe(values)
    if mode == "table":
        result["V9"] = classify(result["pairs"])
        pairs = result["pairs"]["mean"] = {}
        for (pair, group, metric), arrays in diffs.items():
            pairs.setdefault(pair, {}).setdefault(group, {"metrics": {}})["metrics"][metric] = interval(
                np.mean(arrays, axis=0), ref[1])
    for (group, name, metric), values in raw.items():
        if len(values) != 3:
            raise ValueError("Incomplete curve seeds")
        for label, (absolute, delta) in zip((*map(str, base.SEEDS), "mean"), values + [np.mean(values, axis=0)]):
            result["curves"].setdefault(label, {}).setdefault(group, {}).setdefault(name, {})[metric] = dict(
                absolute=interval(absolute, ref[1]), delta=interval(delta, ref[1]))
    for key, groups in result["curves"].items():
        result["frontier"][key] = frontier(groups["A"])
    return result


def summary(out):
    t1 = freeze.read(out / "T1.json")
    result = dict(tables={}, supplement={}, regression=t1["REGRESSION_FAIL"], excluded=t1["excluded"])
    for ds in replay.DATA:
        tables = result["tables"][ds] = {}
        for encoder in replay.ENCODERS[ds]:
            if encoder not in t1["excluded"]:
                tables[encoder] = aggregate(out / "T1" / encoder / ds)
        supplement = result["supplement"][ds] = {}
        for variant in ("L1", "L2", "curve"):
            supplement[variant] = aggregate(out / "T1b" / variant / ds, variant, tables["mlm1"])
    return result
