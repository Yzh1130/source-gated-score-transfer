"""Post hoc R25 regression, strata, fixed-prefix estimates and judgments."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))

from tools.p4.r19 import r19_judge as r19
from tools.p4.r23.r10_exchange import ArrayRecords
from tools.p4.r25.common import ASSIGN, FITS, FIXES, LAYERS, METHODS, METRICS, MIXES, PAIRS, SEEDS, TOP, cell_name

RULES = {
    "V10": ("V10（来源分层）。对有来源层与无来源层分别判读“逐项门控相对图库级强度”："
            "记 d 为该层上 QE+M − QE+CtxOnly 的 AP 差。"
            "三个训练种子都满足 d 不低于 +0.5 且区间下界大于 0：记“该层逐项门控有额外增益”；"
            "三个训练种子都满足 d 不高于 −0.5 且区间上界小于 0：记“该层逐项门控有损失”；"
            "其余：记“该层未达到门槛”，并原样列出三个种子的 d 与区间。"
            "同样的三档规则另用于“逐项门控相对常数迁移”（QE+M − QE+Const）。"
            "某一层在某个范围内对数为 0 时，该层记“无样本”，不判读。"
            "仅红外正样本的前 10 名命中率与 R10 只作描述，不设门槛。"),
    "V11": ("V11（固定前 10 名）。对每个组合，按 A 组 mAP 的保留比例 ρ："
            "三个训练种子都不低于 0.5 记“保留多数增益”；三个训练种子都低于 0.5 记“保留少数增益”；"
            "其余记“随种子而变”。组合的 R1、R5、R10 与“头”方法相同是构造上的性质，只作正确性核对，不作为结果。"
            "另报告组合 QE-DBA>QE+M 在 B 组上相对 QE-DBA 的 mAP 差是否不低于 −0.3（三个种子）。"),
}
LEGACY = ("QE-DBA", "QE+M", "QE+Const")
STRATA_METRICS = (*METRICS, "IR10")
PAIR_METRICS = ("AP", "R10", "IR10")
FIXED_METHODS = ("B*", "A-2f-ctxn", "QE-DBA", "QE+M", *FIXES)
TOL = 1e-9


def layers(qid, gid, availability):
    only_ir = np.isin(qid, gid[availability == 1])
    complete = np.isin(qid, gid[availability == 0])
    return np.where(only_ir, np.where(complete, 0, 1), 2)


def ratio_boot(numerator, denominator, draws=4000, seed=7):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    total = denominator.sum()
    if not total:
        return (None, None, None)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, draws, 64):
        sample = rng.integers(len(denominator), size=(min(64, draws - start), len(denominator)))
        count = denominator[sample].sum(axis=1)
        valid = count > 0
        values.extend(numerator[sample].sum(axis=1)[valid] / count[valid])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(numerator.sum() / total), float(low), float(high)


def v10(rows):
    if any(d is None or d[0] is None for d in rows):
        return "无样本"
    if all(d >= .5 and lo > 0 for d, lo, _ in rows):
        return "该层逐项门控有额外增益"
    if all(d <= -.5 and hi < 0 for d, _, hi in rows):
        return "该层逐项门控有损失"
    return "该层未达到门槛"


def retention(gain, original):
    return gain / original if original > 0 else None


def v11(values):
    if all(p is not None and p >= .5 for p in values):
        return "保留多数增益"
    if all(p is not None and p < .5 for p in values):
        return "保留少数增益"
    return "随种子而变"


def read_cell(unit, mix, assignment):
    path = Path(unit["directory"]) / "records" / cell_name(unit["fit"], mix, assignment)
    with np.load(path, allow_pickle=False) as items:
        return {name: items[name] for name in items.files}


def cell_values(payload, methods, metrics=METRICS):
    values = np.stack([payload[k] * (100. if k in ("R1", "R5", "R10") else 1.) for k in metrics], axis=-1)
    positions = {name: i for i, name in enumerate(payload["methods"].tolist())}
    return values[[positions[name] for name in methods]]


def max_difference(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Different array shapes or nonfinite values in regression")
    return float(np.max(np.abs(a - b), initial=0.))


def check(a, b, key, maxima, limit=0.):
    gap = max_difference(a, b)
    maxima[key] = max(maxima.get(key, 0.), gap)
    if gap > limit:
        raise ValueError(f"{key} max difference {gap:.17g} > {limit:g}")


def archived(path):
    with Path(path).open("rb") as stream:
        return ArrayRecords(stream).load()["records"]


def align(payload, old):
    q = payload["q"]
    old_order = np.argsort(old["q"])
    if not np.array_equal(np.asarray(old["q"])[old_order], q) or not np.array_equal(np.asarray(old["qid"])[old_order], payload["qid"]):
        raise ValueError("Archived and R25 query identifiers differ")
    return old_order


def validate_cell(payload, unit, mix, assignment):
    expected = (unit["fit"], mix, assignment)
    if payload["schema"] != 1 or (payload["fit"].item(), payload["mixture"].item(), payload["assignment"].item()) != expected:
        raise ValueError("Cell provenance does not match its filename")
    if tuple(payload["methods"]) != METHODS + FIXES:
        raise ValueError("Missing, unexpected or unordered methods")
    q, qid, g, gid, av = (payload[key] for key in ("q", "qid", "gallery", "gallery_id", "availability"))
    if (q.ndim != 1 or not len(q) or g.ndim != 1 or not len(g) or np.any(np.diff(q) <= 0)
            or np.any(np.diff(g) <= 0) or q.shape != qid.shape or g.shape != gid.shape or g.shape != av.shape
            or not np.isin(av, (0, 1, 2)).all()):
        raise ValueError("Invalid query/gallery alignment or availability")
    count = len(METHODS) + len(FIXES)
    for metric in METRICS:
        arr = payload[metric]
        if arr.shape != (count, len(q)) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {metric} shape or values")
        if metric in ("R1", "R5", "R10") and not np.isin(arr, (0, 1)).all():
            raise ValueError(f"Invalid binary metric: {metric}")
    top, top_av, pos = (payload[key] for key in TOP)
    if any(array.shape != (count, len(q), min(10, len(g))) for array in (top, top_av, pos)):
        raise ValueError("Invalid top-10 shape")
    indices = np.searchsorted(g, top)
    if indices.max() >= len(g) or not np.array_equal(g[indices], top) or not np.array_equal(av[indices], top_av):
        raise ValueError("Top-10 indices/availability disagree with gallery")
    if not np.array_equal(gid[indices] == qid[None, :, None], pos) or np.any(np.diff(np.sort(top, axis=-1), axis=-1) == 0):
        raise ValueError("Invalid top-10 positives or duplicate gallery indices")
    return layers(qid, gid, av)


def validate(units):
    maxima, missing, inputs = defaultdict(dict), [], set()
    for unit in units:
        scope, seed, fit = (unit[k] for k in ("scope", "seed", "fit"))
        directory = Path(unit["directory"])
        cells = r19.one(directory, "r12_*_cells.csv")
        inputs.update(map(Path, (unit["legacy"], cells)))
        legacy = archived(unit["legacy"])
        ctx = archived(unit["ctx"]) if unit["ctx"] else None
        if ctx is None:
            missing.append(f"{scope}/s{seed}_f{fit}")
        else:
            inputs.add(Path(unit["ctx"]))
        rows = {}
        with cells.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["evalset"] != "test" or row["method"] not in METHODS:
                    continue
                key = (row["mixture"], int(row["aseed"]), row["method"])
                if key in rows or (int(row["split"]), int(row["fold"])) != (fit, 0):
                    raise ValueError(f"Duplicate or incorrect evaluation key: {cells} {key}")
                rows[key] = float(row["mAP"])
        for mix, assignment in itertools.product(MIXES, ASSIGN):
            try:
                path = directory / "records" / cell_name(fit, mix, assignment)
                inputs.add(path)
                payload = read_cell(unit, mix, assignment)
                groups = validate_cell(payload, unit, mix, assignment)
                bucket = maxima[scope]
                check(np.bincount(groups, minlength=3).sum(), len(groups), "layer_count", bucket)
                names = tuple(payload["methods"])
                for name in METHODS:
                    recent = names.index(name)
                    check(payload["AP"][recent].mean(), rows[(mix, assignment, name)], "cells.mAP", bucket, TOL)
                    source = legacy if name in LEGACY else ctx if name == "QE+CtxOnly" else None
                    if source is None:
                        continue
                    reference = source[(fit, "test", mix, assignment, name)]
                    order = align(payload, reference)
                    for metric in ("AP", "R1", "R5", "R10", *TOP) if name in LEGACY else ("AP", "R1", "R5", "R10"):
                        check(payload[metric][recent], np.asarray(reference[metric])[order],
                              f"{name}.{metric}", bucket, TOL if metric == "AP" else 0.)
                for pair in FIXES:
                    for metric in ("R1", "R5", "R10", *TOP):
                        check(payload[metric][names.index(pair)], payload[metric][names.index(pair.partition(">")[0])],
                              f"{pair}.{metric}", bucket)
            except (KeyError, ValueError, OSError) as error:
                raise ValueError(f"{scope}/s{seed}_f{fit}/{mix}/{assignment}: {error}") from error
        del legacy, ctx
    return dict(maxima), missing, inputs


class Bucket:
    def __init__(self, n_id):
        self.counts = np.zeros(n_id, dtype=np.int64)
        self.sums = np.zeros((n_id, len(METHODS), len(STRATA_METRICS)))
        self.queries = set()

    def add(self, groups, q, values):
        np.add.at(self.counts, groups, 1)
        np.add.at(self.sums, groups, values)
        self.queries.update(q.tolist())

    def counts_row(self):
        return dict(n_pairs=int(self.counts.sum()), n_q=len(self.queries), n_id=int(np.count_nonzero(self.counts)))

    def means(self):
        total = self.counts.sum()
        return self.sums.sum(axis=0) / total if total else np.full(self.sums.shape[1:], np.nan)

    def pairs(self, left, right, metric):
        left, right, metric = METHODS.index(left), METHODS.index(right), STRATA_METRICS.index(metric)
        return ratio_boot(self.sums[:, left, metric] - self.sums[:, right, metric], self.counts)


def mean(values):
    vals = list(values)
    return float(np.mean(vals)) if all(value is not None and np.isfinite(value) for value in vals) else None


def record_seed(scope, seed, seed_units, report):
    by_fit = {unit["fit"]: unit for unit in seed_units}
    initial = read_cell(by_fit[FITS[0]], MIXES[0], ASSIGN[0])
    q, qid = initial["q"], initial["qid"]
    identities, cluster = np.unique(qid, return_inverse=True)
    strata = {(mix, level): Bucket(len(identities)) for mix in (*r19.A, "A") for level in LAYERS}
    fixed = {group: np.zeros((len(FIXED_METHODS), len(q), len(METRICS))) for group in r19.GROUPS}
    for group, mixtures in r19.GROUPS.items():
        for mix, fit, assignment in itertools.product(mixtures, FITS, ASSIGN):
            data = read_cell(by_fit[fit], mix, assignment)
            if not (np.array_equal(data["q"], q) and np.array_equal(data["qid"], qid)):
                raise ValueError(f"Changes in query alignment across {scope}/s{seed}")
            fixed[group] += cell_values(data, FIXED_METHODS)
            if group != "A":
                continue
            strata_values = cell_values(data, METHODS)
            ir10 = ((data["top10_av"][:len(METHODS)] == 1) & (data["top10_pos"][:len(METHODS)] == 1)).any(axis=-1) * 100.
            features = np.concatenate((strata_values, ir10[:, :, None]), axis=-1).transpose(1, 0, 2)
            mask = layers(qid, data["gallery_id"], data["availability"])
            for idx, level in enumerate(LAYERS):
                take = mask == idx
                for target in (mix, "A"):
                    strata[target, level].add(cluster[take], q[take], features[take])
        fixed[group] /= len(mixtures) * len(FITS) * len(ASSIGN)

    for (mix, level), bucket in strata.items():
        info = dict(scope=scope, seed=seed, mix=mix, layer=level, **bucket.counts_row())
        report["counts"].append(info)
        for name, metrics in zip(METHODS, bucket.means()):
            for metric, value in zip(STRATA_METRICS, metrics):
                result = float(value) if np.isfinite(value) and not (metric == "IR10" and level == LAYERS[2]) else None
                report["strata"].append(dict(info, method=name, metric=metric, value=result))
        if mix == "A":
            for (left, right), metric in itertools.product(PAIRS, PAIR_METRICS):
                if metric == "IR10" and level == LAYERS[2]:
                    continue
                d, lo, hi = bucket.pairs(left, right, metric)
                report["pairs"].append(dict(info, left=left, right=right, metric=metric, point=d, lo=lo, hi=hi))
    for group, values in fixed.items():
        aps = dict(zip(FIXED_METHODS, values[:, :, 0]))
        common = dict(scope=scope, seed=seed, group=group)
        for method, row in zip(FIXED_METHODS, values.mean(axis=1)):
            report["fixed"].append(dict(common, method=method, **{k: float(v) for k, v in zip(METRICS, row)}))
        for pair in FIXES:
            head, tail = pair.split(">")
            for ref in (head, tail):
                result = r19.frozen_boot(aps[pair] - aps[ref], qid)
                report["fixed_pairs"].append(dict(common, method=pair, reference=ref,
                                                  **{k: float(v) for k, v in zip(("point", "lo", "hi"), result)}))
            if group == "A":
                original = float((aps[tail] - aps[head]).mean())
                gain = float((aps[pair] - aps[head]).mean())
                report["retention"].append(dict(common, method=pair, original_gain=original, fixed_gain=gain,
                                                rho=retention(gain, original)))
    return {(mix, level): set(identities[bucket.counts > 0].tolist()) for (mix, level), bucket in strata.items()}


def averages(report):
    groups = {
        "strata": (("scope", "mix", "layer", "method", "metric"), ("value",)),
        "pairs": (("scope", "mix", "layer", "left", "right", "metric"), ("point",)),
        "fixed": (("scope", "group", "method"), METRICS),
        "fixed_pairs": (("scope", "group", "method", "reference"), ("point",)),
    }
    for table, (keys, fields) in groups.items():
        bins = defaultdict(list)
        for row in report[table]:
            bins[tuple(row[k] for k in keys)].append(row)
        for key, rows in bins.items():
            assert {row["seed"] for row in rows} == set(SEEDS)
            report[table].append(dict(zip(keys, key), seed="mean",
                                      **{f: mean(row[f] for row in rows) for f in fields}))


def judgments(report, scopes):
    output = {}
    for scope in scopes:
        result = {"V10": {}, "V11": {}}
        for level, right in itertools.product(LAYERS[:2], ("QE+CtxOnly", "QE+Const")):
            rows = [row for row in report["pairs"] if row["scope"] == scope and row["layer"] == level
                    and row["metric"] == "AP" and row["left"] == "QE+M" and row["right"] == right and row["seed"] in SEEDS]
            result["V10"][f"{level}/QE+M−{right}"] = dict(label=v10([(r["point"], r["lo"], r["hi"]) for r in rows]), seeds=rows)
        for pair in FIXES:
            rows = [row for row in report["retention"] if row["scope"] == scope and row["method"] == pair]
            result["V11"][pair] = dict(label=v11([row["rho"] for row in rows]), seeds=rows)
        b = [row for row in report["fixed_pairs"] if row["scope"] == scope and row["group"] == "B"
             and row["method"] == FIXES[0] and row["reference"] == "QE-DBA" and row["seed"] in SEEDS]
        result["V11"]["B/QE-DBA>QE+M−QE-DBA"] = dict(all_seeds_ge_minus_point_3=all(row["point"] >= -.3 for row in b), seeds=b)
        output[scope] = result
    return output


def fmt(value):
    return "无定义" if value is None else f"{value:.4f}"


def intervals(rows):
    return " | ".join(f"{r['seed']} {fmt(r['point'])}" + (f" [{fmt(r['lo'])}, {fmt(r['hi'])}]" if "lo" in r else "")
                      for r in rows)


def markdown(report):
    yield "# R25 · 来源分层与固定前 10 名"
    yield "看过原测试结果后设计的 CPU 补充分析。数值为百分点，比例 ρ 除外。"
    yield RULES["V10"]
    yield RULES["V11"]
    yield "顺序：训练种子 101、102、103、等权均值。V10 层内按查询—单元对加权，区间按身份簇比值抽样。"
    yield "V11 按单元再按混合等权。身份簇 bootstrap 4000 次，种子 7。"
    for scope, verdict in report["verdict"].items():
        yield f"## {scope}"
        yield "- 回归最大绝对差 " + "；".join(f"{key}={value:.9g}" for key, value in sorted(report["regression"][scope].items()))
        absent = [item for item in report["ctx_unchecked"] if item.startswith(scope + "/")]
        yield "- QE+CtxOnly 未核对：" + ("、".join(absent) or "无")
        for mix in r19.A:
            labels = [f"{r['layer']}={r['n_pairs']} 对/{r['n_id']} 身份" for r in report["pooled_counts"] if r["scope"] == scope and r["mix"] == mix]
            yield f"- {mix} 三种子合计：" + "；".join(labels)
        for level in LAYERS:
            yield f"- {level}三种子平均（AP/R1/R5/R10/mINP/IR10）：" + "；".join(
                name + " " + "/".join(fmt(r["value"]) for r in report["strata"] if r["scope"] == scope
                                      and r["mix"] == "A" and r["layer"] == level and r["seed"] == "mean" and r["method"] == name)
                for name in METHODS)
            for left, right in PAIRS:
                text = []
                for metric in PAIR_METRICS:
                    rows = [r for r in report["pairs"] if (r["scope"], r["layer"], r["left"], r["right"], r["metric"]) == (scope, level, left, right, metric)]
                    if rows:
                        text.append(metric + " " + intervals(rows))
                yield f"- {level} {left}−{right}：" + "；".join(text)
        for group in r19.GROUPS:
            for seed in (*SEEDS, "mean"):
                yield f"- 固定前 10 名 {group} 组 {seed}（AP/R1/R5/R10/mINP）：" + "；".join(
                    r["method"] + " " + "/".join(fmt(r[m]) for m in METRICS)
                    for r in report["fixed"] if (r["scope"], r["group"], r["seed"]) == (scope, group, seed))
            for combination in FIXES:
                head, tail = combination.split(">")
                chosen = [r for r in report["fixed_pairs"] if (r["scope"], r["group"], r["method"]) == (scope, group, combination)]
                yield f"- {group} {combination} mAP 差：对头 " + intervals([r for r in chosen if r["reference"] == head]) + "；对尾 " + intervals([r for r in chosen if r["reference"] == tail])
        yield "- A 组 ρ：" + "；".join(f"{pair} " + " / ".join(fmt(r["rho"]) for r in verdict["V11"][pair]["seeds"]) for pair in FIXES)
        b = verdict["V11"]["B/QE-DBA>QE+M−QE-DBA"]
        yield f"- B 组三种子差均 ≥ −0.3：{b['all_seeds_ge_minus_point_3']}；" + intervals(b["seeds"])
        yield "- 判读：" + "；".join(f"{rule} {key}={value['label']}" for rule, rows in verdict.items() for key, value in rows.items() if "label" in value)


def analyze(plan, out, print_summary=True):
    units = plan["units"]
    scopes = tuple(dict.fromkeys(unit["scope"] for unit in units))
    expected = set(itertools.product(scopes, SEEDS, FITS))
    if len(units) != len(expected) or {(u["scope"], u["seed"], u["fit"]) for u in units} != expected:
        raise ValueError("Incomplete, repeated, or missing scope/seed/fit units")
    if not expected:
        raise ValueError("No evaluation units")
    regression, missing, inputs = validate(units)
    report = {name: [] for name in ("counts", "pooled_counts", "strata", "pairs", "fixed", "fixed_pairs", "retention")}
    for scope in scopes:
        by_seed = []
        for seed in SEEDS:
            subset = [u for u in units if u["scope"] == scope and u["seed"] == seed]
            by_seed.append(record_seed(scope, seed, subset, report))
        for mix, level in by_seed[0]:
            all_ids = set.union(*(data[mix, level] for data in by_seed))
            rows = [r for r in report["counts"] if (r["scope"], r["mix"], r["layer"]) == (scope, mix, level)]
            report["pooled_counts"].append(dict(scope=scope, mix=mix, layer=level, n_id=len(all_ids),
                                                n_pairs=sum(r["n_pairs"] for r in rows)))
    averages(report)
    report.update(regression=regression, ctx_unchecked=missing, verdict=judgments(report, scopes), rules=RULES)
    out = Path(out)
    out.mkdir(exist_ok=True)
    written = []
    for table in ("counts", "pooled_counts", "strata", "pairs", "fixed", "fixed_pairs", "retention"):
        rows = report[table]
        path = out / f"{table}.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(f for row in rows for f in row)))
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    text = "\n".join(markdown(report)) + "\n"
    for name, data in (("r25_verdict.json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"),
                       ("r25_verdict.md", text)):
        path = out / name
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
        written.append(path)
    inputs.update(Path(path) for unit in units for path in unit.get("inputs", ()))
    with (out / "DIGEST25.txt").open("x", encoding="utf-8", newline="\n") as stream:
        for label, paths in (("input", sorted(inputs)), ("output", written)):
            for path in paths:
                stream.write(f"{label} {r19.sha256(path)}  {path}\n")
    if print_summary:
        print(text, end="", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    argv = parser.parse_args()
    plan = json.loads(argv.plan.read_text(encoding="utf-8"))
    analyze(plan, argv.out)


if __name__ == "__main__":
    main()
