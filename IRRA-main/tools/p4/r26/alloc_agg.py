"""Regress R26 against R25, then summarize within-gallery allocation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))

from tools.p4.r19 import r19_judge as r19
from tools.p4.r25 import strata_agg as r25
from tools.p4.r25.common import ASSIGN, FITS, LAYERS, METRICS, MIXES, SCOPES, SEEDS, cell_name

BASE = ("QE-DBA", "QE+CtxOnly", "QE+M")
GMEAN = "QE+M-gmean"
PERM = "QE+M-perm"
METHODS = (*BASE, GMEAN, PERM)
PAIRS = {
    "D1": ("QE+M", GMEAN),
    "D2": ("QE+M", PERM),
    "D3": (GMEAN, "QE+CtxOnly"),
    "D0": ("QE+M", "QE+CtxOnly"),
}
INTERVAL_COLUMNS = ("point", "lo", "hi")
PAIR_METRICS = (("A", "AP"), ("B", "AP"), ("A", "R10"))
IDS = ("q", "qid", "gallery", "gallery_id", "availability")
LEGACY_METRICS = ("AP", "R1", "R5", "R10")
ABS_METRICS = ("mAP", *METRICS[1:])
COEFFICIENTS = ("r_mean", "r_sd", "r_with_source", "r_without_source", "ctx_mean")
TABLES = ("absolute", "pairs", "shares", "strata", "strata_pairs", "mixtures", "coefficients")
REPORT_FILES = (*(f"{name}.csv" for name in TABLES), "r26_verdict.json", "r26_verdict.md", "DIGEST26.txt")
TOL = 1e-9

RULES = {
    "范围": ("判读只针对范围 rgbt（RGBT-PEDES）。范围 rgbnt（RGBNT201-PEDES 全量）输出同样的全部数字，"
             "只作描述，不给标签，原因是它的 M4、M6c、M1g 上每个仅红外项都有来源，测试身份只有 30 个。"),
    "V12-1": ("V12-1（图库内分配）：A 组 mAP 的 D1，三个训练种子的区间下界都大于 0，记“图库内分配有贡献”；"
               "三个训练种子的区间都含 0 或上界都小于 0，记“未见图库内分配的贡献”；其余记“随种子而变”，原样列出。"
               "D2 用同样的规则另给一个标签。"),
    "V12-2": ("V12-2（份额）：三个训练种子的 ρ 都不低于 0.5，记“增益多数来自图库内分配”；"
               "都低于 0.5，记“增益多数来自图库平均强度”；其余记“随种子而变”；任一训练种子为“无定义”时记“无定义”。"),
    "V12-3": ("V12-3（无来源层）：无来源层 AP 的 D1，三个训练种子的区间下界都大于 0，"
               "记“逐项分配减轻了无来源层的损失”；否则记“未证实”，原样列出。"),
    "描述": "B 组 mAP 的 D1、D2 只作描述。全部如实输出，不因结果好坏增删范围、层、混合或变体。",
}


def allocation_label(intervals):
    if all(lo > 0 for lo, _ in intervals):
        return "图库内分配有贡献"
    if all(lo <= 0 <= hi for lo, hi in intervals) or all(hi < 0 for _, hi in intervals):
        return "未见图库内分配的贡献"
    return "随种子而变"


def share_label(shares):
    if any(value is None for value in shares):
        return "无定义"
    if all(value >= 0.5 for value in shares):
        return "增益多数来自图库内分配"
    if all(value < 0.5 for value in shares):
        return "增益多数来自图库平均强度"
    return "随种子而变"


def no_source_label(intervals):
    if all(lo is not None and lo > 0 for lo, _ in intervals):
        return "逐项分配减轻了无来源层的损失"
    return "未证实"


def cell_paths(unit, mix, assignment):
    name = cell_name(unit["fit"], mix, assignment)
    return Path(unit["directory"]) / "records" / name, Path(unit["archive"]) / name


def load(path, fields):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in fields}


def own_cell(path):
    return load(path, ("schema", "fit", "mixture", "assignment", "methods", *IDS, *METRICS,
                       "r26_methods", "r26_J", "r26_r", "r26_ctx", "r26_pi", "r26_seeds",
                       *(f"r26_{metric}" for metric in METRICS)))


def validate_cell(data, fit, mix, assignment):
    if data["schema"].item() != 1 or tuple(data[k].item() for k in ("fit", "mixture", "assignment")) != (fit, mix, assignment):
        raise ValueError("Cell provenance does not match its filename")
    q, qid, gallery, gid, av = (data[key] for key in IDS)
    if (q.ndim != 1 or not len(q) or gallery.ndim != 1 or not len(gallery) or q.shape != qid.shape
            or gallery.shape != gid.shape or gallery.shape != av.shape or np.any(q[:-1] >= q[1:])
            or np.any(gallery[:-1] >= gallery[1:]) or not np.isin(av, (0, 1, 2)).all()):
        raise ValueError("Invalid query/gallery alignment or availability")

    base = tuple(data["methods"].tolist())
    variants = tuple(data["r26_methods"].tolist())
    repeats = len(variants) - 1
    if len(set(base)) != len(base) or not set(BASE).issubset(base):
        raise ValueError("Incomplete or repeated baseline method rows")
    if repeats < 1 or variants != (GMEAN, *(f"{PERM}-{k}" for k in range(1, repeats + 1))):
        raise ValueError("Invalid R26 method names or permutation count")
    for prefix, names in (("", base), ("r26_", variants)):
        for metric in METRICS:
            arr = data[prefix + metric]
            if arr.shape != (len(names), len(q)) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid shape or value in {prefix}{metric}")
            if metric.startswith("R") and not np.isin(arr, (0, 1)).all():
                raise ValueError(f"Non-binary {prefix}{metric}")

    j = data["r26_J"]
    if not np.issubdtype(j.dtype, np.integer) or not np.array_equal(j, np.flatnonzero(av == 1)):
        raise ValueError("R26 gallery positions disagree with availability")
    for field in ("r26_r", "r26_ctx"):
        arr = data[field]
        if arr.shape != j.shape or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
            raise ValueError(f"Invalid coefficient array: {field}")
    pi, seeds = data["r26_pi"], data["r26_seeds"]
    if (pi.shape != (repeats, len(j)) or not np.issubdtype(pi.dtype, np.integer)
            or not np.all(np.sort(pi, axis=1) == np.arange(len(j))) or seeds.shape != (repeats,)
            or not np.issubdtype(seeds.dtype, np.unsignedinteger)):
        raise ValueError("Invalid R26 permutation indices or seeds")
    return repeats


def validate(units):
    maxima = {scope: {} for scope in SCOPES}
    inputs = {}
    repeats = None
    for unit in units:
        scope, seed, fit = (unit[key] for key in ("scope", "seed", "fit"))
        for mix, assignment in product(MIXES, ASSIGN):
            path, archive = cell_paths(unit, mix, assignment)
            try:
                data = own_cell(path)
                old = load(archive, ("schema", "fit", "mixture", "assignment", "methods", *IDS, *LEGACY_METRICS))
                k = validate_cell(data, fit, mix, assignment)
                if repeats is not None and k != repeats:
                    raise ValueError(f"Permutation count {k} differs from earlier cells ({repeats})")
                repeats = k
                for key in ("schema", "fit", "mixture", "assignment"):
                    if not np.array_equal(old[key], data[key]):
                        raise ValueError(f"R25 archive provenance differs in {key}")
                for field in IDS:
                    if not np.array_equal(data[field], old[field]):
                        raise ValueError(f"R25 archive differs in {field}")
                    maxima[scope][field] = 0.
                for name in BASE:
                    new_index = data["methods"].tolist().index(name)
                    old_names = old["methods"].tolist()
                    if old_names.count(name) != 1:
                        raise ValueError(f"R25 archive must have one {name} row")
                    old_index = old_names.index(name)
                    for metric in LEGACY_METRICS:
                        r25.check(data[metric][new_index], old[metric][old_index], f"{name}.{metric}",
                                  maxima[scope], TOL if metric == "AP" else 0.)
                inputs[path] = r19.sha256(path)
                inputs[archive] = r19.sha256(archive)
            except (KeyError, IndexError, TypeError, ValueError, OSError) as error:
                raise ValueError(f"{scope}/s{seed}_f{fit}/{mix}/{assignment}: {error}") from error
    return maxima, inputs, repeats


def metric_values(data):
    order = [data["methods"].tolist().index(name) for name in BASE]
    values = []
    for metric in METRICS:
        variants = data[f"r26_{metric}"]
        combined = np.vstack((data[metric][order], variants[0], variants[1:].mean(axis=0)))
        values.append(combined * (100. if metric.startswith("R") else 1.))
    return np.stack(values, axis=-1)


def point_differences(values):
    return {name: values[METHODS.index(left)] - values[METHODS.index(right)] for name, (left, right) in PAIRS.items()}


def check_sum(diffs, label):
    if diffs["D0"] is not None:
        error = abs(diffs["D0"] - (diffs["D1"] + diffs["D3"]))
        if error > TOL:
            raise ValueError(f"{label}: |D0 − (D1 + D3)| = {error:.17g} pp")
        return float(error)
    return None


def coefficient_stats(data):
    r, ctx, j = (data[k] for k in ("r26_r", "r26_ctx", "r26_J"))
    gids, av = data["gallery_id"], data["availability"]
    source = np.isin(gids[j], gids[av == 0])
    result = np.full(len(COEFFICIENTS), np.nan)
    if len(r):
        result[[0, 1, 4]] = (r.mean(), r.std(), ctx.mean())
    if source.any():
        result[2] = r[source].mean()
    if (~source).any():
        result[3] = r[~source].mean()
    return result


def intervals_record(interval):
    return {key: float(value) if value is not None else None for key, value in zip(INTERVAL_COLUMNS, interval)}


def record_seed(scope, seed, by_fit, report):
    first = own_cell(cell_paths(by_fit[FITS[0]], MIXES[0], ASSIGN[0])[0])
    q, qid = first["q"], first["qid"]
    identities, clusters = np.unique(qid, return_inverse=True)
    n_id = len(identities)
    shape = (len(METHODS), len(q), len(METRICS))
    group_values = {group: np.zeros(shape) for group in r19.GROUPS}
    counts = {(target, layer): np.zeros(n_id, dtype=np.int64) for target in (*r19.A, "A") for layer in LAYERS}
    sums = {key: np.zeros((n_id, len(METHODS))) for key in counts}
    seed_info = dict(scope=scope, seed=seed)
    for group, mixes in r19.GROUPS.items():
        for mix in mixes:
            mix_values = np.zeros(shape)
            coefficients = []
            for fit, assignment in product(FITS, ASSIGN):
                unit = by_fit[fit]
                data = own_cell(cell_paths(unit, mix, assignment)[0])
                if not (np.array_equal(q, data["q"]) and np.array_equal(qid, data["qid"])):
                    raise ValueError(f"{scope}/s{seed}_f{fit}/{mix}/{assignment}: query alignment changed")
                values = metric_values(data)
                mix_values += values
                coefficients.append(coefficient_stats(data))
                if group == "A":
                    layer_codes = r25.layers(qid, data["gallery_id"], data["availability"])
                    for idx, level in enumerate(LAYERS):
                        take = layer_codes == idx
                        for target in (mix, "A"):
                            np.add.at(counts[target, level], clusters[take], 1)
                            np.add.at(sums[target, level], clusters[take], values[:, take, 0].T)
            group_values[group] += mix_values
            differences = point_differences(mix_values[:, :, 0].mean(axis=1) / (len(FITS) * len(ASSIGN)))
            check_sum(differences, f"{scope}/s{seed}/{mix}")
            report["mixtures"].append(dict(seed_info, mix=mix, **{k: float(v) for k, v in differences.items()}))
            coefs = np.asarray(coefficients)
            col_values, col_cells = {}, {}
            for i, field in enumerate(COEFFICIENTS):
                obs = coefs[np.isfinite(coefs[:, i]), i]
                col_values[field] = float(obs.mean()) if len(obs) else None
                col_cells[f"{field}_cells"] = len(obs)
            report["coefficients"].append(dict(seed_info, mix=mix, **col_values, **col_cells))
        group_values[group] /= len(mixes) * len(FITS) * len(ASSIGN)
        for method, values in zip(METHODS, group_values[group].mean(axis=1)):
            report["absolute"].append(dict(seed_info, group=group, method=method,
                                           **{k: float(v) for k, v in zip(ABS_METRICS, values)}))

    for group, metric in PAIR_METRICS:
        values = group_values[group][:, :, METRICS.index(metric)]
        intervals = {key: intervals_record(r19.frozen_boot(diff, qid)) for key, diff in point_differences(values).items()}
        points = {key: row["point"] for key, row in intervals.items()}
        error = check_sum(points, f"{scope}/s{seed}/{group}/{metric}")
        report["decomposition_max_abs_pp"] = max(report["decomposition_max_abs_pp"], error)
        for pair, interval in intervals.items():
            report["pairs"].append(dict(seed_info, group=group, metric=metric, pair=pair, **interval))
        if (group, metric) == ("A", "AP"):
            report["shares"].append(dict(seed_info, D1=points["D1"], D0=points["D0"],
                                         rho=r25.retention(points["D1"], points["D0"])))

    for (mix, layer), count in counts.items():
        method_sums = sums[mix, layer]
        n_pairs = int(count.sum())
        info = dict(seed_info, mix=mix, layer=layer, n_pairs=n_pairs, n_id=int(np.count_nonzero(count)))
        for method, total in zip(METHODS, method_sums.sum(axis=0)):
            report["strata"].append(dict(info, method=method, AP=float(total / n_pairs) if n_pairs else None))
        if mix == "A":
            intervals = {pair: intervals_record(r25.ratio_boot(delta, count))
                         for pair, delta in point_differences(method_sums.T).items()}
            check_sum({key: row["point"] for key, row in intervals.items()}, f"{scope}/s{seed}/{layer}")
            for pair, interval in intervals.items():
                report["strata_pairs"].append(dict(info, pair=pair, **interval))


def seed_averages(report):
    tables = {
        "absolute": (("scope", "group", "method"), ABS_METRICS, True),
        "pairs": (("scope", "group", "metric", "pair"), ("point",), False),
        "strata": (("scope", "mix", "layer", "method"), ("AP",), False),
        "strata_pairs": (("scope", "mix", "layer", "pair"), ("point",), False),
        "mixtures": (("scope", "mix"), tuple(PAIRS), False),
        "coefficients": (("scope", "mix"), COEFFICIENTS, False),
    }
    for table, (group, fields, std) in tables.items():
        buckets = defaultdict(list)
        for row in report[table]:
            buckets[tuple(row[key] for key in group)].append(row)
        for values, rows in buckets.items():
            if {row["seed"] for row in rows} != set(SEEDS) or len(rows) != len(SEEDS):
                raise ValueError(f"{table}: incomplete training seeds at {values}")
            data = {key: [row[key] for row in rows] for key in fields}
            joined = dict(zip(group, values), seed="mean", **{key: r25.mean(items) for key, items in data.items()})
            if std:
                joined.update({f"{key}_sd": float(np.std(items, ddof=1)) for key, items in data.items()})
            report[table].append(joined)


def verdict(report):
    selects = {
        pair: [row for row in report["pairs"] if row["scope"] == "rgbt" and row["group"] == "A"
               and row["metric"] == "AP" and row["pair"] == pair and row["seed"] in SEEDS]
        for pair in ("D1", "D2")
    }
    shares = [row for row in report["shares"] if row["scope"] == "rgbt"]
    no_source = [row for row in report["strata_pairs"] if row["scope"] == "rgbt" and row["layer"] == LAYERS[1]
                 and row["pair"] == "D1" and row["seed"] in SEEDS]
    return {
        **{f"V12-1 {pair}": dict(label=allocation_label([(r["lo"], r["hi"]) for r in rows]), seeds=rows)
           for pair, rows in selects.items()},
        "V12-2": dict(label=share_label([r["rho"] for r in shares]), seeds=shares),
        "V12-3": dict(label=no_source_label([(r["lo"], r["hi"]) for r in no_source]), seeds=no_source),
    }


def summarize(report):
    def table_row(title, table, fields, formatter, **criteria):
        data = [row for row in report[table] if all(row[key] == value for key, value in criteria.items())]
        columns = []
        for seed in (*SEEDS, "mean"):
            selected = [row for row in data if row["seed"] == seed]
            columns.append(" / ".join(formatter(row, key) for row in selected for key in fields) or "—")
        return f"| {title} | " + " | ".join(columns) + " |"

    def number(row, key):
        return r25.fmt(row[key])

    def absolute(row, key):
        return number(row, key) + (f" (SD {number(row, key + '_sd')})" if row["seed"] == "mean" else "")

    def interval(row, key):
        return number(row, key) + (f" [{number(row, 'lo')}, {number(row, 'hi')}]" if "lo" in row else "")

    yield "# R26 · 图库内分配对照"
    yield "看过原测试结果后设计的 CPU 补充分析。指标与差值以百分点表示。份额 ρ 与迁移系数为比例。"
    yield from RULES.values()
    yield "配对差顺序 D1（QE+M − QE+M-gmean）、D2（QE+M − QE+M-perm）、D3（QE+M-gmean − QE+CtxOnly）、D0（QE+M − QE+CtxOnly）。"
    yield f"QE+M-perm 先在逐查询层面平均 {report['permutations']} 次置换。区间为 4000 次身份簇 bootstrap 的 95% 区间，随机种子为 7。"
    yield "绝对指标顺序 mAP / R1 / R5 / R10 / mINP。层内 AP 顺序 " + " / ".join(METHODS) + "。"
    yield ("系数顺序 QE+M 的 J 内均值 / J 内总体标准差 / 有来源均值 / 无来源均值 / QE+CtxOnly 的 J 内均值。"
           "按可定义的 (拟合种子，分配种子) 格等权平均。"
           f"D0 与 D1 + D3 的最大点估计差 {report['decomposition_max_abs_pp']:.9g} 个百分点。")
    for scope in SCOPES:
        yield ""
        yield f"## {scope}"
        yield "回归最大绝对差 " + " · ".join(f"{k}={v:.9g}" for k, v in sorted(report["regression"][scope].items()))
        yield ""
        yield "| 指标 | 101 | 102 | 103 | 三种子均值 |"
        yield "|---|---|---|---|---|"
        for group, method in product(r19.GROUPS, METHODS):
            yield table_row(f"{group} {method}", "absolute", ABS_METRICS, absolute, scope=scope, group=group, method=method)
        for group, metric in PAIR_METRICS:
            yield table_row(f"{group} {'mAP' if metric == 'AP' else metric} 配对差", "pairs", ("point",), interval,
                            scope=scope, group=group, metric=metric)
        yield table_row("A mAP ρ", "shares", ("rho",), number, scope=scope)
        for layer in LAYERS:
            yield table_row(f"A {layer} AP", "strata", ("AP",), number, scope=scope, mix="A", layer=layer)
            yield table_row(f"A {layer} AP 配对差", "strata_pairs", ("point",), interval, scope=scope, mix="A", layer=layer)
        for mix in MIXES:
            yield table_row(f"{mix} mAP 配对差", "mixtures", tuple(PAIRS), number, scope=scope, mix=mix)
        for mix in MIXES:
            yield table_row(f"{mix} 系数", "coefficients", COEFFICIENTS, number, scope=scope, mix=mix)
        if scope == "rgbt":
            yield ""
            for label, item in report["verdict"].items():
                yield f"- {label} {item['label']}"


def write_report(out, report, inputs, print_summary):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in REPORT_FILES):
        raise ValueError(f"Report outputs already exist: {out}")
    for name in TABLES:
        rows = report[name]
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(field for row in rows for field in row)))
            writer.writeheader()
            if name == "shares":
                writer.writerows(dict(row, rho="无定义") if row["rho"] is None else row for row in rows)
            else:
                writer.writerows(rows)
    markdown = "\n".join(summarize(report)) + "\n"
    for name, text in (("r26_verdict.json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"),
                       ("r26_verdict.md", markdown)):
        with (out / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    with (out / "DIGEST26.txt").open("x", encoding="utf-8", newline="\n") as stream:
        for path, digest in sorted(inputs.items()):
            stream.write(f"input {digest}  {path}\n")
        for name in REPORT_FILES[:-1]:
            stream.write(f"output {r19.sha256(out / name)}  {out / name}\n")
    if print_summary:
        print(markdown, end="", flush=True)


def analyze(plan_path, out, print_summary=True):
    plan_text = plan_path.read_bytes()
    units = json.loads(plan_text)["units"]
    expected = set(product(SCOPES, SEEDS, FITS))
    keys = [(row["scope"], row["seed"], row["fit"]) for row in units]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected exactly one unit for each of the 18 scope/training-seed/fitting-seed combinations")
    regression, inputs, repeats = validate(units)
    inputs[plan_path] = hashlib.sha256(plan_text).hexdigest()
    report = {name: [] for name in TABLES}
    report.update(regression=regression, permutations=repeats, decomposition_max_abs_pp=0., rules=RULES)
    indexed = dict(zip(keys, units))
    for scope, seed in product(SCOPES, SEEDS):
        record_seed(scope, seed, {fit: indexed[scope, seed, fit] for fit in FITS}, report)
    seed_averages(report)
    report["verdict"] = verdict(report)
    write_report(out, report, inputs, print_summary)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true", help="Write Markdown without printing it")
    args = parser.parse_args(argv)
    try:
        analyze(args.plan, args.out, print_summary=not args.quiet)
    except (KeyError, TypeError, ValueError, OSError) as error:
        print(f"STOPPED S: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
