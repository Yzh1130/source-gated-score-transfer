"""Bounded reading copies with a full, source-indexed R18J stream."""
import csv
import json
import math
import os
import shutil
from difflib import SequenceMatcher
from functools import partial
from itertools import zip_longest
from pathlib import Path

from tools.p4.r18.r18_exact import emit
from tools.p4.r31 import freeze, replay
from tools.p4.r31.enc_judge import rounded


def clean_value(value, names, path=""):
    if isinstance(value, float) and not math.isfinite(value):
        names.append(path)
        return None
    if isinstance(value, dict):
        return {k: clean_value(v, names, f"{path}.{k}" if path else str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_value(v, names, f"{path}[{i}]") for i, v in enumerate(value)]
    return value


def exact(source, scope, seed, key, value, counts=None):
    rows = []
    emit(rows, str(source), scope, seed, key, value)
    names = []
    fields = clean_value(rows[0]["v"], names)
    if names:
        if "nonfinite" in fields:
            raise ValueError(f"Reserved field in {source} {key}")
        fields["nonfinite"] = sorted(names)
        rows[0]["v"] = fields
        if counts is not None:
            counts["nonfinite_fields"] += len(names)
            counts["nonfinite_records"] += 1
    return "R18J " + json.dumps(rows[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def flatten(obj, key=""):
    if isinstance(obj, dict):
        for k, x in obj.items():
            yield from flatten(x, (key+"."+str(k)).lstrip("."))
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            yield from flatten(x, f"{key}[{i}]")
    else:
        yield key, obj


def records(out, result, stages, counts=None):
    encode = partial(exact, counts=counts)
    for block in ("tables", "supplement"):
        for ds, items in result[block].items():
            for name, row in items.items():
                scope = ds + "/" + name
                for kind, node in row.items():
                    if kind in ("absolute", "pairs", "curves", "frontier"):
                        for seed, obj in node.items():
                            for key, value in flatten(obj):
                                yield encode(out / "J.json", scope, seed, kind+"."+key, value)
                    else:
                        yield encode(out / "J.json", scope, "all", kind, node)
    for src in ("PRE", "FZ", "T0", "T1", "T1b", "T2"):
        path = out / (src+".json")
        if path.is_file():
            for key, value in flatten(freeze.read(path)):
                yield encode(path, src, "all", key, value)
    for stage, row in stages.items():
        for file in report_files(row):
            if file.suffix == ".json":
                for key, value in flatten(freeze.read(file)):
                    yield encode(file, stage, "all", key, value)
            elif file.suffix == ".csv":
                with file.open(encoding="utf-8-sig", newline="") as stream:
                    for i, record in enumerate(csv.DictReader(stream)):
                        yield encode(file, stage, record.get("seed", "all"), str(i), record)
            elif file.name == "R18J.txt":
                for line in file.read_text(encoding="utf-8").splitlines():
                    if line.startswith("R18J "):
                        item = json.loads(line[5:])
                        yield encode(file, item["set"], item["seed"], item["src"]+"."+item["key"], item["v"])


def report_files(entry):
    for src in entry.get("reports", {}).get("paths", []):
        path = freeze.allowed(src)
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix in (".json", ".csv"))
        elif path.is_file():
            yield path


def brief(stage, row, out):
    yield f"{stage} {row['status']} units={row.get('units', 0)} {row.get('dependencies', '')} [T2.json]"
    for path in report_files(row):
        if path.suffix != ".json" or "archives" in path.name:
            continue
        items = list(flatten(freeze.read(path)))
        labels = [f"{k}={v}" for k, v in items if isinstance(v, (str, bool)) and
                  any(part in k.lower() for part in ("label", "verdict", "claim", "valid", "final", "status"))]
        nums = [f"{k}={rounded(v)}" for k, v in items if isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and any(p in k.lower() for p in ("mean", "map", "r10", "rho", "net", "rate", "delta"))]
        if not nums:
            nums = [f"{k}={rounded(v)}" for k, v in items if type(v) is float and math.isfinite(v)]
        if labels or nums:
            yield " ".join(labels[:6] + nums[:4]) + f" [{path.relative_to(out)}]"


DIGESTS = ("DIGEST31_A.txt", "DIGEST31_B.txt")


def backup(out):
    previous = freeze.allowed(out / "prev_J")
    if previous.exists():
        raise FileExistsError(f"Backup already exists: {previous}")
    sources = [freeze.allowed(out / name) for name in ("J.json", *DIGESTS)]
    if not any(p.exists() for p in sources):
        return None
    for path in sources:
        freeze.fact(path)
    previous.mkdir()
    for path in sources:
        shutil.copy2(path, previous / path.name)
    return previous


def compare(out, previous):
    if previous is None:
        return
    preview = []
    total = 0
    for name in DIGESTS:
        before, after = [(base / name).read_text(encoding="utf-8").splitlines() for base in (previous, out)]
        count = 0
        for op, i, j, k, end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            count += max(j-i, end-k)
            for u, v in zip_longest(range(i, j), range(k, end)):
                if len(preview) >= 80:
                    break
                left = "-" if u is None else f"{u+1}: {before[u]}"
                right = "-" if v is None else f"{v+1}: {after[v]}"
                preview.append(f"{name} old {left} -> new {right}")
        total += count
        print(f"{name} changed_lines={count}")
    print(f"DIGEST changed_lines={total} preview={len(preview)}")
    for line in preview:
        print(line)


def write(out, result):
    t0 = freeze.read(out / "T0.json")
    stages = freeze.read(out / "T2.json")["stages"]
    a = [t0["label"] + " [T0.json]", "回归失败 " + str(list(result["regression"])) + " [T1.json]"]
    b = ["L1 与 L2 相对 L0，曲线为相对 QE-DBA 的变化。数值来自 J.json。"]
    for stage in ("PRE", "FZ", "T0", "T1", "T1b", "T2"):
        path = out / ("STATUS_" + stage)
        if path.is_file():
            row = freeze.read(path)
            a.append(f"{stage} {row['status']} {row.get('wall_seconds')}s [{path.name}]")
    for stage, row in stages.items():
        a.append(f"{stage} {row['status']} {row.get('rebuild', '')} differences={len(row.get('differences', []))} [T2.json]")
        b.extend(brief(stage, row, out))
    a.append("各组依次为 mAP R1 R5 R10 mINP，M0 为 R1 mAP。三种子均值与样本标准差来自 J.json。")
    for ds, tables in result["tables"].items():
        for name, table in tables.items():
            flags = " ".join(f"{k}={table['V9'][k]}" for k in ("V9-1", "V9-2", "V9-3"))
            a.append(f"{ds} {name} {table['V9']['label']} {flags} [J.json]")
            for group in ("A", "B"):
                contrasts = []
                for pair, groups in table["pairs"]["mean"].items():
                    items = [k + "=" + "/".join(rounded(v[t]) for t in ("mean", "lo", "hi"))
                             for k, v in groups[group]["metrics"].items()]
                    contrasts.append(pair + " " + " ".join(items))
                a.append(group + " " + " | ".join(contrasts) + " [J.json]")
            means = table["absolute"]["mean"]
            for method in means["A"] if name == "mlm1" else ("B*", "QE-DBA", "QE+M", "QE+Const", "QEir"):
                line = [method]
                for group in ("A", "B", "M0"):
                    line.append(group)
                    keys = ("R1", "mAP") if group == "M0" else ("mAP", "R1", "R5", "R10", "mINP")
                    for metric in keys:
                        value = means[group][method][metric]
                        line.append(value["mean_2dp_HALF_UP"] + "±" + value["std_2dp_HALF_UP"])
                a.append(" ".join(line)+" [J.json]")
    for ds, items in result["supplement"].items():
        for variant in ("L1", "L2"):
            for g in ("A", "B"):
                for method, values in items[variant]["absolute"]["mean"][g].items():
                    fields = " ".join(k+"="+v["mean_2dp_HALF_UP"] for k, v in values.items())
                    b.append(f"{ds} {variant} {g} {method} {fields} [J.json]")
        curve = items["curve"]
        for g, points in curve["curves"]["mean"].items():
            for name, metrics in points.items():
                bands = " ".join(k+"="+"/".join(rounded(v["delta"][t]) for t in ("mean", "lo", "hi"))
                                 for k, v in metrics.items())
                b.append(f"{ds} {g} {name} {bands} [J.json]")
        for name, row in curve["frontier"]["mean"].items():
            b.append(f"{ds} {name} S2={row['S2']} [J.json]")
    for filename, lines, limit in (("DIGEST31_A.txt", a, 200), ("DIGEST31_B.txt", b, 300)):
        if len(lines) > limit:
            raise ValueError(f"Digest limit exceeded: {filename}")
        (out / filename).write_text("\n".join(lines)+"\n", encoding="utf-8")
    counts = dict(nonfinite_fields=0, nonfinite_records=0)
    temp = freeze.allowed(out / ".exact.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for line in records(out, result, stages, counts):
            stream.write(line+"\n")
    os.replace(temp, out / "EXACT31.jsonl")
    print("EXACT31", json.dumps(counts, sort_keys=True), flush=True)
    return counts
