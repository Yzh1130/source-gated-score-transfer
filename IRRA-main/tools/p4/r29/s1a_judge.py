"""Fixed clean-gallery thresholds and paired development contrasts."""
import math
from statistics import fmean

from tools.p4.r20.r20_judge import SeedData, display
from tools.p4.r23.encoder_cli import clean_metrics as baseline_metrics
from tools.p4.r27.s0_judge import load_seed
from tools.p4.r29.driver import base, mlm, read, s1, shared

TITLE = "第二十九轮 Stage 1a（开发集，身份隔离两折）——用于方法决策，不是测试结果"
RULES = [
    "ViT-L/14 按数据集比较三个种子完整图库 clean R1 均值。达到 MLM1 ViT-B/16 均值 + 1.00 进主表，否则只进补充材料。不重训、不调参。",
    "DCAlign-F 三种子均值低于 DCAlign-S1 均值 − 1.00 或任一种子训练损失非有限，不进主表，不用发布版替代。",
    "比较使用未舍入值。迁移层只报告相对 QE-DBA 的百分点差，身份簇自助法 95% 区间，4000 次，种子 7。"]
PAIRS = [("vitl", "rgbt"), ("vitl", "rgbnt"), ("dcalignf", "rgbt")]


def decision(encoder, baseline, results, finite=True):
    if len(baseline) != 3 or len(results) != 3:
        raise ValueError("Three seeds required")
    large = encoder == "vitl"
    reference = fmean(baseline)
    threshold = reference + (1 if large else -1)
    mean = fmean(results) if finite else None
    passed = finite and mean >= threshold
    result = "进主表" if passed else "只进补充材料" if large else "DCAlign-F 不进主表"
    return dict(reference=reference, threshold=threshold, mean=mean, result=result, finite=finite)


def clean_metrics(path):
    # A new encoder can legitimately score zero. The historical health check
    # requires a strictly positive baseline and is only used for that side.
    import csv
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row, = (x for x in csv.DictReader(stream, delimiter="\t") if x["scenario"] == "clean")
    result = {key: float(row[key]) for key in ("R1", "mAP")}
    if not all(0 <= v <= 100 for v in result.values()):
        raise ValueError(f"Invalid development metrics in {path}")
    return result


def gates(root, out):
    report = {}
    for enc, ds in PAIRS:
        rows = []
        for seed in base.SEEDS:
            name = f"{enc}_{ds}_s{seed}"
            source = (mlm(root, ds, seed)[2] if enc == "vitl" else s1(root, seed) / "dev/export/metrics.tsv")
            target = out / "exports" / name / ("export/metrics.tsv" if enc == "vitl" else "metrics.tsv")
            finite = True
            if enc == "dcalignf":
                run = out / "train" / name / "run"
                finite = not (run / "nonfinite.json").exists()
                if finite:
                    epochs = read(run / "train_record.json")["epochs"]
                    if len(epochs) != 10:
                        raise ValueError("Incomplete Stage II")
                    finite = all(math.isfinite(e["mean_loss"]) for e in epochs)
            rows.append(dict(seed=seed, baseline=baseline_metrics(source), path=str(source),
                             current=clean_metrics(target) if finite else None, finite=finite))
        result = decision(enc, [x["baseline"]["R1"] for x in rows],
                          [x["current"]["R1"] if x["finite"] else None for x in rows],
                          all(x["finite"] for x in rows))
        report[enc + "_" + ds] = dict(result, rows=rows)
        print(enc, ds, result)
    shared.save(out / "reports/G/gates.json", report)


def contrasts(out, enc, ds):
    # Separate split keys retain the three repeated measurements of each query.
    records = {}
    for seed in base.SEEDS:
        data, _ = load_seed(out / "e" / enc, ds, seed, "main")
        for key, value in data.records.items():
            if key[-1] in ("QE+M", "QE+Const", "QEir", "QE-DBA"):
                records[(seed * 10000 + key[0], *key[1:])] = value
    data = SeedData(records)
    for method in ("QE+M", "QE+Const", "QEir"):
        for group in ("A", "B"):
            scores = [data.pair(method, "QE-DBA", group, metric) for metric in ("AP", "R10")]
            yield ["QE-DBA-IR" if method == "QEir" else method, group, *scores]


def summary(out):
    report = read(out / "reports/G/gates.json")
    lines = [TITLE, "", *RULES, "", "## 完整图库 clean", ""]
    results = {}
    for enc, ds in PAIRS:
        label = enc + "_" + ds
        gate = report[label]
        threshold = gate["threshold"]
        lines.extend([f"### {label}  {gate['result']}", "",
                      f"基线 R1 均值 {display(gate['reference'])}，门槛 {display(threshold, gate['mean'])}，"
                      f"当前均值 {display(gate['mean'], threshold)}", "",
                      "|种子|基线 R1|基线 mAP|当前 R1|当前 mAP|", "|---|---:|---:|---:|---:|"])
        for row in gate["rows"]:
            values = [display((row[key] or {}).get(k)) for key in ("baseline", "current") for k in ("R1", "mAP")]
            lines.append(f"|{row['seed']}|" + "|".join(values) + "|")
        lines.append("")
        if not gate["finite"]:
            lines += ["损失非有限，缺少完整三种子迁移结果。", ""]
            continue
        lines.extend(["|相对 QE-DBA|组|ΔmAP [95% CI]|ΔR10 [95% CI]|", "|---|---|---:|---:|"])
        results[label] = list(contrasts(out, enc, ds))
        for method, group, *scores in results[label]:
            cells = [f"{s['mean']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]" for s in scores]
            lines.append(f"|{method}|{group}|" + "|".join(cells) + "|")
        lines.append("")
    shared.save(out / "reports/S1A/contrasts.json", results)
    for file in (out / "reports/S1A/summary.md", out / "DIGEST29_S1A.txt"):
        file.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    from tools.p4.r29.driver import main
    raise SystemExit(main())
