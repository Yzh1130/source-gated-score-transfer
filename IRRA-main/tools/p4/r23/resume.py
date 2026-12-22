"""Verify R23 manifests and the artifacts of the interrupted T0 run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from tools.p4.r18 import workflow
from tools.p4.r19 import driver as r19
from tools.p4.r23 import encoder_cli

CODE = Path(__file__).resolve().parents[3]
LEGACY = "b1d98c77712dee1980df40900cfc4bf17354b042"
# Every other tracked path must be identical, including training/export
# dependencies that are loaded dynamically and non-Python inputs.
HANDOFF_FILES = frozenset({
    "IRRA-main/tools/p4/r23/encoder_stages.py",
    "IRRA-main/tools/p4/r23/resume.py",
    "IRRA-main/tools/p4/r23/README_r23.md",
    "IRRA-main/tests/p4/test_r23_evaluation_resume.py",
})


def compatible(producer, current):
    changed = []
    if producer != current:
        if producer != LEGACY:
            raise ValueError(f"Unsupported R23 artifact producer: {producer}")
        changed = encoder_cli.git("diff", "--name-only", "--no-renames", "-z", producer, current).split("\0")
        changed = sorted(path for path in changed if path)
        incompatible = set(changed) - HANDOFF_FILES
        if incompatible:
            raise ValueError("Training/export revision differs outside R23 orchestration: " +
                             ", ".join(sorted(incompatible)))
    checked = {p.relative_to(CODE).as_posix() for p in workflow.signature_paths("l1")}
    checked.add("tools/p4/r23/training.py")
    return {"producer_commit": producer, "evaluation_commit": current, "changed_paths": changed,
            "training_export_paths": sorted(checked), "training_export_unchanged": True}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest(runner, directory, inputs, commands, parameters, compatibility):
    path = directory / "manifest.json"
    raw = path.read_bytes()
    planned = json.loads(raw)
    safe = {name.removeprefix("IRRA-main/") for name in compatibility["changed_paths"]}

    def code_facts(mapping):
        local = {}
        for name, digest in mapping.items():
            candidate = Path(name)
            relative = candidate.relative_to(CODE).as_posix() if candidate.is_absolute() else candidate.as_posix()
            if relative not in safe:
                local[name] = digest
        return local

    actual_code = code_facts(planned.pop("code"))
    expected = {"schema": 1, "git_commit": compatibility["producer_commit"], "inputs": r19.files_of(inputs),
                "commands": [[str(arg) for arg in command] for command in commands], "parameters": parameters or {},
                "threads": {name: runner.env[name] for name in
                            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    if planned != expected or actual_code != code_facts(runner.code_hashes):
        raise ValueError(f"R23 manifest differs: {path}")
    digest = hashlib.sha256(raw).hexdigest()
    record = read(directory / "driver_run_record.json")
    if record["manifest_sha256"] != digest or record["git_commit"] != expected["git_commit"]:
        raise ValueError(f"R23 run record does not match manifest: {directory}")
    return digest, record


def completed(runner, name, directory, inputs, commands, parameters, compatibility):
    digest, record = manifest(runner, directory, inputs, commands, parameters, compatibility)
    if (record["unit"] != name or record["status"] != "complete" or
            record["exit_codes"] != [0] * len(commands) or
            (directory / ".done").read_text(encoding="utf-8").strip() != digest or
            record["outputs"] != runner.output_hashes(directory)):
        raise ValueError(f"Completed R23 unit outputs or completion record differ: {directory}")
    runner.guard()
    runner.remember(name, directory, "reused", record)
    print("[R23_REUSE]", name, flush=True)
    return directory


def check_pack(unit, archive, recorded_hash):
    import numpy as np
    import torch
    from tools.p4.pack_feats import SCEN, flatten

    if r19.sha256(archive) != recorded_hash:
        raise ValueError(f"T0 pack12 SHA-256 differs from the old log: {archive}")
    packed = unit / "packed" / archive.name
    mapping = read(packed.with_name(f"{archive.stem}_manifest.json"))
    expected, clean = {}, {}

    def identical(left, right):
        return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()

    with np.load(packed, allow_pickle=False) as arrays, np.load(archive, allow_pickle=False) as keys12:
        for scenario in SCEN:
            source = unit / "export/features" / f"{scenario}.pt"
            flat = flatten(torch.load(source, map_location="cpu", weights_only=False), "")
            if scenario == "clean":
                clean = flat
            for key, value in flat.items():
                slot = f"{scenario}/{key}"
                if "fused" in key.lower():
                    expected[slot] = "skipped_fused"
                elif scenario != "clean" and key in clean and clean[key].dtype == value.dtype and np.array_equal(clean[key], value):
                    expected[slot] = "same_as_clean"
                else:
                    expected[slot] = [list(value.shape), str(value.dtype)]
                    if not identical(arrays[slot], value):
                        raise ValueError(f"T0 modality features differ from pack_feats archive: {slot}")
        stored = {key for key, value in expected.items() if isinstance(value, list)}
        if expected != mapping or set(arrays.files) != stored or set(keys12.files) != set(workflow.KEYS12):
            raise ValueError("T0 archive key set or pack_feats manifest differs")
        for key in workflow.KEYS12:
            if not identical(keys12[key], arrays[key]):
                raise ValueError(f"T0 pack12 differs from pack_feats: {key}")


def legacy_smoke(runner, unit, archive, inputs, commands, compatibility):
    _, record = manifest(runner, unit, inputs, commands, {"seed": 101, "epochs": 2, "dev_only": True},
                         compatibility)
    if (record["unit"] != "T0_smoke" or record["status"] != "failed" or
            record["exit_codes"] != [0, 0, 0, 0, 0, 1] or (unit / ".done").exists()):
        raise ValueError("Expected a legacy T0 that completed preparation and failed in evaluation")
    log = (unit / "driver.log").read_text(encoding="utf-8")
    if not log.rstrip().endswith("duplicate per-query record (7001, 'full', 'M0', 7031, 'B*')"):
        raise ValueError("Legacy T0 did not stop at the expected duplicate record")
    pack_records = re.findall(r'\{\s*"keys"\s*:\s*\[[^\]]*\]\s*,\s*"sha256"\s*:\s*"[0-9a-f]{64}"\s*\}', log)
    if len(pack_records) != 1 or json.loads(pack_records[0])["keys"] != list(workflow.KEYS12):
        raise ValueError("Legacy T0 log has no unique pack12 checksum")
    recorded_hash = json.loads(pack_records[0])["sha256"]
    weight, runtime = (unit / "run" / name for name in ("last.pth", "configs.yaml"))
    export = unit / "export"
    log_record = read(export / "export_run_record.json")
    provenance = read(export / "summary.json")["provenance"]
    weight_hash = r19.sha256(weight)
    if (log_record["git_commit"] != compatibility["producer_commit"] or
            log_record["checkpoint"]["sha256"] != weight_hash or provenance["checkpoint_sha256"] != weight_hash or
            provenance["config"]["sha256"] != r19.sha256(runtime)):
        raise ValueError("Legacy T0 checkpoint or runtime config differs from the export records")
    epochs = [json.loads(line) for line in log.splitlines() if line.startswith('{"epoch":')]
    if epochs != read(unit / "run/train_record.json")["epochs"] or [e["epoch"] for e in epochs] != [1, 2]:
        raise ValueError("Legacy T0 training epoch record differs from the old log")
    check_pack(unit, archive, recorded_hash)
    results = r19.files_of([unit / "run", export, unit / "packed", archive, unit / "driver.log",
                            unit / "manifest.json", unit / "driver_run_record.json"])
    print("[R23_REUSE] T0 legacy training, export, pack_feats and pack12", flush=True)
    return {"artifact_check": "legacy export provenance, pack12 log SHA-256, and matching packed arrays",
            "compatibility": compatibility, "pack12_logged_sha256": recorded_hash, "files": results}


def smoke_summary(unit, counts):
    epochs = read(unit / "run/train_record.json")["epochs"]
    if [epoch["epoch"] for epoch in epochs] != [1, 2]:
        raise ValueError("Smoke record does not have exactly two epochs")
    weight_bytes = (unit / "run/last.pth").stat().st_size
    dev_bytes = sum(file.stat().st_size for name in ("export", "packed", "feats")
                    for file in (unit / name).rglob("*") if file.is_file())
    ratio = counts["no_color"] / max(1, counts["dev_captions"])
    return {"epochs": epochs, "estimated_60_epoch_seconds": 60 * sum(e["seconds"] for e in epochs) / 2,
            "peak_gpu_bytes": max(e["peak_gpu_bytes"] for e in epochs), "checkpoint_bytes": weight_bytes,
            "dev_export_pack_bytes": dev_bytes,
            "estimated_formal_three_seed_bytes": int(3 * (weight_bytes + (1 + ratio) * dev_bytes)),
            "estimate_basis": "Measured checkpoint and development payload, scaled by caption counts. Evaluation archives and logs add overhead."}
