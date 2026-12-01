"""Read-only archive stages for the R23 output tree."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import uuid

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as r19
from tools.p4.r19 import r19_judge
from tools.p4.r22.driver import exclusive
from tools.p4.r23 import r10_exchange, stage_process

PROTECTED = ("r13_inputs", "p4_r13_out", "p4_r15_out", "p4_r17_out",
             "p4_r18_out", "p4_r19_out", "p4_r22_out")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
TEXT_EXTENSIONS = {".md", ".txt", ".csv", ".tsv", ".json", ".log", ".yaml", ".yml", ".toml", ".cfg"}


def new(path, payload):
    with path.open("xb") as stream:
        stream.write(payload)


def protected(root):
    """Include directory presence and content hashes, including r13_inputs."""
    facts = {}
    for name in PROTECTED:
        p = root / name
        if p.is_symlink() or p.resolve() != p:
            raise ValueError(f"Protected path redirected: {p}")
        if not p.exists():
            facts[name] = None
            continue
        if not p.is_dir():
            raise ValueError(f"Protected path is not a directory: {p}")
        tree = {}
        for f in sorted(p.rglob("*")):
            if f.is_symlink() or f.resolve() != f:
                raise ValueError(f"Protected path redirected: {f}")
            rel = f.relative_to(p).as_posix()
            if f.is_dir():
                tree[rel] = None
            elif f.is_file():
                tree[rel] = {"bytes": f.stat().st_size, "sha256": r19.sha256(f)}
            else:
                raise ValueError(f"Protected path is not a regular file: {f}")
        facts[name] = tree
    return facts


def differing_path(old, new):
    for name in PROTECTED:
        if old.get(name) == new.get(name):
            continue
        a, b = old.get(name), new.get(name)
        if a is None or b is None:
            return name
        for relative in sorted(set(a) | set(b)):
            if relative not in a or relative not in b or a[relative] != b[relative]:
                return name + "/" + relative
    return "<unknown path>"


def output_tree(root):
    path = root / "p4_r23_out"
    if path.resolve() != path or path.is_symlink():
        raise ValueError("p4_r23_out is redirected")
    if not path.exists():
        path.mkdir()
        new(path / ".r23_output", b"R23\n")
    elif not path.is_dir() or not (path / ".r23_output").is_file():
        raise ValueError("p4_r23_out already exists without an R23 marker")
    for p in path.rglob("*"):
        if p.is_symlink() or p.resolve() != p:
            raise ValueError(f"R23 output path redirected: {p}")
    return path


class Runner:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.baseline = protected(root)
        path = out / "protected.json"
        data = r19.canonical(self.baseline)
        if path.exists():
            if path.read_bytes() != data:
                old = json.loads(path.read_text(encoding="utf-8"))
                raise ValueError(f"Protected paths differ from baseline: {differing_path(old, self.baseline)}")
        else:
            new(path, data)

    def guard(self):
        current = protected(self.root)
        if current != self.baseline:
            raise ValueError(f"Protected paths changed: {differing_path(self.baseline, current)}")

    def signature(self):
        commit = subprocess.check_output(
            ["git", "-c", "core.quotepath=false", "rev-parse", "HEAD"], cwd=CODE, text=True,
        ).strip()
        files = (Path(__file__), Path(r10_exchange.__file__), Path(r19.__file__),
                 Path(r19_judge.__file__), r19_judge.TRANSFER / "r17_judge.py",
                 Path(stage_process.__file__), Path(__file__).with_name("p4_r23.sh"))
        obj = dict(stage="X1", git_commit=commit,
                   code={p.relative_to(CODE).as_posix(): r19.sha256(p) for p in files},
                   protected_sha256=hashlib.sha256(r19.canonical(self.baseline)).hexdigest(),
                   threads={k: os.environ[k] for k in THREADS})
        return r19.canonical(obj)

    def run_x1(self):
        directory = self.out / "r10x"
        signature = self.signature()
        wanted = hashlib.sha256(signature).hexdigest()
        manifest = directory / "manifest.json"
        done = directory / ".done"
        record = directory / "driver_run_record.json"
        if directory.exists():
            if not directory.is_dir() or (not manifest.is_file() and not (directory / "STATUS_X1").is_file()):
                raise FileExistsError("Existing r10x directory was not created by this driver")
            if (manifest.is_file() and manifest.read_bytes() == signature and done.is_file()
                    and done.read_text(encoding="utf-8").strip() == wanted and record.is_file()):
                saved = json.loads(record.read_text(encoding="utf-8"))
                if saved["outputs"] == r19.Runner.output_hashes(directory):
                    self.guard()
                    print("X1 reused verified output.", flush=True)
                    return
            stale = self.out / "_stale"
            stale.mkdir(exist_ok=True)
            previous = stale / f"r10x-{uuid.uuid4().hex}"
            if previous.exists():
                raise FileExistsError(previous)
            directory.rename(previous)
            print(f"X1 preserved prior attempt at {previous}.", flush=True)
        directory.mkdir()
        new(manifest, signature)
        try:
            try:
                report = r10_exchange.evaluate(self.root)
                r10_exchange.write(directory, report)
            finally:
                self.guard()
            new(directory / "STATUS_X1", b"COMPLETE\n")
            new(record, r19.canonical({"manifest_sha256": wanted, "outputs": r19.Runner.output_hashes(directory)}))
            new(done, (wanted + "\n").encode("ascii"))
        except Exception as error:
            mark_stopped(directory, error)
            raise
        print(f"X1 complete: {report['units']} units, {len(report['rows'])} report rows, "
              f"{report['cross_source_checks']} cross-source checks.", flush=True)


def mark_stopped(directory, error):
    directory.mkdir(exist_ok=True)
    status = directory / "STATUS_X1"
    if not status.exists():
        new(status, ("STOPPED\n" + str(error) + "\n").encode("utf-8"))


def pack(root, out):
    target = root / "r23_small.tar"
    with target.open("xb") as stream, tarfile.open(fileobj=stream, mode="w") as archive:
        count = 0
        for source in sorted(out.rglob("*")):
            rel = source.relative_to(out)
            if not source.is_file() or (source.suffix.lower() not in TEXT_EXTENSIONS
                                        and not (not source.suffix and source.name.startswith("STATUS_"))
                                        and source.name != ".done"):
                continue
            data = source.read_bytes()
            name = "p4_r23_out/" + rel.as_posix()
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
            count += 1
    print(f"PACK {target} files={count} bytes={target.stat().st_size} sha256={r19.sha256(target)}", flush=True)
    return target


def run_stage(root, out, stage):
    with exclusive(out / ".driver.lock"):
        try:
            if stage == "P0":
                from tools.p4.r23 import encoder_stages

                return encoder_stages.p0(root, out, lambda: Runner(root, out))
            runner = Runner(root, out)
            if stage == "X1":
                runner.run_x1()
            elif stage == "PACK":
                runner.guard()
                pack(root, out)
                runner.guard()
            else:
                from tools.p4.r23 import encoder_stages

                encoder_stages.run(runner, stage)
        except Exception as error:
            if stage == "X1" and not (out / "r10x").exists():
                mark_stopped(out / "r10x", error)
            elif stage in ("P0", "T0", "T1", "T2"):
                from tools.p4.r23 import encoder_stages

                encoder_stages.finish(out, stage, error=error)
            print(f"STOPPED {stage}: {error}", file=sys.stderr, flush=True)
            return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*stage_process.STAGES, "STATUS"), required=True)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    args = parser.parse_args(argv)
    for name in THREADS:
        os.environ[name] = "1"
    try:
        root = args.root.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        if args.stage == "STATUS":
            return stage_process.status(root)
        out = output_tree(root)
        return stage_process.dispatch(
            out, args.stage, lambda: run_stage(root, out, args.stage),
            exclusive, Path(__file__).with_name("p4_r23.sh"),
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"STOPPED {args.stage}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
