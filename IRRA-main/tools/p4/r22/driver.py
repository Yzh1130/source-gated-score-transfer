"""CPU-only S0 regression and S1 donor-set evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as r19
from tools.p4.r22.core import DONOR_METHODS

EVALUATOR = 'tools/p4/transfer/r22_donor.py'
BASELINE = 'tools/p4/transfer/r19_variants.py'
BASELINE_SHA = '9be549c92312fb2b7f39911bee4a43119caa93060e10b27cd3340aa6292c0a7d'
DATASETS = ('rgbt', 'rgbnt', 'rgbnt_subset')
S0_METHODS = ['B*', 'QE-DBA', 'QE+M', *DONOR_METHODS]
S1_METHODS = ['B*', 'QE-DBA', 'QE+Const', 'QE+M', *DONOR_METHODS]
THREADS = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(r19.canonical(value))
    os.replace(stream.name, path)


@contextmanager
def exclusive(path):
    """A persistent lock file released by the OS when the driver exits."""
    with path.open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def compare_s0(directory, reference):
    """Compare every requested metric cell against its unique S1 counterpart."""
    key_fields = ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method')
    fields = ('mAP', 'R1', 'R5', 'R10', 'mINP', 'dmAP', 'dR1', 'disp_c',
              'share_irtop', 'dR1_irtop', 'dR1_ctop', 'disp_harm', 'disp_help')
    def read(directory):
        path = r19.unique(directory, '*_cells.csv')
        rows = {}
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['method'] not in ('QE-DBA', 'QE+M'):
                    continue
                key = tuple(row[k] for k in key_fields)
                if key in rows:
                    raise ValueError(f'Duplicate cell in {path}: {key}')
                rows[key] = tuple(float(row[k]) for k in fields)
        return rows
    current, archived = read(directory), read(reference)
    expected = {('7001', '0', 'test', mix, '7031', method)
                for mix in ('M0', 'M4') for method in ('QE-DBA', 'QE+M')}
    if current.keys() != expected or not expected <= archived.keys():
        raise ValueError(f'S0 regression cell coverage differs: {directory} versus {reference}')
    for key in sorted(expected):
        for field, a, b in zip(fields, current[key], archived[key]):
            if a != b and not (math.isnan(a) and math.isnan(b)):
                raise ValueError(f'S0 regression mismatch {key}/{field}: {a} != {b}')
    return {'matched_cells': len(expected), 'reference': str(reference), 'tolerance': 0}


class Runner:
    def __init__(self, root, out, stage):
        self.root, self.out, self.stage, self.code = root, out, stage, CODE
        self.records = []
        self.initial_free = shutil.disk_usage(out).free
        self.commit = subprocess.check_output(
            ['git', '-c', 'core.quotepath=false', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        self.env = dict(os.environ, **THREADS)
        self.env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
                        CUDA_VISIBLE_DEVICES='-1', PYTHONPATH=str(CODE))
        self.before = None
        self.code_hashes = {}

    def snapshot(self):
        paths = sorted(p for p in self.root.glob('p4_*_out') if p != self.out)
        required = {self.root / f'p4_r{n}_out' for n in (15, 17, 18, 19)}
        if not required <= set(paths) or any(not p.is_dir() or p.resolve() != p for p in paths):
            raise ValueError('Protected output directories are missing or redirected')
        return r19.files_of(paths)

    def guard(self):
        if self.snapshot() != self.before:
            raise ValueError('Protected output hash inventory changed')
        print('[R22_GUARD] unchanged', len(self.before), flush=True)

    def initialize(self):
        self.before = self.snapshot()
        path = self.out / 'checks/protected.json'
        if path.exists():
            if path.read_bytes() != r19.canonical(self.before):
                raise ValueError('Protected output hash inventory differs from the saved baseline')
        else:
            save(path, self.before)
        for relative, expected in {**r19.FROZEN, BASELINE: BASELINE_SHA}.items():
            if r19.sha256(CODE / relative) != expected:
                raise ValueError(f'Frozen code SHA-256 differs: {relative}')
        self.code_hashes = r19.source_signature(CODE)
        sources = ('core.py', 'driver.py', 'r22_judge.py', 'p4_r22.sh')
        self.code_hashes.update(r19.files_of([CODE / EVALUATOR,
                                             *(CODE / 'tools/p4/r22' / name for name in sources)]))
        if self.initial_free <= 0:
            raise OSError('Output disk has no free space')

    def unit(self, directory, command, inputs, reference=None):
        if directory.resolve() != directory or not directory.is_relative_to(self.out):
            raise ValueError('Unit output is redirected')
        if shutil.disk_usage(self.out).free <= 0:
            raise OSError('Output disk has no free space')
        manifest = dict(git_commit=self.commit, code=self.code_hashes,
                        inputs=r19.files_of(inputs), command=list(map(str, command)), threads=THREADS)
        signature = hashlib.sha256(r19.canonical(manifest)).hexdigest()
        record_path, done = directory / 'driver_run_record.json', directory / '.done'
        outputs = r19.Runner.output_hashes
        if directory.exists():
            saved = json.loads(record_path.read_text(encoding='utf-8')) if record_path.is_file() else {}
            if (done.is_file() and done.read_text(encoding='utf-8').strip() == signature
                    and saved.get('manifest_sha256') == signature and saved.get('outputs') == outputs(directory)):
                self.guard()
                return self.remember(directory, saved, reused=True)
            stale = self.out / '_stale' / (directory.name + '-' + uuid.uuid4().hex)
            if stale.resolve() != stale:
                raise ValueError('Retained output directory is redirected')
            stale.parent.mkdir(exist_ok=True)
            directory.rename(stale)
        directory.mkdir(parents=True)
        save(directory / 'manifest.json', manifest)
        temp = directory / '_tmp'
        temp.mkdir()
        env = dict(self.env, TMP=str(temp), TEMP=str(temp), TMPDIR=str(temp))
        print('[R22_RUN]', directory.relative_to(self.out), flush=True)
        with (directory / 'driver.log').open('wb') as stream:
            try:
                result = subprocess.run(manifest['command'], cwd=CODE, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False)
            finally:
                self.guard()
        if result.returncode:
            raise RuntimeError(f'Unit exited {result.returncode}: {directory / "driver.log"}')
        if r19.files_of(inputs) != manifest['inputs']:
            raise ValueError(f'Unit input changed: {directory}')
        regression = compare_s0(directory, reference) if reference else None
        record = dict(manifest_sha256=signature, git_commit=self.commit, code=manifest['code'],
                      inputs=manifest['inputs'], outputs=outputs(directory), regression=regression)
        save(record_path, record)
        done.write_text(signature + '\n', encoding='utf-8')
        self.remember(directory, record)

    def remember(self, directory, record, reused=False):
        size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
        entry = dict(unit=directory.relative_to(self.out).as_posix(), bytes=size,
                     record_sha256=r19.sha256(directory / 'driver_run_record.json'), reused=reused)
        self.records.append(entry)
        print('[R22_UNIT]', json.dumps(entry), flush=True)

    def project_space(self, unit_count):
        completed = len(self.records)
        used = sum(r['bytes'] for r in self.records)
        projected_remaining = (used * (unit_count - completed) + completed - 1) // completed
        free = shutil.disk_usage(self.out).free
        # Reused bytes were already on disk at stage launch.
        reused = sum(r['bytes'] for r in self.records if r['reused'])
        projected_total = used + projected_remaining
        budget = min(self.initial_free + reused, free + used)
        if projected_total > 0.8 * budget:
            raise OSError(f'Disk projection exceeds 80%: total={projected_total}, budget={budget}, free={free}')

    def finish(self, status, error):
        save(self.out / f'DIGEST22_{self.stage}.json',
             dict(status=status, error=error, git_commit=self.commit, code=self.code_hashes,
                  free_bytes_start=self.initial_free, free_bytes_end=shutil.disk_usage(self.out).free,
                  units=self.records))
        (self.out / f'STATUS_{self.stage}').write_text(status + '\n', encoding='utf-8')


def evaluate(runner, spec, dataset, seed, fit):
    s0 = runner.stage == 'S0'
    directory = runner.out / runner.stage.lower() / dataset / f's{seed}_f{fit}'
    cfg = dict(spec['datasets'][dataset][str(seed)])
    reference = None
    if s0:
        reference = runner.root / 'p4_r19_out/s1' / dataset / directory.name
        cfg['regression'] = str(reference)
    command, inputs = r19.evaluation_commands(
        runner, cfg, seed, fit, directory, S0_METHODS if s0 else S1_METHODS,
        ['M0', 'M4'] if s0 else r19.MIXES, (7031,) if s0 else r19.ASSIGN_SEEDS,
        grid=spec['grid'], regress=s0)
    command[command.index(str(CODE / BASELINE))] = str(CODE / EVALUATOR)
    if cfg['guarded']:
        command[command.index('--expect_sha') + 1] = runner.code_hashes[str(CODE / EVALUATOR)]['sha256']
    command[command.index('--tag') + 1] = f'r22_s{seed}_f{fit}'
    runner.unit(directory, command, inputs, reference)


def run_stage(runner):
    spec = r19.default_specs(runner.root)
    if runner.stage == 'S0':
        for dataset in ('rgbt', 'rgbnt'):
            evaluate(runner, spec, dataset, 101, 7001)
            runner.project_space(2)
        return
    digest = json.loads((runner.out / 'DIGEST22_S0.json').read_text(encoding='utf-8'))
    if ((runner.out / 'STATUS_S0').read_text(encoding='utf-8').strip() != 'COMPLETE'
            or digest['status'] != 'COMPLETE' or digest['code'] != runner.code_hashes):
        raise ValueError('S1 requires a completed S0 with identical code hashes')
    for dataset in DATASETS:
        for seed in r19.SEEDS:
            for fit in r19.FITS:
                evaluate(runner, spec, dataset, seed, fit)
                runner.project_space(27)
    directory = runner.out / 'reports/S1'
    records = sorted((runner.out / 's1').glob('*/*/*_perq_ext.pkl'))
    cells = sorted(p for p in (runner.out / 's1').glob('*/*/*_cells.csv')
                   if not p.name.endswith(('_diag_cells.csv', '_donor_mass.csv')))
    runner.unit(directory, [sys.executable, '-B', CODE / 'tools/p4/r22/r22_judge.py',
                            '--stage', 'S1', '--root', runner.out, '--out_dir', directory], records + cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('S0', 'S1'))
    parser.add_argument('--root', type=Path, default=Path('/root/autodl-tmp'))
    parser.add_argument('--repo', type=Path)
    cli = parser.parse_args(argv)
    root = cli.root.resolve(strict=True)
    if cli.repo is not None and (cli.repo.resolve() / 'IRRA-main') != CODE:
        parser.error('--repo does not match the driver location')
    out = root / 'p4_r22_out'
    if not out.exists():
        out.mkdir()
        (out / '.r22_output').write_text('R22\n', encoding='utf-8')
    if (out.resolve() != out or not (out / '.r22_output').is_file()
            or any(p.is_symlink() or p.resolve() != p for p in out.rglob('*'))):
        parser.error('R22 output path already exists without its marker or is redirected')
    with exclusive(out / '.driver.lock'):
        log_path = out / (cli.stage + '.log')
        with log_path.open('a', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
            runner = Runner(root, out, cli.stage)
            try:
                runner.initialize()
                run_stage(runner)
                runner.guard()
            except Exception as exc:
                runner.finish('STOPPED', str(exc))
                print(str(exc), flush=True)
                return 1
            runner.finish('COMPLETE', None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
