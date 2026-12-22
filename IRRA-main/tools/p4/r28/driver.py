"""Stage 1b orchestration with independent smoke manifests."""
import argparse
from collections import deque
import csv
import pickle
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))
from tools.p4.r27 import driver as old
from tools.p4.r27.driver import (shared, base, process, DATASETS, FORBIDDEN_FLAGS, FORBIDDEN_INPUTS,
                                 validate_command, mlm1, head)
from tools.p4.r27.dino_extract import data_files, image_rows
from tools.p4.r18.workflow import find_run

STAGES = ('PRE', 'S0', 'T', 'X', 'E', 'J')
PROTECTED = old.PROTECTED + ('p4_r27_out',)
RECIPES = ('R1', 'R2')
WEIGHT = Path('/root/.cache/clip/ViT-B-16.pt')
SOURCES = ('driver.py', 'p4_r28.sh', 'b1_model.py', 'b1_train.py', 'b1_export.py', 's1b_judge.py')


def protected_snapshot(root):
    result = {}
    for name in PROTECTED:
        directory = Path(root)/name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for p in sorted(directory.rglob('*')):
            if p.is_symlink():
                raise ValueError('Symlink in protected directory: '+str(p))
            if not p.is_file():
                continue
            stat = p.stat()
            # Do not open held-out files, even for a checksum.
            if ('test' in str(p.relative_to(directory)).lower()
                    or (name == 'p4_r19_out' and stat.st_size > base.LARGE_LIMIT)):
                item = dict(mtime_ns=stat.st_mtime_ns, mode='size_mtime')
            else:
                item = dict(sha256=shared.sha256(p), mode='sha256')
            result[str(p)] = dict(bytes=stat.st_size, **item)
    return result


class Runner(old.Runner):
    def __init__(self, root, stage, par, min_free_gb, smoke=False, code=CODE):
        self.root, self.code = shared.resolved_path(root), shared.resolved_path(code)
        self.out = self.root/'p4_r28_out'
        self.stage, self.smoke = stage, smoke
        self.par = par if stage == 'E' and not smoke else 1
        if stage == 'T' and not smoke:
            self.par = int(os.environ.get('R28_GPU_PAR', '1'))
            if self.par not in (1, 2):
                raise ValueError('R28_GPU_PAR must be 1 or 2')
        self.min_free_gb = min_free_gb
        self.started_at, self.started_clock = shared.now_iso(), time.perf_counter()
        self.guard_lock, self.dispatch_lock, self.event_lock = (threading.RLock() for _ in range(3))
        self.stop_event, self.first_error = threading.Event(), None
        self.events, self.records = [], {}
        self.disk_start_gb = self.check_disk()
        self.checks = self.out/('checks_smoke' if smoke else 'checks')
        self.checks.mkdir(parents=True, exist_ok=True)
        self.before = protected_snapshot(self.root)
        shared.protected_baseline(self.checks/'protected.json', self.before)
        self.env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
                        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.env['PYTHONPATH'] = os.pathsep.join([str(self.code), self.env.get('PYTHONPATH', '')])
        self.commit = head(self.code)
        sources = [self.code.parent/path for path in base.source_paths(self.code)]
        sources += [self.code/'tools/p4/r27'/name for name in old.SOURCES]
        sources += [self.code/'tools/p4/r28'/name for name in SOURCES]
        sources += [self.code/'tools/p4/transfer/r28_s1b.py']
        sources += [self.code/'tools/p4'/path for path in ('transfer/r27_s0.py', 'r23/stage_process.py',
                                                          'r22/driver.py', 'r23/training.py')]
        self.code_hashes = shared.files_of(sources)
        for name, expected in shared.FROZEN.items():
            if shared.sha256(self.code/name) != expected:
                raise ValueError('Frozen source SHA256 mismatch: ' + name)

    def guard(self):
        with self.guard_lock:
            current = protected_snapshot(self.root)
            if current != self.before:
                shared.save(self.checks/'protected_changed.json', current)
                error = ValueError('Protected output changed')
                self.fail(error)
                raise error


def suffix(smoke):
    return '_smoke' if smoke else ''


def require(out, stage, smoke=False):
    for dep in {'T': ['PRE'], 'X': ['T'], 'E': ['S0', 'X'], 'J': ['E']}.get(stage, []):
        label = dep + suffix(smoke)
        path = out/('STATUS_'+label)
        if not path.is_file() or path.read_text().strip() != 'COMPLETE' or (out/f'.driver_{label}.lock').exists():
            raise ValueError(f'{stage} requires {label} COMPLETE')


def reference(root, ds):
    name = 'base_mlm1_s101' if ds == 'rgbt' else 'base_mlm1_rgbnt_s101'
    dataset = 'RGBT-PEDES' if ds == 'rgbt' else 'RGBNT201-PEDES'
    return find_run(root/f'p4_r19_out/mlm1/runs/{ds}_s101'/dataset, name)


def split_file(code, ds):
    return code/'splits'/('dev_190.json' if ds == 'rgbt' else 'rgbnt201_dev30.json')


def pre(r):
    inputs = [WEIGHT, r.root/'p4_r27_out/f/rgbt/s101_split2026/main/eval/r12_rgbt_s101_split2026_cells.csv']
    for ds in DATASETS:
        run = reference(r.root, ds)
        annotation, _ = data_files(old.data_root(r.root, r.code, ds), ds)
        inputs.extend([run/'last.pth', run/'configs.yaml', annotation, split_file(r.code, ds)])
        for seed in base.SEEDS:
            cfg = mlm1(r.root, ds, seed)
            inputs.extend([cfg['dev'], cfg['train_ir']])
            if ds == 'rgbnt':
                inputs.append(cfg['cams'])
    validate_command([], inputs)
    rows = {str(p): dict(bytes=p.stat().st_size, sha256=shared.sha256(p)) if p.is_file() else None for p in inputs}
    versions = {x: importlib.metadata.version(x) for x in ('torch', 'transformers')}
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                  text=True).strip() if shutil.which('nvidia-smi') else None
    shared.save(r.checks/'pre.json', dict(inputs=rows, versions=versions, gpu=gpu, git_commit=r.commit,
                                          free_gb=r.disk_start_gb))
    missing = [p for p, row in rows.items() if not row or not row['bytes']]
    if missing:
        raise FileNotFoundError(missing)
    for seed in base.SEEDS:
        cfg = mlm1(r.root, 'rgbnt', seed)
        base.read_dev_cams(cfg['cams'], cfg['dev'])


def combinations(smoke):
    return [(ds, recipe, seed) for ds in (DATASETS[:1] if smoke else DATASETS)
            for recipe in RECIPES for seed in (base.SEEDS[:1] if smoke else base.SEEDS)]


def label(ds, recipe, seed):
    return f'{ds}/{recipe}/s{seed}'


def eligibility(out, smoke=False):
    records = {}
    valid = list(RECIPES)
    for ds, recipe, seed in combinations(smoke):
        key = label(ds, recipe, seed)
        folder = out/('t'+suffix(smoke))/key
        row = json.loads((folder/'run_record.json').read_text(encoding='utf-8'))
        if (row['dataset'], row['recipe'], row['seed'], row['epochs']) != (ds, recipe, seed, 1 if smoke else 60):
            raise ValueError('Training configuration mismatch')
        records[key] = row
        if row['status'] == 'collapsed':
            if recipe in valid:
                valid.remove(recipe)
        elif row['status'] != 'complete' or not (folder/'last.pth').is_file():
            raise ValueError('Unfinished training '+key)
    return valid, records


def gpu_unit(r, ds, recipe, seed, phase):
    cfg = mlm1(r.root, ds, seed)
    data = old.data_root(r.root, r.code, ds)
    annotation, thermal = data_files(data, ds)
    split = split_file(r.code, ds)
    inputs = [WEIGHT, split, annotation, cfg['train_ir']]
    inputs.extend(image_rows(cfg['train_ir'], 'train_ir', annotation, split, thermal)[1])
    key = label(ds, recipe, seed)
    name = phase+suffix(r.smoke)+'/'+(ds if phase == 'x0' else key)
    directory = r.out/name
    script = 'b1_train.py' if phase == 't' else 'b1_export.py'
    cmd = [sys.executable, '-B', r.code/'tools/p4/r28'/script, '--dataset', ds, '--seed', seed,
           '--root_dir', data, '--dev_split_file', split, '--train_ir_npz', cfg['train_ir'],
           '--output_dir', directory]
    if phase != 'x0':
        cmd += ['--recipe', recipe]
    if phase == 't':
        if r.smoke:
            cmd.append('--smoke')
    else:
        run = reference(r.root, ds)
        checkpoint = (run if phase == 'x0' else r.out/('t'+suffix(r.smoke))/key)/'last.pth'
        inputs.extend([cfg['dev'], checkpoint, run/'configs.yaml'])
        inputs.extend(image_rows(cfg['dev'], 'dev', annotation, split, thermal)[1])
        cmd += ['--dev', cfg['dev'], '--checkpoint', checkpoint, '--config_file', run/'configs.yaml']
        if phase == 'x0':
            cmd.append('--x0')
    return shared.Unit(name, directory, inputs, [cmd])


def evaluation_command(r, ds, seed, split, out, cams, small, recipe=None, assoc=False, reference=False):
    cfg = mlm1(r.root, ds, seed)
    cfg['selections'] = []
    mixes = ['M4', 'M4id'] if small else old.MIXES.copy()
    if cams:
        mixes += ['Mcam1'] if small else ['Mcam1', 'Mcam2']
    cmd, inputs = old.command_for(r, cfg, ds, seed, split, out, mixes,
                                  base.ASSIGNS[:1] if small else base.ASSIGNS, cams, assoc=assoc)
    cmd = [c for c in cmd if c not in ('--b2a', '--frontend_grid_s0')]
    if not reference:
        script = r.code/'tools/p4/transfer/r28_s1b.py'
        cmd[cmd.index(r.code/'tools/p4/transfer/r27_s0.py')] = script
        if cams:
            cmd[cmd.index('--expect_sha')+1] = shared.sha256(script)
    if recipe:
        path = r.out/('x'+suffix(r.smoke))/label(ds, recipe, seed)/'b1.npz'
        cmd += ['--link_variant', 'L4', '--b1_npz', path]
        inputs.append(path)
    return cmd, inputs


def evaluate_plan(r, valid):
    units = []
    prefix = 'e'+suffix(r.smoke)
    for ds in DATASETS:
        for seed in (base.SEEDS[:1] if r.smoke else base.SEEDS):
            cams, dep = None, ()
            if ds == 'rgbnt':
                unit, cams = base.camera_unit(r, mlm1(r.root, ds, seed), seed, prefix)
                units.append(unit)
                dep = (unit.name,)
            for split in (base.SPLITS[:1] if r.smoke else base.SPLITS):
                name = f'{prefix}/{ds}/s{seed}_split{split}'
                directory = r.out/name
                commands, inputs = [], set()
                for recipe in [None, *([] if r.smoke and ds == 'rgbnt' else valid)]:
                    for assoc in (False, True):
                        target = directory/(recipe or 'base')/('a0' if assoc else 'eval')
                        cmd, paths = evaluation_command(r, ds, seed, split, target, cams, r.smoke, recipe, assoc)
                        inputs.update(paths)
                        commands.append(cmd)
                units.append(shared.Unit(name, directory, sorted(inputs), commands, dependencies=dep))
    return units


def regression(r):
    prefix = 's0'+suffix(r.smoke)
    for ds in DATASETS:
        cams = None
        if ds == 'rgbnt':
            camera, cams = base.camera_unit(r, mlm1(r.root, ds, 101), 101, prefix)
            shared.run_units(r, [camera])
        folders = []
        for version in ('reference', 'plain'):
            name = f'{prefix}/{ds}/{version}'
            target = r.out/name
            cmd, inputs = evaluation_command(r, ds, 101, 2026, target, cams, True, reference=version == 'reference')
            cmd.extend(['--b2a', '--frontend_grid_s0'])
            r.unit(name, target, inputs, [cmd])
            folders.append(target)
        tag = ds+'_s101_split2026'
        base.compare_outputs(*folders, tag)
        def queries(folder):
            with (folder/f'r20_{tag}_perq_dev.pkl').open('rb') as stream:
                return pickle.dumps(pickle.load(stream)['records'])
        if queries(folders[0]) != queries(folders[1]):
            raise ValueError('Query parity mismatch')
    name = prefix+'/full'
    cmd, inputs = evaluation_command(r, 'rgbt', 101, 2026, r.out/name, None, False)
    r.unit(name, r.out/name, inputs, [cmd])
    def cells(directory):
        with (directory/'r12_rgbt_s101_split2026_cells.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        table = {tuple(row[x] for x in ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method')): row for row in rows}
        if not rows or len(table) != len(rows):
            raise ValueError('Missing or duplicate cells')
        return table
    expected = cells(r.root/'p4_r27_out/f/rgbt/s101_split2026/main/eval')
    actual = cells(r.out/name)
    for key, row in actual.items():
        for field, value in row.items():
            other = expected[key][field]
            if value != other and not abs(float(value)-float(other)) <= 1e-12:
                raise ValueError(f'F mismatch {key} {field}')


def evaluate(r):
    mark = suffix(r.smoke)
    if r.stage == 'PRE':
        pre(r)
    elif r.stage == 'S0':
        regression(r)
    elif r.stage == 'T':
        shared.run_units(r, [gpu_unit(r, *key, 't') for key in combinations(r.smoke)])
        valid, records = eligibility(r.out, r.smoke)
        shared.save(r.checks/'training.json', dict(eligible=valid, records=records))
        print('Eligible', valid, flush=True)
    elif r.stage == 'X':
        shared.run_units(r, [gpu_unit(r, ds, None, 101, 'x0') for ds in DATASETS])
        valid, _ = eligibility(r.out, r.smoke)
        if r.smoke:
            valid = valid[:1]
        shared.run_units(r, [gpu_unit(r, *key, 'x') for key in combinations(r.smoke) if key[1] in valid])
        shared.save(r.checks/'exported.json', valid)
    elif r.stage == 'E':
        valid, _ = eligibility(r.out, r.smoke)
        expected = valid[:1] if r.smoke else valid
        if json.loads((r.checks/'exported.json').read_text()) != expected:
            raise ValueError('Repeat X for current training records')
        import numpy as np
        for ds, recipe, seed in combinations(r.smoke):
            if recipe not in expected:
                continue
            key = label(ds, recipe, seed)
            path = r.out/('x'+mark)/key/'b1.npz'
            validate_command([], [path])
            with np.load(path, allow_pickle=False) as z:
                info = json.loads(z['provenance'].item())
            if ((info['dataset'], info['recipe'], info['seed']) != (ds, recipe, seed)
                    or info['checkpoint_sha256'] != shared.sha256(r.out/('t'+mark)/key/'last.pth')):
                raise ValueError('Unpaired B1 export '+key)
        shared.run_units(r, evaluate_plan(r, expected))
    else:
        output = r.out/'reports'/('S1B'+mark)
        cmd = [sys.executable, '-B', r.code/'tools/p4/r28/s1b_judge.py', '--root', r.out, '--out', output]
        if r.smoke:
            cmd.append('--smoke')
        r.unit('J'+mark, output, [r.out/('e'+mark), r.checks/'training.json'], [cmd])


def finish(out, label, commit, runner, error, par):
    if runner:
        try:
            runner.guard()
        except Exception as exc:
            error = exc
    state = 'STOPPED' if error else 'COMPLETE'
    lines = [f'R28 {label}', 'STATUS '+state, 'git_commit '+commit, 'error '+str(error or 'none')]
    if runner:
        units = {name: {k: item['record'].get(k) for k in ('wall_seconds', 'peak_rss_bytes', 'status')}
                 for name, item in runner.records.items()}
        stats = dict(units=units, par=runner.par, wall_seconds=time.perf_counter()-runner.started_clock,
                     free_gb=shutil.disk_usage(runner.root).free/2**30)
        lines.append(json.dumps(stats))
        if runner.smoke:
            shared.save(runner.checks/(label+'_estimate.json'), stats)
    (out/f'DIGEST28_{label}.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (out/f'STATUS_{label}').write_text(state+'\n', encoding='utf-8')
    print(label, state, error or '', flush=True)
    return int(error is not None)


def status(root):
    out = root/'p4_r28_out'
    print('free_bytes', shutil.disk_usage(root).free)
    for stage in STAGES:
        for label in (stage, stage+'_smoke'):
            file = out/('STATUS_'+label)
            log = out/'logs'/f'{label}.log'
            pid = process.read_pid(log.with_suffix('.pid'))
            if label != stage and not (file.exists() or pid or log.exists()):
                continue
            print(label, file.read_text().strip() if file.exists() else 'idle', 'PID', pid, 'live', process.is_live(pid))
            if log.is_file():
                with log.open(encoding='utf-8', errors='replace') as stream:
                    print(''.join(deque(stream, maxlen=20)), end='')
    return 0


def dispatch(out, label, task):
    from tools.p4.r22.driver import exclusive
    detach = os.environ.get('R28_DETACH', '0')
    if os.name == 'nt':
        os.environ['R27_DETACH'] = detach
        return old.dispatch(out, label, task)
    os.environ['R23_DETACH'] = detach if process.GATE not in os.environ else '0'
    return process.dispatch(out, label, task, exclusive, Path(__file__).with_name('p4_r28.sh'))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--stage', required=True, choices=(*STAGES, 'STATUS'))
    parser.add_argument('--root', type=Path, default='/root/autodl-tmp')
    parser.add_argument('--repo', type=Path, default=CODE.parent)
    parser.add_argument('--par', type=shared.positive_integer, default=1)
    parser.add_argument('--min_free_gb', type=shared.minimum_free, default=10.)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root, code = args.root.resolve(), args.repo.resolve()/'IRRA-main'
    out = root/'p4_r28_out'
    if out.resolve() != out or (out/'logs').resolve() != out/'logs':
        raise ValueError('Output path redirected')
    if args.stage == 'STATUS':
        return status(root)
    out.mkdir(exist_ok=True)
    label = args.stage + ('_smoke' if args.smoke else '')

    def task():
        commit = head(code)
        with shared.stage_lock(out, label, commit):
            (out/f'STATUS_{label}').write_text('RUNNING\n', encoding='utf-8')
            runner = error = None
            try:
                require(out, args.stage, args.smoke)
                runner = Runner(root, args.stage, args.par, args.min_free_gb, args.smoke, code)
                evaluate(runner)
            except BaseException as exc:
                error = exc
            return finish(out, label, commit, runner, error, args.par)
    return dispatch(out, label, task)


if __name__ == '__main__':
    raise SystemExit(main())
