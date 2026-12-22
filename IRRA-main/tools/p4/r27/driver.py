"""Development-only stage planning, immutable inputs and bounded execution."""
from __future__ import annotations

import argparse
import ast
from collections import deque
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as shared
from tools.p4.r20 import driver as base
from tools.p4.r23 import stage_process as process

STAGES = ('PRE', 'S0', 'F', 'L', 'D', 'DL', 'J')
PROTECTED = base.PROTECTED + tuple(f'p4_r{i}_out' for i in (20, 22, 23, 25, 26))
FORBIDDEN_FLAGS = base.FORBIDDEN_FLAGS
DATASETS = ('rgbt', 'rgbnt')
FORBIDDEN_INPUTS = base.FORBIDDEN_INPUTS | {
    f'{ds}_{part}_s{seed}.npz' for ds in DATASETS for seed in base.SEEDS for part in ('test', 'testnov')}
VARIANTS = {'F': ('main',), 'L': ('L0', 'L1', 'L2', 'raw'), 'DL': ('L3cls', 'L3gem')}
MIXES = base.MIXES[1:] + ['M10', 'M6b']
EXTRA = ['--curves_s0', '--b2a', '--leak_diag', '--frontend_grid_s0']
SOURCES = ('driver.py', 'p4_r27.sh', 'dino_extract.py', 's0_judge.py')


def validate_command(command, inputs=()):
    def check(value):
        name = str(value).replace('\\', '/').split('/')[-1].lower().strip('"\'')
        if name in FORBIDDEN_INPUTS or re.search(r'(?:^|[_.-])test(?:nov)?(?:[_.-]|$)', name):
            raise ValueError('Forbidden input: ' + name)
    for path in inputs:
        check(path)
        check(Path(path).resolve())
        if Path(path).is_dir():
            for child in Path(path).rglob('*'):
                check(child)
    for token in command:
        check(str(token).split('=', 1)[-1])
    return base.validate_command(command, inputs)


def mlm1(root, ds, seed):
    root = Path(root)
    source = root/'p4_r19_out/mlm1'
    label = f'{ds}_dev_s{seed}'
    cfg = dict(dev=source/'feats'/label/(label+'.npz'),
               train_ir=source/'train_ir'/f'{ds}_s{seed}'/'train_ir.npz',
               selections=[source/'eval'/ds/f's{seed}_f{fit}'/f'r12_r19_s{seed}_f{fit}_selection.json'
                           for fit in shared.FITS])
    if ds == 'rgbnt':
        cfg['cams'] = root/f'p4_r18_out/feats/cams_s{seed}.npz'
    return cfg


def s4_frontends(cfg):
    # S4 uses full-development fits. Trace their selected coordinates without
    # feeding them into either half of the development cross-validation.
    result = {}
    for fit, path in zip(shared.FITS, cfg['selections']):
        validate_command([], [path])
        rows = json.loads(path.read_text(encoding='utf-8'))
        chosen = {row['method']: ast.literal_eval(row['chosen']) for row in rows
                  if row['method'] in ('QE-DBA', 'QEir') and int(row['split']) == fit and int(row['fold']) == 0}
        if set(chosen) != {'QE-DBA', 'QEir'} or any(len(v) != 3 for v in chosen.values()):
            raise ValueError(f'Missing front end in {path}')
        result[str(fit)] = chosen
    return result


def protected_snapshot(root):
    return base.protected_snapshot(root, directories=PROTECTED)


class Runner(base.Runner):
    def __init__(self, root, stage, par, min_free_gb, smoke=False, code=CODE):
        self.root, self.code = shared.resolved_path(root), shared.resolved_path(code)
        self.out = self.root/'p4_r27_out'
        self.stage, self.smoke = stage, smoke
        self.par = 1 if smoke or stage in ('S0', 'D', 'PRE', 'J') else par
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
        sources += [self.code/'tools/p4/r27'/name for name in SOURCES]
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

    def unit(self, name, directory, inputs, commands, parameters=None):
        try:
            for command in commands:
                validate_command(command, inputs)
            self.guard()
            if self.stop_event.is_set():
                raise RuntimeError('Dispatch stopped')
            return shared.Runner.unit(self, name, directory, inputs, commands, parameters)
        except BaseException as error:
            self.fail(error)
            raise


def head(code):
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code, text=True).strip()


def require(out, stage, smoke=False):
    for dep in {'F': ['S0'], 'L': ['S0'], 'DL': ['D'], 'J': ['F', 'L']}.get(stage, []):
        status = out/f'STATUS_{dep}'
        if not status.exists() or status.read_text().strip() != 'COMPLETE' or (out/f'.driver_{dep}.lock').exists():
            raise ValueError(f'{stage} requires {dep} COMPLETE')
    if stage in ('PRE', 'J') and smoke:
        raise ValueError('Only S0, F, L, D, DL accept smoke')


def feature(out, ds, seed, part):
    return out/'d'/ds/f's{seed}_{part}.npz'


def pre(runner):
    root = runner.root
    required = set(map(Path, base.specification_inputs(base.default_spec(root))))
    optional = []
    for ds in DATASETS:
        for seed in base.SEEDS:
            cfg = mlm1(root, ds, seed)
            required.update([cfg['dev'], cfg['train_ir'], *cfg['selections']])
            for part in ('dev', 'train_ir'):
                path = feature(runner.out, ds, seed, part)
                optional.extend([path, path.with_suffix('.json')])
    model = root/'cache/dinov2-base'
    optional.extend(sorted(x for x in model.rglob('*') if x.is_file()))
    rows = []
    for path in sorted(required) + optional:
        validate_command([], [path])
        exists = path.is_file()
        rows.append(dict(path=str(path), required=path in required, exists=exists,
                         bytes=path.stat().st_size if exists else None, sha256=shared.sha256(path) if exists else None))
    versions = {}
    for package in ('torch', 'transformers'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'unavailable'
    def read(path):
        return Path(path).read_text().strip() if Path(path).is_file() else 'unavailable'
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip() if shutil.which('nvidia-smi') else None
    model_files = [row for row in rows if Path(row['path']).is_relative_to(model)]
    import hashlib
    model_size = sum(row['bytes'] for row in model_files) if model.is_dir() else None
    model_hash = hashlib.sha256(shared.canonical(model_files)).hexdigest() if model.is_dir() else None
    report = dict(model_bytes=model_size, model_manifest_sha256=model_hash, git_commit=runner.commit, cpu_count=os.cpu_count(), free_gb=runner.disk_start_gb,
                  memory=read('/proc/meminfo').splitlines()[:3], memory_max=read('/sys/fs/cgroup/memory.max'),
                  gpu=gpu, versions=versions, inputs=rows, model_dir=str(model), model_present=model.is_dir())
    shared.save(runner.checks/'pre.json', report)
    print(json.dumps(report, ensure_ascii=False))
    missing = [x['path'] for x in rows if x['required'] and not x['exists']]
    if missing:
        raise FileNotFoundError(missing)
    shared.save(runner.checks/'s4_frontends.json',
                {f'{ds}_s{s}': s4_frontends(mlm1(root, ds, s)) for ds in DATASETS for s in base.SEEDS})
    for seed in base.SEEDS:
        path = mlm1(root, 'rgbnt', seed)['cams']
        for cfg in (mlm1(root, 'rgbnt', seed), base.default_spec(root)['datasets']['rgbnt'][str(seed)]):
            base.read_dev_cams(path, cfg['dev'])


def command_for(runner, cfg, ds, seed, split, directory, mixes, assigns, cams, *, p0=False,
                reference=False, variant='main', assoc=False, grid='v3'):
    command, inputs = base.eval_command(runner, cfg, ds, seed, split, directory, expanded=p0,
                                        mixes=mixes, assigns=assigns, cams=cams, grid=grid)
    if not reference:
        script = runner.code/'tools/p4/transfer/r27_s0.py'
        command[command.index(runner.code/'tools/p4/transfer/r20_dq.py')] = script
        if ds == 'rgbnt':
            command[command.index('--expect_sha')+1] = shared.sha256(script)
    if not p0:
        inputs += cfg['selections']
        methods = [*base.BASE_METHODS, 'QEir']
        if variant == 'main':
            methods += ['A-2f-ctxn', 'QE+EM']
        command[command.index('--methods')+1:command.index('--grid_preset')] = methods
        if assoc:
            command += ['--assoc_learn', '--assoc_jacc', '--assoc_diag_only', '--dump_gate']
        else:
            command += ['--dev_ext_metrics', '--perq_dev', *(EXTRA if variant == 'main' else ['--leak_diag'])]
        if variant != 'main':
            command += ['--link_variant', 'L0' if variant == 'raw' else variant]
        if variant == 'raw':
            command.append('--no_platt')
        if variant.startswith('L3'):
            for part, option in [('dev', '--dino_dev'), ('train_ir', '--dino_train')]:
                path = feature(runner.out, ds, seed, part)
                inputs += [path, path.with_suffix('.json')]
                command += [option, path]
    return command, inputs


def plan(runner, stage, smoke=False):
    units = []
    prefix = stage.lower() + ('_smoke' if smoke else '')
    for ds in DATASETS:
        for seed in (base.SEEDS[:1] if smoke else base.SEEDS):
            cfg = mlm1(runner.root, ds, seed)
            cams, dep = None, ()
            if ds == 'rgbnt':
                camera, cams = base.camera_unit(runner, cfg, seed, prefix)
                units.append(camera)
                dep = (camera.name,)
            for split in (base.SPLITS[:1] if smoke else base.SPLITS):
                mixes = ['M4', 'M4id'] if smoke else MIXES.copy()
                if cams:
                    mixes += ['Mcam1'] if smoke else ['Mcam1', 'Mcam2']
                name = f'{prefix}/{ds}/s{seed}_split{split}'
                directory = runner.out/name
                inputs, commands = [], []
                for variant in VARIANTS[stage]:
                    for assoc in ([False, True] if variant not in ('main', 'raw') else [False]):
                        target = directory/variant/('a0' if assoc else 'eval')
                        cmd, paths = command_for(runner, cfg, ds, seed, split, target, mixes,
                                                 base.ASSIGNS[:1] if smoke else base.ASSIGNS, cams,
                                                 variant=variant, assoc=assoc)
                        commands.append(cmd)
                        inputs.extend(paths)
                units.append(shared.Unit(name, directory, sorted(set(map(Path, inputs))), commands,
                                         dict(mixes=mixes, smoke=smoke), dep))
    return units


def compare(first, second, tag, mode):
    import numpy as np
    def path(folder, suffix):
        return folder/f'r12_{tag}_{suffix}'
    def table(folder, suffix):
        data = {}
        with path(folder, suffix).open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                key = tuple(row.get(k) for k in ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method'))
                if key in data:
                    raise ValueError(f'Duplicate {key}')
                data[key] = row
        return data
    if mode == 'exact':
        base.compare_outputs(first, second, tag)
    if mode == 'extra' and path(first, 'selection.json').read_bytes() != path(second, 'selection.json').read_bytes():
        raise ValueError('Selection changed')
    for suffix in (['cells.csv'] if mode == 'p0' else ['cells.csv', 'diag_cells.csv', 'summary.csv']):
        a, b = table(first, suffix), table(second, suffix)
        if not a or not a.keys() <= b.keys():
            raise ValueError('Missing rows: ' + suffix)
        for key, row in a.items():
            for field, old in row.items():
                new = b[key][field]
                if new != old and not (mode == 'p0' and abs(float(new)-float(old)) <= 1e-12):
                    raise ValueError(f'{key} {field} changed: {old} vs {new}')
    filename = f'r20_{tag}_items.npz'
    if mode != 'p0':
        if (first/filename).read_bytes() != (second/filename).read_bytes():
            raise ValueError('Item bytes changed')
    else:
        with np.load(first/filename) as a, np.load(second/filename) as b:
            mask = np.isin(b['mixture'], np.unique(a['mixture'])) & (b['aseed'] == 2026)
            for key in ('split', 'fold', 'evalset', 'mixture', 'aseed', 'gidx', 'u', 'E'):
                if not np.array_equal(a[key], b[key][mask]):
                    raise ValueError('P0 item mismatch: ' + key)
    print('PARITY', mode, tag, flush=True)


def regression(runner):
    prefix = 's0_smoke' if runner.smoke else 's0'
    spec = base.default_spec(runner.root)
    for ds in DATASETS:
        cfg = spec['datasets'][ds]['101']
        cams = None
        if ds == 'rgbnt':
            unit, cams = base.camera_unit(runner, cfg, 101, prefix)
            runner.unit(unit.name, unit.directory, unit.inputs, unit.commands, unit.parameters)
        outputs = {}
        for label, flags in [('reference', []), ('plain', []), ('extra', EXTRA), ('L0', ['--link_variant', 'L0'])]:
            directory = runner.out/prefix/ds/label
            outputs[label] = directory
            cmd, inputs = command_for(runner, cfg, ds, 101, 2026, directory,
                ['M4', 'M4id'] + (['Mcam1'] if cams else []), [2026], cams, p0=True, reference=label == 'reference')
            runner.unit(f'{prefix}/{ds}/{label}', directory, inputs, [cmd + flags])
        tag = ds + '_s101_split2026'
        compare(outputs['reference'], outputs['plain'], tag, 'exact')
        compare(outputs['plain'], outputs['extra'], tag, 'extra')
        compare(outputs['plain'], outputs['L0'], tag, 'exact')
        compare(outputs['plain'], runner.root/'p4_r20_out/p0'/ds/'s101_split2026', tag, 'p0')


def data_root(root, code, ds):
    if ds == 'rgbnt':
        return code/'datasets/TextReID'
    from tools.p4.r23.training import dataset_root
    import yaml
    path = root/'p4_preexp/configs/p4/base_clean.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {'root_dir': root/'MRAF_DATA_ROOT'}
    return Path(dataset_root(config)['effective'])


def dino_plan(runner):
    from tools.p4.r27 import dino_extract as dino
    model = runner.root/'cache/dinov2-base'
    weight = dino.check_model(model)
    config = json.loads((model/'config.json').read_text(encoding='utf-8'))
    if (config.get('hidden_size'), config.get('num_hidden_layers'), config.get('num_attention_heads')) != (768, 12, 12):
        raise ValueError('Expected the DINOv2-base architecture')
    units = []
    seeds = base.SEEDS[:1] if runner.smoke else base.SEEDS
    for ds in DATASETS:
        name = ('d_smoke/' if runner.smoke else 'd/') + ds
        directory = runner.out/name
        data = data_root(runner.root, runner.code, ds)
        annotation, thermal = dino.data_files(data, ds)
        split = runner.code/'splits'/('dev_190.json' if ds == 'rgbt' else 'rgbnt201_dev30.json')
        inputs = [weight, model/'config.json', annotation, split]
        commands = []
        for part, option in [('dev', '--dev'), ('train_ir', '--train_ir_npz')]:
            sources = [mlm1(runner.root, ds, seed)[part] for seed in seeds]
            validate_command([], sources)
            inputs.extend(sources)
            for source in sources:
                _, paths = dino.image_rows(source, part, annotation, split, thermal)
                inputs.extend(paths)
            outputs = [directory/f's{seed}_{part}.npz' for seed in seeds]
            commands.append([sys.executable, '-B', runner.code/'tools/p4/r27/dino_extract.py',
                             '--model_dir', model, '--dataset', ds, '--root_dir', data, '--dev_split_file', split,
                             '--split', part, option, *sources, '--output', *outputs])
        units.append(shared.Unit(name, directory, sorted(set(inputs)), commands))
    return units


def verify_features(runner):
    from tools.p4.r27.dino_extract import archive_ids, load_features
    weights = set()
    for ds in DATASETS:
        for seed in (base.SEEDS[:1] if runner.smoke else base.SEEDS):
            for part in ('dev', 'train_ir'):
                path = feature(runner.out, ds, seed, part)
                source = mlm1(runner.root, ds, seed)[part]
                record = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                if record['dataset'] != ds or record['split'] != part:
                    raise ValueError('Feature dataset or split mismatch')
                weights.add(record['weight_sha256'])
                load_features(path, source, archive_ids(source, part), 'cls')
    if len(weights) != 1:
        raise ValueError('Inconsistent weight hashes')


def evaluate(runner):
    stage, out = runner.stage, runner.out
    if stage == 'PRE':
        pre(runner)
    elif stage == 'S0':
        regression(runner)
    elif stage == 'J':
        roots = [out/'f', out/'l']
        cmd = [sys.executable, '-B', runner.code/'tools/p4/r27/s0_judge.py', '--root', out,
               '--out', out/'reports/S0']
        if (out/'STATUS_DL').is_file() and (out/'STATUS_DL').read_text().strip() == 'COMPLETE':
            roots.append(out/'dl')
            cmd.append('--dl')
        runner.unit('J', out/'reports/S0', roots, [cmd])
    else:
        if stage == 'DL':
            verify_features(runner)
        if stage in VARIANTS:
            for ds in DATASETS:
                for seed in (base.SEEDS[:1] if runner.smoke else base.SEEDS):
                    s4_frontends(mlm1(runner.root, ds, seed))
        units = dino_plan(runner) if stage == 'D' else plan(runner, stage, runner.smoke)
        shared.run_units(runner, units)


def finish(out, label, commit, runner, error, par):
    if runner is not None:
        try:
            runner.guard()
        except Exception as changed:
            error = changed
    status = 'STOPPED' if error else 'COMPLETE'
    lines = ['R27 '+label, 'STATUS '+status, 'git_commit '+commit, 'error '+str(error or 'none')]
    if runner:
        records = {}
        for name, entry in sorted(runner.records.items()):
            records[name] = {k: entry['record'].get(k) for k in ('wall_seconds', 'peak_rss_bytes', 'status')}
            lines.append('UNIT '+json.dumps(dict(unit=name, **records[name])))
        lines.append('SUMMARY '+json.dumps(dict(events=runner.events, wall_seconds=time.perf_counter()-runner.started_clock,
            free_gb_start=runner.disk_start_gb, free_gb_end=shutil.disk_usage(runner.root).free/2**30)))
        if runner.smoke and not error:
            peaks = [r['peak_rss_bytes'] for r in records.values() if r['peak_rss_bytes'] is not None]
            estimate = dict(units=records, max_unit_rss_bytes=max(peaks, default=None),
                            parallel_rss_bytes=max(peaks)*par if peaks else None, par=par,
                            note='Serial smoke, child RSS from wait4 when available. Excludes driver and GPU memory.')
            if runner.stage in VARIANTS:
                times = {name.split('/')[1]: row['wall_seconds'] for name, row in records.items() if '/cameras/' not in name}
                estimate['scaled_seconds'] = 15 * (times['rgbt']*15 + times['rgbnt']*12) / par
            shared.save(runner.checks/(label+'_estimate.json'), estimate)
            lines.append('ESTIMATE '+json.dumps(estimate))
            print(lines[-1])
    (out/f'DIGEST27_{label}.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (out/f'STATUS_{label}').write_text(status+'\n', encoding='utf-8')
    print(label, status, error or '', flush=True)
    return int(error is not None)


def status(root):
    out = root/'p4_r27_out'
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
    launcher = Path(__file__).with_name('p4_r27.sh')
    if os.name != 'nt':
        if os.environ.get('R27_DETACH') == '1' and process.GATE not in os.environ:
            os.environ['R23_DETACH'] = '1'
        else:
            os.environ.pop('R23_DETACH', None)
        return process.dispatch(out, label, task, exclusive, launcher)
    # Local Windows rehearsal has no POSIX file descriptors or setsid.
    logs = out/'logs'
    logs.mkdir(exist_ok=True)
    pid, log = logs/(label+'.pid'), logs/(label+'.log')
    if os.environ.get('R27_CHILD') == '1':
        with shared.stage_lock(logs, label+'_child', 'local'):
            for _ in range(200):
                owner = process.read_pid(pid)
                if owner in (os.getpid(), os.getppid()):
                    break
                time.sleep(.025)
            else:
                raise RuntimeError('Missing PID claim')
            try:
                return process.run_claimed(task, pid, log, True)
            finally:
                # A Windows venv launcher can be the process owning the claim.
                if process.read_pid(pid) == owner:
                    pid.unlink(missing_ok=True)
    if os.environ.get('R27_DETACH') == '1':
        with exclusive(logs/f'.{label}.launch.lock'):
            if process.is_live(process.read_pid(pid)):
                raise RuntimeError('already running')
            pid.unlink(missing_ok=True)
            with log.open('ab') as stream:
                child = subprocess.Popen([sys.executable, '-B', *sys.argv], env=dict(os.environ, R27_CHILD='1'),
                    stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            process.claim(pid, child.pid)
        print(label, child.pid)
        return 0
    os.environ.pop('R23_DETACH', None)
    return process.dispatch(out, label, task, exclusive, launcher)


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
    out = root/'p4_r27_out'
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
