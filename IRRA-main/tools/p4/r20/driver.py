"""Development-only PRE, S0 and P0 execution with immutable inputs."""
from __future__ import annotations
import argparse
import ast
import collections
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from tools.p4.r19 import driver as shared

SEEDS = (101, 102, 103)
SPLITS = (2026, 2027, 2028, 2029, 2030)
ASSIGNS = (2026, 2027, 2028)
MIXES = 'M0 M4 M6c M1g M4c60 M9 M5e M5f M4id'.split()
BASE_METHODS = 'B* QE-DBA QE+M QE+Const'.split()
METHODS = ('B* QE-DBA QE+M QE+DQ QE+M~R1 QE+DQ~R1 QE+M~R2 QE+DQ~R2 '
           'QE+Const QE+EM QE+Orc QE+OrcE QE+OrcU QE+OrcA QE+M-wc QE+M-cc QE+DQ-wc QE+DQ-cc').split()
P1_METHODS = METHODS + 'QE+MX QE+DQX QE+MX~R1 QE+DQX~R1 QE+MX~R2 QE+DQX~R2'.split()
ASSOC_METHODS = 'QE+A QE+A~R1 QE+A~R2 QE+J QE+J~R1 QE+J~R2'.split()
R20_OPTIONS = ['--dq_gate', '--calib', '--curves2d', 'M', 'DQ', 'OrcU', '--curves1d', 'OrcE',
               '--lam_curve', '--topk_protect', '10', '--dev_ext_metrics', '--perq_dev',
               '--dump_items', '--dump_gate', '--loss_decomp']
FORBIDDEN_FLAGS = frozenset({'--test_npz', '--test_seed', '--fixed_selection',
                            '--assign_nested_from', '--max_per_id', '--allow_crossfit_test'})
FORBIDDEN_INPUTS = frozenset(
    [f'test_base_s{s}.npz' for s in SEEDS] +
    [f'r201_test_s{s}.npz' for s in SEEDS] +
    [f'r201_testnov_s{s}.npz' for s in SEEDS])
PROTECTED = ('p4_r15_out', 'p4_r17_out', 'p4_r18_out', 'p4_r19_out')
LARGE_LIMIT = 64 * 1024 * 1024


def forbid_input(path):
    name = str(path).replace('\\', '/').rsplit('/', 1)[-1].strip('\"\'').lower()
    if name in {x.lower() for x in FORBIDDEN_INPUTS} or (name.startswith('test') and name.endswith('.npz')):
        raise ValueError('Forbidden input: ' + str(path))


def validate_command(command, inputs=()):
    for path in inputs:
        forbid_input(path)
        directory=Path(path)
        if directory.is_dir():
            for nested in directory.rglob('*'):
                if nested.is_file():forbid_input(nested)
    values = list(map(str, command))
    for i, value in enumerate(values):
        for flag in FORBIDDEN_FLAGS:
            if re.search(re.escape(flag) + r'(?:=|\b)', value):
                raise ValueError('Forbidden parameter: ' + flag)
        forbid_input(value)
        if value.startswith('--') and '=' in value:
            option,argument=value.split('=',1)
            forbid_input(argument)
            if option in ('--base','--adapter'):forbid_input(argument+'.npz')
        if i and values[i-1] in ('--base', '--adapter'):
            forbid_input(value + '.npz')
    return values


def default_spec(root):
    root = Path(root)
    result = {'seeds': list(SEEDS), 'split_seeds': list(SPLITS), 'assign_seeds': list(ASSIGNS),
              'grid': 'v3', 'datasets': {'rgbt': {}, 'rgbnt': {}}}
    for seed in SEEDS:
        result['datasets']['rgbt'][str(seed)] = {
            'dev': str(root / ('p4_r15_out/feats' if seed == 103 else 'r13_inputs') / f'base_ref_s{seed}.npz'),
            'train_ir': str(root / ('p4_r15_out/train_ir' if seed == 103 else 'p4_r13_out/train_ir') / f'base_ref_s{seed}_train_ir.npz')}
        result['datasets']['rgbnt'][str(seed)] = {
            'dev': str(root / f'p4_r18_out/feats/r201_dev_s{seed}.npz'),
            'train_ir': str(root / f'p4_r18_out/train_ir/r201_s{seed}_train_ir.npz'),
            'cams': str(root / f'p4_r18_out/feats/cams_s{seed}.npz')}
    return result


def specification_inputs(spec, cameras=True):
    paths = []
    for dataset in ('rgbt', 'rgbnt'):
        for seed in spec['seeds']:
            cfg = spec['datasets'][dataset][str(seed)]
            paths.extend(cfg[key] for key in ('dev', 'train_ir'))
            if dataset == 'rgbnt' and cameras:
                paths.append(cfg['cams'])
    for path in paths:
        forbid_input(path)
    return sorted(set(map(str, paths)))


def protected_snapshot(root, large_limit=LARGE_LIMIT, *, directories=PROTECTED):
    result = {}
    for name in directories:
        directory = Path(root) / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():
                raise ValueError('Symlink in protected directory: ' + str(path))
            if not path.is_file():
                continue
            stat = path.stat()
            row = {'bytes': stat.st_size}
            if name == 'p4_r19_out' and stat.st_size > large_limit:
                row.update(mtime_ns=stat.st_mtime_ns, mode='size_mtime')
            else:
                row.update(sha256=shared.sha256(path), mode='sha256')
            result[str(shared.resolved_path(path))] = row
    return result


def source_paths(code=CODE):
    code = Path(code)
    paths = set(shared.calculation_paths(code))
    paths.add('IRRA-main/tools/p4/r19/driver.py')
    paths.update('IRRA-main/tools/p4/r20/' + name for name in
                 ('calib.py', 'driver.py', 'r20_judge.py', '__init__.py'))
    paths.add('IRRA-main/tools/p4/r20/p4_r20.sh')
    paths.add('IRRA-main/tools/p4/transfer/r20_dq.py')
    return sorted(paths)


def require_s0(out, code=CODE):
    out = Path(out)
    status = out/'STATUS_S0'
    if not status.is_file() or status.read_text(encoding='utf-8').strip() != 'COMPLETE':
        raise ValueError('P0 requires STATUS_S0=COMPLETE')
    path = out/'DIGEST20_S0.txt'
    if not path.is_file():
        raise ValueError('P0 requires DIGEST20_S0.txt')
    commits = re.findall(r'^git_commit ([0-9a-f]{40})$', path.read_text(encoding='utf-8'), re.M)
    if len(commits) != 1:
        raise ValueError('S0 digest must contain one full git_commit')
    for refs in ((commits[0], 'HEAD'), ('HEAD',)):
        check = subprocess.run(['git', 'diff', '--quiet', *refs, '--', *source_paths(code)],
                               cwd=Path(code).parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if check.returncode:
            raise ValueError('P0 evaluation paths differ from S0 commit: ' + check.stderr.decode('utf-8', errors='replace'))


def require_a0(out, commit):
    out = Path(out)
    report = out/'reports/A0/a0_report.json'
    if not report.is_file():
        raise ValueError('A1 requires reports/A0/a0_report.json')
    decision = json.loads(report.read_text(encoding='utf-8')).get('decision', {})
    if decision.get('code') != 'proceed_A1':
        raise ValueError('A1 requires A0 decision.code=proceed_A1; got ' + str(decision.get('code')))
    digest = out/'DIGEST20_A0.txt'
    if not digest.is_file():
        raise ValueError('A1 requires DIGEST20_A0.txt')
    commits = re.findall(r'^git_commit ([0-9a-f]{40})$', digest.read_text(encoding='utf-8'), re.M)
    if commits != [commit]:
        raise ValueError('A0 git_commit does not equal HEAD')
    status = out/'STATUS_A0'
    if not status.is_file() or status.read_text(encoding='utf-8').strip() != 'COMPLETE':
        raise ValueError('A1 requires STATUS_A0=COMPLETE')


def dev_arrays(path):
    import numpy as np
    forbid_input(path)
    with np.load(path, allow_pickle=False) as data:
        qraw = np.asarray(data['clean/query_raw_pids']).copy()
        tp = np.asarray(data['clean/txt_pids'])
        gp = np.asarray(data['clean/img_pids'])
        if tp.shape != qraw.shape:
            raise ValueError('Development query PID shape mismatch')
        mapping = {}
        for pid, raw in zip(tp.tolist(), qraw.tolist()):
            if int(pid) in mapping and mapping[int(pid)] != int(raw):
                raise ValueError('One development PID maps to multiple raw IDs')
            mapping[int(pid)] = int(raw)
        item_raw = np.array([mapping[int(pid)] for pid in gp], dtype=np.int64)
    return qraw, item_raw


def fold_assignments(qraw, seed, folds=2, source=None):
    """Execute the inherited fold function with its explicit identity inputs."""
    import numpy as np
    source = Path(source or CODE/'tools/p4/transfer/r20_dq.py')
    node = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                if isinstance(n, ast.FunctionDef) and n.name == 'split_folds')
    scope = {'np': np, 'uq': np.unique(qraw), 'args': SimpleNamespace(folds=folds)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
    return scope['split_folds'](seed)


def read_dev_cams(cams_path, dev_path):
    import numpy as np
    forbid_input(cams_path)
    _, raw = dev_arrays(dev_path)
    with np.load(cams_path, allow_pickle=False) as data:
        cams = np.asarray(data['dev_cams']).copy()
    if cams.shape != raw.shape:
        raise ValueError('dev_cams length does not match development gallery')
    return cams, raw


def derive_dev_cams(source, dev, output):
    import numpy as np
    cams, _ = read_dev_cams(source, dev)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, dev_cams=cams, test_cams=np.empty(0, dtype=cams.dtype))
    return {'source': str(source), 'source_sha256': shared.sha256(source),
            'dev': str(dev), 'dev_sha256': shared.sha256(dev), 'items': len(cams)}


def cam_statistics(cams_path, dev_path, splits=SPLITS, source=None):
    import numpy as np
    cams, raw = read_dev_cams(cams_path, dev_path)
    qraw, _ = dev_arrays(dev_path)
    def both(ids, mask):
        return sum({'cam1', 'cam2'} <= {str(x) for x in cams[mask & (raw == pid)]} for pid in ids)
    counts = []
    for split in splits:
        mapping = fold_assignments(qraw, split, source=source)
        for fold in range(2):
            mask = np.array([mapping[int(pid)] != fold for pid in raw])
            ids = np.unique(raw[mask])
            counts.append({'split': int(split), 'fold': fold, 'identities': len(ids),
                           'n_bothcam_ids': both(ids, mask)})
    return {'items': len(raw), 'identities': len(np.unique(raw)),
            'n_bothcam_ids': both(np.unique(raw), np.ones(len(raw), bool)),
            'camera_counts': dict(collections.Counter(map(str, cams))), 'evaluation_folds': counts}


class Runner(shared.Runner):
    def __init__(self, root, code=CODE, par=1, min_free_gb=10, stage='S0', synthetic=False):
        self.root, self.code = shared.resolved_path(root), shared.resolved_path(code)
        self.out = self.root/'p4_r20_out'
        self.stage, self.par = stage, 1 if stage in ('PRE', 'S0') else par
        if isinstance(par, bool) or not isinstance(par, int) or par < 1:
            raise ValueError('par must be a positive integer')
        if not math.isfinite(min_free_gb) or min_free_gb < 0:
            raise ValueError('min_free_gb must be finite and nonnegative')
        self.min_free_gb, self.synthetic = min_free_gb, synthetic
        self.started_at, self.started_clock = shared.now_iso(), time.perf_counter()
        self.guard_lock, self.dispatch_lock, self.event_lock = threading.RLock(), threading.RLock(), threading.RLock()
        self.stop_event, self.first_error = threading.Event(), None
        self.events, self.records = [], {}
        self.disk_start_gb = self.check_disk()
        self.checks = self.out/'checks'
        self.checks.mkdir(parents=True, exist_ok=True)
        self.before = protected_snapshot(self.root)
        shared.protected_baseline(self.checks/'protected.json', self.before)
        if stage == 'P1':
            self.p0_before = self.snapshot_p0()
            shared.save(self.checks/'p1_protected_p0.json', {'snapshot': self.p0_before})
        if stage in ('A0', 'A1'):
            self.assoc_before = self.snapshot_assoc_outputs()
            shared.save(self.checks/(stage.lower()+'_protected_p0_p1.json'), {'snapshot': self.assoc_before})
        self.env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
                        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.env['PYTHONPATH'] = os.pathsep.join([str(self.code/'tests/p4'), str(self.code), self.env.get('PYTHONPATH', '')])
        paths = [self.code.parent/p for p in source_paths(self.code)]
        paths += [self.code/'tools/p4/r20/README_r20.md'] if (self.code/'tools/p4/r20/README_r20.md').is_file() else []
        self.code_hashes = shared.files_of(paths)
        self.commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=self.code, text=True).strip()
        for relative, expected in shared.FROZEN.items():
            if shared.sha256(self.code/relative) != expected:
                raise ValueError('Frozen source SHA256 mismatch: ' + relative)

    def snapshot_p0(self):
        return protected_snapshot(self.out, directories=('p0',)) if (self.out/'p0').exists() else None

    def snapshot_assoc_outputs(self):
        return {name: protected_snapshot(self.out, directories=(name,)) if (self.out/name).exists() else None
                for name in ('p0', 'p1')}

    def guard(self):
        with self.guard_lock:
            current = protected_snapshot(self.root)
            if current != self.before:
                shared.save(self.checks/'protected_changed.json', current)
                raise ValueError('Protected output changed; stopping')
            if self.stage == 'P1':
                p0_current = self.snapshot_p0()
                if p0_current != self.p0_before:
                    shared.save(self.checks/'p1_protected_p0_changed.json', {'snapshot': p0_current})
                    raise ValueError('Protected P0 output changed; stopping')
            if self.stage in ('A0', 'A1'):
                snapshot = self.snapshot_assoc_outputs()
                if snapshot != self.assoc_before:
                    shared.save(self.checks/(self.stage.lower()+'_protected_p0_p1_changed.json'), {'snapshot': snapshot})
                    raise ValueError('Protected P0/P1 output changed; stopping')
            print('[R20_GUARD] unchanged', len(current), flush=True)

    def unit(self, name, directory, inputs, commands, parameters=None):
        try:
            validate_inputs = inputs() if callable(inputs) else inputs
            for command in commands:
                validate_command(command, validate_inputs)
            return super().unit(name, directory, validate_inputs, commands, parameters)
        except BaseException as exc:
            self.fail(exc)
            raise

    def finish(self, stage, status, error=None):
        try:
            self.guard()
        except BaseException as exc:
            status, error = 'STOPPED', exc
        destination = self.checks if stage == 'PRE' else self.out
        (destination/('STATUS_'+stage)).write_text(status+'\n', encoding='utf-8', newline='\n')
        rss = [(r['record'].get('peak_rss_bytes'), n) for n, r in self.records.items()
               if r['record'].get('peak_rss_bytes') is not None]
        maximum = max(rss) if rss else (None, None)
        summary = dict(unit_count=len(self.events), wall_seconds=time.perf_counter()-self.started_clock,
                       peak_rss_bytes=maximum[0], peak_rss_unit=maximum[1],
                       free_gb_start=self.disk_start_gb, free_gb_end=shutil.disk_usage(self.root).free/(1024**3),
                       started_at=self.started_at, finished_at=shared.now_iso())
        lines = ['R20 '+stage, 'STATUS '+status, 'git_commit '+self.commit,
                 'error '+(str(error) if error else 'none'),
                 'events '+json.dumps(sorted(self.events, key=lambda x:x['unit']), ensure_ascii=False)]
        if stage == 'S0':
            lines.append('Mode parity on synthetic held-out archives is checked locally only; no held-out archive read by this stage.')
        for name, entry in sorted(self.records.items()):
            row = dict(unit=name, **{k:entry['record'].get(k) for k in ('wall_seconds', 'peak_rss_bytes', 'status')})
            lines.append('UNIT '+json.dumps(row, ensure_ascii=False, sort_keys=True))
        if stage in ('P0', 'P1', 'A0', 'A1'):
            report_dir=self.out/'reports'/(stage+'_smoke' if getattr(self,'smoke',False) else stage)
            for path in sorted(report_dir.glob('summary.md')):
                lines += ['REPORT '+str(path.relative_to(self.out)), path.read_text(encoding='utf-8')]
        if hasattr(self,'estimate'):
            lines.append(stage+'_ESTIMATE '+json.dumps(self.estimate,ensure_ascii=False,sort_keys=True))
        lines.append('SUMMARY '+json.dumps(summary, ensure_ascii=False, sort_keys=True))
        (destination/('DIGEST20_'+stage+'.txt')).write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
        print('R20_SUMMARY', json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
        if error is not None:
            raise error


def compile_sources(sources):
    results = []
    for name, source in sources:
        try:
            compile(source, name, 'exec', dont_inherit=True)
        except SyntaxError as exc:
            results.append({'file': name, 'ok': False, 'line': exc.lineno, 'message': exc.msg})
        else:
            results.append({'file': name, 'ok': True})
    return results


def pre(runner, spec):
    python_paths = sorted((runner.code/'tools/p4/r20').glob('*.py'))
    python_paths.append(runner.code/'tools/p4/transfer/r20_dq.py')
    sources = [(path.relative_to(runner.code).as_posix(), path.read_text(encoding='utf-8-sig'))
               for path in python_paths]
    syntax = {'python_version': sys.version, 'syntax_check': compile_sources(sources)}
    shared.save(runner.checks/'pre.json', {'git_commit': runner.commit, **syntax})
    print('PRE_SYNTAX', json.dumps(syntax, ensure_ascii=False), flush=True)
    failures = [result for result in syntax['syntax_check'] if not result['ok']]
    if failures:
        details = '; '.join(f"{row['file']}:{row['line']}: {row['message']}" for row in failures)
        raise SyntaxError(details)
    paths = specification_inputs(spec)
    rows = []
    for path in paths:
        p = Path(path)
        rows.append({'path': path, 'exists': p.is_file(), 'bytes': p.stat().st_size if p.is_file() else None,
                     'sha256': shared.sha256(p) if p.is_file() else None})
    shared.save(runner.checks/'inputs.json', {'inputs': rows})
    if any(not x['exists'] for x in rows):
        raise FileNotFoundError('Missing development input: '+', '.join(x['path'] for x in rows if not x['exists']))
    stats = {}
    for seed in spec['seeds']:
        cfg = spec['datasets']['rgbnt'][str(seed)]
        stats[str(seed)] = cam_statistics(cfg['cams'], cfg['dev'], source=runner.code/'tools/p4/transfer/r20_dq.py')
    def text(path):
        p = Path(path)
        return p.read_text(encoding='utf-8').strip() if p.is_file() else 'unavailable'
    shared.save(runner.checks/'pre.json', {'git_commit': runner.commit, 'cpu_count': os.cpu_count(),
        'free_gb': shutil.disk_usage(runner.root).free/(1024**3),
        'memory_max': text('/sys/fs/cgroup/memory.max'), 'memory_current': text('/sys/fs/cgroup/memory.current'),
        'rgbnt_development_cameras': stats, 'forbidden_inputs': sorted(FORBIDDEN_INPUTS), **syntax})
    print('PRE_INPUTS_OK',len(rows),flush=True)


def eval_command(runner, cfg, dataset, seed, split, directory, *, baseline=False, expanded=True,
                 mixes=None, assigns=None, cams=None, tag=None, grid='v3', gate_x=False,
                 assoc=False, diag_only=False):
    script = runner.code/'tools/p4/transfer'/('r19_variants.py' if baseline else 'r20_dq.py')
    command = [sys.executable, '-B']
    if dataset == 'rgbnt':
        command += [runner.code/'tools/p4/r18/run_frozen.py', '--expect_sha', shared.sha256(script),
                    '--log', directory/'degenerate_fits.json', '--']
    command += [script, '--b12', '.', '--feats', Path(cfg['dev']).parent, '--base', Path(cfg['dev']).stem,
        '--adapter', Path(cfg['dev']).stem, '--assign', 'none', '--out', directory, '--tag', tag or f'{dataset}_s{seed}_split{split}',
        '--folds', '2', '--split_seeds', str(split), '--assign_seeds', *map(str, assigns or ASSIGNS),
        '--mixes', *(mixes or MIXES), '--methods',
        *((P1_METHODS if gate_x else METHODS) + (ASSOC_METHODS if assoc else []) if expanded else BASE_METHODS),
        '--grid_preset', grid, '--select_rule', 'constrained', '--r_max', '0.999999', '--tie_break', 'bstar',
        '--link_map', 'train_lda', '--train_ir_npz', cfg['train_ir'], '--skip_joint']
    inputs = [cfg['dev'], cfg['train_ir']]
    if expanded:
        options = R20_OPTIONS.copy()
        if gate_x:
            curves_end = options.index('--curves1d')
            options[curves_end:curves_end] = ['MX', 'DQX']
            options.append('--gate_x')
        if assoc:
            curves_end = options.index('--curves1d')
            options[curves_end:curves_end] = ['A', 'J']
        command += options
    if assoc:
        command += ['--assoc_learn', '--assoc_jacc']
    if diag_only:
        command += ['--assoc_diag_only', '--dump_gate']
    if cams is not None:
        command += ['--item_cams', cams]
        inputs.append(cams)
        if expanded:
            command += ['--cam_homophily']
    validate_command(command, inputs)
    return command, inputs


def camera_unit(runner, cfg, seed, prefix):
    directory = runner.out/prefix/'cameras'/f's{seed}'
    target = directory/'dev_only.npz'
    command = [sys.executable,'-B',Path(__file__).resolve(),'dev-cams','--source',cfg['cams'],
               '--dev',cfg['dev'],'--output',target]
    return shared.Unit(f'{prefix}/cameras/s{seed}', directory, [cfg['cams'],cfg['dev']], [command],
                       {'source_sha256':shared.sha256(cfg['cams']), 'dev_only':True}), target


def compare_outputs(first, second, tag, *, expanded=False):
    first, second = Path(first), Path(second)
    if not expanded:
        for suffix in ('cells.csv', 'diag_cells.csv', 'selection.json', 'summary.csv'):
            a,b=first/f'r12_{tag}_{suffix}', second/f'r12_{tag}_{suffix}'
            if a.read_bytes()!=b.read_bytes():
                raise ValueError('S0 byte parity mismatch: '+suffix)
        return {'byte_equal':True,'files':4}
    def rows(path, suffix):
        with (path/f'r12_{tag}_{suffix}').open(encoding='utf-8',newline='') as stream:
            result={}
            for row in csv.DictReader(stream):
                if row['method'] not in BASE_METHODS or row['mixture'] not in ('M4','M4id'):
                    continue
                key=tuple((k,row[k]) for k in ('split','fold','evalset','mixture','aseed','method') if k in row)
                if key in result:raise ValueError('Duplicate S0 row')
                result[key]=row
            return result
    for suffix in ('cells.csv','diag_cells.csv'):
        a,b=rows(first,suffix),rows(second,suffix)
        if set(a)!=set(b):raise ValueError('S0 original row keys changed')
        for key in a:
            if any(a[key][field]!=b[key].get(field) for field in a[key]):
                raise ValueError('S0 original row values changed: '+str(key))
    expected = set(P1_METHODS + ASSOC_METHODS)
    expected.update(name+'|top10' for name in ('QE+M','QE+DQ','QE+Const'))
    lambdas = [i/10 for i in range(1,11)]
    expected.update(f'QE+{signal}@{lam:g},{eta:g}' for signal in ('M','DQ','OrcU','MX','DQX','A','J')
                    for lam in lambdas for eta in (.5,.75,1.,1.5,2.))
    expected.update(f'QE+OrcE@{lam:g}' for lam in lambdas)
    expected.update(f'QE+M@{i/10:g}' for i in range(11))
    groups = collections.defaultdict(set)
    with (second/f'r12_{tag}_cells.csv').open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            key=tuple(row[name] for name in ('split','fold','evalset','mixture','aseed'))
            if row['method'] in groups[key]:
                raise ValueError('Duplicate S0 expanded method: '+str(key))
            groups[key].add(row['method'])
    if not groups:
        raise ValueError('S0 expanded cells are empty')
    with (first/f'r12_{tag}_cells.csv').open(encoding='utf-8',newline='') as stream:
        coordinates={(r['split'],r['fold'],r['evalset'],r['aseed']) for r in csv.DictReader(stream)}
    mixes=('M4','M4id','Mcam1','Mcam2') if tag.startswith('rgbnt') else ('M4','M4id')
    required_groups={(split,fold,evalset,mix,aseed) for split,fold,evalset,aseed in coordinates for mix in mixes}
    if set(groups)!=required_groups:
        raise ValueError('S0 expanded evaluation groups changed: '+str(sorted(required_groups-set(groups))))
    for key, methods in sorted(groups.items()):
        missing=expected-methods
        if missing:
            raise ValueError('S0 new methods are missing in '+str(key)+': '+', '.join(sorted(missing)))
    return {'original_rows_equal':True,'new_methods_present':True}


def s0(runner,spec):
    for dataset in ('rgbt','rgbnt'):
        cfg=spec['datasets'][dataset]['101'];tag=dataset+'_s0'
        cams=None
        if dataset=='rgbnt':
            unit,cams=camera_unit(runner,cfg,101,'s0')
            runner.unit(unit.name,unit.directory,unit.inputs,unit.commands,unit.parameters)
        locations=[]
        for name,baseline,expanded in [('reference',True,False),('plain',False,False),('expanded',False,True)]:
            directory=runner.out/'s0'/dataset/name
            mixes=['M4','M4id']+(['Mcam1','Mcam2'] if expanded and dataset=='rgbnt' else [])
            command,inputs=eval_command(runner,cfg,dataset,101,2026,directory,baseline=baseline,
                expanded=expanded,mixes=mixes,assigns=[2026],cams=cams if expanded else None,
                tag=tag,grid=spec.get('grid','v3'),gate_x=expanded,assoc=expanded)
            runner.unit('S0/'+dataset+'/'+name,directory,inputs,[command],
                        {'dataset':dataset,'train_seed':101,'split_seed':2026,'expanded':expanded})
            locations.append(directory)
        checkdir=runner.out/'s0'/dataset/'parity'
        commands=[]
        for a,b,expanded in [(locations[0],locations[1],False),(locations[1],locations[2],True)]:
            command=[sys.executable,'-B',Path(__file__).resolve(),'compare','--first',a,'--second',b,'--tag',tag]
            if expanded:command+=['--expanded']
            commands.append(command)
        runner.unit('S0/'+dataset+'/parity',checkdir,[*locations],commands)


def plan_development(runner,spec,smoke=False,stage='P0'):
    units=[];prefix=stage.lower()+('_smoke' if smoke else '')
    seeds=[101] if smoke else spec['seeds']
    splits=[2026] if smoke else spec['split_seeds']
    for dataset in ('rgbt','rgbnt'):
        for seed in seeds:
            cfg=spec['datasets'][dataset][str(seed)];cams=None;dependency=()
            if dataset=='rgbnt' and stage != 'A0':
                cam,cams=camera_unit(runner,cfg,seed,prefix)
                units.append(cam);dependency=(cam.name,)
            for split in splits:
                directory=runner.out/prefix/dataset/f's{seed}_split{split}'
                mixes=(['M4','M4id']+(['Mcam1'] if dataset=='rgbnt' else [])) if smoke else MIXES+(['Mcam1','Mcam2'] if dataset=='rgbnt' and stage != 'A0' else [])
                command,inputs=eval_command(runner,cfg,dataset,seed,split,directory,mixes=mixes,
                    assigns=[2026] if smoke else spec['assign_seeds'],cams=cams,grid=spec.get('grid','v3'),
                    gate_x=stage=='P1', assoc=stage in ('A0','A1'),
                    expanded=stage != 'A0', diag_only=stage == 'A0')
                units.append(shared.Unit(f'{prefix}/{dataset}/s{seed}_split{split}',directory,inputs,[command],
                    {'dataset':dataset,'train_seed':seed,'split_seed':split,'smoke':smoke},dependency))
    return units


def run_development(runner,spec,smoke=False,stage='P0'):
    p0_root = runner.out/'p0'
    if stage in ('P1', 'A0', 'A1') and not smoke and not p0_root.is_dir():
        raise FileNotFoundError(p0_root)
    units=plan_development(runner,spec,smoke,stage)
    oldpar=runner.par
    if smoke:runner.par=1
    try:shared.run_units(runner,units)
    finally:runner.par=oldpar
    report_name=stage+('_smoke' if smoke else '')
    prefix=report_name.lower()
    directory=runner.out/'reports'/report_name
    command=[sys.executable,'-B',runner.code/'tools/p4/r20/r20_judge.py',stage.lower(),
             '--root',runner.out/prefix,'--out',directory]
    inputs = [runner.out/prefix]
    if smoke:command+=['--smoke']
    elif stage in ('P1', 'A0', 'A1'):
        command += ['--p0_root', p0_root]
        inputs.append(p0_root)
    runner.unit('judge_'+report_name,directory,inputs,[command],{'smoke':smoke})
    if smoke:
        records=[v['record'] for k,v in runner.records.items() if k.startswith(prefix+'/') and '/cameras/' not in k]
        walls=[r['wall_seconds'] for r in records];peaks=[r['peak_rss_bytes'] for r in records if r['peak_rss_bytes'] is not None]
        by_dataset={dataset:runner.records[f'{prefix}/{dataset}/s101_split2026']['record']['wall_seconds']
                    for dataset in ('rgbt','rgbnt')}
        factors={'rgbt':len(MIXES)*len(ASSIGNS)/2,'rgbnt':(len(MIXES)+2)*len(ASSIGNS)/3}
        scaled=sum(by_dataset[d]*factors[d]*15 for d in by_dataset)
        estimate={'basis':'two serial smoke units; unscaled extrapolation plus evaluation-cell-scaled extrapolation; fixed fitting and I/O costs prevent a precise forecast',
            'full_units':30,'smoke_seconds_by_dataset':by_dataset,'evaluation_cell_factors':factors,
            'unscaled_serial_seconds':sum(walls)/len(walls)*30 if walls else None,
            'cell_scaled_serial_seconds':scaled,'cell_scaled_wall_seconds_at_par':scaled/runner.par,
            'max_unit_rss_bytes':max(peaks) if peaks else None,
            'parallel_rss_bytes':max(peaks)*runner.par if peaks else None,'par':runner.par,
            'rss_note':'child-process RSS only; Windows without wait4 reports null; excludes driver overhead'}
        runner.estimate=estimate
        shared.save(runner.checks/(stage+'_smoke_estimate.json'),estimate)
        print(stage+'_ESTIMATE',json.dumps(estimate,sort_keys=True),flush=True)
        for path in sorted((runner.out/prefix).rglob('r20_*_gate.json')):
            value=json.loads(path.read_text(encoding='utf-8'))
            rows=value if isinstance(value,list) else value.get('fits',value.get('records',[value]))
            for row in rows:
                timing={k:v for k,v in row.items() if 'second' in k or 'timing' in k or k in ('split','fold')}
                print(stage+'_FIT_TIMES',str(path),json.dumps(timing,sort_keys=True),flush=True)


def main(argv=None):
    args=sys.argv[1:] if argv is None else list(argv)
    if args and args[0]=='dev-cams':
        ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--dev',required=True);ap.add_argument('--output',required=True)
        a=ap.parse_args(args[1:]);print(json.dumps(derive_dev_cams(a.source,a.dev,a.output),ensure_ascii=False));return 0
    if args and args[0]=='compare':
        ap=argparse.ArgumentParser();ap.add_argument('--first',required=True);ap.add_argument('--second',required=True);ap.add_argument('--tag',required=True);ap.add_argument('--expanded',action='store_true')
        a=ap.parse_args(args[1:]);print(json.dumps(compare_outputs(a.first,a.second,a.tag,expanded=a.expanded)));return 0
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['PRE','S0','P0','P1','A0','A1'],required=True)
    ap.add_argument('--root',default='/root/autodl-tmp');ap.add_argument('--repo');ap.add_argument('--spec')
    ap.add_argument('--synthetic',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--par',type=shared.positive_integer,default=1);ap.add_argument('--min_free_gb',type=shared.minimum_free,default=10)
    a=ap.parse_args(args)
    code=Path(a.repo).resolve()/'IRRA-main' if a.repo else CODE
    root=Path(a.root).resolve();out=root/'p4_r20_out';checks=out/'checks'
    checks.mkdir(parents=True,exist_ok=True)
    destination=checks if a.stage=='PRE' else out
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,text=True).strip()
    with shared.stage_lock(destination,a.stage,commit):
        runner=None;error=None
        (destination/('STATUS_'+a.stage)).write_text('RUNNING\n',encoding='utf-8',newline='\n')
        try:
            if a.smoke and a.stage not in ('P0','P1','A1'):raise ValueError('Smoke is only defined for P0, P1 and A1')
            if a.spec and not a.synthetic:raise ValueError('A local specification requires --synthetic')
            if a.stage in ('P0','P1','A0','A1'):require_s0(out,code)
            if a.stage == 'A1':require_a0(out,commit)
            runner=Runner(root,code,a.par,a.min_free_gb,a.stage,a.synthetic)
            runner.smoke=a.smoke
            spec=json.loads(Path(a.spec).read_text(encoding='utf-8')) if a.spec else default_spec(root)
            specification_inputs(spec, cameras=a.stage != 'A0')
            if a.stage=='PRE':pre(runner,spec)
            elif a.stage=='S0':s0(runner,spec)
            else:run_development(runner,spec,a.smoke,a.stage)
        except BaseException as exc:
            error=exc
        finally:
            if runner is not None:
                try:runner.finish(a.stage,'COMPLETE' if error is None else 'STOPPED',error)
                except BaseException as exc:error=exc
            else:
                (destination/('STATUS_'+a.stage)).write_text('STOPPED\n',encoding='utf-8',newline='\n')
                (destination/('DIGEST20_'+a.stage+'.txt')).write_text('R20 '+a.stage+'\nSTATUS STOPPED\ngit_commit '+commit+'\nerror '+str(error)+'\n',encoding='utf-8',newline='\n')
        if error is not None:
            print(type(error).__name__+': '+str(error),file=sys.stderr,flush=True)
            return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
