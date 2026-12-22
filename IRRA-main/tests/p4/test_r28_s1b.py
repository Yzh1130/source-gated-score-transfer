from pathlib import Path
import sys

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
import json
import pickle
from types import SimpleNamespace
from tools.p4.r27 import driver as old, dino_extract as d
from test_r27_s0 import make_fixture, run


def test_equal_sources(tmp_path):
    cfg = json.loads(make_fixture(tmp_path/'inputs').read_text())['datasets']['rgbt']['101']
    cfg['selections'] = []
    dev, train = Path(cfg['dev']), Path(cfg['train_ir'])
    arrays, flags = {}, []
    meta = dict(train_sha256=d.sha256(train), dev_sha256=d.sha256(dev))
    for part, path in [('dev', dev), ('train', train)]:
        with np.load(path) as z:
            x = z['clean/f_ir' if part == 'dev' else 'f_ir'].astype(np.float32)
            ids = d.dev_arrays(path)[1] if part == 'dev' else z['raw_pids']
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            arrays[part+'/raw_pids'] = ids
            if part == 'dev':
                meta['states'] = [k[:-5] for k in z.files if k.endswith('/f_ir')]
                arrays.update({s+'/f_ir': x for s in meta['states']})
            else:
                arrays['train/f_ir'] = x
            target = tmp_path/(part+'.npz')
            info = dict(source_sha256=d.sha256(path), weight_file='mock', weight_sha256='abc')
            np.savez(target, cls=x, gem=x, raw_pids=ids, indices=np.arange(len(ids)),
                     preprocess=json.dumps(d.PREPROCESS), **info)
            target.with_suffix('.json').write_text(json.dumps(dict(**info, count=len(ids),
                preprocess=d.PREPROCESS, npz_sha256=d.sha256(target))))
            flags += ['--dino_'+part, target]
    b1 = tmp_path/'b1.npz'
    np.savez(b1, **arrays, provenance=json.dumps(meta))
    for name, extra in [('ref', []), ('plain', []), ('L3cls', flags), ('L4', ['--b1_npz', b1])]:
        out = tmp_path/name
        out.mkdir()
        cmd, _ = old.command_for(SimpleNamespace(code=CODE), cfg, 'rgbt', 101, 2026, out,
                                ['M4', 'M4id'], [2026], None, grid='dev')
        if name != 'ref':
            cmd[2] = CODE/'tools/p4/transfer/r28_s1b.py'
        run([c for c in cmd if c not in ('--b2a', '--frontend_grid_s0')] +
            (['--link_variant', name]+extra if extra else []))
        if name in ('plain', 'L3cls', 'L4'):
            a0 = tmp_path/(name+'_a0')
            a0.mkdir()
            cmd, _ = old.command_for(SimpleNamespace(code=CODE), cfg, 'rgbt', 101, 2026, a0,
                                    ['M4', 'M4id'], [2026], None, grid='dev', assoc=True)
            cmd[2] = CODE/'tools/p4/transfer/r28_s1b.py'
            run(cmd + (['--link_variant', name]+extra if extra else []))
    tag = 'rgbt_s101_split2026'
    from tools.p4.r28 import s1b_judge as judge
    for version in ('plain', 'L4'):
        unit = tmp_path/'e/rgbt/s101_split2026'/('base' if version == 'plain' else version)
        unit.mkdir(parents=True)
        import shutil
        shutil.copytree(tmp_path/version, unit/'eval')
        shutil.copytree(tmp_path/(version+'_a0'), unit/'a0')
    for key in ('L3cls', 'L4'):
        with np.load(tmp_path/(key+'_a0')/f'r20_{tag}_assoc_items.npz') as z:
            if key == 'L3cls':
                origin = dict(z)
            else:
                for k in z.files:
                    np.testing.assert_array_equal(z[k], origin[k])
    for recipe in (None, 'L4'):
        judge.load(tmp_path/'e', 'rgbt', 101, recipe, True)
    for left, right in [('ref', 'plain'), ('L3cls', 'L4')]:
        for suffix in ('cells.csv', 'selection.json', 'diag_cells.csv', 'summary.csv'):
            def content(v):
                return (tmp_path/v/f'r12_{tag}_{suffix}').read_bytes().replace(b'-L3cls', b'-L4')
            assert content(left) == content(right)
        def queries(v):
            with (tmp_path/v/f'r20_{tag}_perq_dev.pkl').open('rb') as file:
                return {(*k[:-1], k[-1].replace('-L3cls', '-L4')): pickle.dumps(x)
                        for k, x in pickle.load(file)['records'].items()}
        assert queries(left) == queries(right)
