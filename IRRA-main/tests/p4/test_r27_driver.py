"""Boundaries and resumability with no external jobs."""
from pathlib import Path
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from tools.p4.r27 import driver as d


def create(root):
    for name in d.PROTECTED:
        (root/name).mkdir()
        (root/name/'marker').write_text('fixed')
    return d.Runner(root, 'F', 1, 0)


def test_requires(tmp_path):
    for stage in ('F', 'L', 'DL', 'J'):
        with pytest.raises(ValueError):
            d.require(tmp_path, stage)
    for stage in ('S0', 'D', 'F', 'L'):
        (tmp_path/('STATUS_'+stage)).write_text('COMPLETE\n')
    for stage in ('F', 'L', 'DL', 'J'):
        d.require(tmp_path, stage)


def test_forbidden_and_guard(tmp_path):
    for flag in d.FORBIDDEN_FLAGS:
        with pytest.raises(ValueError):
            d.validate_command(['python', flag+'=x'])
    for name in d.FORBIDDEN_INPUTS:
        with pytest.raises(ValueError):
            d.validate_command(['--base', Path(name).stem])
        with pytest.raises(ValueError):
            d.validate_command(['--input='+name])
    r = create(tmp_path)
    (tmp_path/'p4_r26_out/marker').write_text('different')
    with pytest.raises(ValueError, match='Protected'):
        r.unit('never', r.out/'never', [], [['missing']])
    assert r.stop_event.is_set()
    assert not (r.out/'never').exists()


def test_manifest(tmp_path):
    r = create(tmp_path)
    cmd = [sys.executable, '-c', 'print(27)']
    for n in [1, 1, 2]:
        r.unit('example', r.out/'example', [], [cmd], dict(n=n))
    assert r.events[1]['status'] == 'reused'
    assert len(list((r.out/'_stale').glob('*/manifest.json'))) == 1
    with pytest.raises(ValueError):
        r.unit('bad', r.out/'bad', [], [cmd+['--test_npz']])
    assert d.finish(r.out, 'F', r.commit, r, r.first_error, 1) == 1
    assert (r.out/'STATUS_F').read_text().strip() == 'STOPPED'


def test_smoke_and_formal(tmp_path):
    runner = SimpleNamespace(code=CODE, root=tmp_path, out=tmp_path/'p4_r27_out')
    for seed in d.base.SEEDS:
        cams = d.mlm1(tmp_path, 'rgbnt', seed)['cams']
        cams.parent.mkdir(parents=True, exist_ok=True)
        cams.write_bytes(b'cams')
    for stage, count in [('F', 1), ('L', 7), ('DL', 4)]:
        for smoke in (True, False):
            units = [u for u in d.plan(runner, stage, smoke) if '/cameras/' not in u.name]
            assert len(units) == (2 if smoke else 30)
            for u in units:
                assert len(u.commands) == count
                assert ('_smoke' in u.name) == smoke
                assert ('M6b' in u.parameters['mixes']) != smoke
                for cmd in u.commands:
                    d.validate_command(cmd)
                    assert cmd[cmd.index('--folds')+1] == '2'
                    assert len(cmd[cmd.index('--assign_seeds')+1:cmd.index('--mixes')]) == (1 if smoke else 3)


def test_detached(tmp_path):
    folder = tmp_path/'a/b/c/d'
    folder.mkdir(parents=True)
    script = folder/'fake.py'
    script.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(CODE)!r})
from tools.p4.r27 import driver as d
d.__file__ = __file__
def task():
    print('running', flush=True)
    time.sleep(5)
    return 0
raise SystemExit(d.dispatch(Path({str(tmp_path)!r}), 'F', task))
""")
    (folder/'p4_r27.sh').write_text('exec "$PYTHON" -B "' + str(script) + '"\n', newline='\n')
    def start():
        return subprocess.run([sys.executable, '-B', script], env=dict(os.environ, R27_DETACH='1'),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    before = time.monotonic()
    result = start()
    assert result.returncode == 0, result.stdout
    assert time.monotonic()-before < 5
    pid, log = tmp_path/'logs/F.pid', tmp_path/'logs/F.log'
    assert d.process.is_live(d.process.read_pid(pid))
    assert start().returncode != 0
    for _ in range(200):
        if not pid.exists():
            break
        time.sleep(.1)
    assert not pid.exists() and log.read_text().strip().endswith('EXIT 0')


def test_model_and_feature_prerequisites(tmp_path):
    from tools.p4.r27.dino_extract import check_model
    runner = SimpleNamespace(code=CODE, root=tmp_path, out=tmp_path/'p4_r27_out', smoke=False)
    with pytest.raises(FileNotFoundError):
        d.dino_plan(runner)
    with pytest.raises(FileNotFoundError):
        d.verify_features(runner)
    (tmp_path/'config.json').write_text('{"model_type":"dinov2"}')
    with pytest.raises(FileNotFoundError):
        check_model(tmp_path)
    (tmp_path/'model.safetensors').write_bytes(b'')
    with pytest.raises(FileNotFoundError):
        check_model(tmp_path)


def test_s4_trace(tmp_path):
    import json
    cfg = d.mlm1(tmp_path, 'rgbt', 101)
    for fit, file in zip(d.shared.FITS, cfg['selections']):
        file.parent.mkdir(parents=True)
        file.write_text(json.dumps([dict(split=fit, fold=0, method=m, chosen='(1, 0, 0.0)')
                                    for m in ('QE-DBA', 'QEir')]))
    assert d.s4_frontends(cfg)['7001']['QEir'] == (1, 0, 0.)
    file.write_text('[]')
    with pytest.raises(ValueError):
        d.s4_frontends(cfg)
