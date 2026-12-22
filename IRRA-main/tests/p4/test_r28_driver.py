from pathlib import Path
import sys

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
import os
import subprocess
import time
from types import SimpleNamespace
from tools.p4.r28 import driver as d


def test_dependencies(tmp_path):
    for stage in ('T', 'X', 'E', 'J'):
        with pytest.raises(ValueError):
            d.require(tmp_path, stage)
    for dep in ('T', 'PRE', 'S0', 'E'):
        (tmp_path/('STATUS_'+dep)).write_text('COMPLETE')
    with pytest.raises(ValueError, match='X COMPLETE'):
        d.require(tmp_path, 'E')
    (tmp_path/'STATUS_X').write_text('COMPLETE')
    for stage in d.STAGES:
        d.require(tmp_path, stage)
    with pytest.raises(ValueError):
        d.require(tmp_path, 'J', True)


def test_guard(tmp_path):
    for flag in d.FORBIDDEN_FLAGS:
        with pytest.raises(ValueError):
            d.validate_command([flag+'=x'])
    for name in d.FORBIDDEN_INPUTS:
        with pytest.raises(ValueError):
            d.validate_command(['--dev', name])
    for name in d.PROTECTED:
        (tmp_path/name).mkdir()
    r = d.Runner(tmp_path, 'E', 1, 0)
    for n in (1, 1, 2):
        r.unit('work', r.out/'work', [], [[sys.executable, '-c', 'print(28)']], dict(n=n))
    assert r.events[1]['status'] == 'reused' and (r.out/'_stale').is_dir()
    (tmp_path/'p4_r27_out/changed').write_text('changed')
    with pytest.raises(ValueError, match='Protected'):
        r.guard()
    assert r.stop_event.is_set()


def test_units(tmp_path):
    r = SimpleNamespace(root=tmp_path, code=CODE, out=tmp_path/'p4_r28_out', smoke=False)
    for seed in d.base.SEEDS:
        cams = d.mlm1(tmp_path, 'rgbnt', seed)['cams']
        cams.parent.mkdir(exist_ok=True, parents=True)
        cams.touch()
    assert d.combinations(True) == [('rgbt', 'R1', 101), ('rgbt', 'R2', 101)]
    assert len(d.combinations(False)) == 12
    for ds, recipe, seed in d.combinations(False):
        folder = r.out/'t'/d.label(ds, recipe, seed)
        collapsed = (ds, recipe, seed) == ('rgbnt', 'R2', 103)
        d.shared.save(folder/'run_record.json', dict(dataset=ds, recipe=recipe, seed=seed, epochs=60,
                      status='collapsed' if collapsed else 'complete'))
        if not collapsed:
            (folder/'last.pth').touch()
    valid, _ = d.eligibility(r.out)
    assert valid == ['R1']
    for r.smoke in [True, False]:
        units = [u for u in d.evaluate_plan(r, valid) if '/cameras/' not in u.name]
        assert len(units) == (2 if r.smoke else 30)
        for unit in units:
            assert len(unit.commands) == (2 if r.smoke and '/rgbnt/' in unit.name else 4)
            for cmd in unit.commands:
                d.validate_command(cmd)
                assert '--b2a' not in cmd and '--frontend_grid_s0' not in cmd
                assert ('M6b' in cmd) != r.smoke
                assert not any('/R2/' in str(x) for x in cmd)
                if '--assoc_diag_only' not in cmd:
                    assert '--leak_diag' in cmd and '--curves_s0' in cmd


def test_detached(tmp_path):
    folder = tmp_path/'a/b/c/d'
    folder.mkdir(parents=True)
    script = folder/'fake.py'
    script.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(CODE)!r})
from tools.p4.r28 import driver as d
d.__file__ = __file__
def task():
    time.sleep(6)
    return 0
raise SystemExit(d.dispatch(Path({str(tmp_path)!r}), 'E', task))
""", encoding='utf-8')
    (folder/'p4_r28.sh').write_text('exec "$PYTHON" -B "'+str(script)+'"\n', newline='\n')
    def start():
        return subprocess.run([sys.executable, '-B', script], env=dict(os.environ, R28_DETACH='1'),
                              capture_output=True)
    before = time.monotonic()
    assert start().returncode == 0 and time.monotonic()-before < 6
    pid, log = tmp_path/'logs/E.pid', tmp_path/'logs/E.log'
    assert d.process.is_live(d.process.read_pid(pid)) and start().returncode != 0
    for _ in range(200):
        if not pid.exists():
            break
        time.sleep(.1)
    assert not pid.exists() and log.read_text().strip().endswith('EXIT 0')
