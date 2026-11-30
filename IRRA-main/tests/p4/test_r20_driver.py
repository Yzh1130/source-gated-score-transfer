"""Synthetic development-only stage and input-boundary checks."""
from pathlib import Path
import ast
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

CODE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE));sys.path.insert(0,str(Path(__file__).parent))
from tools.p4.r20 import driver


def make_fixture(root,n_ids=24,dim=8):
    """Three training seeds with disjoint synthetic fitting-identity features."""
    import test_r17 as fixture
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for name in driver.PROTECTED:
        (root/name).mkdir(parents=True,exist_ok=True)
        (root/name/'unchanged.marker').write_bytes(b'protected bytes')
    spec=driver.default_spec(root);spec['grid']='dev'
    for seed in driver.SEEDS:
        rng=np.random.default_rng(seed);blank=(rng.standard_normal(dim),rng.standard_normal(dim))
        dev=fixture.make_archive(rng,n_ids,100000,dim,blank)
        training=fixture.make_archive(rng,n_ids+6,900000,dim,blank)
        train={'f_ir':training['clean/f_ir'],'f_rgb':training['clean/f_rgb'],
               'raw_pids':training['clean/query_raw_pids'][::2][training['clean/img_pids']]}
        for dataset in ('rgbt','rgbnt'):
            cfg=spec['datasets'][dataset][str(seed)]
            for key,arrays in [('dev',dev),('train_ir',train)]:
                path=Path(cfg[key]);path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,**arrays)
            if dataset=='rgbnt':
                path=Path(cfg['cams']);path.parent.mkdir(parents=True,exist_ok=True)
                # Each identity has both cameras; no held-out feature archive exists.
                counts={};cams=[]
                for pid in dev['clean/img_pids']:
                    i=counts.get(int(pid),0);cams.append('cam1' if i%2==0 else 'cam2');counts[int(pid)]=i+1
                np.savez_compressed(path,dev_cams=np.asarray(cams),test_cams=np.array(['not-loaded']))
    path=root/'development_spec.json';path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    return path


def tiny_runner(root,stage='P0'):
    for name in driver.PROTECTED:
        (root/name).mkdir(parents=True,exist_ok=True)
        (root/name/'marker').write_bytes(b'unchanged')
    with patch.object(driver,'source_paths',return_value=[]):
        return driver.Runner(root,stage=stage,min_free_gb=0)


class BoundaryTests(unittest.TestCase):
    def test_compile_sources_reports_syntax_errors_with_file_and_line(self):
        invalid, valid = driver.compile_sources([
            ('invalid.py', 'def f(:\n    pass'),
            ('valid.py', 'def f():\n    return 1'),
        ])
        self.assertFalse(invalid['ok'])
        self.assertEqual((invalid['file'], invalid['line']), ('invalid.py', 1))
        self.assertEqual(valid, {'file': 'valid.py', 'ok': True})

    def test_s0_requires_every_new_method_and_curve_in_every_evaluation_group(self):
        with tempfile.TemporaryDirectory() as temp:
            first=Path(temp)/'plain';second=Path(temp)/'expanded'
            first.mkdir();second.mkdir();tag='rgbnt_s0'
            fields=['split','fold','evalset','mixture','aseed','method','mAP','R1']
            def write(directory,suffix,rows):
                with (directory/f'r12_{tag}_{suffix}').open('w',encoding='utf-8',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            base=[];expanded=[]
            for fold in (0,1):
                for mix in ('M4','M4id','Mcam1','Mcam2'):
                    names=set(driver.P1_METHODS+driver.ASSOC_METHODS)|{'QE+M|top10','QE+DQ|top10','QE+Const|top10'}
                    names|={f'QE+{s}@{i/10:g},{e:g}' for s in ('M','DQ','OrcU','MX','DQX','A','J') for i in range(1,11) for e in (.5,.75,1.,1.5,2.)}
                    names|={f'QE+OrcE@{i/10:g}' for i in range(1,11)}|{f'QE+M@{i/10:g}' for i in range(11)}
                    self.assertEqual(len(names),404)
                    for method in sorted(names):
                        row=dict(zip(fields,[2026,fold,'half',mix,2026,method,50,40]));expanded.append(row)
                        if mix in ('M4','M4id') and method in driver.BASE_METHODS:base.append(row)
            for suffix in ('cells.csv','diag_cells.csv'):
                write(first,suffix,base);write(second,suffix,expanded)
            self.assertTrue(driver.compare_outputs(first,second,tag,expanded=True)['new_methods_present'])
            for absent in (lambda r:r['fold']==0 and r['method']=='QE+DQX@0.1,0.5',
                           lambda r:r['fold']==0 and r['method']=='QE+A@0.1,0.5',
                           lambda r:r['fold']==1 and r['method']=='QE+J~R1',
                           lambda r:r['fold']==1 and 'DQ' in r['method'],
                           lambda r:r['mixture']=='Mcam2'):
                write(second,'cells.csv',[r for r in expanded if not absent(r)])
                with self.assertRaisesRegex(ValueError,'S0'):driver.compare_outputs(first,second,tag,expanded=True)

    def test_forbidden_flags_and_inputs_are_rejected(self):
        for flag in driver.FORBIDDEN_FLAGS:
            with self.subTest(flag=flag),self.assertRaisesRegex(ValueError,'Forbidden parameter'):
                driver.validate_command(['python','tool.py',flag,'x'])
            with self.assertRaises(ValueError):driver.validate_command(['tool',flag+'=x'])
        for name in (*driver.FORBIDDEN_INPUTS,'test_unlisted.npz'):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'Forbidden input'):
                driver.validate_command(['python','tool.py','--source','/fake/'+name])
            with self.assertRaises(ValueError):driver.validate_command(['tool'],['/fake/'+name])
        driver.validate_command(['tool','--base','base_ref_s101','--adapter','r201_dev_s101'])
        with self.assertRaises(ValueError):driver.validate_command(['tool','--base','test_unlisted'])
        with self.assertRaises(ValueError):driver.validate_command(['tool','--base=test_unlisted'])
        with self.assertRaises(ValueError):driver.validate_command(['tool','--source=r201_test_s101.npz'])
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);(directory/'test_hidden.npz').touch()
            with self.assertRaises(ValueError):driver.validate_command(['tool'],[directory])

    def test_rejected_unit_does_not_start_and_status_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            runner=tiny_runner(Path(temp));unit=runner.out/'p0'/'forbidden'
            with self.assertRaisesRegex(ValueError,'Forbidden parameter') as error:
                runner.unit('bad',unit,[],[[sys.executable,'--test_npz','no']])
            self.assertFalse(unit.exists())
            with self.assertRaises(ValueError):runner.finish('P0','STOPPED',error.exception)
            self.assertEqual((runner.out/'STATUS_P0').read_text(),'STOPPED\n')
            self.assertIn('Forbidden parameter',(runner.out/'DIGEST20_P0.txt').read_text())

    def test_default_paths_match_development_inputs_only(self):
        spec=driver.default_spec('/root/autodl-tmp')
        paths=[Path(p).as_posix() for p in driver.specification_inputs(spec)]
        self.assertEqual(len(paths),15)
        self.assertIn('/root/autodl-tmp/r13_inputs/base_ref_s101.npz',paths)
        self.assertIn('/root/autodl-tmp/p4_r15_out/train_ir/base_ref_s103_train_ir.npz',paths)
        self.assertIn('/root/autodl-tmp/p4_r18_out/feats/cams_s103.npz',paths)
        self.assertFalse(any('test' in Path(p).name for p in paths))


class CameraTests(unittest.TestCase):
    def test_only_dev_camera_key_is_read_and_lengths_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);spec=json.loads(make_fixture(root,n_ids=6).read_text())
            cfg=spec['datasets']['rgbnt']['101'];source=Path(cfg['cams']);output=root/'dev_only.npz'
            with np.load(source,allow_pickle=False) as z:expected=z['dev_cams'].copy()
            buffer=io.BytesIO();np.save(buffer,expected,allow_pickle=False)
            # The unused member cannot be decoded as an array.
            with zipfile.ZipFile(source,'w') as archive:
                archive.writestr('dev_cams.npy',buffer.getvalue());archive.writestr('test_cams.npy',b'invalid unused array')
            driver.derive_dev_cams(source,cfg['dev'],output)
            with np.load(output,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['dev_cams'],expected);self.assertEqual(z['test_cams'].size,0)
            self.assertEqual(driver.cam_statistics(source,cfg['dev'],source=CODE/'tools/p4/transfer/r19_variants.py')['n_bothcam_ids'],6)
            with self.assertRaises(FileExistsError):driver.derive_dev_cams(source,cfg['dev'],output)
            np.savez(source,dev_cams=np.empty(0),test_cams=np.empty(0))
            with self.assertRaisesRegex(ValueError,'length'):driver.read_dev_cams(source,cfg['dev'])

    def test_fold_statistics_use_the_exact_inherited_fold_function(self):
        qraw=np.repeat(np.arange(12)+100,2)
        for seed in driver.SPLITS:
            mapping=driver.fold_assignments(qraw,seed,source=CODE/'tools/p4/transfer/r19_variants.py')
            perm=np.random.default_rng(seed).permutation(np.unique(qraw))
            self.assertEqual(mapping,{int(pid):i%2 for i,pid in enumerate(perm)})

    def test_pre_writes_only_checks_and_has_five_two_fold_camera_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);spec=json.loads(make_fixture(root,n_ids=6).read_text())
            runner=tiny_runner(root,'PRE')
            original=driver.fold_assignments
            with patch.object(driver,'fold_assignments',side_effect=lambda q,s,source=None:original(q,s,source=CODE/'tools/p4/transfer/r19_variants.py')):
                driver.pre(runner,spec)
            runner.finish('PRE','COMPLETE')
            self.assertTrue(all(p.relative_to(runner.out).parts[0]=='checks' for p in runner.out.rglob('*') if p.is_file()))
            report=json.loads((runner.checks/'pre.json').read_text())
            self.assertEqual(report['python_version'], sys.version)
            source_files = {p.relative_to(CODE).as_posix() for p in (CODE/'tools/p4/r20').glob('*.py')}
            source_files.add('tools/p4/transfer/r20_dq.py')
            self.assertEqual({row['file'] for row in report['syntax_check'] if row['ok']}, source_files)
            self.assertEqual(len(report['rgbnt_development_cameras']['101']['evaluation_folds']),10)
            inputs=(runner.checks/'inputs.json').read_text()
            self.assertTrue(all(name not in inputs for name in driver.FORBIDDEN_INPUTS))
            self.assertEqual((runner.checks/'STATUS_PRE').read_text(),'COMPLETE\n')


class PlanTests(unittest.TestCase):
    def test_smoke_has_two_sequential_evaluation_units_full_has_thirty(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);spec=json.loads(make_fixture(root,n_ids=6).read_text());runner=SimpleNamespace(out=root/'p4_r20_out',code=CODE)
            with patch.object(driver.shared,'sha256',return_value='0'*64):
                smoke=driver.plan_development(runner,spec,True);full=driver.plan_development(runner,spec,False)
            evals=[u for u in smoke if u.parameters.get('dataset')]
            self.assertEqual(len(evals),2);self.assertEqual([u.parameters['dataset'] for u in evals],['rgbt','rgbnt'])
            self.assertEqual(len([u for u in full if u.parameters.get('dataset')]),30)
            self.assertEqual(len([u for u in full if '/cameras/' in u.name]),3)
            for unit in smoke+full:
                for command in unit.commands:driver.validate_command(command,unit.inputs)
            rgbnt=evals[1];self.assertEqual(len(rgbnt.dependencies),1)
            values=list(map(str,rgbnt.commands[0]));self.assertIn('--cam_homophily',values)
            self.assertIn('Mcam1',values);self.assertNotIn('Mcam2',values)
            self.assertNotIn('--perq_ext',values)
            self.assertEqual(evals[0].parameters['split_seed'],2026)

    def test_p1_plan_and_p0_command_parity(self):
        from types import SimpleNamespace
        baseline = subprocess.check_output(['git', 'show',
            '278ccbc32093d1a2f8584e73b01c338cc2ef5800:IRRA-main/tools/p4/r20/driver.py'], cwd=CODE)
        names = {'ASSIGNS', 'MIXES', 'METHODS', 'BASE_METHODS', 'R20_OPTIONS'}
        nodes = [node for node in ast.parse(baseline).body
                 if isinstance(node, ast.FunctionDef) and node.name in ('eval_command', 'plan_p0')
                 or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)]
        original = vars(driver).copy()
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'driver.py@278ccbc3', 'exec'), original)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = json.loads(make_fixture(root, n_ids=6).read_text())
            runner = SimpleNamespace(out=root/'p4_r20_out', code=CODE)
            with patch.object(driver.shared, 'sha256', return_value='0'*64):
                for smoke in (False, True):
                    old_units = original['plan_p0'](runner, spec, smoke)
                    current = driver.plan_development(runner, spec, smoke)
                    self.assertEqual([unit.commands for unit in old_units], [unit.commands for unit in current])
                    extended = driver.plan_development(runner, spec, smoke, 'P1')
                    prefix = 'p1_smoke' if smoke else 'p1'
                    self.assertEqual(len(extended), 3 if smoke else 33)
                    self.assertEqual(sum('/cameras/' in unit.name for unit in extended), 1 if smoke else 3)
                    for unit in extended:
                        self.assertTrue(unit.name.startswith(prefix+'/'))
                        command = driver.validate_command(unit.commands[0], unit.inputs)
                        self.assertFalse(set(command) & driver.FORBIDDEN_FLAGS)
                        self.assertFalse(set(command) & driver.FORBIDDEN_INPUTS)
                        if unit.parameters.get('dataset'):
                            self.assertIn('--gate_x', command)
                            self.assertIn('QE+DQX~R1', command)
                            self.assertEqual(command[command.index('--curves2d')+1:command.index('--curves1d')],
                                             ['M', 'DQ', 'OrcU', 'MX', 'DQX'])

    def test_s0_gate_x_is_limited_to_expanded_units(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = json.loads(make_fixture(root, n_ids=6).read_text())
            runner = SimpleNamespace(out=root/'p4_r20_out', code=CODE, unit=unittest.mock.Mock())
            with patch.object(driver.shared, 'sha256', return_value='0'*64):
                driver.s0(runner, spec)
            commands = {call.args[0]: list(map(str, call.args[3][0])) for call in runner.unit.call_args_list}
            for dataset in ('rgbt', 'rgbnt'):
                for name in ('reference', 'plain', 'expanded'):
                    self.assertEqual('--gate_x' in commands[f'S0/{dataset}/{name}'], name == 'expanded')

    def test_source_gate_requires_complete_and_unchanged_evaluation_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repo=root/'repository';code=repo/'IRRA-main';code.mkdir(parents=True)
            source=code/'calc.py';source.write_text('x=1\n')
            def git(*args):return subprocess.check_output(['git',*args],cwd=repo,stderr=subprocess.DEVNULL).decode().strip()
            git('init');git('config','user.email','synthetic@example.invalid');git('config','user.name','Synthetic')
            git('add','IRRA-main/calc.py');git('commit','-m','synthetic');commit=git('rev-parse','HEAD')
            out=root/'out';out.mkdir()
            with patch.object(driver,'source_paths',return_value=['IRRA-main/calc.py']):
                with self.assertRaisesRegex(ValueError,'COMPLETE'):driver.require_s0(out,code)
                (out/'STATUS_S0').write_text('RUNNING\n')
                with self.assertRaises(ValueError):driver.require_s0(out,code)
                (out/'STATUS_S0').write_text('COMPLETE\n');(out/'DIGEST20_S0.txt').write_text('git_commit '+commit+'\n')
                driver.require_s0(out,code)
                source.write_text('x=2\n')
                with self.assertRaisesRegex(ValueError,'differ'):driver.require_s0(out,code)
                git('add','IRRA-main/calc.py');git('commit','-m','synthetic second')
                with self.assertRaises(ValueError):driver.require_s0(out,code)

    def test_cli_dependency_and_disk_failures_leave_stopped_status(self):
        for stage,extra,reason in [('P0',[], 'COMPLETE'),('S0',['--min_free_gb','1e12'],'磁盘不足')]:
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                with patch('sys.stderr',new_callable=io.StringIO) as error:
                    result=driver.main(['--stage',stage,'--root',str(root),*extra])
                self.assertEqual(result,1)
                out=root/'p4_r20_out'
                self.assertEqual((out/('STATUS_'+stage)).read_text(),'STOPPED\n')
                self.assertIn(reason,(out/('DIGEST20_'+stage+'.txt')).read_text())
                self.assertIn(reason,error.getvalue())

    def test_source_paths_exclude_unconnected_interventions(self):
        paths=driver.source_paths(CODE)
        self.assertIn('IRRA-main/tools/p4/r20/calib.py',paths)
        self.assertNotIn('IRRA-main/tools/p4/r20/interventions.py',paths)


class AssociationDriverTests(unittest.TestCase):
    def test_a0_a1_plans_and_p0_p1_commands_match_the_starting_commit(self):
        from types import SimpleNamespace
        baseline = subprocess.check_output(['git','show',
            'f948dfaf7338a00735f9d95b039d533341c3ee8f:IRRA-main/tools/p4/r20/driver.py'],cwd=CODE)
        names = {'ASSIGNS','MIXES','METHODS','P1_METHODS','BASE_METHODS','R20_OPTIONS'}
        nodes = [node for node in ast.parse(baseline).body if
            isinstance(node,ast.FunctionDef) and node.name in ('eval_command','plan_development') or
            isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets)]
        original = vars(driver).copy()
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'driver@f948dfaf','exec'),original)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);spec = json.loads(make_fixture(root,n_ids=6).read_text())
            runner = SimpleNamespace(out=root/'p4_r20_out',code=CODE)
            with patch.object(driver.shared,'sha256',return_value='0'*64):
                for stage in ('P0','P1'):
                    for smoke in (False,True):
                        old = original['plan_development'](runner,spec,smoke,stage)
                        new = driver.plan_development(runner,spec,smoke,stage)
                        self.assertEqual([u.commands for u in old],[u.commands for u in new])
                        self.assertEqual([u.inputs for u in old],[u.inputs for u in new])
                        self.assertEqual([u.parameters for u in old],[u.parameters for u in new])
                a0 = driver.plan_development(runner,spec,stage='A0')
                self.assertEqual(len(a0),30)
                for unit in a0:
                    command = driver.validate_command(unit.commands[0],unit.inputs)
                    self.assertEqual(len(unit.inputs),2)
                    self.assertFalse(unit.dependencies)
                    for flag in ('--assoc_learn','--assoc_jacc','--assoc_diag_only','--dump_gate'):
                        self.assertIn(flag,command)
                    for forbidden in ('--item_cams','--calib','--gate_x','Mcam1','Mcam2',*driver.FORBIDDEN_FLAGS):
                        self.assertNotIn(forbidden,command)
                    start = command.index('--methods')+1
                    self.assertEqual(command[start:command.index('--grid_preset')],driver.BASE_METHODS)
                for smoke,size in ((False,33),(True,3)):
                    units = driver.plan_development(runner,spec,smoke,'A1')
                    self.assertEqual(len(units),size)
                    for unit in units:
                        command = driver.validate_command(unit.commands[0],unit.inputs)
                        self.assertFalse(set(command)&driver.FORBIDDEN_FLAGS)
                        self.assertFalse(set(command)&driver.FORBIDDEN_INPUTS)
                        if unit.parameters.get('dataset'):
                            self.assertIn('--assoc_learn',command)
                            self.assertIn('--assoc_jacc',command)
                            self.assertNotIn('--assoc_diag_only',command)
                            self.assertTrue(set(driver.ASSOC_METHODS)<=set(command))
                            self.assertEqual(command[command.index('--curves2d')+1:command.index('--curves1d')],
                                             ['M','DQ','OrcU','A','J'])
                recorder = SimpleNamespace(out=runner.out,code=CODE,unit=unittest.mock.Mock())
                driver.s0(recorder,spec)
                for call in recorder.unit.call_args_list:
                    if call.args[0].startswith('S0/') and '/parity' not in call.args[0]:
                        command = list(map(str,call.args[3][0]))
                        self.assertEqual('--assoc_learn' in command,call.args[0].endswith('/expanded'))
                        self.assertEqual('--assoc_jacc' in command,call.args[0].endswith('/expanded'))

    def test_a1_rejects_missing_negative_and_stale_a0_and_writes_stopped_reason(self):
        commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
        for case in ('missing_report','stop','wrong_commit','incomplete'):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as temp:
                root = Path(temp);out = root/'p4_r20_out'
                (out/'reports/A0').mkdir(parents=True)
                if case != 'missing_report':
                    (out/'reports/A0/a0_report.json').write_text(json.dumps(dict(decision=dict(
                        code='stop' if case=='stop' else 'proceed_A1'))))
                (out/'DIGEST20_A0.txt').write_text('git_commit '+('0'*40 if case=='wrong_commit' else commit)+'\n')
                (out/'STATUS_A0').write_text('STOPPED' if case=='incomplete' else 'COMPLETE')
                with patch.object(driver,'require_s0'),patch.object(driver,'Runner') as runner,patch('sys.stderr',new_callable=io.StringIO):
                    self.assertEqual(driver.main(['--stage','A1','--root',str(root),'--smoke']),1)
                runner.assert_not_called()
                self.assertEqual((out/'STATUS_A1').read_text(),'STOPPED\n')
                self.assertIn('error ',(out/'DIGEST20_A1.txt').read_text())
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp);(out/'reports/A0').mkdir(parents=True)
            (out/'reports/A0/a0_report.json').write_text('{"decision":{"code":"proceed_A1"}}')
            (out/'DIGEST20_A0.txt').write_text('git_commit '+commit+'\n')
            (out/'STATUS_A0').write_text('COMPLETE')
            driver.require_a0(out,commit)

    def test_a0_a1_protect_both_previous_output_directories(self):
        for stage in ('A0','A1'):
            for target in ('p0','p1'):
                with self.subTest(stage=stage,target=target),tempfile.TemporaryDirectory() as temp:
                    root = Path(temp);out = root/'p4_r20_out'
                    for name in ('p0','p1'):
                        (out/name).mkdir(parents=True)
                        (out/name/'sentinel').write_bytes(b'original')
                    runner = tiny_runner(root,stage)
                    runner.guard()
                    (out/target/'sentinel').write_bytes(b'modified')
                    with self.assertRaisesRegex(ValueError,'Protected P0/P1'):
                        runner.finish(stage,'COMPLETE')
                    self.assertEqual((out/('STATUS_'+stage)).read_text(),'STOPPED\n')
                    self.assertTrue((runner.checks/(stage.lower()+'_protected_p0_p1_changed.json')).is_file())


class ResumeAndGuardTests(unittest.TestCase):
    def test_p1_protects_p0_file_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p0_file = root/'p4_r20_out/p0/rgbt/metrics.csv'
            p0_file.parent.mkdir(parents=True)
            p0_file.write_bytes(b'original')
            runner = tiny_runner(root, 'P1')
            runner.guard()
            p0_file.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'Protected P0 output changed'):
                runner.finish('P1', 'COMPLETE')
            self.assertEqual((runner.out/'STATUS_P1').read_text().strip(), 'STOPPED')
            self.assertTrue((runner.checks/'p1_protected_p0_changed.json').is_file())

    def test_manifest_reuses_then_retains_stale_and_command_is_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);runner=tiny_runner(root);source=root/'input.bin';source.write_bytes(b'input')
            directory=runner.out/'p0/unit';command=[sys.executable,'-B','-c','from pathlib import Path;import sys;Path(sys.argv[1]).write_text("value")',str(directory/'result')]
            runner.unit('unit',directory,[source],[command],{'x':1})
            manifest=json.loads((directory/'manifest.json').read_text());self.assertEqual(manifest['commands'],[command])
            runner.unit('unit',directory,[source],[command],{'x':1});self.assertEqual(runner.events[-1]['status'],'reused')
            runner.unit('unit',directory,[source],[command],{'x':2})
            self.assertEqual(len(list((runner.out/'_stale').iterdir())),1)
            runner.finish('P0','COMPLETE')

    def test_large_file_uses_stat_small_files_use_hash_and_guard_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);runner=tiny_runner(root)
            large=root/'p4_r19_out'/'large.bin'
            with large.open('wb') as stream:stream.truncate(driver.LARGE_LIMIT+1)
            original=driver.shared.sha256
            def sha(path):
                if Path(path)==large:raise AssertionError('Large payload was read')
                return original(path)
            with patch.object(driver.shared,'sha256',side_effect=sha):
                snapshot=driver.protected_snapshot(root)
            self.assertEqual(snapshot[str(driver.shared.resolved_path(large))]['mode'],'size_mtime')
            runner.before=snapshot
            stat=large.stat();os.utime(large,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
            with self.assertRaisesRegex(ValueError,'Protected'):runner.guard()
            with self.assertRaises(ValueError):runner.finish('P0','COMPLETE')
            self.assertEqual((runner.out/'STATUS_P0').read_text(),'STOPPED\n')

    def test_legacy_directories_use_hash_even_above_the_large_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);runner=tiny_runner(root)
            snapshot=driver.protected_snapshot(root,large_limit=1)
            for name in driver.PROTECTED:
                row=snapshot[str(driver.shared.resolved_path(root/name/'marker'))]
                self.assertEqual(row['mode'],'size_mtime' if name=='p4_r19_out' else 'sha256')
            small=root/'p4_r19_out'/'small.bin';small.write_bytes(b'abc')
            before=driver.protected_snapshot(root)
            stat=small.stat();small.write_bytes(b'xyz');os.utime(small,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            after=driver.protected_snapshot(root)
            self.assertNotEqual(before,after)
            self.assertEqual(before[str(driver.shared.resolved_path(small))]['mode'],'sha256')

    def test_missing_or_forbidden_pre_input_fails_without_starting_calculation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);spec=json.loads(make_fixture(root,n_ids=6).read_text());runner=tiny_runner(root,'PRE')
            Path(spec['datasets']['rgbt']['101']['dev']).unlink()
            with self.assertRaises(FileNotFoundError):driver.pre(runner,spec)
            self.assertTrue((runner.checks/'inputs.json').is_file())
            spec['datasets']['rgbt']['101']['dev']=str(root/'test_unlisted.npz')
            with self.assertRaises(ValueError):driver.pre(runner,spec)


if __name__=='__main__':unittest.main(verbosity=2)
