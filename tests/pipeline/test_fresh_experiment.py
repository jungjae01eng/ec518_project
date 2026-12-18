"""Bounded CPU fixtures for native V3 PPO checkpoints and CLI admission."""
from copy import deepcopy
from types import SimpleNamespace
import random
import numpy as np
import json
import hashlib
import io
import zipfile
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from av_rig_design.pipeline.experiment import load_experiment_config, _resume_boundary
from av_rig_design.pipeline.fresh_experiment import execute, validate_config, references, load_settings, comparison_plan, capture_check
from tests.fixtures.checkpoints import CheckpointFeatures, assert_equal
from tests.fixtures.paths import SOURCE
from tests.pipeline.test_fresh_environment import FreshFixture
from tests.pipeline.test_vehicle_bank_experiment import VehicleFixture, BankFixture, settings
from tests.pipeline.test_experiment import predictable_placement


def fixture_components():
    return VehicleFixture(), FreshFixture(), dict(features_extractor_class=CheckpointFeatures, net_arch=[8])


def fixture_settings(root):
    result=settings(root)
    scene=Path(root)/'scene.json'
    scene.write_text('{}')
    result['fresh_scene']=str(scene)
    result['pm_schedule']['total_steps']=10008
    return result


def fixture_references(environment,config,settings):
    # References are deliberately CPU fixture scores, not simulated evidence.
    return dict(scope='synthetic fixture', optimizer_steps=environment.optimizer_steps)


def rng_preserving_references(environment,config,settings):
    """Exercise development RNG consumption without perturbing the learner stream."""
    python_state,numpy_state,torch_state=random.getstate(),np.random.get_state(),torch.get_rng_state()
    try:
        random.random(); np.random.rand(3); torch.rand(3)
        return fixture_references(environment,config,settings)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def assert_checkpoint_state_equal(test, left, right):
    """Compare learner contents rather than ZIP timestamps or timing metadata."""
    assert_equal(test,torch.load(left/'training.pt',map_location='cpu'),
                 torch.load(right/'training.pt',map_location='cpu'))
    with zipfile.ZipFile(left/'policy.zip') as a,zipfile.ZipFile(right/'policy.zip') as b:
        for member in ('policy.pth','policy.optimizer.pth'):
            assert_equal(test,torch.load(io.BytesIO(a.read(member)),map_location='cpu'),
                         torch.load(io.BytesIO(b.read(member)),map_location='cpu'))


class FreshExperimentTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config=load_experiment_config(SOURCE/'configs/mucar_v3_vehicle.yaml')

    def test_reject_unverified_tasks_and_changed_ppo(self):
        for field,value in [('experiment','C'),('experiment','D')]:
            config=deepcopy(self.config);config[field]=value
            with self.assertRaises(ValueError):validate_config(config)
        config=deepcopy(self.config);config['ppo']['n_epochs']=2
        with self.assertRaises(ValueError):validate_config(config)

    def test_capture_calibration_tolerates_roundoff_and_rejects_real_change(self):
        class PerturbedCapture(FreshFixture):
            def __init__(self, difference):
                super().__init__();self.difference=difference
            def capture(self, rig, role):
                cases=super().capture(rig,role)
                if self.calls==2:
                    cases[0]['inputs']['extrinsics'][0,0,0,3] += self.difference
                return cases
        for difference,success in [(1e-5,True),(.1,False)]:
            with tempfile.TemporaryDirectory() as root:
                run=fixture_settings(root)
                with patch('av_rig_design.simulation.fresh.FreshCarlaProvider',return_value=PerturbedCapture(difference)):
                    if success:
                        result=capture_check(self.config,run)
                        self.assertEqual(result['status'],'captured_distinct_targets')
                        self.assertEqual(len(set(result['vehicle_target_hashes'])),2)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'calibration'):
                            capture_check(self.config,run)
                        self.assertTrue((Path(run['output'])/'INCOMPLETE').exists())
                        failure=json.loads((Path(run['output'])/'failure.json').read_text())
                        self.assertIn('calibration', failure['error'])

    def test_execute_preserves_pre_rollout_scene_failure(self):
        with tempfile.TemporaryDirectory() as root:
            run=fixture_settings(root)
            components=fixture_components()
            components[1].last_failure=dict(scene_id='fresh-train-00000001-fixture',
                scene_seed=42, attempts_consumed=2,
                ego_spawn_attempts=[dict(attempt=1, success=False,
                    failure_classification='spawn_collision')])
            with patch('av_rig_design.camera_design.ppo.learn_multitask_chunk',
                       side_effect=RuntimeError('fixture ego spawn rejected')):
                with self.assertRaisesRegex(RuntimeError,'fixture ego spawn rejected'):
                    execute(self.config,run,components=components,reference_fn=fixture_references)
            output=Path(run['output'])
            failure=json.loads((output/'failure.json').read_text())
            self.assertEqual(failure['completed_decisions'],0)
            self.assertEqual(failure['scene_failure'],components[1].last_failure)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse(list(output.glob('checkpoint-*')))

    def test_success_requires_both_closes_and_cleanup_failure_preserves_checkpoint(self):
        from stablebaselines3.common.logger import configure
        for failed_resources in ((), ('logger',), ('environment',), ('logger','environment')):
            with self.subTest(failed_resources=failed_resources), tempfile.TemporaryDirectory() as root, predictable_placement():
                run=fixture_settings(root)
                output=Path(run['output'])
                components=fixture_components()
                closed=[]
                errors={name:RuntimeError('fixture '+name+' cleanup failed') for name in failed_resources}

                def close_resource(name, original):
                    # Neither close may observe a published success, even on the happy path.
                    self.assertFalse((output/'summary.json').exists())
                    self.assertTrue((output/'INCOMPLETE').exists())
                    closed.append(name)
                    original()
                    if name in errors:
                        raise errors[name]

                provider_close=components[1].close
                components[1].close=lambda:close_resource('environment',provider_close)
                def configure_logger(*args, **kwargs):
                    logger=configure(*args, **kwargs)
                    logger_close=logger.close
                    logger.close=lambda:close_resource('logger',logger_close)
                    return logger

                with patch('stablebaselines3.common.logger.configure',side_effect=configure_logger):
                    if failed_resources:
                        with self.assertRaises(RuntimeError) as caught:
                            execute(self.config,run,components=components,reference_fn=fixture_references)
                        self.assertIs(caught.exception,errors[failed_resources[0]])
                    else:
                        result=execute(self.config,run,components=components,reference_fn=fixture_references)
                        self.assertEqual(result['status'],'completed_bounded_run')

                self.assertEqual(closed,['logger','environment'])
                self.assertEqual((output/'INCOMPLETE').exists(),bool(failed_resources))
                self.assertEqual((output/'summary.json').exists(),not failed_resources)
                self.assertEqual((output/'failure.json').exists(),bool(failed_resources))
                if failed_resources:
                    failure=json.loads((output/'failure.json').read_text())
                    self.assertEqual(failure['error'],repr(errors[failed_resources[0]]))
                    self.assertEqual(failure['completed_decisions'],18)
                    self.assertEqual(failure['cleanup_errors'],[
                        dict(resource=name,error=repr(errors[name])) for name in failed_resources])
                checkpoint=output/'checkpoint-00000018'
                self.assertFalse((checkpoint/'INCOMPLETE').exists())
                receipt=json.loads((checkpoint/'checkpoint.json').read_text())
                self.assertEqual(receipt['timesteps'],18)
                for name,digest in receipt['sha256'].items():
                    self.assertEqual(hashlib.sha256((checkpoint/name).read_bytes()).hexdigest(),digest)

    def test_primary_failure_survives_both_cleanup_failures(self):
        from stablebaselines3.common.logger import configure
        with tempfile.TemporaryDirectory() as root:
            run=fixture_settings(root)
            components=fixture_components()
            primary=RuntimeError('fixture acquisition failed')
            closed=[]
            def fail_close(name, original):
                closed.append(name)
                original()
                raise RuntimeError('fixture '+name+' cleanup failed')
            provider_close=components[1].close
            components[1].close=lambda:fail_close('environment',provider_close)
            def configure_logger(*args, **kwargs):
                logger=configure(*args, **kwargs)
                logger_close=logger.close
                logger.close=lambda:fail_close('logger',logger_close)
                return logger
            with patch('stablebaselines3.common.logger.configure',side_effect=configure_logger), \
                 patch('av_rig_design.camera_design.ppo.learn_multitask_chunk',side_effect=primary):
                with self.assertRaises(RuntimeError) as caught:
                    execute(self.config,run,components=components,reference_fn=fixture_references)
            self.assertIs(caught.exception,primary)
            self.assertEqual(closed,['logger','environment'])
            output=Path(run['output'])
            failure=json.loads((output/'failure.json').read_text())
            self.assertEqual(failure['error'],repr(primary))
            self.assertEqual([e['resource'] for e in failure['cleanup_errors']],closed)
            self.assertEqual(failure['completed_decisions'],0)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'summary.json').exists())
            self.assertFalse(list(output.glob('checkpoint-*')))

    def test_development_failure_preserves_verified_boundary_and_resumes_equivalently(self):
        with tempfile.TemporaryDirectory() as root,predictable_placement():
            full=fixture_settings(root)
            full['output']=str(Path(root)/'full');full['stop_timesteps']=36
            execute(self.config,full,components=fixture_components(),reference_fn=rng_preserving_references)
            interrupted=deepcopy(full)
            interrupted['output']=str(Path(root)/'interrupted');interrupted['stop_timesteps']=18
            output=Path(interrupted['output'])
            checkpoint=output/'checkpoint-00000018'
            components=fixture_components()
            primary=RuntimeError('fixture post-rollout development failed')
            calls=[]

            def fail_post_rollout(environment,config,settings):
                result=rng_preserving_references(environment,config,settings)
                calls.append(environment.optimizer_steps)
                if len(calls)==1:
                    self.assertFalse(checkpoint.exists())
                    return result
                # The boundary must already be complete and independently verifiable.
                self.assertFalse((checkpoint/'INCOMPLETE').exists())
                receipt=json.loads((checkpoint/'checkpoint.json').read_text())
                self.assertEqual(receipt['timesteps'],18)
                for name,digest in receipt['sha256'].items():
                    self.assertEqual(hashlib.sha256((checkpoint/name).read_bytes()).hexdigest(),digest)
                raise primary

            with self.assertRaises(RuntimeError) as caught:
                execute(self.config,interrupted,components=components,reference_fn=fail_post_rollout)
            self.assertIs(caught.exception,primary)
            self.assertEqual(calls,[0,36])
            self.assertTrue(components[1].closed)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'summary.json').exists())
            failure=json.loads((output/'failure.json').read_text())
            self.assertEqual(failure['error'],repr(primary))
            self.assertEqual(failure['completed_decisions'],18)
            assert_checkpoint_state_equal(self,Path(full['output'])/'checkpoint-00000018',checkpoint)

            # A new fixture process state can continue from the incomplete run's valid pair.
            resumed=deepcopy(full)
            resumed['output']=str(Path(root)/'resumed');resumed['resume']=str(checkpoint)
            execute(self.config,resumed,components=fixture_components(),reference_fn=rng_preserving_references)
            assert_checkpoint_state_equal(self,Path(full['output'])/'checkpoint-00000036',
                                          Path(resumed['output'])/'checkpoint-00000036')

    def test_spawn_failure_evidence_is_saved_without_retry(self):
        class RejectedCapture(FreshFixture):
            last_failure = dict(scene_seed=40194941, scene_draw=1,
                capture=dict(ego_spawn_attempts=[dict(success=False, clearance_m=.05)]))
            def capture(self, rig, role):
                raise RuntimeError('Spawn failed because of collision at spawn position')
        with tempfile.TemporaryDirectory() as root:
            run=fixture_settings(root)
            with patch('av_rig_design.simulation.fresh.FreshCarlaProvider', return_value=RejectedCapture()):
                with self.assertRaisesRegex(RuntimeError, 'collision'):
                    capture_check(self.config, run)
            output=Path(run['output'])
            self.assertEqual(json.loads((output/'failure.json').read_text()), RejectedCapture.last_failure)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'complete.json').exists())

    def test_admission_rejects_wrong_horizon_and_donor_before_rpc(self):
        with tempfile.TemporaryDirectory() as root:
            run=fixture_settings(root)
            for key in ('baseline_receipt','panel_specification'):
                run.pop(key)
            path=Path(root)/'settings.json'
            path.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError,'donor'):
                load_settings(path,self.config)
            run['pm_schedule']['total_steps']=108
            path.write_text(json.dumps(run))
            with patch('av_rig_design.pipeline.experiment._file_sha256',return_value='6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676'):
                with self.assertRaisesRegex(ValueError,'10008'):
                    load_settings(path,self.config)

    def test_final_comparison_is_plan_only_and_random_camera_count_matches(self):
        with tempfile.TemporaryDirectory() as root:
            selected=Path(root)/'selected.json';nuscenes=Path(root)/'nuscenes.json'
            selected.write_text(json.dumps(dict(rig=self.config['references']['fixed_rig'][:2],provenance='fixture selection')))
            nuscenes.write_text(json.dumps(dict(rig=self.config['references']['fixed_rig'],provenance='fixture nuScenes declaration, not verified geometry')))
            result=comparison_plan(self.config,Path(root)/'plan.json',selected,nuscenes)
            self.assertEqual(result['status'],'prepared_not_evaluated')
            self.assertEqual([len(rig) for rig in result['random_rigs']],[2,2,2])
            self.assertEqual(len(result['unresolved']),3)
            with self.assertRaises(FileExistsError):
                comparison_plan(self.config,Path(root)/'plan.json',selected,nuscenes)

    def test_references_preserve_learning_state_and_keep_all_random_rigs(self):
        class ReferenceFixture(BankFixture):
            def capture_extended_validation(self, rig):
                random.random(); np.random.rand(); torch.rand(1)
                return self.capture(rig, 'design_validation')
        with tempfile.TemporaryDirectory() as root:
            run=fixture_settings(root)
            run['server']['validation_port']=2080
            provider=ReferenceFixture()
            model=VehicleFixture(); model.train()
            environment=SimpleNamespace(perception=model, provider=FreshFixture(), optimizer_steps=0)
            rng=(random.getstate(), np.random.get_state(), torch.get_rng_state())
            state=deepcopy(model.state_dict())
            with patch('av_rig_design.simulation.fresh.load_development_bank',return_value={'maps':{'design_validation':'Town05_Opt'}}), \
                 patch('av_rig_design.simulation.provider.ExclusiveCarlaOwner'), \
                 patch('av_rig_design.simulation.fresh.FreshDevelopmentProvider',return_value=provider):
                result=references(environment,self.config,run)
            assert_equal(self,state,model.state_dict())
            assert_equal(self,rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
            self.assertTrue(model.training)
            self.assertEqual(len(result['random_six']),3)
            self.assertEqual(len(result['layout_changes']),2)
            self.assertTrue(provider.closed)

    def test_uninterrupted_and_resumed_two_rollouts_match(self):
        with tempfile.TemporaryDirectory() as root, predictable_placement():
            run=fixture_settings(root)
            run['output']=str(Path(root)/'full');run['stop_timesteps']=36
            execute(self.config,run,components=fixture_components(),reference_fn=rng_preserving_references)
            first=deepcopy(run);first['output']=str(Path(root)/'first');first['stop_timesteps']=18
            execute(self.config,first,components=fixture_components(),reference_fn=rng_preserving_references)
            second=deepcopy(run);second['output']=str(Path(root)/'second')
            second['resume']=str(Path(first['output'])/'checkpoint-00000018')
            execute(self.config,second,components=fixture_components(),reference_fn=rng_preserving_references)
            # The shared native payload covers PM/optimizer/scheduler, provider,
            # FIFO, next policy observation and Python/NumPy/Torch random states.
            full=torch.load(Path(run['output'])/'checkpoint-00000036/training.pt',map_location='cpu')
            restored=torch.load(Path(second['output'])/'checkpoint-00000036/training.pt',map_location='cpu')
            assert_equal(self,full,restored)
            for member in ('policy.pth', 'policy.optimizer.pth'):
                with zipfile.ZipFile(Path(run['output'])/'checkpoint-00000036/policy.zip') as a, \
                     zipfile.ZipFile(Path(second['output'])/'checkpoint-00000036/policy.zip') as b:
                    assert_equal(self,torch.load(io.BytesIO(a.read(member)),map_location='cpu'),
                                 torch.load(io.BytesIO(b.read(member)),map_location='cpu'))
            for current,start,stop in [(run,1,37),(second,19,37)]:
                rows=[json.loads(s) for s in (Path(current['output'])/'progress.jsonl').read_text().splitlines()]
                self.assertEqual([r['decision'] for r in rows],list(range(start,stop)))
                self.assertTrue(all(r['fifo_occupancy'] == len(r['fifo_scene_ids']) for r in rows))
                self.assertTrue(all(len(r['pm_losses']) == r['pm_updated_this_decision'] for r in rows))
                self.assertTrue(all(r['scheduler_steps'] == r['pm_updates'] for r in rows))
            receipt=json.loads((Path(second['output'])/'checkpoint-00000036/checkpoint.json').read_text())
            self.assertEqual(receipt['provenance']['profile']['protocol'],'mucar_v3_fresh_v1')
            self.assertFalse(receipt['provenance']['policy_ortho_init'])
            self.assertEqual(full['environment']['optimizer_steps'],72)
            bad=deepcopy(receipt['provenance']);bad['profile']['ppo']['n_epochs']=2
            second['stop_timesteps']=54;second['resume']=str(Path(second['output'])/'checkpoint-00000036')
            with self.assertRaisesRegex(ValueError,'identity'):_resume_boundary(second,bad)

    def test_batchnorm_mode_is_checkpoint_bound(self):
        with tempfile.TemporaryDirectory() as root, predictable_placement():
            frozen = fixture_settings(root)
            frozen['pm_bn_mode'] = 'frozen_running_stats'
            frozen['output'] = str(Path(root) / 'frozen')
            execute(self.config, frozen, components=fixture_components(),
                reference_fn=fixture_references)
            receipt = json.loads((Path(frozen['output']) / 'checkpoint-00000018' /
                'checkpoint.json').read_text())
            identity = receipt['provenance']['pm_batchnorm']
            self.assertEqual(identity['mode'], 'frozen_running_stats')
            self.assertEqual(len(identity['donor_bn_state_sha256']), 64)
            self.assertEqual(receipt['provenance']['profile']['protocol'], 'mucar_v3_fresh_v1')
            normal = deepcopy(frozen)
            normal['pm_bn_mode'] = 'normal'
            normal['resume'] = str(Path(frozen['output']) / 'checkpoint-00000018')
            normal['output'] = str(Path(root) / 'normal-resume')
            normal['stop_timesteps'] = 36
            with self.assertRaisesRegex(ValueError, 'identity'):
                execute(self.config, normal, components=fixture_components(),
                    reference_fn=fixture_references)


if __name__=='__main__':unittest.main()
