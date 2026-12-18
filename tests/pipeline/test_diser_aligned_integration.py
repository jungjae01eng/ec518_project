"""Synthetic CPU protocol evidence; no completed donor or CARLA success claimed."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from av_rig_design.pipeline.experiment import load_experiment_config
from av_rig_design.pipeline.fresh_experiment import (
    BC_70_30_DONOR_PROTOCOL, BC_90_10_DONOR_PROTOCOL, BC_DONOR_PROTOCOL, DISER_PROTOCOL,
    _donor_options, stage1_sources,
    frozen_rig_comparison, verify_selected_rigs, read_scene_configuration, load_settings)
from av_rig_design.pipeline.environment import MultiTaskCameraEnv
from av_rig_design.evaluation.metrics import evaluate_cases
from tests.fixtures.paths import SOURCE
from tests.fixtures.checkpoints import CheckpointFeatures
from tests.pipeline.test_vehicle_lane_environment import TwoTaskPM, TwoTaskFreshFixture
from tests.pipeline import test_vehicle_lane_end_to_end


class NativeFixture(TwoTaskFreshFixture):
    provenance = dict(protocol=DISER_PROTOCOL, capture_configuration_sha256='b'*64)

    def capture(self, rig, role):
        case = super().capture(rig, role)[0]
        lane, valid = case['targets']['lane_bev'], case['targets']['lane_valid']
        case['metadata'].update(vehicle_target_scope='npc_only', lane_status='native_bc_depth_ground_v1',
            scene_signature=hashlib.sha256(str(self.calls).encode()).hexdigest(),
            requested_npcs=15, actual_npcs=15, npc_actors=[dict(actor_id=i) for i in range(15)],
            lane_teacher_sha256='e'*64, lane_teacher_world_pose_carla=np.eye(4).tolist(),
            lane_evidence=dict(source_frame=10, paint_cells=int(lane.sum()),
                known_negative_cells=int((valid & ~lane.astype(bool)).sum()), unknown_cells=int((~valid).sum())))
        return [case]


class DevelopmentFixture(NativeFixture):
    def capture_extended_validation(self, rig):
        random.random(); np.random.rand(); torch.rand(1)
        self.calls = 0
        cases = []
        for _ in range(2):
            case = self.capture(rig, 'train')[0]
            case['metadata'].update(role='design_validation', split='val', map_name='Town05_Opt')
            cases.append(case)
        return cases


class DiserAlignedIntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = load_experiment_config(SOURCE/'configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml')

    def test_controlled_profiles_and_strict_bc_dispatch(self):
        control = load_experiment_config(SOURCE/'configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml')
        control['environment'].update(objective='joint', reward_weights=dict(vehicle=.5,lane=.5,signal=0.))
        self.assertEqual(control, self.config)
        self.assertEqual(self.config['perception']['loss_coefficients'],
            dict(vehicle=1., lane=1., signal=0.))
        self.assertEqual(self.config['perception']['stage1_donor_protocol'], BC_70_30_DONOR_PROTOCOL)
        options = _donor_options(self.config, dict(stage1_checkpoint_sha256='a'*64, donor_protocol=BC_70_30_DONOR_PROTOCOL))
        self.assertEqual(options['expected_training_sources'], stage1_sources(self.config))
        self.assertEqual(options['donor_protocol'], BC_70_30_DONOR_PROTOCOL)
        self.assertEqual(options['expected_protocol'], BC_70_30_DONOR_PROTOCOL)
        for wrong in (None, BC_DONOR_PROTOCOL, BC_90_10_DONOR_PROTOCOL, 'v2_scc9120376_vehicle_lane_exploratory_v1'):
            with self.assertRaisesRegex(ValueError, 'completed B.C'):
                _donor_options(self.config, dict(stage1_checkpoint_sha256='a'*64, donor_protocol=wrong))
        scene = read_scene_configuration(SOURCE/'configs/mucar_v3_diser_vehicle_lane_scene.yaml')
        self.assertEqual(scene['protocol'], DISER_PROTOCOL)

    def test_vehicle90_pilot_is_explicit_for_both_initializers(self):
        from av_rig_design.perception.stage1_donor import VEHICLE90_SHA256
        config = deepcopy(self.config)
        config['perception']['stage1_donor_protocol'] = BC_90_10_DONOR_PROTOCOL
        options = _donor_options(config, dict(stage1_checkpoint_sha256=VEHICLE90_SHA256,
                                               donor_protocol=BC_90_10_DONOR_PROTOCOL))
        self.assertEqual(options['donor_protocol'], BC_90_10_DONOR_PROTOCOL)
        self.assertEqual(options['expected_protocol'], BC_90_10_DONOR_PROTOCOL)
        self.assertEqual(options['expected_sha256'], VEHICLE90_SHA256)
        self.assertEqual(options['expected_training_sources'], stage1_sources(self.config))
        with self.assertRaisesRegex(ValueError, 'completed B.C'):
            _donor_options(config, dict(stage1_checkpoint_sha256=VEHICLE90_SHA256,
                                        donor_protocol=BC_70_30_DONOR_PROTOCOL))

    def test_frozen_reference_check_preserves_incomplete_on_failure(self):
        from types import SimpleNamespace
        from av_rig_design.pipeline.fresh_experiment import reference_check
        for capture_fails, close_fails in ((False, False), (True, False), (False, True)):
            with self.subTest(capture_fails=capture_fails, close_fails=close_fails), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                calls = []
                def close():
                    calls.append('close')
                    if close_fails:
                        raise RuntimeError('environment cleanup failed')
                environment = SimpleNamespace(close=close)
                settings = dict(output=str(root/'references'), stage1_checkpoint_sha256='a'*64,
                    donor_protocol=BC_70_30_DONOR_PROTOCOL)
                with patch('av_rig_design.pipeline.experiment._prepare_run',
                           return_value=(environment, None, {'runner_source_sha256': {'runner': 'b'*64}})), \
                     patch('av_rig_design.pipeline.fresh_experiment.references',
                           side_effect=RuntimeError('reference capture failed') if capture_fails else None,
                           return_value={'fixed_one': {}, 'fixed_six': {}, 'random_six': []}):
                    if capture_fails or close_fails:
                        with self.assertRaises(RuntimeError):
                            reference_check(self.config, settings)
                        self.assertTrue((root/'references/INCOMPLETE').is_file())
                        self.assertTrue((root/'references/failure.json').is_file())
                        self.assertFalse((root/'references/references.json').exists())
                    else:
                        result = reference_check(self.config, settings)
                        self.assertEqual(result['status'], 'completed_frozen_development_check')
                        self.assertEqual(result['donor_protocol'], BC_70_30_DONOR_PROTOCOL)
                        self.assertTrue((root/'references/references.json').is_file())
                        self.assertFalse((root/'references/INCOMPLETE').exists())
                self.assertEqual(calls, ['close'])

    def test_native_bank_matches_nested_train_acquisition(self):
        from av_rig_design.simulation.fresh import FreshDiserVehicleLaneProvider

        scene_path = SOURCE/'configs/mucar_v3_diser_vehicle_lane_scene.yaml'
        provider = FreshDiserVehicleLaneProvider(read_scene_configuration(scene_path))
        try:
            train_acquisition = deepcopy(provider.provenance)
        finally:
            provider.close()
        # The native DEV bank records static replay provenance at top level and
        # embeds the distinct fresh TRAIN protocol it was prepared against.
        bank = dict(provenance=dict(protocol='native_development',
            scene_behavior='fixed DEV anchors',train_acquisition=train_acquisition),
            maps=dict(design_validation='Town05_Opt'))
        self.assertNotEqual(bank['provenance'], train_acquisition)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root/'training.pt'; checkpoint.write_bytes(b'synthetic admission fixture')
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            dataset = root/'dataset'; dataset.mkdir()
            manifest = dataset/'manifest.json'; manifest.write_text('{}')
            settings = dict(version=1,dataset_root=str(dataset),panels=str(manifest),
                canonical_annotations=None,perception_checkpoint=str(checkpoint),
                policy_initializer=str(checkpoint),stage1_checkpoint_sha256=digest,
                donor_protocol=BC_70_30_DONOR_PROTOCOL,
                pm_schedule=dict(max_lr=.0004,weight_decay=.01,total_steps=10008),
                chunk_timesteps=18,stop_timesteps=18,perception_device='cpu',policy_device='cpu',
                output=str(root/'references'),resume=None,fresh_scene=str(scene_path.resolve()),
                server=dict(host='127.0.0.1',port=2070,owned=True,validation_port=2080))
            path = root/'settings.json'; path.write_text(json.dumps(settings))
            with patch('av_rig_design.pipeline.fresh_experiment._provider_types',
                       return_value=(FreshDiserVehicleLaneProvider,None,lambda unused: bank)), \
                 patch('av_rig_design.perception.stage1_donor.inspect_bc_donor') as donor_check:
                self.assertEqual(load_settings(path,self.config)['donor_protocol'],BC_70_30_DONOR_PROTOCOL)
                donor_check.assert_called_once()
                changed = deepcopy(train_acquisition)
                changed['requested_npcs'] = 14
                bank['provenance']['train_acquisition'] = changed
                with self.assertRaisesRegex(ValueError,'TRAIN and development lane acquisition'):
                    load_settings(path,self.config)
                del bank['provenance']['train_acquisition']
                with self.assertRaisesRegex(ValueError,'TRAIN and development lane acquisition'):
                    load_settings(path,self.config)

    def test_native_unknown_lane_keeps_vehicle_reward_and_two_updates(self):
        provider = NativeFixture()
        original = provider.capture
        def empty(rig, role):
            cases = original(rig, role)
            case = cases[0]
            case['targets']['lane_bev'][:] = 0
            case['targets']['lane_valid'][:] = False
            case['metadata']['lane_evidence'].update(paint_cells=0, known_negative_cells=0, unknown_cells=40000)
            return cases
        provider.capture = empty
        pm = TwoTaskPM()
        optimizer = torch.optim.AdamW(pm.parameters(),lr=.0004)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0004,total_steps=10008)
        env = MultiTaskCameraEnv(pm, optimizer, scheduler, provider,
            loss_coefficients=self.config['perception']['loss_coefficients'], **self.config['environment'])
        self.addCleanup(env.close)
        _, reward, _, info = env.step(np.ones(7))
        self.assertEqual(env.optimizer_steps, 2)
        self.assertEqual(env.scheduler.last_epoch, 2)
        self.assertEqual(info['evaluation']['scores']['lane'], 0.)
        self.assertEqual(info['evaluation']['counts']['lane']['known_cells'], 0)
        self.assertEqual(info['evaluation']['lane_unknown_scenes'], 1)
        self.assertAlmostEqual(reward,.5*info['evaluation']['scores']['vehicle'])
        self.assertEqual(float(pm.lane.grad),0.)
        self.assertNotEqual(float(pm.vehicle.grad),0.)
        old_case = deepcopy(env.fresh_fifo[0])
        old_case['metadata']['fresh_scene_protocol']='mucar_v3_vehicle_lane_fresh_v1'
        with self.assertRaisesRegex(ValueError,'known lane'):
            evaluate_cases(pm,[old_case],supervision='vehicle_lane')

    def test_native_protocol_recovery_matches_uninterrupted_fixture(self):
        helper = test_vehicle_lane_end_to_end.VehicleLaneEndToEndTest()
        helper.config = self.config
        def components():
            return TwoTaskPM(),NativeFixture(),dict(features_extractor_class=CheckpointFeatures,net_arch=[8])
        with patch('tests.pipeline.test_vehicle_lane_end_to_end.components',side_effect=components):
            helper._check_recovery(BC_70_30_DONOR_PROTOCOL)

    def test_actual_rigs_are_scored_frozen_on_identical_development_targets(self):
        selected = {name:dict(rig=deepcopy(self.config['references']['fixed_rig'][:count]),
                    provenance=dict(selection='synthetic CPU fixture'))
                    for name,count in [('vehicle_selected',1),('joint_selected',3)]}
        provider = DevelopmentFixture()
        before=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        result=frozen_rig_comparison(TwoTaskPM(),provider,self.config,selected)
        self.assertEqual(len(result['candidates']),14)
        self.assertTrue(result['state_unchanged'])
        self.assertEqual(len(result['paired_differences']),11)
        self.assertEqual(random.getstate(),before[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1],before[1][1]))
        self.assertTrue(torch.equal(torch.get_rng_state(),before[2]))
        self.assertEqual(result['candidates']['joint_selected']['camera_count'],3)
        original=provider.capture_extended_validation
        def mismatch(rig):
            rows=original(rig)
            if len(rig)==3:
                rows[0]['targets']['vehicle_bev'][0,0,0,0]=1
            return rows
        provider.capture_extended_validation=mismatch
        with self.assertRaisesRegex(ValueError,'targets or lane validity'):
            frozen_rig_comparison(TwoTaskPM(),provider,self.config,selected)

    def test_comparison_preserves_primary_and_records_cleanup_failures(self):
        from av_rig_design.pipeline.fresh_experiment import evaluate_selected_rigs
        from types import SimpleNamespace
        for capture_fails,close_fails in ((True,True),(False,True),(False,False)):
            with self.subTest(capture_fails=capture_fails,close_fails=close_fails), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                selection=root/'selected.json'
                selection.write_text(json.dumps({'vehicle_selected':{},'joint_selected':{}}))
                bank=root/'bank.json';bank.write_text('{}')
                settings=dict(resume=None,stage1_checkpoint_sha256='a'*64,donor_protocol=BC_70_30_DONOR_PROTOCOL,
                    perception_checkpoint='diagnostic fixture',perception_device='cpu',panels=str(bank),
                    server=dict(host='fixture',validation_port=2080),output=str(root/'out'))
                closes=[]
                def close():
                    closes.append(True)
                    if close_fails:raise RuntimeError('fixture close failed')
                provider=SimpleNamespace(close=close)
                primary=RuntimeError('fixture evaluation failed')
                with patch('av_rig_design.pipeline.fresh_experiment.verify_selected_rigs',return_value={'scope':'synthetic fixture'}), \
                     patch('av_rig_design.perception.stage1_donor.load_bc_donor',return_value=SimpleNamespace(stage1_provenance={})), \
                     patch('av_rig_design.pipeline.fresh_experiment._provider_types',return_value=(None,lambda *a:provider,lambda p:{'maps':{}})), \
                     patch('av_rig_design.simulation.provider.ExclusiveCarlaOwner'), \
                     patch('av_rig_design.pipeline.fresh_experiment.frozen_rig_comparison',side_effect=primary if capture_fails else None,return_value={}):
                    if capture_fails or close_fails:
                        with self.assertRaises(RuntimeError) as caught:
                            evaluate_selected_rigs(self.config,settings,selection)
                        if capture_fails:self.assertIs(caught.exception,primary)
                        failure=json.loads((root/'out/failure.json').read_text())
                        self.assertEqual(len(failure['cleanup_errors']),int(close_fails))
                        self.assertTrue((root/'out/INCOMPLETE').exists())
                        self.assertFalse((root/'out/comparison.json').exists())
                    else:
                        evaluate_selected_rigs(self.config,settings,selection)
                        self.assertTrue((root/'out/comparison.json').exists())
                        self.assertFalse((root/'out/INCOMPLETE').exists())
                self.assertEqual(closes,[True])

    def test_selected_geometry_bound_to_completed_episode_and_common_donor(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); selections={}
            for name,objective in [('vehicle_selected','vehicle'),('joint_selected','joint')]:
                run=root/name;run.mkdir();bundle=run/'checkpoint-00000018';bundle.mkdir()
                rig=deepcopy(self.config['references']['fixed_rig'][:3])
                ledger=run/'transitions.jsonl'
                ledger.write_text(json.dumps(dict(timestep=6,terminal=True,information=dict(requested_rig=rig)))+'\n')
                (run/'summary.json').write_text(json.dumps(dict(status='completed_bounded_run',timesteps=18)))
                hashes={}
                for filename in ('policy.zip','training.pt'):
                    (bundle/filename).write_bytes(b'synthetic fixture only')
                    hashes[filename]=hashlib.sha256((bundle/filename).read_bytes()).hexdigest()
                cfg=deepcopy(self.config)
                cfg['environment'].update(objective=objective,reward_weights=dict(vehicle=1. if objective=='vehicle' else .5,lane=0. if objective=='vehicle' else .5,signal=0.))
                provenance=dict(profile=cfg,scope='bounded_live_development',donor_protocol=BC_70_30_DONOR_PROTOCOL,pm_handoff=dict(protocol=BC_70_30_DONOR_PROTOCOL),
                    runner_source_sha256={'runner':'c'*64},inputs=dict(perception_checkpoint='a'*64,policy_initializer='a'*64,panels='d'*64,canonical_annotations=None),
                    provider=dict(protocol=DISER_PROTOCOL,configuration=dict(seed=2022,map_name='Town03_Opt',assets={'calibration':'e'*64})),
                    pm_schedule=dict(max_lr=.0004,weight_decay=.01,total_steps=10008),
                    chunk_timesteps=18,policy_ortho_init=False,devices=dict(perception_device='cpu',policy_device='cpu'),
                    development_acquisition_compatibility=dict(protocol='native-development',cohort='four-layouts'))
                (bundle/'checkpoint.json').write_text(json.dumps(dict(format_version=1,chunk_size=18,timesteps=18,sha256=hashes,provenance=provenance)))
                selections[name]=dict(rig=rig,provenance=dict(run=str(run),decision=6,
                    transitions_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()))
            verified=verify_selected_rigs(selections,self.config,'a'*64)
            self.assertEqual(verified['completed_timesteps'],18)
            self.assertEqual(verified['budget_scope'],'bounded_development_search')
            receipt_path=root/'joint_selected/checkpoint-00000018/checkpoint.json'
            original=json.loads(receipt_path.read_text())
            # Runtime settings live outside the YAML profile and must not hide
            # extra interventions in a purported reward-only comparison.
            changes=[('pm_batchnorm',dict(mode='frozen_running_stats')),
                     ('pm_schedule',dict(max_lr=.001,weight_decay=.01,total_steps=10008)),
                     ('provider',dict(protocol=DISER_PROTOCOL,configuration={'seed':99})),
                     ('development_acquisition_compatibility',dict(protocol='different-development')),
                     ('inputs',dict(perception_checkpoint='a'*64,policy_initializer='a'*64,panels='f'*64,canonical_annotations=None))]
            for key,value in changes:
                changed=deepcopy(original);changed['provenance'][key]=value
                receipt_path.write_text(json.dumps(changed))
                with self.subTest(runtime_field=key), self.assertRaisesRegex(ValueError,'runtime protocol'):
                    verify_selected_rigs(selections,self.config,'a'*64)
            receipt_path.write_text(json.dumps(original))
            summary_path=root/'joint_selected/summary.json'
            summary_path.write_text(json.dumps(dict(status='completed_bounded_run',timesteps=36)))
            with self.assertRaisesRegex(ValueError,'completed budget'):
                verify_selected_rigs(selections,self.config,'a'*64)
            summary_path.write_text(json.dumps(dict(status='completed_bounded_run',timesteps=18)))
            # Relocating machine paths cannot itself invalidate semantic identity.
            relocated=deepcopy(original)
            relocated['provenance']['devices']={'perception_device':'cpu','policy_device':'cpu'}
            relocated['provenance']['fresh_scene_spec_sha256']='9'*64
            relocated['provenance']['pm_batchnorm']={'mode':'normal','donor_checkpoint_sha256':'a'*64}
            receipt_path.write_text(json.dumps(relocated))
            verify_selected_rigs(selections,self.config,'a'*64)
            receipt_path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError,'common donor'):
                verify_selected_rigs(selections,self.config,'b'*64)
            selections['vehicle_selected']['rig'][0][0]+=.01
            with self.assertRaisesRegex(ValueError,'geometry'):
                verify_selected_rigs(selections,self.config,'a'*64)


if __name__=='__main__':
    unittest.main()
