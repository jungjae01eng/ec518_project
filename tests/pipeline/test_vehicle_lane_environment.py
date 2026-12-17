"""Two-task fresh environment accounting; synthetic CPU evidence, never CARLA."""
from copy import deepcopy
from pathlib import Path
import unittest
import tempfile
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from av_rig_design.pipeline.environment import MultiTaskCameraEnv
from av_rig_design.pipeline.experiment import load_experiment_config, _resume_boundary
from av_rig_design.pipeline.fresh_experiment import validate_config, stage1_sources, capture_check
from av_rig_design.camera_design.rewards import objective_reward
from av_rig_design.evaluation.metrics import evaluate_cases
from av_rig_design.perception.training import supervised_fifo_update
from tests.fixtures.pipeline import CaptureProvider
from tests.fixtures.paths import SOURCE


class TwoTaskPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.vehicle = nn.Parameter(torch.tensor(.2))
        self.lane = nn.Parameter(torch.tensor(.2))

    def forward(self, inputs):
        assert set(inputs) == {'image', 'intrinsics', 'extrinsics'}
        return dict(bev=self.vehicle.expand(1, 1, 200, 200), lane=self.lane.expand(1, 1, 200, 200))


class TwoTaskFreshFixture(CaptureProvider):
    provenance = dict(protocol='mucar_v3_vehicle_lane_fresh_v1', capture_configuration_sha256='b'*64)
    partitions = dict(train=[('whole-map:Town03_Opt', -1)],
                      design_validation=[('whole-map:Town05_Opt', -1)], test=[('whole-map:Town04_Opt', -1)])

    def capture(self, rig, role):
        if role != 'train':
            raise AssertionError('Development data entered TRAIN')
        self.calls += 1
        case = self.case(rig, role, 0)
        case['targets'] = {k: case['targets'][k] for k in ('vehicle_bev', 'lane_bev', 'lane_valid')}
        case['targets']['vehicle_bev'][:, :, :self.calls, :] = 0
        metadata = case['metadata']
        for key in list(metadata):
            if key.startswith('signal_'):
                del metadata[key]
        metadata.update(scene_id='two-task-' + str(self.calls), scene_signature='scene-' + str(self.calls),
            task_scope='vehicle_lane', vehicle_target_scope='npc_and_static_vehicle_components_excluding_ego',
            fresh_scene_protocol=self.provenance['protocol'], map_name='Town03_Opt', map_fingerprint='a'*64,
            capture_configuration_sha256='b'*64, lane_review_sha256='c'*64,
            lane_negative_mask_sha256='d'*64, lane_catalog_sha256='e'*64,
            lane_status='reviewed_scoped', layout_id='fixture', approach_id='anchor0', lane_review_approach_id='anchor0',
            ego_world_pose_carla=np.eye(4).tolist(), lane_review_ego_pose_carla=np.eye(4).tolist(),
            teacher_frame_ids=[10]*3, semantic_frame_ids=[10]*len(rig), depth_frame_ids=[10]*len(rig))
        return [case]


def make_two_task(objective='joint'):
    model = TwoTaskPM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10008)
    return MultiTaskCameraEnv(model, optimizer, scheduler, TwoTaskFreshFixture(), supervision='vehicle_lane',
        objective=objective, reward_weights=dict(vehicle=1. if objective=='vehicle' else .5,
                                               lane=0. if objective=='vehicle' else .5, signal=0.),
        loss_coefficients=dict(vehicle=1.,lane=1.,signal=0.),
        transition_protocol='mucar_v3_vehicle_lane_fresh_v1')


class VehicleLaneEnvironmentTest(unittest.TestCase):
    def test_profiles_differ_only_in_reward_and_pin_same_sources(self):
        control = load_experiment_config(SOURCE/'configs/mucar_v3_vehicle_lane_vehicle_reward.yaml')
        joint = load_experiment_config(SOURCE/'configs/mucar_v3_vehicle_lane_joint_reward.yaml')
        self.assertEqual(stage1_sources(control), stage1_sources(joint))
        control['environment']['objective'] = joint['environment']['objective']
        control['environment']['reward_weights'] = joint['environment']['reward_weights']
        self.assertEqual(control, joint)
        bad=deepcopy(joint);bad['perception']['stage1_source_manifest_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'source manifest'):validate_config(bad)

    def test_explicit_rewards_and_prefit_then_two_updates(self):
        for objective,expected in (('joint',(.995+.5)/2),('vehicle',.995)):
            env=make_two_task(objective);self.addCleanup(env.close)
            env.step(-np.ones(7))
            self.assertEqual(env.optimizer_steps,0)
            original=evaluate_cases;steps=[]
            def score(*args,**kwargs):
                steps.append(env.optimizer_steps)
                return original(*args,**kwargs)
            with patch('av_rig_design.pipeline.environment.evaluate_cases',side_effect=score):
                _,reward,_,info=env.step(np.ones(7))
            self.assertEqual(steps,[0])
            self.assertAlmostEqual(reward,expected)
            self.assertAlmostEqual(info['reward_components']['lane'],.5)
            self.assertEqual(env.optimizer_steps,2)
            self.assertEqual(env.scheduler.last_epoch,2)
            self.assertEqual(info['validation_scene_ids'],[])
            self.assertIsNotNone(env.perception.lane.grad)
            self.assertIsNotNone(env.perception.vehicle.grad)
            self.assertEqual(objective_reward(info['evaluation'],'lane',dict(lane=1.)),.5)

    def test_fifo_mixed_counts_persists_and_evicts_oldest(self):
        env=make_two_task();self.addCleanup(env.close)
        for _ in range(6):env.step(np.ones(7))
        self.assertEqual([c['inputs']['image'].shape[1] for c in env.fresh_fifo],[1,2,3,4,5,6])
        env.reset();env.step(np.ones(7))
        self.assertEqual([c['metadata']['scene_id'] for c in env.fresh_fifo],['two-task-'+str(i) for i in range(2,8)])
        self.assertEqual(env.optimizer_steps,14)
        self.assertTrue(all(set(c['targets'])=={'vehicle_bev','lane_bev','lane_valid'} for c in env.fresh_fifo))

    def test_each_retained_lane_example_contributes_gradient(self):
        provider=TwoTaskFreshFixture();rig=[[0.,0.,1.5,0.,0.,90.]]
        cases=[provider.capture(rig*n,'train')[0] for n in range(1,7)]
        def grad(rows):
            model=TwoTaskPM();optimizer=torch.optim.SGD(model.parameters(),lr=0.)
            supervised_fifo_update(model,rows,optimizer,supervision='vehicle_lane',
                loss_coefficients=dict(vehicle=1.,lane=1.,signal=0.))
            return model.lane.grad.clone()
        original=grad(cases)
        for index in range(6):
            changed=deepcopy(cases);changed[index]['targets']['lane_bev'][:]=0
            self.assertFalse(torch.equal(original,grad(changed)),index)

    def test_resume_rejects_task_reward_bn_labels_sources_and_donor_changes(self):
        env=make_two_task();self.addCleanup(env.close)
        env.step(np.ones(7));state=env.state_dict()
        for key,value in [('supervision','vehicle'),('reward_weights',dict(vehicle=1.,lane=0.,signal=0.)),
                          ('bn_adaptation','frozen_running_stats'),('transition_protocol','mucar_v3_fresh_v1')]:
            changed=deepcopy(state);changed['configuration'][key]=value
            with self.assertRaises(ValueError):env.load_state_dict(changed)
        changed=deepcopy(state);changed['fresh']['fifo'][0]['targets']['lane_bev'][0,0,0,0]=0
        with self.assertRaisesRegex(ValueError,'lane target integrity'):env.load_state_dict(changed)
        # Bundle provenance is compared before any policy/PM state is applied.
        provenance=dict(profile={'protocol':'mucar_v3_vehicle_lane_fresh_v1'},
            inputs={'perception_checkpoint':'a'*64},runner_source_sha256={'runner.py':'b'*64},
            provider={'lane_review_sha256':'c'*64},pm_batchnorm={'mode':'normal'})
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            hashes={}
            for name in ('policy.zip','training.pt'):
                (root/name).write_bytes(b'fixture receipt payload')
                hashes[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            (root/'checkpoint.json').write_text(json.dumps(dict(format_version=1,sha256=hashes,
                provenance=provenance,chunk_size=18,timesteps=18)))
            settings=dict(resume=str(root),chunk_timesteps=18,stop_timesteps=36)
            self.assertEqual(_resume_boundary(settings,provenance),18)
            for section,key in (('profile','protocol'),('inputs','perception_checkpoint'),
                                ('runner_source_sha256','runner.py'),('provider','lane_review_sha256'),
                                ('pm_batchnorm','mode')):
                changed=deepcopy(provenance);changed[section][key]='incompatible'
                with self.assertRaisesRegex(ValueError,'identity'):_resume_boundary(settings,changed)

    def test_two_capture_completion_requires_cleanup_and_preserves_primary(self):
        config=load_experiment_config(SOURCE/'configs/mucar_v3_vehicle_lane_joint_reward.yaml')
        for capture_fails,cleanup_fails in ((False,False),(False,True),(True,True)):
            with self.subTest(capture_fails=capture_fails,cleanup_fails=cleanup_fails), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);scene=root/'scene.json';scene.write_text('{}')
                output=root/'capture';settings=dict(output=str(output),fresh_scene=str(scene))
                provider=TwoTaskFreshFixture();provider.close_calls=0
                capture=provider.capture
                def acquire(rig,role):
                    if capture_fails:raise RuntimeError('primary capture failure')
                    return capture(rig,role)
                def close():
                    provider.close_calls+=1
                    self.assertFalse((output/'complete.json').exists())
                    self.assertTrue((output/'INCOMPLETE').is_file())
                    if cleanup_fails:raise RuntimeError('owned cleanup failure')
                    provider.closed=True
                with patch.object(provider,'capture',side_effect=acquire), patch.object(provider,'close',side_effect=close), \
                        patch('av_rig_design.simulation.fresh.FreshVehicleLaneProvider',return_value=provider):
                    if capture_fails or cleanup_fails:
                        primary='primary capture failure' if capture_fails else 'owned cleanup failure'
                        with self.assertRaisesRegex(RuntimeError,primary):capture_check(config,settings)
                        self.assertTrue((output/'INCOMPLETE').is_file())
                        self.assertFalse((output/'complete.json').exists())
                        failure=json.loads((output/'failure.json').read_text())
                        self.assertIn(primary,failure['error'])
                        self.assertIn('owned cleanup failure',failure['cleanup_errors'][0]['error'])
                    else:
                        self.assertEqual(capture_check(config,settings)['captures'],2)
                        self.assertFalse((output/'INCOMPLETE').exists())
                        self.assertTrue((output/'complete.json').is_file())
                self.assertEqual(provider.close_calls,1)

    def test_zero_valid_or_missing_lane_fails_before_fit(self):
        for missing in (False,True):
            env=make_two_task('vehicle');self.addCleanup(env.close)
            original=env.provider.capture
            def invalid(rig,role):
                cases=original(rig,role)
                if missing:del cases[0]['targets']['lane_valid']
                else:cases[0]['targets']['lane_valid'][:]=False
                return cases
            with patch.object(env.provider,'capture',side_effect=invalid), self.assertRaises(ValueError):
                env.step(np.ones(7))
            self.assertEqual(env.optimizer_steps,0)
            self.assertEqual(env.fresh_fifo,[])


if __name__=='__main__':unittest.main()
