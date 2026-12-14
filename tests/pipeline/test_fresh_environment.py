"""CPU fixtures for current-scene PPO reward and six-observation PM adaptation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.utils.checkpoint

from av_rig_design.pipeline.environment import MultiTaskCameraEnv
from av_rig_design.perception.training import supervised_fifo_update, capture_perception_training_state, restore_perception_training_state, _scheduler_snapshot
from av_rig_design.evaluation.metrics import evaluate_cases
from tests.fixtures.pipeline import CaptureProvider, TinyPM
from tests.fixtures.checkpoints import assert_equal


class FreshFixture(CaptureProvider):
    provenance = dict(protocol='mucar_v3_fresh_v1', capture_configuration_sha256='a'*64)
    partitions = dict(train=[('whole-map:train-map', -1)],
                      design_validation=[('whole-map:val-map', -1)], test=[('whole-map:test-map', -1)])
    def capture(self, rig, role):
        if role != 'train':
            raise AssertionError('PPO requested development data')
        self.calls += 1
        case = self.case(rig, role, 0)
        case['metadata'].update(scene_id='fresh-' + str(self.calls),
            task_scope='vehicle_only', vehicle_target_scope='npc_only',
            fresh_scene_protocol='mucar_v3_fresh_v1', capture_configuration_sha256='a'*64,
            map_name='train-map', map_fingerprint='b'*64, layout_id='fixture',
            scene_signature='scene-' + str(self.calls))
        case['targets'] = dict(vehicle_bev=case['targets']['vehicle_bev'])
        case['targets']['vehicle_bev'][:, :, :self.calls, :] = 0
        case['inputs']['image'][:] = self.calls / 100.
        return [case]


def make_fresh():
    model = TinyPM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10008)
    return MultiTaskCameraEnv(model, optimizer, scheduler, FreshFixture(),
        supervision='vehicle', objective='vehicle', episode_len=6,
        loss_coefficients=dict(vehicle=1., lane=0., signal=0.),
        transition_protocol='mucar_v3_fresh_v1')


class FreshEnvironmentTest(unittest.TestCase):
    def test_empty_skip_and_prefit_same_scene_then_nonempty_skip_captures(self):
        env = make_fresh(); self.addCleanup(env.close)
        _, reward, _, _ = env.step(-np.ones(7))
        self.assertEqual(reward, 0.)
        self.assertEqual(env.provider.calls, 0)
        self.assertEqual(env.optimizer_steps, 0)
        original = evaluate_cases
        before = []
        def scoring(model, cases, **kw):
            before.append(env.optimizer_steps)
            return original(model, cases, **kw)
        with patch('av_rig_design.pipeline.environment.evaluate_cases', side_effect=scoring):
            obs, reward, _, info = env.step(np.ones(7))
        self.assertEqual(before, [0])
        self.assertEqual(reward, 199/200)
        self.assertEqual(info['training_scene_ids'], ['fresh-1'])
        self.assertEqual(info['validation_scene_ids'], [])
        np.testing.assert_array_equal(obs['image'][:, :1], env.fresh_fifo[-1]['inputs']['image'])
        self.assertEqual(env.optimizer_steps, 2)
        self.assertEqual(env.scheduler.last_epoch, 2)
        env.step(-np.ones(7))
        self.assertEqual(env.provider.calls, 2)
        self.assertEqual(env.optimizer_steps, 4)
        self.assertEqual(len(env.cameras), 1)
        self.assertTrue(all(k == {'image', 'intrinsics', 'extrinsics'} for k in env.perception.seen_keys))
        self.assertFalse(env.perception.training)

    def test_rejected_waypoints_do_not_create_extra_updates_or_transition(self):
        env = make_fresh(); self.addCleanup(env.close)
        original = env.provider.capture
        def admitted_after_collision(rig, role):
            cases = original(rig, role)
            cases[0]['metadata']['ego_spawn_attempts'] = [
                dict(attempt=1, success=False, failure_classification='spawn_collision'),
                dict(attempt=2, success=True)]
            return cases
        with patch.object(env.provider, 'capture', side_effect=admitted_after_collision):
            _, reward, _, info = env.step(np.ones(7))
        self.assertGreater(reward, 0.)
        self.assertEqual(info['training_scene_ids'], ['fresh-1'])
        self.assertEqual(env.steps, 1)
        self.assertEqual(len(env.fresh_fifo), 1)
        self.assertEqual(env.optimizer_steps, 2)
        self.assertEqual(env.scheduler.last_epoch, 2)
        self.assertEqual(env._transition_revision, 1)

        failed = make_fresh(); self.addCleanup(failed.close)
        with patch.object(failed.provider, 'capture',
                          side_effect=RuntimeError('Ego spawn failed after bounded attempts')):
            with self.assertRaisesRegex(RuntimeError, 'bounded attempts'):
                failed.step(np.ones(7))
        self.assertEqual(failed.steps, 0)
        self.assertEqual(failed._transition_revision, 0)
        self.assertEqual(failed.optimizer_steps, 0)
        self.assertEqual(failed.scheduler.last_epoch, 0)
        self.assertEqual(failed.fresh_fifo, [])
        self.assertEqual(failed.fresh_seen_scene_ids, [])

    def test_fifo_survives_episode_reset_and_mixed_camera_counts(self):
        env=make_fresh(); self.addCleanup(env.close)
        for _ in range(6):env.step(np.ones(7))
        self.assertEqual(len(env.cameras), 6)
        self.assertEqual([c['inputs']['image'].shape[1] for c in env.fresh_fifo], [1,2,3,4,5,6])
        env.reset()
        env.step(np.ones(7))
        self.assertEqual([c['metadata']['scene_id'] for c in env.fresh_fifo],
                         ['fresh-'+str(i) for i in range(2,8)])
        self.assertEqual(env.optimizer_steps, 14)

    def test_older_case_changes_gradient_and_mean_loss_scales_equally(self):
        provider=FreshFixture()
        rig=[[0.,0.,1.5,0.,0.,90.]]
        cases=provider.capture(rig,'train')+provider.capture(rig*2,'train')
        losses=[]; grads=[]
        for c in cases:
            model=TinyPM(); opt=torch.optim.SGD(model.parameters(),lr=0.)
            result=supervised_fifo_update(model,[c],opt,loss_coefficients=dict(vehicle=1.,lane=0.,signal=0.))
            losses.append(result['loss']); grads.append(model.vehicle.grad.clone())
        model=TinyPM();opt=torch.optim.SGD(model.parameters(),lr=0.)
        result=supervised_fifo_update(model,cases,opt,loss_coefficients=dict(vehicle=1.,lane=0.,signal=0.))
        self.assertAlmostEqual(result['loss'], sum(losses)/2)
        torch.testing.assert_close(model.vehicle.grad,(grads[0]+grads[1])/2)
        prior=model.vehicle.grad.clone()
        changed=deepcopy(cases);changed[0]['targets']['vehicle_bev'][:]=0
        supervised_fifo_update(model,changed,opt,loss_coefficients=dict(vehicle=1.,lane=0.,signal=0.))
        self.assertFalse(torch.equal(prior,model.vehicle.grad))
        np.testing.assert_array_equal(changed[-1]['targets']['vehicle_bev'],cases[-1]['targets']['vehicle_bev'])

    def test_every_retained_mixed_camera_case_contributes_gradient(self):
        provider=FreshFixture();rig=[[0.,0.,1.5,0.,0.,90.]]
        cases=[provider.capture(rig*count,'train')[0] for count in range(1,7)]
        def gradient(samples):
            model=TinyPM();opt=torch.optim.SGD(model.parameters(),lr=0.)
            supervised_fifo_update(model,samples,opt,loss_coefficients=dict(vehicle=1.,lane=0.,signal=0.))
            return model.vehicle.grad.clone()
        original=gradient(cases)
        for index in range(6):
            changed=deepcopy(cases)
            changed[index]['targets']['vehicle_bev'][:]=0
            self.assertFalse(torch.equal(original,gradient(changed)), index)

    def test_restore_produces_identical_future_training_and_rejects_corruption(self):
        a,b=make_fresh(),make_fresh();self.addCleanup(a.close);self.addCleanup(b.close)
        a.step(np.ones(7));a.step(-np.ones(7))
        state=a.state_dict()
        pm=capture_perception_training_state(a.perception,a.optimizer,a.scheduler,a.optimizer_steps)
        restore_perception_training_state(pm,b.perception,b.optimizer,b.scheduler)
        b.load_state_dict(state)
        ao,ar,ad,ai=a.step(np.ones(7));bo,br,bd,bi=b.step(np.ones(7))
        assert_equal(self,ao,bo);self.assertEqual(ar,br);assert_equal(self,a.state_dict(),b.state_dict())
        assert_equal(self,a.perception.state_dict(),b.perception.state_dict())
        assert_equal(self,a.optimizer.state_dict(),b.optimizer.state_dict())
        assert_equal(self,_scheduler_snapshot(a.scheduler),_scheduler_snapshot(b.scheduler))
        wrong=deepcopy(state);wrong['fresh']['fifo'].reverse()
        with self.assertRaisesRegex(ValueError,'ordering'):b.load_state_dict(wrong)
        wrong=deepcopy(state);wrong['configuration']['transition_protocol']='finite'
        with self.assertRaisesRegex(ValueError,'protocol'):b.load_state_dict(wrong)
        wrong=deepcopy(state);wrong['fresh']['schema']=2
        with self.assertRaisesRegex(ValueError,'schema'):b.load_state_dict(wrong)
        wrong=deepcopy(state)
        wrong['fresh']['fifo'][0]['metadata']['capture_configuration_sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'configuration'):b.load_state_dict(wrong)
        wrong=deepcopy(state);wrong['provider']['map_fingerprint']='c'*64
        with self.assertRaisesRegex(ValueError,'map differs'):b.load_state_dict(wrong)
        wrong=deepcopy(state);wrong['provider']['draw_counter']=3
        with self.assertRaisesRegex(ValueError,'counters differ'):b.load_state_dict(wrong)

    def test_scoring_does_not_change_batchnorm_buffers(self):
        class BufferedPM(TinyPM):
            def __init__(self):
                super().__init__();self.bn=torch.nn.BatchNorm2d(3)
                self.register_buffer('extra',torch.ones(1),persistent=False)
            def forward(self, inputs):
                self.bn(inputs['image'][:,0]);return super().forward(inputs)
        model=BufferedPM();model.train()
        cases=FreshFixture().capture([[0.,0.,1.5,0.,0.,90.]],'train')
        before={n:t.clone() for n,t in list(model.named_parameters())+list(model.named_buffers())}
        evaluate_cases(model,cases,supervision='vehicle')
        self.assertTrue(model.training)
        for n,t in list(model.named_parameters())+list(model.named_buffers()):torch.testing.assert_close(t,before[n])

    def test_full_fifo_frozen_batchnorm_retains_buffers_and_updates_affine(self):
        class CheckpointedPM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.body = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1),
                    torch.nn.BatchNorm2d(3), torch.nn.ReLU())
                self.vehicle = torch.nn.Parameter(torch.tensor(.2))
                with torch.no_grad():
                    self.body[0].weight.fill_(.25)
                    self.body[0].bias.fill_(.1)

            def forward(self, inputs):
                # Backward recomputes the body just like the V3 EfficientNet path.
                image = inputs['image'][:, 0, :, :2, :2]
                features = torch.utils.checkpoint.checkpoint(self.body, image, use_reentrant=False)
                logit = self.vehicle + features.mean((1, 2, 3))
                return dict(bev=logit[:, None, None, None].expand(-1, 1, 200, 200))

        cases = []
        for index in range(6):
            case = FreshFixture().capture([[0., 0., 1.5, 0., 0., 90.]], 'train')[0]
            case['inputs']['image'][:] = .1 + index * .1
            case['targets']['vehicle_bev'][:] = index % 2
            cases.append(case)
        torch.manual_seed(17)
        frozen = CheckpointedPM().eval()
        normal = deepcopy(frozen)
        before = {name: value.clone() for name, value in frozen.named_buffers()}
        affine_before = frozen.body[1].weight.detach().clone()
        vehicle_before = frozen.vehicle.detach().clone()
        coefficients = dict(vehicle=1., lane=0., signal=0.)
        frozen_opt = torch.optim.AdamW(frozen.parameters(), lr=.01)
        normal_opt = torch.optim.AdamW(normal.parameters(), lr=.01)
        frozen_report = supervised_fifo_update(frozen, cases, frozen_opt,
            loss_coefficients=coefficients, batchnorm_mode='frozen_running_stats')
        normal_report = supervised_fifo_update(normal, cases, normal_opt,
            loss_coefficients=coefficients, batchnorm_mode='normal')
        self.assertEqual(frozen_report['observations'], 6)
        self.assertEqual(len(frozen_report['per_sample']['vehicle']), 6)
        self.assertGreater(len(set(round(x, 8) for x in frozen_report['per_sample']['vehicle'])), 1)
        self.assertEqual(len(normal_report['per_sample']['vehicle']), 6)
        for name, value in frozen.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertEqual(int(normal.body[1].num_batches_tracked), 12)
        self.assertIsNotNone(frozen.body[1].weight.grad)
        self.assertIsNotNone(frozen.vehicle.grad)
        self.assertGreater(float(frozen.body[1].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(frozen.vehicle.grad.abs().sum()), 0.)
        self.assertFalse(torch.equal(frozen.body[1].weight, affine_before))
        self.assertFalse(torch.equal(frozen.vehicle, vehicle_before))
        self.assertFalse(frozen.training)
        self.assertFalse(frozen.body[1].training)
        scored_before = {name: value.clone() for name, value in frozen.named_buffers()}
        evaluate_cases(frozen, [cases[0]], supervision='vehicle')
        for name, value in frozen.named_buffers():
            torch.testing.assert_close(value, scored_before[name], rtol=0, atol=0)

        with self.assertRaisesRegex(ValueError, 'BatchNorm adaptation mode'):
            supervised_fifo_update(frozen, cases, frozen_opt,
                loss_coefficients=coefficients, batchnorm_mode='unknown')

    def test_action_boundaries_and_eighteen_decision_update_accounting(self):
        env=make_fresh(); self.addCleanup(env.close)
        for episode in range(3):
            env.reset()
            for decision in range(6):
                action=np.ones(7) if decision % 2 else np.array([1., -1., -1., -1., -1., -1., -1.])
                _, _, done, info=env.step(action)
                self.assertEqual(done,decision==5)
                self.assertEqual(info['physical_camera_count'],decision+1)
                self.assertEqual(info['fitted_scene_ids'],[info['fifo_scene_ids']]*2)
                if decision==0:
                    np.testing.assert_array_equal(env.cameras[0],np.array(env.ranges[1:])[:,0])
                elif decision==1:
                    np.testing.assert_array_equal(env.cameras[1],np.array(env.ranges[1:])[:,1])
            with self.assertRaisesRegex(ValueError,'capacity'):
                env._apply_action(np.ones(7))
            self.assertEqual(len(env.cameras),6)
        self.assertEqual(env.optimizer_steps,36)
        self.assertEqual(env.scheduler.last_epoch,36)
        self.assertEqual(len(env.fresh_fifo),6)

    def test_horizon_and_reused_scene_fail_closed(self):
        env=make_fresh();self.addCleanup(env.close)
        env.scheduler.last_epoch=10007
        with self.assertRaisesRegex(ValueError,'horizon'):env.step(np.ones(7))
        self.assertEqual(env.provider.calls,0)
        env=make_fresh();self.addCleanup(env.close)
        env.step(np.ones(7));env.provider.calls=0
        with self.assertRaisesRegex(ValueError,'reused'):env.step(-np.ones(7))
        self.assertEqual(env.optimizer_steps,2)
        with self.assertRaisesRegex(RuntimeError,'failed'):env.step(-np.ones(7))

if __name__ == '__main__':unittest.main()
