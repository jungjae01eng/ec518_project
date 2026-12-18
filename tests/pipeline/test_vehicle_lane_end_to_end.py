"""Real CPU PPO plumbing with explicitly synthetic two-task perception/capture."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from av_rig_design.pipeline.experiment import load_experiment_config, _resume_boundary
from av_rig_design.pipeline.fresh_experiment import execute, prepare
from av_rig_design.perception.cvt import V2_EXPLORATORY
from tests.fixtures.checkpoints import CheckpointFeatures
from tests.fixtures.paths import SOURCE
from tests.pipeline.test_experiment import predictable_placement
from tests.pipeline.test_fresh_experiment import (
    assert_checkpoint_state_equal, fixture_settings, rng_preserving_references)
from tests.pipeline.test_vehicle_lane_environment import TwoTaskPM, TwoTaskFreshFixture


def components():
    return TwoTaskPM(), TwoTaskFreshFixture(), dict(
        features_extractor_class=CheckpointFeatures, net_arch=[8])


class VehicleLaneEndToEndTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = load_experiment_config(
            SOURCE/'configs/mucar_v3_vehicle_lane_joint_reward.yaml')

    def check_pair(self, output, step):
        pair = output/('checkpoint-%08d' % step)
        receipt = json.loads((pair/'checkpoint.json').read_text())
        self.assertEqual(receipt['timesteps'], step)
        self.assertFalse((pair/'INCOMPLETE').exists())
        self.assertEqual(set(receipt['sha256']), {'policy.zip', 'training.pt'})
        for name, expected in receipt['sha256'].items():
            self.assertEqual(hashlib.sha256((pair/name).read_bytes()).hexdigest(), expected)
        return pair

    def test_real_ppo18_and_recovery36_equal_uninterrupted(self):
        self._check_recovery()

    def test_exploratory_donor_identity_survives_recovery_and_rejects_crossover(self):
        self._check_recovery(V2_EXPLORATORY)

    @unittest.skipUnless(os.environ.get('EC518_V2_DONOR'), 'Requires archived SCC 9120376 checkpoint')
    def test_native_exploratory_encoder_rebind_and_fresh_counters(self):
        from stablebaselines3 import PPO
        from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
        from av_rig_design.camera_design.ppo import (
            learn_multitask_chunk, load_multitask_checkpoint, save_multitask_checkpoint)
        from av_rig_design.perception.cvt import V2_CHECKPOINT_SHA256
        from av_rig_design.pipeline.experiment import _prepare_run
        from av_rig_design.pipeline.fresh_experiment import load_components

        # Empty fixture gates exercise the native policy serializer without rendering
        # or forwarding synthetic images through the real perception network.
        with tempfile.TemporaryDirectory() as root:
            settings = fixture_settings(root)
            donor = os.environ['EC518_V2_DONOR']
            settings.update(donor_protocol=V2_EXPLORATORY, stage1_checkpoint_sha256=V2_CHECKPOINT_SHA256,
                            perception_checkpoint=donor, policy_initializer=donor)

            def construct():
                pm, provider, policy = load_components(self.config, settings, 'cpu')
                provider.close()
                env, model, provenance = _prepare_run(self.config, settings, admission=True,
                    components=(pm, TwoTaskFreshFixture(), policy))
                self.addCleanup(env.close)
                # The dummy capture provider is injected, but the saved class is native.
                provenance['scope'] = 'native_encoder_cpu_fixture'
                return env, model, provenance

            with predictable_placement(present=False):
                env, model, provenance = construct()
            learn_multitask_chunk(model, 18)
            self.assertEqual(env.optimizer_steps, 0)
            pair = save_multitask_checkpoint(Path(root)/'pair', model, provenance)
            restored_env, _, expected = construct()
            # Same-process cloudpickle caching can hide a missing rebind on restart.
            with patch.object(PPO, 'load', wraps=PPO.load) as load:
                restored = load_multitask_checkpoint(pair, restored_env, expected_provenance=expected)
            custom = load.call_args.kwargs['custom_objects']
            self.assertIs(custom['policy_kwargs']['features_extractor_class'], BEVFeatureExtractor)
            self.assertIs(type(restored.policy.features_extractor), BEVFeatureExtractor)
            self.assertEqual(restored.policy.features_extractor.encoder_provenance['protocol'], V2_EXPLORATORY)
            for key, tensor in model.policy.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.policy.state_dict()[key]), key)
            bad_env, _, _ = construct()
            bad_env.provider.draw_counter = 1
            with self.assertRaisesRegex(ValueError, 'Fresh provider'):
                load_multitask_checkpoint(pair, bad_env, expected_provenance=expected)

    def _check_recovery(self, protocol=None):
        # RNG-consuming reference fixtures restore their state, just like real DEV.
        # Native PPO, optimizer, scheduler and checkpoint code are not mocked.
        def execute_fixture(settings):
            parts = components()
            if protocol:
                parts[0].stage1_provenance = dict(protocol=protocol, exploratory=True)
            return execute(self.config, settings, components=parts, reference_fn=rng_preserving_references)

        with tempfile.TemporaryDirectory() as root, predictable_placement():
            full = fixture_settings(root)
            full.update(output=str(Path(root)/'full'), stop_timesteps=36)
            if protocol:
                full.update(donor_protocol=protocol,
                            stage1_checkpoint_sha256=hashlib.sha256(Path(full['perception_checkpoint']).read_bytes()).hexdigest())
            execute_fixture(full)
            first = deepcopy(full)
            first.update(output=str(Path(root)/'first'), stop_timesteps=18)
            result = execute_fixture(first)
            self.assertEqual(result['timesteps'], 18)
            self.assertEqual(result['pm_optimizer_steps'], 36)
            pair = self.check_pair(Path(first['output']), 18)
            second = deepcopy(full)
            second.update(output=str(Path(root)/'second'), resume=str(pair))
            if protocol:
                provenance = json.loads((pair/'checkpoint.json').read_text())['provenance']
                self.assertEqual(provenance['donor_protocol'], protocol)
                self.assertEqual(provenance['pm_handoff']['protocol'], protocol)
                del provenance['donor_protocol']
                with self.assertRaisesRegex(ValueError, 'identity'):
                    _resume_boundary(second, provenance)
                with self.assertRaisesRegex(ValueError, 'fresh two-task'):
                    prepare(self.config, None, None, None, None, None, original='fixture', donor_protocol=protocol)
            result = execute_fixture(second)
            if protocol:
                self.assertEqual(result['donor_protocol'], protocol)
            self.assertEqual(result['initial_timesteps'], 18)
            self.assertEqual(result['timesteps'], 36)
            self.assertEqual(result['pm_optimizer_steps'], 72)
            self.assertEqual(result['distinct_train_targets'], 36)
            restored = self.check_pair(Path(second['output']), 36)
            assert_checkpoint_state_equal(self, Path(full['output'])/'checkpoint-00000036', restored)
            for run, start in ((first, 1), (second, 19)):
                output = Path(run['output'])
                rows = [json.loads(line) for line in (output/'progress.jsonl').read_text().splitlines()]
                self.assertEqual([r['decision'] for r in rows], list(range(start, start+18)))
                self.assertTrue(all(r['scheduler_steps'] == r['pm_updates'] for r in rows))
                self.assertTrue(all(r['pm_updated_this_decision'] == 2 for r in rows))
                self.assertEqual(rows[-1]['fifo_occupancy'], 6)
                self.assertFalse((output/'INCOMPLETE').exists())
                rollout = json.loads((output/'rollouts.jsonl').read_text())
                self.assertEqual(rollout['ppo_optimizer_steps'], 30)
                self.assertEqual(rollout['ppo_optimization_epochs'], 10)
                self.assertEqual(rollout['final_camera_counts'], [6, 6, 6])
                self.assertEqual(len(rollout['train_prefit_components']), 18)

    def test_dev_failure_and_cleanup_preserve_verified_pair_and_primary(self):
        with tempfile.TemporaryDirectory() as root, predictable_placement():
            run = fixture_settings(root)
            output = Path(run['output'])
            parts = components()
            primary = RuntimeError('synthetic DEV failure')
            closed = []
            def close():
                closed.append(True)
                raise RuntimeError('synthetic provider cleanup failure')
            parts[1].close = close
            def dev(env, config, settings):
                if env.optimizer_steps:
                    self.check_pair(output, 18)
                    raise primary
                return rng_preserving_references(env, config, settings)
            with self.assertRaises(RuntimeError) as caught:
                execute(self.config, run, components=parts, reference_fn=dev)
            self.assertIs(caught.exception, primary)
            self.assertEqual(closed, [True])
            self.check_pair(output, 18)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'summary.json').exists())
            failure = json.loads((output/'failure.json').read_text())
            self.assertEqual(failure['error'], repr(primary))
            self.assertEqual(failure['cleanup_errors'][0]['resource'], 'environment')


if __name__ == '__main__':
    unittest.main()
