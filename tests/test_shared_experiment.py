"""Profile parity and direct compatibility with the shared Gym environment."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from test_multitask_ppo import CaptureProvider, TinyPM
from multitask_ppo import MultiTaskCameraEnv
from shared_experiment import load_experiment_config, describe_config

ROOT = Path(__file__).resolve().parents[1] / 'av_rig_design/configs'


class SharedExperimentTest(unittest.TestCase):
    def test_profiles_keep_shared_protocol_and_all_objectives(self):
        profiles = [load_experiment_config(ROOT / ('shared_experiment_'+name+'.yaml')) for name in ('a', 'b')]
        for key in ('perception', 'budget', 'ppo', 'evaluation_threshold', 'canonical_annotations'):
            self.assertEqual(profiles[0][key], profiles[1][key])
        for name, width in (('a', 4), ('b', 7)):
            for objective in ('vehicle', 'signal', 'joint'):
                config = load_experiment_config(ROOT / ('shared_experiment_'+name+'.yaml'), objective)
                model = TinyPM()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=20)
                env = MultiTaskCameraEnv(model, optimizer, scheduler, CaptureProvider(), **config['environment'])
                self.assertEqual(env.action_space.shape, (width,))
                self.assertEqual(env.objective, objective)
                self.assertFalse(describe_config(config)['configuration_complete'])
                self.assertEqual(env.optimizer_steps, 0)
                env.close()

    def test_annotation_mode_requires_an_explicit_manifest_and_preserves_fresh_default(self):
        config = load_experiment_config(ROOT / 'shared_experiment_b.yaml')
        self.assertEqual(describe_config(config)['target_protocol'], 'fresh_same_frame_v1')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.yaml'
            config['canonical_annotations'] = '/declared/verified/manifest.json'
            path.write_text(yaml.safe_dump(config))
            loaded = load_experiment_config(path)
            self.assertEqual(describe_config(loaded)['target_protocol'], 'canonical_static_lane_v1')
            self.assertEqual(describe_config(loaded)['canonical_annotations'], config['canonical_annotations'])
            # Profile preparation declares the path; the provider verifies it before RPC.
            config['canonical_annotations'] = True
            path.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                load_experiment_config(path)

    def test_profile_rejects_changed_loss_bounds_budget_and_objective(self):
        base = load_experiment_config(ROOT / 'shared_experiment_a.yaml')
        bad = []
        config = deepcopy(base); config['perception']['loss_coefficients']['lane'] = 0; bad.append(config)
        config = deepcopy(base); config['references']['fixed_rig'][0][0] = 0; bad.append(config)
        config = deepcopy(base); config['budget']['search_timesteps'] = 19; bad.append(config)
        config = deepcopy(base); config['environment']['objective'] = 'lane'; bad.append(config)
        config = deepcopy(base); config['environment']['single_cam'] = False; bad.append(config)
        for key in ('episode_len', 'updates_per_case'):
            config = deepcopy(base); config['environment'][key] = True; bad.append(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.yaml'
            for config in bad:
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError): load_experiment_config(path)


if __name__ == '__main__': unittest.main()
