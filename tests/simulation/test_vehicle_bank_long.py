"""Offline expanded-bank and six-layout sampler checks; no CARLA RPC."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
from av_rig_design.simulation.contracts import rig_calibration
from av_rig_design.simulation.vehicle_bank import file_hash, mask_hash
from av_rig_design.simulation.vehicle_bank_long import (
    PROTOCOL, SAMPLE_SIZE, SAMPLING_MODE, NEW_SEEDS, LongVehicleBankProvider,
    _check_rendered_rgb, _expected_identity, _verify_partial, load_long_bank,
    migrate_partial_source, source_hashes)
from av_rig_design.simulation.vehicle_bank_replay import _spawn_at_recorded_pose
from tests.simulation.test_vehicle_bank import RIG, fixture as old_fixture


def expanded_fixture(root):
    """Build synthetic scenes with separate, reconstructible vehicle targets."""
    origin_dir = root / 'origin'
    origin_dir.mkdir()
    origin_manifest, old = old_fixture(origin_dir)
    bank = dict(protocol=PROTOCOL, maps=old['maps'], requested_npcs=15, retained_tick=1,
        source_sha256=source_hashes(), origin_manifest_sha256=file_hash(origin_manifest),
        sample_size=SAMPLE_SIZE, sampling_mode=SAMPLING_MODE, matching=old['matching'],
        panels={role: [dict(entry, raw_path='origin/' + entry['raw_path']) for entry in entries]
                for role, entries in old['panels'].items()},
        analysis_validation=[])
    K, E = rig_calibration(RIG)
    for global_index, (role, index, seed) in enumerate(
            [(role, index, seed) for role, seeds in NEW_SEEDS.items()
             for index, seed in enumerate(seeds)]):
        scene_id, expected_seed = _expected_identity(role, index)
        assert seed == expected_seed
        x = 2. + (global_index % 12) * 3.
        y = 2.5 + (global_index // 12) * 2.
        pose = np.eye(4)
        pose[0, 3], pose[1, 3] = x, y
        corners = np.array([[x+1, x+1, x-1, x-1, x+1, x+1, x-1, x-1],
                            [y+.5, y-.5, y-.5, y+.5, y+.5, y-.5, y-.5, y+.5],
                            [0, 0, 0, 0, 1, 1, 1, 1], [1] * 8], np.float64)[None]
        mask = corrected_vehicle_bev(corners)
        raw_path = root / (scene_id + '.npz')
        image = np.broadcast_to(np.arange(400, dtype=np.uint8)[None, None, None, :],
                                (6, 3, 224, 400)).copy()
        np.savez_compressed(raw_path, image=image,
            intrinsics=K[0], extrinsics=E[0], rig_configuration=np.array(RIG), bev=mask,
            snapshot_frame=np.array(11), rgb_frame_ids=np.full(6, 11),
            ego_world_pose_carla=np.eye(4), npc_world_poses_carla=pose[None],
            vehicle_boxes_ego_carla=corners)
        entry = dict(scene_id=scene_id, layout_id=scene_id, role=role, scene_seed=seed,
            map_name='Town03_Opt' if role == 'train' else 'Town05_Opt',
            map_fingerprint='a'*64 if role == 'train' else 'b'*64,
            junction_id=-1, acquisition_frame=11, requested_npcs=15,
            ego=dict(blueprint='vehicle.test.ego', color=None, pose=np.eye(4).tolist()),
            npcs=[dict(blueprint='vehicle.test.npc', color=None, pose=pose.tolist())],
            weather={}, lights={}, vehicle_mask_sha256=mask_hash(mask),
            positive_vehicle_cells=int(mask.sum()), raw_path=raw_path.name,
            raw_sha256=file_hash(raw_path),
            acquisition_cleanup=dict(completed=True, cleanup_errors=[]))
        if role == 'train':
            bank['panels']['train'].append(entry)
        else:
            bank['analysis_validation'].append(entry)
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(bank))
    (root / 'complete.json').write_text(json.dumps(dict(status='passed',
        train_layouts=60, design_validation_layouts=3, analysis_validation_layouts=9,
        unique_vehicle_masks=72, origin_manifest_sha256=file_hash(origin_manifest),
        manifest_sha256=file_hash(manifest))))
    return manifest, bank


class Owner:
    timeout = 1.
    def client_for(self, role):
        return None, 1
    def close(self):
        pass


def capture_stub(client, entry, rig, timeout, owner):
    K, E = rig_calibration(rig)
    return dict(image=np.zeros((len(rig), 3, 224, 400), np.uint8),
        intrinsics=K[0], extrinsics=E[0], bev=corrected_vehicle_bev(entry['_boxes']),
        metadata=dict(snapshot_frame=13, rgb_frame_ids=[13] * len(rig), world_episode_id=1))


class LongVehicleBankTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest, self.bank = expanded_fixture(self.root)

    def test_full_bank_preserves_origin_and_verifies_72_distinct_targets(self):
        bank = load_long_bank(self.manifest)
        self.assertEqual((len(bank['panels']['train']), len(bank['panels']['design_validation']),
                          len(bank['analysis_validation'])), (60, 3, 9))
        masks = [entry['vehicle_mask_sha256'] for entry in
            bank['panels']['train'] + bank['panels']['design_validation'] + bank['analysis_validation']]
        self.assertEqual(len(set(masks)), 72)

    def test_six_case_sampler_restores_rng_and_exposures(self):
        provider = LongVehicleBankProvider(self.manifest, Owner(), sampling_seed=2026120718,
                                           capture_fn=capture_stub)
        first = provider.capture(RIG, 'train')
        self.assertEqual(len(first), 6)
        first_ids = [case['metadata']['scene_id'] for case in first]
        self.assertEqual(len(set(first_ids)), 6)
        state = provider.state_dict()
        self.assertEqual(state['draw_counter'], 1)
        self.assertEqual(sum(state['exposure_counts'].values()), 6)
        next_ids = [case['metadata']['scene_id'] for case in provider.capture(RIG, 'train')]
        other = LongVehicleBankProvider(self.manifest, Owner(), sampling_seed=2026120718,
                                        capture_fn=capture_stub)
        other.load_state_dict(state)
        self.assertEqual(next_ids,
            [case['metadata']['scene_id'] for case in other.capture(RIG, 'train')])

    def test_reference_and_extended_panels_do_not_advance_sampler(self):
        provider = LongVehicleBankProvider(self.manifest, Owner(), sampling_seed=2026120718,
                                           capture_fn=capture_stub)
        state = provider.state_dict()
        historical = provider.capture_historical_train(RIG)
        development = provider.capture(RIG, 'design_validation')
        extended = provider.capture_extended_validation(RIG)
        self.assertEqual((len(historical), len(development), len(extended)), (6, 3, 9))
        self.assertEqual(provider.state_dict(), state)
        self.assertTrue(all(case['metadata']['role'] == 'design_validation' for case in extended))

    def test_fixed_map_pair_routes_to_role_owner(self):
        class Pair:
            def __init__(self):
                self.owners = {'train': Owner(), 'design_validation': Owner()}
            def close(self):
                pass
        pair = Pair()
        seen = []
        def check_owner(client, entry, rig, timeout, owner):
            seen.append(owner)
            return capture_stub(client, entry, rig, timeout, owner)
        provider = LongVehicleBankProvider(self.manifest, pair, sampling_seed=2026120718,
                                           capture_fn=check_owner)
        provider.capture(RIG, 'train')
        provider.capture(RIG, 'design_validation')
        provider.capture_extended_validation(RIG)
        self.assertTrue(all(owner is pair.owners['train'] for owner in seen[:6]))
        self.assertTrue(all(owner is pair.owners['design_validation'] for owner in seen[6:]))
        provider.close()

    def test_partial_recovery_rejects_orphan_capture(self):
        partial = deepcopy(self.bank)
        partial['panels']['train'] = partial['panels']['train'][:8]
        partial['analysis_validation'] = []
        retained = {entry['raw_path'] for entry in partial['panels']['train'][6:]}
        for path in self.root.glob('vehicle-*.npz'):
            if path.name not in retained:
                path.unlink()
        _verify_partial(partial, self.root)
        # Recovery verification must leave the disk manifest JSON-serializable.
        json.dumps(partial)
        self.assertNotIn('_boxes', partial['panels']['train'][6])
        (self.root / 'orphan.npz').write_bytes(b'orphan')
        _verify_partial(partial, self.root)
        (self.root / 'vehicle-orphan.npz').write_bytes(b'orphan')
        with self.assertRaisesRegex(ValueError, 'orphaned'):
            _verify_partial(partial, self.root)

    def test_dark_spatially_rendered_view_passes_but_blank_frames_fail(self):
        image = np.broadcast_to(np.arange(400, dtype=np.uint8)[None, None, None, :],
                                (6, 3, 224, 400)).copy()
        image[2] = 0
        image[2, 0, :3, :] = 13
        image[2, 0, 0, 0] = 22
        self.assertLess(image[2].std(), 2.)
        stats = _check_rendered_rgb(image)
        self.assertGreater(stats['max_channel_spatial_std'][2], 1.)
        blank = image.copy()
        blank[2] = 0
        with self.assertRaisesRegex(ValueError, 'blank'):
            _check_rendered_rgb(blank)
        uniform_color = image.copy()
        uniform_color[2] = np.array([30, 60, 90], np.uint8)[:, None, None]
        with self.assertRaisesRegex(ValueError, 'blank'):
            _check_rendered_rgb(uniform_color)

    def test_replay_spawn_restores_exact_pose_after_road_collision(self):
        # A retained frame may be too low to pass CARLA's spawn collision test.
        class Blueprint:
            def set_attribute(self, name, value):
                self.color = value

        class World:
            attempts = []
            def get_blueprint_library(self):
                return self
            def find(self, name):
                return Blueprint()
            def spawn_actor(self, blueprint, transform):
                self.attempts.append(transform.location.z)
                if transform.location.z < .5:
                    raise RuntimeError('Spawn failed because of collision at spawn position')
                return Actor()

        class Actor:
            id = 73
            def set_simulate_physics(self, enabled):
                self.physics = enabled
            def set_transform(self, transform):
                self.pose = transform.get_matrix()

        pose = np.eye(4)
        pose[2, 3] = -.25
        world = World()
        context = dict(world=world, actor_ids=[], actor_roles={}, sensor_ids=[], normal_sensors=[])
        record = dict(blueprint='vehicle.test', color=None, pose=pose.tolist())
        actor, clearance = _spawn_at_recorded_pose(context, record, 'ego')
        self.assertEqual(world.attempts, [-.25, .75])
        self.assertEqual(clearance, 1.)
        self.assertFalse(actor.physics)
        np.testing.assert_allclose(actor.pose, pose, rtol=0, atol=2e-4)
        self.assertEqual(context['actor_ids'], [73])
        self.assertEqual(context['actor_roles'], {'73': 'vehicle'})

    def test_pinned_partial_source_migration_preserves_backup_and_quarantine(self):
        partial = deepcopy(self.bank)
        partial['analysis_validation'] = partial['analysis_validation'][:6]
        for path in (self.root / 'manifest.json', self.root / 'complete.json'):
            path.unlink()
        quarantine = self.root / 'quarantine'
        quarantine.mkdir()
        orphan_name = 'vehicle-analysis_validation-006.npz'
        (self.root / orphan_name).rename(quarantine / orphan_name)
        retained = {entry['raw_path'] for entry in partial['panels']['train'][6:]
                    + partial['analysis_validation']}
        for path in self.root.glob('vehicle-*.npz'):
            if path.name not in retained:
                path.unlink()
        old_module_hash = 'a' * 64
        partial['source_sha256']['simulation/vehicle_bank_long.py'] = old_module_hash
        partial_path = self.root / 'partial.json'
        partial_path.write_text(json.dumps(partial))
        with patch('av_rig_design.simulation.vehicle_bank_long.PRIOR_MODULE_SHA256', old_module_hash), \
             patch('av_rig_design.simulation.vehicle_bank_long.PRIOR_PARTIAL_SHA256', file_hash(partial_path)), \
             patch('av_rig_design.simulation.vehicle_bank_long.QUARANTINED_ORPHAN_SHA256',
                   file_hash(quarantine / orphan_name)):
            receipt = migrate_partial_source(self.root)
            self.assertEqual(receipt['status'], 'migrated_without_rpc')
            upgraded = json.loads(partial_path.read_text())
            self.assertEqual(upgraded['source_sha256'], source_hashes())
            self.assertEqual(len(upgraded['analysis_validation']), 6)
            _verify_partial(upgraded, self.root)
            self.assertTrue((self.root / 'source-migration' / 'partial-before-quality.json').is_file())
            self.assertTrue((quarantine / orphan_name).is_file())


if __name__ == '__main__':
    unittest.main()
