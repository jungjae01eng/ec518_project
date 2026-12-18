"""Offline vehicle-bank admission and matched-layout tests; no simulator is used."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.data_collection.diser_annotations import corrected_vehicle_bev
from av_rig_design.simulation.contracts import rig_calibration
from av_rig_design.simulation.vehicle_bank import (MAPS, PROTOCOL, SEEDS, VehicleBankProvider,
    assert_replayed_scene, file_hash, load_bank, mask_hash, source_hashes, validate_bank)
from av_rig_design.simulation.vehicle_bank import traffic_manager_ports, _require_unused_tm_ports


RIG = [[0., 0., 1.5, 0., 0., 90.]] * 6


def fixture(directory):
    """Nine genuinely different footprints and hash-bound six-view observations."""
    K, E = rig_calibration(RIG)
    bank = dict(protocol=PROTOCOL, maps=MAPS, requested_npcs=15, retained_tick=1,
                source_sha256=source_hashes(), panels={}, matching='held measured poses')
    counter = 0
    for role, seeds in SEEDS.items():
        bank['panels'][role] = []
        for index, seed in enumerate(seeds):
            counter += 1
            center = 2. + counter * 3.
            pose = np.eye(4)
            pose[0, 3] = center
            corners = np.array([[center+1, center+1, center-1, center-1, center+1, center+1, center-1, center-1],
                [.5, -.5, -.5, .5, .5, -.5, -.5, .5],
                [0, 0, 0, 0, 1, 1, 1, 1], [1] * 8], np.float64)[None]
            mask = corrected_vehicle_bev(corners)
            name = f'{role}-{index}'
            path = directory / (name + '.npz')
            np.savez_compressed(path, image=np.zeros((6, 3, 224, 400), np.uint8),
                intrinsics=K[0], extrinsics=E[0], rig_configuration=np.array(RIG), bev=mask,
                snapshot_frame=np.array(7), rgb_frame_ids=np.full(6, 7), ego_world_pose_carla=np.eye(4),
                npc_world_poses_carla=pose[None], vehicle_boxes_ego_carla=corners)
            entry = dict(scene_id=name, layout_id=name, role=role, scene_seed=seed,
                map_name=MAPS[role], map_fingerprint='a'*64 if role == 'train' else 'b'*64,
                junction_id=-1, acquisition_frame=7, requested_npcs=15,
                ego=dict(blueprint='vehicle.test.ego', color=None, pose=np.eye(4).tolist()),
                npcs=[dict(blueprint='vehicle.test.npc', color=None, pose=pose.tolist())],
                weather={}, lights={}, vehicle_mask_sha256=mask_hash(mask), positive_vehicle_cells=int(mask.sum()),
                raw_path=path.name, raw_sha256=file_hash(path),
                acquisition_cleanup=dict(completed=True, cleanup_errors=[]))
            bank['panels'][role].append(entry)
    manifest = directory / 'manifest.json'
    manifest.write_text(json.dumps(bank))
    (directory / 'complete.json').write_text(json.dumps(dict(status='passed', train_layouts=6,
        design_validation_layouts=3, unique_vehicle_masks=9, manifest_sha256=file_hash(manifest))))
    return manifest, bank


class VehicleBankTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest, self.bank = fixture(self.root)

    def test_saved_bank_has_nine_distinct_target_contents(self):
        loaded = load_bank(self.manifest)
        masks = [entry['vehicle_mask_sha256'] for panel in loaded['panels'].values() for entry in panel]
        self.assertEqual(len(set(masks)), 9)
        self.assertEqual([len(loaded['panels'][role]) for role in MAPS], [6, 3])

    def test_same_target_with_new_identity_is_rejected(self):
        bank = deepcopy(self.bank)
        bank['panels']['train'][1]['vehicle_mask_sha256'] = bank['panels']['train'][0]['vehicle_mask_sha256']
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            validate_bank(bank)

    def test_empty_or_unfinished_capture_is_not_admitted(self):
        for field, value in [('positive_vehicle_cells', 0),
                             ('acquisition_cleanup', dict(completed=False, cleanup_errors=[]))]:
            bank = deepcopy(self.bank)
            bank['panels']['train'][0][field] = value
            with self.assertRaises(ValueError):
                validate_bank(bank)

    def test_cross_role_map_or_seed_overlap_is_rejected(self):
        for field in ('map_fingerprint', 'scene_seed'):
            bank = deepcopy(self.bank)
            bank['panels']['design_validation'][0][field] = bank['panels']['train'][0][field]
            with self.assertRaises(ValueError):
                validate_bank(bank)

    def test_source_change_is_rejected_before_loading_captures(self):
        with patch('av_rig_design.simulation.vehicle_bank.source_hashes', return_value={}):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                load_bank(self.manifest)

    def test_missing_successful_cleanup_receipt_blocks_admission(self):
        receipt = json.loads((self.root / 'complete.json').read_text())
        receipt['status'] = 'cleanup_failed'
        (self.root / 'complete.json').write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'completion receipt'):
            load_bank(self.manifest)
        (self.root / 'complete.json').unlink()
        with self.assertRaises(FileNotFoundError):
            load_bank(self.manifest)

    def test_rehashed_wrong_calibration_and_stale_frame_are_rejected(self):
        entry = self.bank['panels']['train'][0]
        path = self.root / entry['raw_path']
        with np.load(path) as archive:
            original = {key: archive[key].copy() for key in archive.files}
        for field in ('intrinsics', 'rgb_frame_ids'):
            bad = deepcopy(original)
            bad[field] = bad[field] + 1
            np.savez_compressed(path, **bad)
            entry['raw_sha256'] = file_hash(path)
            self.manifest.write_text(json.dumps(self.bank))
            receipt = json.loads((self.root / 'complete.json').read_text())
            receipt['manifest_sha256'] = file_hash(self.manifest)
            (self.root / 'complete.json').write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                load_bank(self.manifest)

    def test_replay_rejects_changed_actual_vehicle_positions(self):
        entry = load_bank(self.manifest)['panels']['train'][0]
        poses = np.asarray([actor['pose'] for actor in entry['npcs']])
        mask = assert_replayed_scene(entry, entry['_boxes'], entry['ego']['pose'], poses, {}, {})
        self.assertEqual(mask_hash(mask), entry['vehicle_mask_sha256'])
        poses[0, 0, 3] += .1
        with self.assertRaisesRegex(ValueError, 'geometry'):
            assert_replayed_scene(entry, entry['_boxes'], entry['ego']['pose'], poses, {}, {})

    def test_provider_reuses_all_distinct_layouts_for_each_rig(self):
        class Owner:
            timeout = 1.
            def client_for(self, role):
                return None, 1
            def close(self):
                pass
        calls = []
        def capture(client, entry, rig, timeout, owner):
            calls.append((entry['scene_id'], len(rig)))
            K, E = rig_calibration(rig)
            return dict(image=np.zeros((len(rig), 3, 224, 400), np.uint8), intrinsics=K[0], extrinsics=E[0],
                bev=corrected_vehicle_bev(entry['_boxes']), metadata=dict(snapshot_frame=9,
                    rgb_frame_ids=[9]*len(rig), world_episode_id=1))
        provider = VehicleBankProvider(self.manifest, Owner(), capture_fn=capture)
        a, b = provider.capture(RIG[:1], 'train'), provider.capture(RIG, 'train')
        self.assertEqual([case['metadata']['scene_id'] for case in a], [case['metadata']['scene_id'] for case in b])
        self.assertEqual(len({mask_hash(case['targets']['vehicle_bev'][0, 0]) for case in a}), 6)
        self.assertEqual(len(calls), 12)
        self.assertTrue(all(set(case['targets']) == {'vehicle_bev'} for case in a + b))
        provider.load_state_dict(provider.state_dict())

    def test_each_map_uses_a_distinct_tm_and_second_busy_port_is_rejected(self):
        ports = traffic_manager_ports(8070)
        self.assertEqual(ports, {'train': 8070, 'design_validation': 8080})
        class Connection:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        with patch('av_rig_design.simulation.vehicle_bank.socket.create_connection',
                   side_effect=[OSError('unused'), Connection()]):
            with self.assertRaisesRegex(RuntimeError, '8080'):
                _require_unused_tm_ports('localhost', ports)

    def test_failed_capture_is_not_retried_or_replaced(self):
        class Owner:
            timeout = 1.
            def client_for(self, role):
                return None, 1
        def fail(*args, **kwargs):
            raise TimeoutError('Missing exact sensor frame')
        provider = VehicleBankProvider(self.manifest, Owner(), capture_fn=fail)
        with self.assertRaises(TimeoutError):
            provider.capture(RIG, 'train')
        with self.assertRaises(RuntimeError):
            provider.capture(RIG, 'train')


if __name__ == '__main__':
    unittest.main()
