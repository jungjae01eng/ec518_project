"""Generation plans and serialized pilot/bulk record admission."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import yaml
from tests.fixtures.paths import PROJECT
from tests.fixtures.geometry import BEV, MAP_XML, sample, dataset_sample
from av_rig_design.simulation.labels import (
    build_vehicle_bev,
    canonical_opendrive_sha256,
    load_plan,
    load_dataset_plan,
    static_vehicle_boxes_to_ego,
    validate_sample,
    validate_dataset_sample,
)


class MultitaskLabelsTest(unittest.TestCase):
    def test_capture_plan_rejects_reserved_intersections_and_wrong_map(self):
        project_root = PROJECT
        plan_path = project_root / 'av_rig_design/configs/multitask_labels.yaml'
        plan = yaml.safe_load(plan_path.read_text())
        with tempfile.TemporaryDirectory() as directory:
            map_path = Path(directory) / 'map.xodr'
            config_path = Path(directory) / 'plan.yaml'
            map_path.write_text(MAP_XML)
            plan['map'].update(
                opendrive_path=str(map_path),
                canonical_opendrive_sha256=canonical_opendrive_sha256(MAP_XML),
            )
            config_path.write_text(yaml.safe_dump(plan))
            load_plan(config_path)

            # Reserved/unassigned junctions, overlapping splits and changed maps fail.
            invalid_plans = [deepcopy(plan) for _ in range(5)]
            for invalid_plan, junction_id in zip(invalid_plans[:3], (26, 87, 999)):
                invalid_plan['scene']['junction_id'] = junction_id
            invalid_plans[3]['partitions']['test'] = [143]
            invalid_plans[4]['map']['canonical_opendrive_sha256'] = '0' * 64
            for invalid_plan in invalid_plans:
                with self.subTest(plan=invalid_plan):
                    config_path.write_text(yaml.safe_dump(invalid_plan))
                    with self.assertRaises(ValueError):
                        load_plan(config_path)

    def test_prediction_inputs_exclude_ground_truth_and_bad_arrays(self):
        validate_sample(*sample())

        rotated_ego = np.eye(4)
        rotated_ego[:2, :2] = [[0., -1.], [1., 0.]]
        # A proper camera rotation is allowed; a reflection is not.
        inputs, targets, metadata = sample()
        inputs['extrinsics'][0, 0] = rotated_ego.astype(np.float32)
        validate_sample(inputs, targets, metadata)
        inputs['extrinsics'][0, 0, 2, 2] = -1.  # Reflection cannot be a rigid camera rotation.
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)
        for key in ('vehicle_bev', 'lane_bev', 'signal_state', 'actor_id', 'teacher', 'depth', 'route'):
            with self.subTest(key=key):
                inputs, targets, metadata = sample()
                inputs[key] = np.array([1])
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        invalid_inputs = (
            ('image', np.zeros((1, 1, 3, 224, 400), np.float64)),
            ('image', np.full((1, 1, 3, 224, 400), -1., np.float32)),
            ('extrinsics', np.zeros((1, 1, 4, 4), np.float32)),
        )
        for key, value in invalid_inputs:
            with self.subTest(key=key):
                inputs, targets, metadata = sample()
                inputs[key] = value
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        invalid_targets = (
            ('vehicle_bev', np.full((1, 1, 200, 200), 2, np.uint8)),
            ('lane_bev', np.zeros((1, 1, 200, 200), np.float32)),
            ('signal_state', np.array([3], np.int64)),
        )
        for key, value in invalid_targets:
            with self.subTest(target=key):
                inputs, targets, metadata = sample()
                targets[key] = value
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, metadata)

        # Unknown cells cannot silently become positive lane supervision.
        inputs, targets, metadata = sample()
        targets['lane_valid'][:] = False
        targets['lane_bev'][0, 0, 1, 1] = 1
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)

    def test_label_frames_and_camera_independent_signal_eligibility(self):
        inputs, targets, metadata = sample()
        metadata['signal_visible'] = False
        validate_sample(inputs, targets, metadata)
        for field in ('image_frame', 'snapshot_frame', 'label_frame', 'signal_frame'):
            with self.subTest(field=field):
                mismatched_frame = dict(metadata, **{field: 11})
                with self.assertRaises(ValueError):
                    validate_sample(inputs, targets, mismatched_frame)

        invalid_metadata = (
            dict(metadata, lane_source_frame=11),
            dict(metadata, lane_status='verified'),
        )
        for changed_metadata in invalid_metadata:
            with self.assertRaises(ValueError):
                validate_sample(inputs, targets, changed_metadata)

        # A missing class is valid only when the governing signal is ineligible.
        targets['signal_state'][0] = -1
        with self.assertRaises(ValueError):
            validate_sample(inputs, targets, metadata)
        targets['signal_eligible'][0] = False
        validate_sample(inputs, targets, metadata)


class MulticameraDatasetGeometryTest(unittest.TestCase):
    dataset_sample = staticmethod(dataset_sample)

    def test_combined_vehicle_scope_retains_static_component_provenance(self):
        arrays = self.dataset_sample(1)
        raw = np.array([[[x, y, z] for x in (9., 11.) for y in (2., 4.) for z in (0., 2.)]])
        static = static_vehicle_boxes_to_ego(raw, arrays['ego_world_pose_carla'])
        metadata = json.loads(arrays['metadata_json'])
        metadata.update(vehicle_label_scope='npc_and_static_vehicle_components_excluding_ego',
            static_vehicle_components=[dict(id=13801854858346203118, name='reviewed static car', semantic_type='Car')])
        arrays.update(npc_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            static_vehicle_boxes_world_carla=raw, static_vehicle_boxes_ego_carla=static,
            vehicle_boxes_ego_carla=static, bev=build_vehicle_bev(static, BEV)[0],
            metadata_json=json.dumps(metadata))
        self.assertEqual(arrays['bev'][0, 80, 106], 1)
        validate_dataset_sample(arrays)
        altered = deepcopy(arrays)
        altered['static_vehicle_boxes_ego_carla'][0, 0, 0] += .2
        with self.assertRaises(ValueError):
            validate_dataset_sample(altered)
        altered = deepcopy(arrays)
        altered['vehicle_boxes_ego_carla'] = np.empty((0, 4, 8))
        altered['bev'][:] = 0
        with self.assertRaises(ValueError):
            validate_dataset_sample(altered)

    def test_one_two_six_camera_samples_keep_invisible_governing_signals_eligible(self):
        for count in (1, 2, 6):
            with self.subTest(cameras=count):
                self.assertEqual(validate_dataset_sample(self.dataset_sample(count)), count)

    def test_bulk_sample_rejects_stale_calibration_frames_and_false_visibility(self):
        original = self.dataset_sample(2)
        self.assertEqual(validate_dataset_sample(original), 2)
        mutations = (
            ('stale RGB frame', 'rgb_frame_ids', 1, 9),
            ('shifted extrinsics', 'extrinsics', (1, 0, 3), .5),
            ('wrong intrinsics', 'intrinsics', (1, 0, 0), original['intrinsics'][1, 0, 0] + 10.),
            ('stale teacher frame', 'teacher_frame', None, np.int64(9)),
            ('nonfinite teacher depth', 'teacher_depth_m', (0, 0), np.nan),
            ('unobserved lane validity', 'lane_valid', (0, 100, 100), True),
            ('false visibility', 'metadata_json', None, True),
        )
        for name, field, index, value in mutations:
            changed = deepcopy(original)
            if field == 'metadata_json':
                metadata = json.loads(changed[field])
                metadata['signal_visibility'][0]['visible'] = value
                changed[field] = json.dumps(metadata)
            elif index is None:
                changed[field] = value
            else:
                changed[field][index] = value
            with self.subTest(mutation=name), self.assertRaises(ValueError):
                validate_dataset_sample(changed)


    def test_confirmed_absent_is_masked_and_ambiguity_is_not_absence(self):
        arrays = self.dataset_sample(1)
        meta = json.loads(arrays['metadata_json'])
        meta.update(signal_association=dict(status='absent'), signal_presence=False, signal_presence_valid=True)
        arrays.update(signal_state=np.int64(-1), signal_eligible=np.bool_(False), metadata_json=json.dumps(meta))
        validate_dataset_sample(arrays)
        meta['signal_association']['status'] = 'ambiguous'
        arrays['metadata_json'] = json.dumps(meta)
        with self.assertRaises(ValueError):
            validate_dataset_sample(arrays)
        meta.update(signal_presence=None, signal_presence_valid=False)
        arrays['metadata_json'] = json.dumps(meta)
        validate_dataset_sample(arrays)

    def test_dataset_plan_keeps_distinct_maps_and_original_camera_bounds(self):
        path = PROJECT / 'av_rig_design/configs/multitask_dataset.yaml'
        plan = load_dataset_plan(path)
        with tempfile.TemporaryDirectory() as directory:
            invalid = deepcopy(plan)
            invalid['splits']['val']['map_name'] = invalid['splits']['train']['map_name']
            tmp = Path(directory) / 'plan.yaml'
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid = deepcopy(plan)
            invalid['camera']['bounds']['fov'][0] = 20.
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid = deepcopy(plan)
            invalid['scene']['unique_signal_fraction'] = .5
            tmp.write_text(yaml.safe_dump(invalid))
            with self.assertRaises(ValueError):
                load_dataset_plan(tmp)
            invalid_scope = deepcopy(plan)
            invalid_scope['vehicle_label_scope'] = 'npc_only'
            invalid_types = deepcopy(plan)
            invalid_types['static_vehicle_classes'].remove('Train')
            invalid_quality = deepcopy(plan)
            invalid_quality['lane_quality']['min_negative_cells'] = 1
            for invalid in (invalid_scope, invalid_types, invalid_quality):
                tmp.write_text(yaml.safe_dump(invalid))
                with self.assertRaises(ValueError):
                    load_dataset_plan(tmp)


if __name__ == '__main__':
    unittest.main()
