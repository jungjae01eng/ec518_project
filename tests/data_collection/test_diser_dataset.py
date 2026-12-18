"""Verify six-view trial admission, calibration, synchronization and interrupted writes."""
import copy
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.data_collection import diser_dataset as dataset
from av_rig_design.data_collection.diser_rigs import paper_rig_metadata, paper_uniform_rig
from av_rig_design.data_collection.six_view_format import CAMERA_NAMES


class FakeCapture:
    last_cleanup = {'completed':True, 'cleanup_errors':[], 'remaining_actor_ids':[]}

    @contextmanager
    def capture_trial(self, seed, *, auxiliary):
        def frames():
            for slot in range(2):
                frame=seed+slot
                data=dict.fromkeys(dataset.BASE_ARRAYS, np.zeros(1))
                data.update(image=np.zeros((6,3,224,400),np.uint8),frame=frame,
                            rgb_frame_ids=np.full(6,frame),snapshot_frame=np.array(frame),
                            camera_names=np.asarray(CAMERA_NAMES), metadata={'trial_step':slot},
                            bev=np.zeros((1,200,200),np.uint8))
                yield data
        yield frames()


class RandomCapture(FakeCapture):
    @contextmanager
    def capture_trial(self, seed, *, auxiliary):
        import carla
        from tests.simulation.test_diser_annotations import teacher

        def observed():
            with super(RandomCapture, self).capture_trial(seed, auxiliary=auxiliary) as frames:
                for raw in frames:
                    rig = paper_uniform_rig(seed)
                    poses, intrinsics = [], []
                    for x, y, z, pitch, yaw, fov in rig:
                        pose = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw))
                        poses.append(pose.get_matrix())
                        focal = 200 / np.tan(np.deg2rad(fov / 2))
                        intrinsics.append([[focal, 0, 200], [0, focal, 112], [0, 0, 1]])
                    optical = np.array([[0,1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])
                    raw.update(vehicle_boxes_ego_carla=np.empty((0,4,8)), rig_configuration=rig, camera_fov_degrees=rig[:, 5], intrinsics=np.array(intrinsics),
                               camera_ego_poses_carla=np.array(poses), camera_world_poses_carla=np.array(poses),
                               ego_world_pose_carla=np.eye(4), extrinsics=optical @ np.linalg.inv(poses) @ np.diag([1,-1,1,1]))
                    raw['metadata'].update(paper_rig_metadata(seed), scene_seed=seed, rgb_sensor_ids=list(range(100,106)))
                    if auxiliary:
                        top = teacher()
                        # A uniform sky view supplies no valid lane cells and is still admissible.
                        top.update(semantic=np.broadcast_to(np.uint8(10), (2048,2048)),
                                   depth_m=np.broadcast_to(np.float32(1000), (2048,2048)),
                                   rgb=np.broadcast_to(np.uint8(0), (2048,2048,3)))
                        for key in ('frame','rgb_frame','semantic_frame','depth_frame'):
                            top[key] = raw['frame']
                        raw['auxiliary'] = dict(status='available', teacher=top, inventory_complete=True,
                                                ego_path=[], path_complete=False, path_end_reason='junction_start',
                                                light_records=[], rig_annotation_frame_ids=raw['rgb_frame_ids'],
                                                rig_semantic=np.broadcast_to(np.uint8(10), (6,224,400)),
                                                rig_depth_m=np.broadcast_to(np.float32(1000), (6,224,400)))
                    yield raw
        yield observed()


class ReconstructedTrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        plan,_=dataset.load_plan(dataset.DEFAULT_PLAN)
        plan.update(pref=2,start_ix=0,skipframes=1)
        plan['splits']['train']['trials']=2
        self.spec=dataset.protocol(plan, True)
        self.steps=(0,1)
        self.manifest=dataset.recover_split(self.root,self.spec,'train',self.steps)

    def test_resume_recovers_a_published_trial_once_and_rejects_corrupt_sample(self):
        initial=copy.deepcopy(self.manifest)
        dataset.collect_trials(self.root,self.spec,'train',self.steps,self.manifest,FakeCapture(),1)
        dataset.save_json(self.root/'train/manifest.json',initial)
        repaired=dataset.recover_split(self.root,self.spec,'train',self.steps)
        self.assertEqual(self.manifest,repaired)
        self.assertEqual(repaired,dataset.recover_split(self.root,self.spec,'train',self.steps))
        first=self.root/'train'/repaired['samples'][0]['path']
        digest=dataset.checksum(first)
        dataset.collect_trials(self.root,self.spec,'train',self.steps,repaired,FakeCapture(),1)
        self.assertEqual(digest,dataset.checksum(first))
        self.assertEqual([r['index'] for r in repaired['samples']],[0,1,2,3])
        self.assertEqual(repaired['status'],'complete')
        first.write_bytes(b'invalid test fixture')
        with self.assertRaisesRegex(ValueError,'changed sample'):
            dataset.recover_split(self.root,self.spec,'train',self.steps,verify_only=True)

    def test_one_row_trial_resume_preserves_seed_frame_and_original_file(self):
        plan, steps = dataset.load_plan(dataset.AV_ROOT / 'configs/diser_random_six_pilot_v2.yaml')
        spec = dataset.protocol(plan, False)
        root = self.root / 'strided'
        manifest = dataset.recover_split(root, spec, 'train', steps)
        initial = copy.deepcopy(manifest)

        class OneFrame(RandomCapture):
            @contextmanager
            def capture_trial(self, seed, *, auxiliary):
                start = 1000 * seed
                self.last_cleanup = dict(completed=True, cleanup_errors=[], remaining_actor_ids=[],
                                         trial_start_frame=start, trial_final_frame=start+150, trial_ticks=150)
                with super().capture_trial(seed, auxiliary=False) as frames:
                    raw = next(frames)
                    raw.update(frame=start+51, snapshot_frame=np.array(start+51), rgb_frame_ids=np.full(6, start+51))
                    raw['metadata'].update(trial_step=50, trial_start_frame=start, ticks_since_trial_start=51)
                    yield iter([raw])

        backend = OneFrame()
        dataset.collect_trials(root, spec, 'train', steps, manifest, backend, 1)
        first = manifest['samples'][0].copy()
        dataset.save_json(root/'train/manifest.json', initial)  # Process exited after publishing the trial.
        manifest = dataset.recover_split(root, spec, 'train', steps)
        self.assertEqual(manifest['samples'], [first])
        dataset.collect_trials(root, spec, 'train', steps, manifest, backend, 1)
        rows = dataset.recover_split(root, spec, 'train', steps, verify_only=True)['samples']
        self.assertEqual([(r['sample_id'], r['scene_seed'], r['trial_step']) for r in rows],
                         [('train-0000000', 42, 50), ('train-0000001', 43, 50)])
        self.assertEqual(dataset.checksum(root/'train'/first['path']), first['sha256'])
        receipt = root/'train/trials/trial-000000/trial.json'
        changed = dataset.read_json(receipt)
        changed['cleanup']['trial_final_frame'] -= 99
        dataset.save_json(receipt, changed)
        with self.assertRaisesRegex(ValueError, 'simulator clock'):
            dataset.recover_split(root, spec, 'train', steps, verify_only=True)

    def test_offset_records_preserve_global_identity_through_recovery(self):
        spec = copy.deepcopy(self.spec)
        spec['plan']['splits']['train'].update(sample_index_offset=25000, seed_offset=25000)
        root = self.root / 'additional'
        manifest = dataset.recover_split(root, spec, 'train', self.steps)
        empty = copy.deepcopy(manifest)
        self.assertEqual(manifest['sample_index_offset'], 25000)
        self.assertNotIn('sample_index_offset', self.manifest)
        dataset.collect_trials(root, spec, 'train', self.steps, manifest, FakeCapture(), 1)
        first = copy.deepcopy(manifest['samples'])
        dataset.save_json(root/'train/manifest.json', empty)
        manifest = dataset.recover_split(root, spec, 'train', self.steps)
        self.assertEqual(manifest['samples'], first)
        dataset.collect_trials(root, spec, 'train', self.steps, manifest, FakeCapture(), 1)
        verified = dataset.recover_split(root, spec, 'train', self.steps, verify_only=True)
        self.assertEqual([r['index'] for r in verified['samples']], [25000,25001,25002,25003])
        self.assertEqual([r['sample_id'] for r in verified['samples']],
                         [f'train-{i:07d}' for i in range(25000,25004)])
        self.assertEqual([r['scene_seed'] for r in verified['samples']], [25042,25042,25043,25043])
        self.assertEqual(verified['samples'][:2], first)
        for row in verified['samples']:
            with np.load(root/'train'/row['path'], allow_pickle=False) as saved:
                self.assertEqual(int(saved['sample_index']), row['index'])
                self.assertEqual(str(saved['sample_id']), row['sample_id'])
        # Repeated recovery cannot create another record or silently renumber a payload.
        self.assertEqual(dataset.recover_split(root, spec, 'train', self.steps), verified)
        with self.assertRaisesRegex(ValueError, 'Manifest settings differ'):
            dataset.recover_split(root, self.spec, 'train', self.steps)

    def test_plan_rejects_invalid_sample_offsets(self):
        import yaml
        plan = copy.deepcopy(self.spec['plan'])
        path = self.root / 'plan.yaml'
        for offset in (-1, True, 1.5, '25000'):
            plan['splits']['train']['sample_index_offset'] = offset
            path.write_text(yaml.safe_dump(plan))
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, 'Sample index offset'):
                dataset.load_plan(path)

    def test_annotation_failure_keeps_the_original_vehicle_observations(self):
        with patch.object(dataset,'annotate_observation',side_effect=RuntimeError('teacher unavailable')):
            dataset.collect_trials(self.root,self.spec,'train',self.steps,self.manifest,FakeCapture(),1)
        with np.load(self.root/'train'/self.manifest['samples'][0]['path'],allow_pickle=False) as data:
            self.assertEqual(data['image'].shape,(6,3,224,400))
            self.assertEqual(int(data['snapshot_frame']),42)
            self.assertFalse(data['lane_valid'].any())
            self.assertFalse(data['signal_eligible'].item())
            self.assertIn('teacher unavailable', str(data['metadata_json']))


class RandomizedAdmissionTests(unittest.TestCase):
    def test_identity_and_critical_sensor_failures_without_selection_on_coverage(self):
        with RandomCapture().capture_trial(42, auxiliary=True) as frames:
            raw = next(frames)
        args = ('train-0000000', 0, 'train', 0, 0, 42, 'a'*64)
        record = dataset.frame_arrays(raw, *args, randomized=True)
        self.assertFalse(record['lane_valid'].any())
        self.assertFalse(record['signal_eligible'])
        for key in ('extrinsics', 'intrinsics', 'camera_ego_poses_carla', 'rig_configuration'):
            broken = dict(raw, **{key:raw[key][::-1]})
            with self.subTest(key=key), self.assertRaises(ValueError):
                dataset.frame_arrays(broken, *args, randomized=True)
        evidence = raw['auxiliary']
        for key in ('rig_semantic', 'rig_depth_m'):
            raw['auxiliary'] = dict(evidence, **{key:np.empty((5,224,400))})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'passive sensor'):
                dataset.frame_arrays(raw, *args, randomized=True)
        raw['auxiliary'] = dict(evidence, teacher=dict(evidence['teacher'], road_tag=1, nonpaint_ground_tags={'Terrain':6}))
        with self.assertRaisesRegex(ValueError, 'passive sensor'):
            dataset.frame_arrays(raw, *args, randomized=True)
        raw['auxiliary'] = evidence
        raw['auxiliary']['inventory_complete'] = False
        with self.assertRaisesRegex(ValueError, 'passive sensor'):
            dataset.frame_arrays(raw, *args, randomized=True)
        raw['auxiliary'] = {'status':'disabled'}
        base = dataset.frame_arrays(raw, *args, randomized=True, auxiliary=False)
        for key in dataset.BASE_ARRAYS:
            np.testing.assert_array_equal(base[key], record[key])



    def test_trial_integrity_fails_before_publication(self):
        class WrongCadence(RandomCapture):
            @contextmanager
            def capture_trial(self, seed, *, auxiliary):
                with super().capture_trial(seed, auxiliary=auxiliary) as stream:
                    frames = list(stream)
                    frames[1]['snapshot_frame'] += 1
                    yield iter(frames)

        plan, _ = dataset.load_plan(dataset.AV_ROOT/'configs/diser_random_six_pilot_v1.yaml')
        spec = dataset.protocol(plan, True)
        incomplete = RandomCapture()
        incomplete.last_cleanup = dict(FakeCapture.last_cleanup, completed=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            steps = (0, 1)
            m = dataset.recover_split(root, spec, 'train', steps)
            for backend, error in ((incomplete, RuntimeError), (WrongCadence(), ValueError)):
                with self.subTest(backend=type(backend).__name__), self.assertRaises(error):
                    dataset.collect_trials(root, spec, 'train', steps, m, backend, limit=1)
                self.assertEqual([], list((root/'train/trials').iterdir()))
                self.assertEqual([], dataset.recover_split(root,spec,'train',steps)['samples'])


if __name__=='__main__':
    unittest.main()
