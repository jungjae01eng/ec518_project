"""Check saved signal, visibility and lane evidence used in collection prefix reviews."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from av_rig_design.data_collection import diser_dataset as native
from av_rig_design.data_collection.diser_25k_review import review_records


class PrefixReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = dict(split='train',config_sha256='fixture-config',samples=[])

    def add(self, *, state=None, visibility=False, status='absent', fallback=False):
        index = len(self.manifest['samples'])
        frame = 100+index
        sid = f'train-{index:07d}'
        relative = f'trials/trial-{index//10:06d}/{sid}.npz'
        path = self.root/'train'/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        vehicle = np.zeros((1,200,200),np.uint8)
        vehicle[0,80,108]=1
        lane = vehicle.copy()
        valid = lane.astype(bool)
        valid[0,81,108]=True
        signal = dict(status=status,signal_id=None,visibility=[])
        lights = []
        eligible, target = False, -1
        if state is not None:
            target = {'Red':0,'Yellow':1,'Green':2,'Off':-1}.get(state,state)
            eligible = target in (0,1,2)
            signal.update(status='unique',signal_id=8,state_valid=eligible,state_frame=frame,
                          visibility=[dict(visible=visibility,visibility_valid=visibility is not None) for _ in range(6)])
            lights=[dict(id=8,state=state,state_frame=frame)]
        annotation = dict(frame=frame,lane=dict(status='paint_and_supported_ground',paint_cells=1,
            known_negative_cells=1,unknown_cells=39998),signal=signal)
        if fallback:
            lane[:]=0
            valid[:]=False
            annotation.update(error='Explicit decoder failure',lane=dict(status='unavailable'))
        arrays=dict(bev=vehicle,lane_bev=lane,lane_valid=valid,snapshot_frame=np.array(frame,np.int64),
            signal_state=np.array(target,np.int64),signal_eligible=np.array(eligible),
            metadata_json=np.array(json.dumps(dict(annotations=annotation,
                auxiliary_evidence=dict(status='available',light_records=lights)))))
        np.savez_compressed(path,**arrays)
        row=dict(sample_id=sid,index=index,trial=index//10,scene_seed=42+index//10,
                 snapshot_frame=frame,path=relative,sha256=native.checksum(path))
        self.manifest['samples'].append(row)
        return path

    def edit(self,path,change):
        with np.load(path,allow_pickle=False) as saved:
            data={key:saved[key] for key in saved.files}
        change(data)
        np.savez_compressed(path,**data)
        next(row for row in self.manifest['samples'] if row['path']==str(path.relative_to(self.root/'train')))['sha256']=native.checksum(path)

    def test_classes_visibility_and_correlated_trial_counts_are_preserved(self):
        self.add(state='Red',visibility=False)
        self.add(state=1,visibility=True)
        self.add(state='Green',visibility=None)
        self.add(status='ambiguous')
        self.add()
        before=copy.deepcopy(self.manifest)
        report=review_records(self.root,self.manifest,5)
        self.assertEqual(report['eligible_signals'],3)
        self.assertEqual(report['eligible_trials'],1)
        self.assertEqual(report['eligible_classes'],dict(red=1,yellow=1,green=1))
        self.assertEqual(report['eligible_visibility'],dict(visible=1,invisible=1,unknown=1))
        self.assertEqual(report['lane']['paint_cells'],5)
        self.assertEqual(report['lane']['known_negative_cells'],5)
        self.assertEqual(report['vehicle']['positive_cells'],5)
        self.assertEqual(report['approval_blockers'],[])
        self.assertEqual(before,self.manifest)
        json.dumps(report,allow_nan=False)

    def test_absence_missing_classes_and_offcamera_labels_do_not_block_alone(self):
        self.add(state='Red',visibility=False)
        self.add(state='Off')
        self.add()
        report=review_records(self.root,self.manifest,3)
        self.assertEqual(report['eligible_signals'],1)
        self.assertEqual(report['eligible_visibility']['invisible'],1)
        self.assertTrue(report['coverage_gaps'])
        self.assertFalse(report['approval_blockers'])

    def test_prefix_digest_is_stable_after_future_records_are_appended(self):
        self.add(state='Red')
        first=review_records(self.root,self.manifest,1)
        self.add()
        later=review_records(self.root,self.manifest,1)
        self.assertEqual(first['reviewed_population_sha256'],later['reviewed_population_sha256'])
        self.assertNotEqual(first['manifest_snapshot_sha256'],later['manifest_snapshot_sha256'])
        self.assertEqual(first['reviewed_population_sha256'],native.content_hash(self.manifest['samples'][:1]))

    def test_decoder_failure_and_missing_metadata_inhibit_approval(self):
        path=self.add(fallback=True)
        report=review_records(self.root,self.manifest,1)
        self.assertEqual(report['auxiliary_decode_failures'],1)
        self.assertTrue(report['approval_blockers'])
        self.assertEqual(report['auxiliary_failure_examples'][0]['sha256'],self.manifest['samples'][0]['sha256'])
        self.edit(path,lambda data:data.__setitem__('metadata_json',np.array('{}')))
        with self.assertRaisesRegex(ValueError,'train-0000000.*SHA'):
            review_records(self.root,self.manifest,1)

    def test_masked_optional_failure_remains_available_for_human_review(self):
        self.add(state='Red', visibility=False)
        self.add(fallback=True)
        report = review_records(self.root, self.manifest, 2)
        self.assertEqual(report['eligible_signals'], 1)
        self.assertEqual(report['auxiliary_decode_failures'], 1)
        self.assertEqual(report['auxiliary_failure_examples'][0]['sample_id'], 'train-0000001')
        self.assertEqual(report['approval_blockers'], [])

    def test_invalid_lane_and_signal_inputs_fail_closed(self):
        for field,value in (('lane_valid',np.zeros((1,200,200),bool)),
                            ('signal_eligible',np.array(False))):
            with self.subTest(field=field):
                self.manifest['samples']=[]
                path=self.add(state='Red')
                self.edit(path,lambda data:data.__setitem__(field,value))
                with self.assertRaises(ValueError):
                    review_records(self.root,self.manifest,1)

    def test_missing_target_coverage_blocks_approval_and_bad_hash_is_rejected(self):
        path=self.add(fallback=True)
        self.edit(path,lambda data:data.__setitem__('bev',np.zeros((1,200,200),np.uint8)))
        report=review_records(self.root,self.manifest,1)
        self.assertTrue(any('No eligible' in v for v in report['approval_blockers']))
        self.assertTrue(any('No positive vehicle' in v for v in report['approval_blockers']))
        self.assertTrue(any('No valid lane' in v for v in report['approval_blockers']))
        path.write_bytes(b'corrupt disposable fixture')
        with self.assertRaisesRegex(ValueError,'SHA differs'):
            review_records(self.root,self.manifest,1)
        with self.assertRaisesRegex(ValueError,'Need 500'):
            review_records(self.root,self.manifest)


if __name__=='__main__':
    unittest.main()
