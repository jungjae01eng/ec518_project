"""Completed B+C donor admission tests; fixtures are not trained checkpoints."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from av_rig_design.perception.stage1_donor import PROTOCOL, file_sha256, inspect_bc_donor
from av_rig_design.perception.cvt import NUSCENES_VEHICLE_SHA256
from av_rig_design.perception.stage1_training import VEHICLE70_PROTOCOL, VEHICLE90_PROTOCOL, load_configuration
from cross_view_transformer.data.stage1_bc import CONFIG_HASHES, TRAIN_MANIFESTS, VAL1189_MANIFEST


class BCDonorAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.bundle = self.root / 'checkpoint-00075000'
        self.bundle.mkdir()
        self.sources = {'reviewed-training.py': 'a' * 64}
        profile = Path(__file__).resolve().parents[2] / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml'
        cfg = load_configuration(profile)
        identity = dict(configuration=cfg, source_sha256=self.sources,
                        initializer_sha256=NUSCENES_VEHICLE_SHA256,
                        datasets=dict(train=dict(records=30000, manifests=list(TRAIN_MANIFESTS),
                            configurations=list(CONFIG_HASHES), offsets=[0, 25000], vehicle_target='npc_only'),
                            validation=dict(records=1189, split='val', config_sha256=CONFIG_HASHES[0],
                                            manifest_sha256=VAL1189_MANIFEST)))
        loss = dict(vehicle_weight=1., lane_weight=1.,
            vehicle={'_target_': 'cross_view_transformer.losses.BinarySegmentationLoss',
                     'alpha': -1., 'gamma': 2., 'label_indices': None},
            lane={'_target_': 'av_rig_design.perception.losses.MaskedLaneLoss'})
        model = {'_target_': 'av_rig_design.perception.cvt.build_vehicle_lane_cvt',
                 'dim_last': 64, 'outputs': dict(bev=[0, 1], center=[1, 2]),
                 'encoder': dict(backbone=dict(model_name='efficientnet-b4', image_height=224, image_width=400),
                    cross_view=dict(image_height=224, image_width=400),
                    bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100, w_meters=100, offset=0))}
        self.saved = dict(global_step=75000, epoch=40,
            hyper_parameters=dict(experiment=dict(protocol=PROTOCOL), optimizer=cfg['optimizer'],
                                  scheduler=cfg['scheduler'], loss=loss,
                                  model=model),
            state_dict={'backbone.lane_head.weight': torch.ones(1, 1, 1, 1),
                        'backbone.lane_head.bias': torch.zeros(1),
                        'backbone.cvt.encoder.fixture': torch.ones(1),
                        'backbone.cvt.to_logits.fixture': torch.ones(1)},
            optimizer_states=[dict(state={0: dict(step=75000)})],
            lr_schedulers=[dict(total_steps=75000, last_epoch=75000)],
            stage1_bc=dict(schema=1, protocol=PROTOCOL, identity=identity,
                cursor=dict(epoch=40, next_batch=0, optimizer_updates=75000, sample_presentations=1200000)))
        counts = dict(tp=1, fp=1, fn=1, predicted=2, target=2, known=4,
                      iou=1/3, precision=.5, recall=.5)
        self.metrics = dict(step=75000, threshold=0.4, state_unchanged=True, scenes=1189,
                            per_camera_count={str(k): dict(vehicle=counts, lane=counts) for k in range(1, 7)})
        self.write_fixture()

    def tearDown(self):
        self.temporary.cleanup()

    def write_fixture(self):
        path = self.bundle / 'training.pt'
        torch.save(self.saved, path)
        self.digest = file_sha256(path)
        (self.bundle / 'checkpoint.json').write_text(json.dumps(dict(
            schema=1, protocol=self.saved['stage1_bc']['protocol'], global_step=75000,
            sha256={'training.pt': self.digest})))
        validation = self.root / 'validation-step-00075000.json'
        validation.write_text(json.dumps(self.metrics))
        (self.root / 'completion.json').write_text(json.dumps(dict(status='completed', global_step=75000,
            checkpoint_sha256=self.digest, validation_sha256=file_sha256(validation))))

    def inspect(self, expected_protocol=PROTOCOL):
        return inspect_bc_donor(self.bundle, expected_sha256=self.digest,
                                expected_training_sources=self.sources,
                                expected_protocol=expected_protocol)

    def use_weighted_protocol(self, protocol=VEHICLE70_PROTOCOL):
        """Make the completed fixture declare one specific weighted lineage."""
        profile = Path(__file__).resolve().parents[2] / f'av_rig_design/configs/{protocol}.yaml'
        cfg = load_configuration(profile)
        self.saved['stage1_bc']['protocol'] = protocol
        self.saved['stage1_bc']['identity']['configuration'] = cfg
        self.saved['hyper_parameters']['experiment']['protocol'] = protocol
        self.saved['hyper_parameters']['optimizer'] = cfg['optimizer']
        self.saved['hyper_parameters']['scheduler'] = cfg['scheduler']
        self.saved['hyper_parameters']['loss']['vehicle_weight'] = cfg['loss_weights']['vehicle']
        self.saved['hyper_parameters']['loss']['lane_weight'] = cfg['loss_weights']['lane']
        self.write_fixture()

    def test_completed_contract_is_separate_from_older_donors(self):
        result = self.inspect()
        self.assertEqual(result['protocol'], PROTOCOL)
        self.assertEqual(result['sample_presentations'], 1200000)

    def test_vehicle70_requires_explicit_protocol_and_exact_loss(self):
        self.use_weighted_protocol()
        self.assertEqual(self.inspect(VEHICLE70_PROTOCOL)['protocol'], VEHICLE70_PROTOCOL)
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.inspect()
        self.saved['hyper_parameters']['loss']['vehicle_weight'] = 1.0
        self.saved['hyper_parameters']['loss']['lane_weight'] = 1.0
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'native loss'):
            self.inspect(VEHICLE70_PROTOCOL)

    def test_vehicle70_rejects_wrong_source_and_unsupported_variant(self):
        self.use_weighted_protocol()
        with self.assertRaisesRegex(ValueError, 'source'):
            inspect_bc_donor(self.bundle, expected_sha256=self.digest,
                expected_training_sources={'wrong': 'b' * 64}, expected_protocol=VEHICLE70_PROTOCOL)
        with self.assertRaisesRegex(ValueError, 'supported'):
            self.inspect('vehicle_lane_stage1_bc30k_unknown_v1')
        with self.assertRaisesRegex(ValueError, '9262642'):
            self.inspect(VEHICLE90_PROTOCOL)
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.inspect(PROTOCOL)

    def test_vehicle90_pilot_requires_job_digest_protocol_and_loss(self):
        self.use_weighted_protocol(VEHICLE90_PROTOCOL)
        with self.assertRaisesRegex(ValueError, '9262642'):
            self.inspect(VEHICLE90_PROTOCOL)
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.inspect(VEHICLE70_PROTOCOL)
        # Replace only the fixed payload digest, retaining every native validation check.
        pin = 'av_rig_design.perception.stage1_donor.VEHICLE90_SHA256'
        with patch(pin, self.digest):
            self.assertEqual(self.inspect(VEHICLE90_PROTOCOL)['protocol'], VEHICLE90_PROTOCOL)
        self.saved['hyper_parameters']['loss']['lane_weight'] = .6
        self.write_fixture()
        with patch(pin, self.digest), self.assertRaisesRegex(ValueError, 'native loss'):
            self.inspect(VEHICLE90_PROTOCOL)

    def test_native_loader_restores_both_heads_after_strict_admission(self):
        from av_rig_design.perception.stage1_donor import load_bc_donor
        # Tiny declared architecture fixture: real admission and strict tensor load,
        # with only Hydra construction substituted to avoid a production-sized CVT.
        model=torch.nn.Module()
        model.cvt=torch.nn.Module()
        model.cvt.encoder=torch.nn.Module()
        model.cvt.encoder.register_parameter('fixture',torch.nn.Parameter(torch.zeros(1)))
        model.cvt.to_logits=torch.nn.Module()
        model.cvt.to_logits.register_parameter('fixture',torch.nn.Parameter(torch.zeros(1)))
        model.lane_head=torch.nn.Conv2d(1,1,1)
        with patch('hydra.utils.instantiate',return_value=model) as factory:
            loaded=load_bc_donor(self.bundle,expected_sha256=self.digest,
                                expected_training_sources=self.sources,device='cpu')
        self.assertFalse(factory.call_args.args[0]['encoder']['backbone']['pretrained'])
        self.assertFalse(loaded.training)
        self.assertEqual(loaded.stage1_provenance['protocol'],PROTOCOL)
        for key,value in loaded.state_dict().items():
            self.assertTrue(torch.equal(value,self.saved['state_dict']['backbone.'+key]))
        self.use_weighted_protocol()
        with patch('hydra.utils.instantiate', return_value=model):
            weighted = load_bc_donor(self.bundle, expected_sha256=self.digest,
                expected_training_sources=self.sources,
                expected_protocol=VEHICLE70_PROTOCOL, device='cpu')
        self.assertEqual(weighted.stage1_provenance['protocol'], VEHICLE70_PROTOCOL)
        for key, value in weighted.state_dict().items():
            self.assertTrue(torch.equal(value, self.saved['state_dict']['backbone.' + key]))

    def test_checkpoint_digest_and_source_map_are_required(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            inspect_bc_donor(self.bundle, expected_sha256='0' * 64, expected_training_sources=self.sources)
        with self.assertRaisesRegex(ValueError, 'source'):
            inspect_bc_donor(self.bundle, expected_sha256=self.digest, expected_training_sources={'wrong': 'b' * 64})

    def test_partial_run_and_missing_final_validation_rejected(self):
        (self.root / 'INCOMPLETE').write_text('evaluation failed')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.inspect()
        (self.root / 'INCOMPLETE').unlink()
        self.saved['stage1_bc']['cursor']['optimizer_updates'] = 74999
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, '75000'):
            self.inspect()

    def test_scheduler_and_optimizer_counters_cannot_disagree(self):
        self.saved['lr_schedulers'][0]['last_epoch'] = 74999
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'scheduler'):
            self.inspect()
        self.saved['lr_schedulers'][0]['last_epoch'] = 75000
        self.saved['optimizer_states'][0]['state'][0]['step'] = 74999
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'optimizer counters'):
            self.inspect()

    def test_tampered_validation_and_dataset_identity_rejected(self):
        (self.root / 'validation-step-00075000.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'completion receipt'):
            self.inspect()
        self.saved['stage1_bc']['identity']['datasets']['train']['manifests'][1] = 'f' * 64
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'dataset identities'):
            self.inspect()

    def test_native_loss_cannot_contradict_declared_objective(self):
        self.saved['hyper_parameters']['loss']['lane_weight'] = .1
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'native loss'):
            self.inspect()

    def test_finite_validation_and_full_encoder_required(self):
        self.metrics['per_camera_count']['1']['vehicle']['iou'] = float('nan')
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'finite proportions'):
            self.inspect()
        self.metrics['per_camera_count']['1']['vehicle']['iou'] = 1/3
        del self.saved['state_dict']['backbone.cvt.encoder.fixture']
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'finite CVT'):
            self.inspect()


if __name__ == '__main__':
    unittest.main()
