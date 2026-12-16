"""CPU-only fixtures for the reviewed A100 deployment gate, without training."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import scc_stage1_bc_review as guard


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return sha256(path.read_bytes()).hexdigest()


class ReviewedAdmission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        deploy = patch.object(guard, 'DEPLOY', root)
        deploy.start()
        self.addCleanup(deploy.stop)
        self.prior, self.study, self.job = root / 'job-9253112', root / 'job-9255169', root / 'fresh'
        self.path = root / 'review.json'
        (root / 'SOURCE_SHA256SUMS').write_text('fixture')
        runtime = dict(gpu_name='A100', numerical_backend='fixture')
        old = dict(source_sha256={}, numerical_backend='fixture')
        admission = dict(identity=old, status='admitted_without_training', native_decode=dict(status='passed'))
        write(self.job / 'admission/admission.json', admission)
        write(self.job / 'runtime.json', runtime)
        write(self.study / 'runtime.json', runtime)
        write(self.study / 'deterministic-probe/probe.json',
              dict(status='unsupported', optimizer_updates=0, failure='upsample_bilinear2d_backward_out_cuda'))
        exact = dict(bit_exact=True)
        write(self.prior / 'recovery/comparison.json', dict(status='failed', initial_state=exact,
              immediate_restore=exact, failed_comparisons=['split_boundary', 'continuation']))
        capacity = {}
        for name in ('six-camera', 'six-camera-max-lr'):
            updates = [dict(physical_batch=16, cameras=6, lr=.004, scheduler_step=i, optimizer_step_counts=[i],
                            model_state_finite=True, optimizer_state_finite=True) for i in range(1, 4)]
            capacity[name] = write(self.prior / name / 'phase.json',
                                   dict(status='passed', device='cuda', identity=old, final_step=3, updates=updates))
        diagnostic = dict(production_admission=False, capacity_receipts=capacity,
                          prior_admission_sha256=write(self.prior / 'admission/admission.json', admission),
                          prior_runtime_sha256=write(self.prior / 'runtime.json', runtime))
        common = dict(identity=dict(old, recovery_diagnostic=diagnostic), runtime=runtime)
        write(self.study / 'seed/study.json', dict(common, status='passed'))

        # Model one held-out reference and three other trajectories on the same six batches.
        rows = [dict(step=i, cameras=i, physical_batch=16, sample_presentations=i*16,
                     sample_ids=['id'], source_datasets=['B'], payload_sha256=['hash'], selected_camera_indices=[0],
                     batch_tensor_sha256={'bev': 'test'}, global_indices=list(range(16*i-16, 16*i)),
                     sampler=dict(epoch=0, next_batch=i), metrics=dict(scheduler_step=i),
                     snapshots=dict.fromkeys(guard.STAGES)) for i in range(1, 7)]
        base = dict(common, status='passed', updates=rows, final_step=6, sample_presentations=96, immediate_restore=exact)
        controls = [dict(sha256=write(self.study / f'control-{i}/study.json', dict(base, role='control')))
                    for i in range(3)]
        names = ('loss', 'terms.lane', 'terms.vehicle', 'prediction.lane', 'prediction.bev',
                 'probability.lane', 'probability.bev')
        tensor = dict(differing_elements=0, maximum_absolute=0., rms_absolute=0., foreground_disagreement=0.)
        stage = dict(exact=True, exact_failures=[], tensors=dict.fromkeys(names, tensor))
        bounds = {f'{i}/{s}': dict.fromkeys(names) for i in range(1, 7) for s in guard.STAGES}
        digest = write(self.study / 'envelope/envelope.json',
                       dict(common, status='locked', control_receipts=controls, bounds=bounds))
        base.update(envelope_sha256=digest)
        replay = dict(immediate_restore=exact, updates=rows[3:])
        write(self.study / 'heldout/study.json', dict(base, role='heldout', same_process=replay))
        write(self.study / 'recovered/study.json', dict(base, role='recovered', updates=rows[3:]))
        for role, step in guard.CHECKPOINTS:
            write(self.study / role / f'checkpoint-{step:08d}/checkpoint.json',
                  dict(global_step=step, sha256={'training.pt': 'hash'}))
        comparisons = {}
        for key, count in guard.COUNTS.items():
            start = 1 if key.startswith('heldout') else 4
            comparisons[key] = dict(within_envelope=False, failures=[{}]*count,
                                    first_recorded_difference=dict(stage=f'{start}/backward'))
            name = 'heldout-vs-control-' + key[-1] if start == 1 else key.replace('_', '-')
            write(self.study / 'assessment' / (name + '.json'), {k: stage for k in bounds if int(k[0]) >= start})
        write(self.study / 'assessment/assessment.json', dict(common, status='no_go', production_qualified=False,
              exact_restoration=True, comparisons=comparisons, envelope_sha256=digest))

    def test_separate_decision_and_checkpoint_verification(self):
        receipt = guard.review(self.prior, self.study)
        self.assertEqual((receipt['historical_screen'], receipt['decision'], receipt['numerical_equivalence']),
                         ('no_go', 'GO', 'unqualified'))
        self.assertEqual(len(receipt['numerical_peaks']), 5)
        self.assertEqual(receipt['deterministic_probe']['status'], 'unsupported')
        self.assertIn(str(self.study / 'deterministic-probe/probe.json'), receipt['evidence_sha256'])
        digest = write(self.path, receipt)
        verifier = Mock(side_effect=[dict(global_step=3), dict(global_step=6)])
        with patch.dict(sys.modules, {'av_rig_design.perception.stage1_training': Mock(verify_checkpoint=verifier)}):
            guard.verify(self.path, digest, self.job)
        self.assertEqual(verifier.call_count, 2)

    def test_changed_deployment_runtime_or_receipt_rejected(self):
        digest = write(self.path, guard.review(self.prior, self.study))
        with self.assertRaisesRegex(ValueError, 'digest'):
            guard.verify(self.path, 'wrong', self.job)
        write(self.job / 'runtime.json', {})
        with self.assertRaisesRegex(ValueError, 'runtime'):
            guard.verify(self.path, digest, self.job)
        (guard.DEPLOY / 'SOURCE_SHA256SUMS').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'evidence'):
            guard.verify(self.path, digest, self.job)

    def test_exact_mismatch_and_nonfinite_comparison_rejected(self):
        path = self.study / 'assessment/fresh-process.json'
        data = json.loads(path.read_text())
        data['6/postupdate']['exact_failures'] = ['rng']
        write(path, data)
        with self.assertRaisesRegex(ValueError, 'Discrete state'):
            guard.review(self.prior, self.study)
        data['6/backward']['tensors']['loss']['maximum_absolute'] = float('nan')
        write(path, data)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            guard.review(self.prior, self.study)

    def test_repeated_update_rejected(self):
        path = self.study / 'recovered/study.json'
        item = json.loads(path.read_text())
        item['updates'][1] = item['updates'][0]
        write(path, item)
        with self.assertRaisesRegex(ValueError, 'continuation'):
            guard.review(self.prior, self.study)

    def test_create_refuses_overwrite(self):
        self.path.write_text('preserved')
        with patch.object(sys, 'argv', ['review', 'create', '--prior-job', str(self.prior),
                                       '--study-job', str(self.study), '--output', str(self.path)]):
            with self.assertRaises(FileExistsError):
                guard.main()
        self.assertEqual(self.path.read_text(), 'preserved')
