"""Offline matched-capture and exclusive-owner contracts; no CARLA RPC."""

from copy import deepcopy
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from av_rig_design.simulation.provider import CarlaCaptureProvider, ExclusiveCarlaOwner, FixedMapCarlaOwners
from tests.fixtures.providers import LifecycleWorld, LifecycleClient, make_provider_fixture


class FixedMapOwnersTest(unittest.TestCase):
    def setUp(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        self.clients = {role: LifecycleClient(LifecycleWorld(town)) for role, town in maps.items()}
        for client in self.clients.values():
            client.set_timeout = Mock()
        self.factory = Mock(side_effect=[self.clients['train'], self.clients['design_validation']])
        self.owners = FixedMapCarlaOwners('remote-fixture', 2050, 2060, maps,
                                         owned=True, client_factory=self.factory)

    def test_each_remote_role_keeps_its_preloaded_world_without_map_loads(self):
        for role in ('train', 'design_validation', 'train'):
            client, episode = self.owners.client_for(role)
            self.assertIs(client, self.clients[role])
            self.assertEqual(episode, client.world.id)
        self.assertEqual(self.factory.call_args_list[0].args, ('remote-fixture', 2050))
        self.assertEqual(self.factory.call_args_list[1].args, ('remote-fixture', 2060))
        self.clients['design_validation'].world.name = 'Town01'
        with self.assertRaisesRegex(RuntimeError, 'Expected preloaded design_validation map Town05_Opt'):
            self.owners.client_for('design_validation')
        for client in self.clients.values():
            self.assertEqual(client.loads, [])
        self.owners.close()

    def test_validation_owner_closes_if_train_cleanup_fails(self):
        self.owners.owners['train'].unverified = True
        with self.assertRaisesRegex(RuntimeError, 'restoration remains unverified'):
            self.owners.close()
        self.assertTrue(self.owners.owners['design_validation'].closed)

    def test_overlapping_and_collection_blocks_are_rejected_without_rpc(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        for port in (2050, 2051, 2052, 2040, 2041, 2042, True):
            with self.subTest(port=port), self.assertRaises(ValueError):
                FixedMapCarlaOwners('remote-fixture', 2050, port, maps, owned=True,
                                   client_factory=self.factory)
        self.factory.assert_not_called()


class CarlaProviderTest(unittest.TestCase):
    def setUp(self):
        self.reset_fixture()

    def reset_fixture(self):
        self.fixture = make_provider_fixture()
        self.owner, self.capture = self.fixture.owner, self.fixture.capture
        self.plan, self.assets = self.fixture.plan, self.fixture.assets
        self.panels, self.rig = self.fixture.panels, self.fixture.rig

    def provider(self, **options):
        return self.fixture.provider(**options)

    def canonical_fixture(self):
        return self.fixture.canonical_fixture()

    def test_sensor_runtime_options_preserve_canonical_provenance_and_frozen_plan(self):
        asset, contract = self.canonical_fixture()
        events, budgets, callbacks = [], [], []
        plan_before = deepcopy(self.plan)
        with patch.dict(sys.modules, {'av_rig_design.simulation.annotations': SimpleNamespace(CanonicalLaneTargets=asset)}):
            default = self.provider(canonical_annotations='verified-fixture')
            provider = self.provider(canonical_annotations='verified-fixture',
                sensor_receive_timeout=120., sensor_diagnostics=events.append)
        self.assertEqual(provider.provenance, default.provenance)
        self.assertEqual(provider.canonical_contract, contract)

        def capture_with_runtime(*args, **kwargs):
            budgets.append(kwargs.pop('sensor_receive_timeout'))
            callbacks.append(kwargs.pop('sensor_diagnostics'))
            return self.capture(*args, **kwargs)

        provider.capture_fn = capture_with_runtime
        provider.capture(self.rig, 'train')
        # Invoke after the loop too: each callback must retain its own case IDs.
        for callback in callbacks:
            callback(dict(event='sensor_wait', status='received', role='untrusted'))
        self.assertEqual(budgets, [120.] * len(self.panels['train']))
        self.assertEqual([event['scene_id'] for event in events], [case['scene_id'] for case in self.panels['train']])
        self.assertTrue(all(event['role'] == 'train' for event in events))
        self.assertEqual(provider.plan, plan_before)
        self.assertEqual(self.plan, plan_before)
        self.assertEqual(provider.provenance, default.provenance)

    def test_default_capture_adds_no_sensor_options_and_from_dataset_forwards_optin(self):
        provider = self.provider()
        provider.capture_fn = Mock(wraps=self.capture)
        provider.capture(self.rig, 'train')
        for call in provider.capture_fn.call_args_list:
            self.assertNotIn('sensor_receive_timeout', call.kwargs)
            self.assertNotIn('sensor_diagnostics', call.kwargs)
        events = []
        with patch('av_rig_design.simulation.provider._read_assets',
                   return_value=(self.plan, self.assets, {'test_double': True})):
            configured = CarlaCaptureProvider.from_dataset('/fixture', self.panels, self.owner,
                sensor_receive_timeout=120., sensor_diagnostics=events.append)
        self.assertEqual(configured.sensor_receive_timeout, 120.)
        self.assertEqual(configured.provenance, provider.provenance)
        configured.sensor_diagnostics({'event': 'probe'})
        self.assertEqual(events, [{'event': 'probe'}])

    def test_invalid_sensor_options_are_rejected_without_capture(self):
        for budget in (True, False, 0, -1, float('inf'), float('nan'), '120'):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, 'Sensor receive'):
                self.provider(sensor_receive_timeout=budget)
        with self.assertRaisesRegex(ValueError, 'Sensor diagnostics'):
            self.provider(sensor_diagnostics='not callable')
        self.assertEqual(self.capture.calls, 0)

    def test_only_canonical_capture_receives_independent_recorded_npc_copies(self):
        provider = self.provider()
        provider.capture_fn = Mock(wraps=self.capture)
        provider.capture(self.rig, 'train')
        self.assertTrue(all('recorded_npcs' not in call.kwargs for call in provider.capture_fn.call_args_list))
        asset, contract = self.canonical_fixture()
        with patch.dict(sys.modules, {'av_rig_design.simulation.annotations': SimpleNamespace(CanonicalLaneTargets=asset)}):
            provider = self.provider(canonical_annotations='verified-fixture')
        observed = []

        def capture_with_recorded_actors(*args, **kwargs):
            records = kwargs['recorded_npcs']
            observed.append(deepcopy(records))
            records[0]['pose'][0][3] = 999.
            return self.capture(*args, **kwargs)

        provider.capture_fn = capture_with_recorded_actors
        provider.capture(self.rig, 'train')
        for spec, records in zip(self.panels['train'], observed):
            self.assertEqual(records, contract['entries']['train:' + spec['layout_id']]['geometry']['npcs'])
        self.assertEqual(provider.canonical_contract, contract)

    def test_explicit_canonical_support_is_fixed_with_separate_source_frames(self):
        asset, contract = self.canonical_fixture()
        with patch.dict(sys.modules, {'av_rig_design.simulation.annotations': SimpleNamespace(CanonicalLaneTargets=asset)}):
            provider = self.provider(canonical_annotations='verified-fixture')
        self.capture.validity_drift = True
        cases = provider.capture(self.rig * 2, 'train')
        for case in cases:
            metadata = case['metadata']
            self.assertEqual(set(case['inputs']), {'image', 'intrinsics', 'extrinsics'})
            self.assertTrue(case['targets']['lane_valid'].all())
            self.assertEqual(metadata['fresh_lane_teacher']['lane_valid']['changed_cells'], 1)
            self.assertEqual(metadata['lane_status'], 'canonical_reference_support')
            self.assertEqual(metadata['lane_coverage']['total_valid_cells'], 40000)
            self.assertEqual(metadata['label_frame'], metadata['snapshot_frame'])
            self.assertNotEqual(metadata['lane_source_frame'], metadata['snapshot_frame'])
            self.assertEqual(metadata['lane_annotation']['contract_sha256'], contract['manifest_sha256'])
        self.assertEqual(provider.provenance['target_protocol'], 'canonical_static_lane_v1')

    def test_canonical_support_rejects_scene_vehicle_signal_and_resume_changes(self):
        for flag in ('geometry_drift', 'mask_drift', 'signal_drift', 'stale_calibration'):
            self.reset_fixture()
            asset, _ = self.canonical_fixture()
            with patch.dict(sys.modules, {'av_rig_design.simulation.annotations': SimpleNamespace(CanonicalLaneTargets=asset)}):
                provider = self.provider(canonical_annotations='verified-fixture')
            setattr(self.capture, flag, True)
            with self.assertRaises(ValueError):
                provider.capture(self.rig * 2, 'train')
        self.reset_fixture()
        asset, _ = self.canonical_fixture()
        with patch.dict(sys.modules, {'av_rig_design.simulation.annotations': SimpleNamespace(CanonicalLaneTargets=asset)}):
            provider = self.provider(canonical_annotations='verified-fixture')
        with self.assertRaises(ValueError):
            self.provider().load_state_dict(provider.state_dict())

    def test_action_dependent_cameras_and_matched_phases_keep_only_rgb_calibration_inputs(self):
        provider = self.provider()
        first = provider.capture(self.rig, 'design_validation')
        second = provider.capture(self.rig + [[.2, .1, 1.6, -5., 180., 110.]], 'design_validation')
        self.assertEqual([int(c['targets']['signal_state'][0]) for c in first], [0, 1, 2, -1])
        self.assertEqual(second[0]['inputs']['image'].shape, (1, 2, 3, 224, 400))
        self.assertEqual(set(second[0]['inputs']), {'image', 'intrinsics', 'extrinsics'})
        self.assertEqual(first[0]['metadata']['scene_signature'], second[0]['metadata']['scene_signature'])
        self.assertNotEqual(first[0]['metadata']['snapshot_frame'], second[0]['metadata']['snapshot_frame'])
        self.assertIs(second[-1]['targets']['signal_eligible'][0].item(), False)
        self.assertIsNone(second[-1]['metadata']['signal_visible'])

    def test_invisible_governing_signal_remains_eligible(self):
        rig = [[0., 0., 1.5, 0., 180., 90.]]
        cases = self.provider().capture(rig, 'train')
        self.assertTrue(cases[0]['targets']['signal_eligible'].item())
        self.assertIs(cases[0]['metadata']['signal_visible'], False)

    def test_geometry_mask_calibration_and_ambient_drift_fail_closed(self):
        cases = [('geometry_drift', 'geometry_matches=False'),
                 ('mask_drift', "changed_masks=['bev']"),
                 ('stale_calibration', None), ('signal_drift', None), ('settings_drift', None)]
        for flag, detail in cases:
            with self.subTest(flag=flag):
                self.reset_fixture()
                provider = self.provider()
                provider.capture(self.rig, 'train')
                setattr(self.capture, flag, True)
                with self.assertRaises(ValueError) as raised:
                    provider.capture(self.rig * 2, 'train')
                if detail is not None:
                    self.assertIn('train:governed', str(raised.exception))
                    self.assertIn(detail, str(raised.exception))
                with self.assertRaisesRegex(RuntimeError, 'Only open'):
                    provider.capture(self.rig, 'train')

    def test_one_changed_lane_validity_cell_blocks_admission_and_resumption(self):
        provider = self.provider()
        provider.capture(self.rig, 'train')
        self.capture.validity_drift = True
        with self.assertRaises(ValueError) as raised:
            provider.capture(self.rig * 2, 'train')
        message = str(raised.exception)
        self.assertIn('geometry_matches=True', message)
        self.assertIn("changed_masks=['lane_valid']", message)
        self.assertIn('scene_id=train0', message)
        self.assertIn('cameras=2', message)
        with self.assertRaises(RuntimeError):
            provider.capture(self.rig, 'train')
        with self.assertRaises(ValueError):
            self.provider().load_state_dict(provider.state_dict())

    def test_direct_provider_rejects_corrupt_signal_metadata_before_matrix_admission(self):
        changes = [dict(signal_association=dict(status='ambiguous')), dict(signal_presence=False),
                   dict(signal_presence_valid=1), dict(actual_signal_state='Green'),
                   dict(signal_visible=None),
                   dict(signal_visibility=[dict(visible=True, visibility_valid=True, in_fov=False,
                                                 projection_valid=True, occlusion_checked=False)])]
        for change in changes:
            with self.subTest(change=change):
                self.reset_fixture()
                self.capture.metadata_changes = change
                with self.assertRaises(ValueError):
                    self.provider().capture(self.rig, 'train')

    def test_state_continuation_retains_scene_proofs_and_checks_configuration(self):
        provider = self.provider()
        provider.capture(self.rig, 'train')
        state = provider.state_dict()
        restored = self.provider()
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)
        restored.capture(self.rig * 2, 'train')
        corrupt = deepcopy(state)
        corrupt['layouts']['train:governed']['targets']['bev'] = 'broken'
        with self.assertRaisesRegex(ValueError, 'hashes'):
            self.provider().load_state_dict(corrupt)
        corrupt = deepcopy(state)
        corrupt['layouts']['train:governed']['geometry']['ego_pose'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.provider().load_state_dict(corrupt)
        self.panels['train'][0]['scene_seed'] = 50
        with self.assertRaises(ValueError):
            self.provider()

    def test_reserved_roles_invalid_rigs_and_incomplete_counterbalance_are_rejected(self):
        provider = self.provider()
        with self.assertRaises(RuntimeError):
            provider.capture(self.rig, 'test')
        self.assertEqual(self.owner.requests, [])
        for rig in ([], [[0., 0., 1., 0., 0., 90.]], [[0., 0., 1.5, 0., 0., 200.]]):
            with self.assertRaises(ValueError):
                provider.capture(rig, 'train')
        self.panels['train'].pop(0)
        with self.assertRaisesRegex(ValueError, 'matched R/Y/G'):
            self.provider()

    def test_native_a_bounds_are_preserved_without_b_height_clamping(self):
        provider = self.provider(single_cam=True)
        rig = [[1.72200568478, -.00475453292289, 1.05, -5., 0., 80.]]
        cases = provider.capture(rig, 'train')
        self.assertEqual(cases[0]['metadata']['rig_configuration'], rig)
        with self.assertRaises(ValueError):
            provider.capture(self.rig, 'train')


class ExclusiveCarlaOwnerTest(unittest.TestCase):
    """Owner checks need only lifecycle doubles, without capture panels."""

    def test_owner_requires_explicit_dedicated_non_collection_endpoint(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        for options in (dict(owned=False, port=2050), dict(owned=True, port=2040),
                        dict(owned=True, port='2040'), dict(owned=True, port=True),
                        dict(owned=True, port=65534)):
            with self.assertRaises(ValueError):
                ExclusiveCarlaOwner('127.0.0.1', maps=maps, **options)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        self.assertIsNone(owner.client)
        owner.close()
        self.assertTrue(owner.closed)

    def test_owner_rejects_any_collection_endpoint_overlap_before_rpc(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        factory = Mock()
        for port in range(2038, 2043):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, 'non-collection'):
                ExclusiveCarlaOwner('127.0.0.1', port, maps, owned=True, client_factory=factory)
        for port in (2037, 2043):
            owner = ExclusiveCarlaOwner('127.0.0.1', port, maps, owned=True, client_factory=factory)
            self.assertIsNone(owner.client)
            owner.close()
        factory.assert_not_called()

    def test_owner_requires_finite_positive_real_timeout_without_rpc(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        factory = Mock()
        for timeout in (float('nan'), float('inf'), -float('inf'), 0, -1, True, False, '30', None):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, 'finite positive real'):
                ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True,
                                    timeout=timeout, client_factory=factory)
        for timeout in (1, .5, np.float32(.25), np.float64(30.)):
            owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True,
                                        timeout=timeout, client_factory=factory)
            self.assertEqual(owner.timeout, float(timeout))
            self.assertIsNone(owner.client)
            owner.close()
        factory.assert_not_called()

    def test_owner_context_restores_frozen_colors_then_flags_without_rewinding_phase(self):
        world = LifecycleWorld()
        world.advance_after_unfreeze = True
        client = LifecycleClient(world)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050,
            {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}, owned=True)
        with owner.ambient_lights(client, 'train') as baseline:
            self.assertEqual(baseline, {'10': dict(state='Red', frozen=True), '20': dict(state='Red', frozen=True)})
            self.assertTrue(all(light.frozen and light.state == 'Red' for light in world.lights))
            with self.assertRaises(RuntimeError):
                with owner.ambient_lights(client, 'train'):
                    pass
        self.assertTrue(all(not light.frozen and light.state == 'Yellow' for light in world.lights))
        self.assertFalse(owner.active)
        self.assertFalse(owner.unverified)

    def test_owner_failure_keeps_primary_cause_and_cleanup_detail(self):
        world, maps = LifecycleWorld(), {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        with self.assertRaisesRegex(RuntimeError, 'deliberate restore failure') as raised:
            with owner.ambient_lights(LifecycleClient(world), 'train'):
                world.lights[0].fail_restore = True
                raise ValueError('primary capture failure')
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertIn('primary capture failure', str(raised.exception.__cause__))
        self.assertTrue(owner.unverified)
        self.assertFalse(owner.active)
        with self.assertRaisesRegex(RuntimeError, 'remains unverified'):
            owner.close()
        self.assertFalse(owner.closed)
        with self.assertRaises(RuntimeError):
            owner.client_for('train')

    def test_owner_refuses_occupied_or_synchronous_world_before_map_load(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        world, client = LifecycleWorld('Town01'), None
        client = LifecycleClient(world)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        owner.client = client
        for field in ('occupied', 'synchronous'):
            setattr(world, field, True)
            with self.assertRaisesRegex(RuntimeError, 'empty asynchronous'):
                owner.client_for('train')
            setattr(world, field, False)
            self.assertEqual(client.loads, [])
        _, episode = owner.client_for('train')
        self.assertEqual(client.loads, ['Town03_Opt'])
        self.assertEqual(episode, 99)


if __name__ == '__main__':
    unittest.main()
