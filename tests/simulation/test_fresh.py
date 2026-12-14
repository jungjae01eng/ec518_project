"""Offline V3 provider tests with a deterministic ordinary-traffic client fixture."""
from copy import deepcopy
from types import SimpleNamespace
import random
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.simulation.contracts import rig_calibration, validate_capture_case
from av_rig_design.simulation.fresh import FreshCarlaProvider, PROTOCOL

RIG = [[0., 0., 1.5, 0., 0., 90.]]


class Client:
    """Produce measured boxes and calibrations without importing CARLA."""
    def __init__(self, **kwargs):
        self.options = kwargs
        # A constructor may consume RNG while preparing assets; this must not
        # affect the next scene across a reconnect.
        np.random.uniform(size=17)
        random.random()
        self.world = SimpleNamespace(get_map=lambda: SimpleNamespace(to_opendrive=lambda: '<OpenDRIVE/>'))
        self._world_context = {'traffic_manager': SimpleNamespace(set_random_device_seed=lambda value: None)}
        self.closed = False

    def rollout(self, rig):
        n = len(rig)
        k, e = rig_calibration(rig)
        x, y = np.random.uniform(4, 30), np.random.uniform(-20, 20)
        box = np.array([[x+1,x+1,x-1,x-1,x+1,x+1,x-1,x-1],
                        [y+.5,y-.5,y-.5,y+.5,y+.5,y-.5,y-.5,y+.5],
                        [0,0,0,0,1,1,1,1], [1]*8],dtype=np.float64)
        self.last_capture = dict(intrinsics=k[0],extrinsics=e[0],cleanup=dict(completed=True,cleanup_errors=[]),
            metadata=dict(map_name=self.options['map_name'],requested_npcs=15,actual_npcs=1,
                snapshot_frame=42,rgb_frame_ids=[42]*n,world_episode_id=7,junction_id=6,
                ego_world_pose_carla=np.eye(4).tolist(),npc_actors=[dict(blueprint='vehicle.fixture',x=x,y=y)],weather={}))
        return [[np.full((1,n,3,224,400),np.random.uniform(),np.float32), k[0], [[box]], [[box]]]]

    def close(self):self.closed = True


class FreshProviderTests(unittest.TestCase):
    def provider(self, **values):
        return FreshCarlaProvider(values,client_factory=Client)

    def test_constructor_has_no_rpc_and_names_disjoint_partitions(self):
        p=self.provider()
        self.assertIsNone(p._client)
        self.assertEqual(p.partitions['train'],[('whole-map:Town03_Opt',-1)])
        with self.assertRaises(ValueError):self.provider(development_map='Town03_Opt')
        with self.assertRaises(ValueError):self.provider(development_map='Town03')

    def test_each_capture_gets_new_scene_with_full_npc_targets(self):
        p=self.provider()
        a,b=p.capture(RIG,'train')[0],p.capture(RIG,'train')[0]
        self.assertNotEqual(a['metadata']['scene_id'],b['metadata']['scene_id'])
        self.assertNotEqual(a['metadata']['vehicle_mask_sha256'],b['metadata']['vehicle_mask_sha256'])
        self.assertEqual(a['metadata']['actual_npcs'],1)
        self.assertEqual(a['metadata']['requested_npcs'],15)
        self.assertEqual(set(a['targets']),{'vehicle_bev'})
        self.assertEqual(p._client.options['max_spawn_attempts'],8)
        self.assertEqual(p._client.options['max_rollout_attempts'],1)
        self.assertFalse(p._client.options['filter_occluded'])
        self.assertTrue(p._client.options['strict_npc_setup'])
        self.assertEqual(p._client.options['spawn_clearance'], .05)
        self.assertEqual(p._client.options['ego_spawn_clearance'], .10)
        self.assertTrue(p._client.options['traffic_cache_dir'])
        self.assertEqual(p._client.options['traffic_cache_dir'], p._traffic_cache)
        self.assertEqual(p.draw_counter,2)

    def test_resume_restores_next_scene_and_preserves_policy_random_streams(self):
        p=self.provider(seed=56)
        p.capture(RIG,'train')
        saved=p.state_dict()
        np.random.seed(891);random.seed(98)
        numpy_expected=np.random.get_state();python_expected=random.getstate()
        a=p.capture(RIG*2,'train')[0]
        self.assertTrue(np.array_equal(numpy_expected[1],np.random.get_state()[1]))
        self.assertEqual(numpy_expected[2:],np.random.get_state()[2:])
        self.assertEqual(python_expected,random.getstate())
        q=self.provider(seed=56);q.load_state_dict(saved)
        b=q.capture(RIG*2,'train')[0]
        self.assertEqual(a['metadata'],b['metadata'])
        for key in a['inputs']:np.testing.assert_array_equal(a['inputs'][key],b['inputs'][key])
        np.testing.assert_array_equal(a['targets']['vehicle_bev'],b['targets']['vehicle_bev'])

    def test_empty_development_and_bad_resume_are_rejected(self):
        p=self.provider()
        with self.assertRaises((ValueError,RuntimeError)):p.capture([],'train')
        with self.assertRaises(RuntimeError):p.capture(RIG,'design_validation')
        saved=p.state_dict();saved['provenance']['protocol']='vehicle_bank_long_v1'
        with self.assertRaises(ValueError):p.load_state_dict(saved)
        saved=p.state_dict();saved['draw_counter']=-1
        with self.assertRaises(ValueError):p.load_state_dict(saved)

    def test_changed_map_is_rejected_before_scene_generation(self):
        p=self.provider();p.capture(RIG,'train')
        state=p.state_dict();state['map_fingerprint']='a'*64
        q=self.provider();q.load_state_dict(state)
        with patch.object(Client,'rollout') as rollout:
            with self.assertRaisesRegex(ValueError,'OpenDRIVE'):q.capture(RIG,'train')
            rollout.assert_not_called()
        self.assertTrue(q._client.closed)

    def test_failed_capture_poisoned_without_retry(self):
        p=self.provider()
        with patch.object(Client,'rollout',side_effect=RuntimeError('fixture failure')) as rollout:
            with self.assertRaisesRegex(RuntimeError,'fixture failure'):p.capture(RIG,'train')
            with self.assertRaises(RuntimeError):p.capture(RIG,'train')
            self.assertEqual(rollout.call_count,1)
        self.assertIn('fixture failure', p.last_failure['error'])
        self.assertEqual(p.last_failure['scene_draw'], 1)
        self.assertEqual(p.last_failure['configuration']['ego_spawn_clearance'], .10)
        with self.assertRaises(RuntimeError):p.state_dict()
        p.close();self.assertTrue(p._client.closed)

    def test_failed_capture_preserves_all_rejected_waypoints(self):
        class FailedClient(Client):
            def rollout(self, rig):
                self.last_capture = dict(scene_selection=dict(waypoint_index=10817),
                    ego_spawn_attempts=[dict(attempt=1, selected_waypoint_index=10817,
                        success=False, failure_classification='spawn_collision',
                        requested_transform=dict(location=dict(x=162., y=63., z=.10))),
                        dict(attempt=2, selected_waypoint_index=7741,
                        success=False, failure_classification='spawn_collision')],
                    cleanup=dict(completed=True, cleanup_errors=[]))
                raise RuntimeError('Ego spawn failed after bounded attempts')
        provider = FreshCarlaProvider(dict(max_spawn_attempts=2), client_factory=FailedClient)
        with self.assertRaisesRegex(RuntimeError, 'bounded attempts'):
            provider.capture(RIG, 'train')
        failure = provider.last_failure
        self.assertEqual(failure['attempts_consumed'], 2)
        self.assertEqual([a['selected_waypoint_index'] for a in failure['ego_spawn_attempts']],
                         [10817, 7741])
        self.assertEqual([a['scene_seed'] for a in failure['ego_spawn_attempts']],
                         [failure['scene_seed']]*2)
        self.assertEqual([a['scene_id'] for a in failure['ego_spawn_attempts']],
                         [failure['scene_id']]*2)
        self.assertTrue(failure['capture']['cleanup']['completed'])
        provider.close()

    def test_calibration_and_frame_mismatch_are_rejected(self):
        p=self.provider()
        case=p.capture(RIG,'train')[0]
        for corrupt in ('frame','calibration'):
            c=deepcopy(case)
            if corrupt=='frame':c['metadata']['label_frame']=41
            else:c['inputs']['intrinsics'][0,0,0,0]+=1
            with self.assertRaises(ValueError):validate_capture_case(c,'train',p.partitions,'live',RIG,supervision='vehicle')

    def test_protocol_cannot_claim_a_bank_and_maps_keep_real_junction(self):
        p=self.provider()
        c=p.capture(RIG,'train')[0]
        self.assertNotIn('bank_manifest_sha256',c['metadata'])
        self.assertEqual(c['metadata']['junction_id'],6)
        self.assertEqual(c['metadata']['fresh_scene_protocol'],PROTOCOL)
        c['metadata']['map_name']='Town05_Opt'
        with self.assertRaises(ValueError):validate_capture_case(c,'train',p.partitions,'live',RIG,supervision='vehicle')


class StrictNpcSetupTests(unittest.TestCase):
    def test_collisions_allowed_but_postspawn_failures_propagate(self):
        from unittest.mock import Mock
        import carla
        from av_rig_design.simulation.scene import add_npcs
        position = carla.Transform(carla.Location(10, 0, 0))
        blueprint = SimpleNamespace(has_attribute=lambda name: False)
        actor = SimpleNamespace(set_autopilot=Mock(side_effect=RuntimeError('TM disconnected')))
        world = SimpleNamespace(get_map=lambda: SimpleNamespace(
            get_waypoint=lambda location: SimpleNamespace(transform=position)),
            spawn_actor=Mock(side_effect=RuntimeError('Spawn failed because of collision at spawn position')))
        registered = []
        args = (world, 1, [blueprint], carla.Transform(), [position], .1, False, 0., 0., 8070)
        with patch('numpy.random.uniform', return_value=0.):
            self.assertEqual(add_npcs(*args, strict_setup=True), [])
            world.spawn_actor = Mock(return_value=actor)
            with self.assertRaisesRegex(RuntimeError, 'TM disconnected'):
                add_npcs(*args, strict_setup=True,
                         on_spawn=lambda actor, role: registered.append(actor))
            self.assertEqual(registered, [actor])
            self.assertEqual(world.spawn_actor.call_count, 1)
            world.spawn_actor = Mock(side_effect=RuntimeError('RPC timeout'))
            with self.assertRaisesRegex(RuntimeError, 'RPC timeout'):
                add_npcs(*args, strict_setup=True)
            self.assertEqual(add_npcs(*args), [])


class TrafficManagerCacheTests(unittest.TestCase):
    """Exercise native initialization wiring without connecting to CARLA."""
    def setup_cache(self, directory, *, files=None, empty=False):
        from pathlib import Path
        from unittest.mock import Mock
        events = []
        def cook(path):
            events.append('cook')
            Path(path).write_bytes(b'' if empty else b'fixture-map-cache')
        road_map = SimpleNamespace(name='Carla/Maps/Town03_Opt',
            cook_in_memory_map=cook, to_opendrive=lambda: '<OpenDRIVE/>')
        world = SimpleNamespace(get_map=lambda: road_map, get_actors=lambda: [],
            get_settings=lambda: SimpleNamespace(), get_weather=lambda: SimpleNamespace())
        client = SimpleNamespace(get_world=lambda: world, set_timeout=Mock(),
            set_files_base_folder=Mock(return_value=True), get_server_version=lambda: '0.9.15',
            get_required_files=Mock(return_value=files if files is not None else ['Carla/Maps/TM/Town03_Opt.bin']))
        def tm(port):
            events.append('tm')
            raise RuntimeError('stop before any simulator mutation')
        client.get_trafficmanager = Mock(side_effect=tm)
        return client, world, events

    def initialize(self, client, directory, lifecycle):
        from av_rig_design.simulation import scene
        with patch.object(scene.carla, 'Client', return_value=client), patch.object(
                scene.socket, 'create_connection', side_effect=OSError('free port')):
            scene.init_env('localhost',2070,8070,400,224,5,'unused','unused',2022,
                'Town03_Opt',1.,reuse_world=True,lifecycle=lifecycle,traffic_cache_dir=directory)

    def test_cooks_before_tm_and_records_content_identity(self):
        import tempfile
        from pathlib import Path
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            client, world, events = self.setup_cache(directory)
            context = {}
            with self.assertRaisesRegex(RuntimeError, 'stop before'):
                self.initialize(client,directory,context)
            self.assertEqual(events,['cook','tm'])
            client.get_required_files.assert_called_once_with('TM',False)
            self.assertEqual(context['traffic_cache']['sha256'],hashlib.sha256(b'fixture-map-cache').hexdigest())
            self.assertFalse(context['tm_owned'])
            self.assertTrue((Path(directory)/'0.9.15/Carla/Maps/TM/Town03_Opt.bin').is_file())

    def test_default_does_not_change_historical_cache_behavior(self):
        client, world, events = self.setup_cache(None)
        with self.assertRaisesRegex(RuntimeError, 'stop before'):
            self.initialize(client,None,{})
        self.assertEqual(events,['tm'])
        client.set_files_base_folder.assert_not_called()
        client.get_required_files.assert_not_called()

    def test_bad_paths_or_wrong_maps_fail_before_tm(self):
        import tempfile
        for files in ([], ['../Town03_Opt.bin'], ['/Town03_Opt.bin'],
                      ['Carla/Maps/TM/Town04.bin'], ['Town03_Opt.bin','Town05.bin']):
            with self.subTest(files=files), tempfile.TemporaryDirectory() as directory:
                client, world, events = self.setup_cache(directory,files=files)
                with self.assertRaises(ValueError):self.initialize(client,directory,{})
                self.assertEqual(events,[])
                client.get_trafficmanager.assert_not_called()

    def test_empty_cache_and_selection_failure_do_not_construct_tm(self):
        import tempfile
        for failure in ('empty','selection'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                client, world, events = self.setup_cache(directory,empty=True)
                if failure == 'selection':client.set_files_base_folder.return_value=False
                with self.assertRaises(RuntimeError):self.initialize(client,directory,{})
                client.get_trafficmanager.assert_not_called()

    def test_stale_cache_is_not_overwritten(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/'existing.bin';old.write_bytes(b'preserve')
            client, world, events=self.setup_cache(directory)
            with self.assertRaisesRegex(ValueError,'fresh private'):
                self.initialize(client,directory,{})
            self.assertEqual(old.read_bytes(),b'preserve')
            client.set_files_base_folder.assert_not_called()
            client.get_trafficmanager.assert_not_called()

    def test_occupied_world_prevents_cache_preparation(self):
        client, world, events=self.setup_cache(None)
        world.get_actors=lambda:[SimpleNamespace(id=7,type_id='vehicle.fixture')]
        with self.assertRaisesRegex(RuntimeError,'pre-existing'):
            self.initialize(client,'unused',{})
        client.set_files_base_folder.assert_not_called()
        client.get_trafficmanager.assert_not_called()


class DevelopmentSubsetTests(unittest.TestCase):
    def test_subset_requires_exact_manifest_receipt_and_geometry_source(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from av_rig_design.simulation.fresh import load_development_bank, FreshDevelopmentProvider
        from av_rig_design.simulation.vehicle_bank import file_hash
        geometry = 'simulation/labels.py'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            bank = dict(origin_manifest_sha256='b'*64, maps={'design_validation':'Town05_Opt'},
                source_sha256={geometry:file_hash(Path('av_rig_design')/geometry)},
                analysis_validation=[dict(map_name='Town05_Opt', map_fingerprint='c'*64,
                    junction_id=index, scene_id=str(index)) for index in range(9)])
            path.write_text(json.dumps(bank))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt = dict(status='passed',train_layouts=60,design_validation_layouts=3,
                analysis_validation_layouts=9,unique_vehicle_masks=72,
                origin_manifest_sha256='b'*64,manifest_sha256=digest)
            (path.parent/'complete.json').write_text(json.dumps(receipt))
            with patch('av_rig_design.simulation.fresh.DEVELOPMENT_MANIFEST',digest), patch(
                    'av_rig_design.simulation.vehicle_bank_long._validate_new_entry',
                    return_value=np.zeros((0,4,8))) as validate:
                result = load_development_bank(path)
                self.assertEqual(set(result['panels']), {'design_validation'})
                self.assertEqual(validate.call_count,9)
                self.assertTrue(all(call.args[1]=='analysis_validation' for call in validate.call_args_list))
                provider = FreshDevelopmentProvider(path, SimpleNamespace(close=lambda:None))
                with self.assertRaises(RuntimeError):provider.capture(RIG,'train')
                with patch('av_rig_design.simulation.vehicle_bank.file_hash', side_effect=
                        lambda p: digest if Path(p)==path else 'd'*64):
                    with self.assertRaisesRegex(ValueError,'compatibility'):
                        load_development_bank(path)
                receipt['status']='pending'
                (path.parent/'complete.json').write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError,'completion'):
                    load_development_bank(path)
                path.write_text('{}')
                with self.assertRaisesRegex(ValueError,'immutable'):
                    load_development_bank(path)





class EgoSpawnClearanceTests(unittest.TestCase):
    """V3 ego height changes must not resample the scene or move NPCs."""
    def test_same_waypoint_rejection_and_success_preserve_transform(self):
        import carla
        from unittest.mock import Mock
        from av_rig_design.simulation.carla import _spawn_normal_ego
        class Blueprint:
            id = 'vehicle.citroen.c3'
            def __iter__(self): return iter(())
        selected = carla.Transform(carla.Location(185.65, 58.85, 0), carla.Rotation(yaw=179.85))
        waypoint = SimpleNamespace(transform=selected, road_id=1066, lane_id=-1, section_id=0, s=0.)
        world = SimpleNamespace(get_map=lambda: SimpleNamespace(get_waypoint=lambda loc: waypoint))
        def spawn(bp, pose):
            if pose.location.z < .09:
                raise RuntimeError('Spawn failed because of collision at spawn position')
            return SimpleNamespace(id=42)
        world.spawn_actor = Mock(side_effect=spawn)
        with patch('numpy.random.choice', side_effect=AssertionError('unexpected fallback')):
            rejected = []
            with self.assertRaisesRegex(RuntimeError, 'collision'):
                _spawn_normal_ego(world, Blueprint(), selected, [selected], 1, .05, lambda a,r:a, rejected)
            accepted = []
            actor, pose = _spawn_normal_ego(world, Blueprint(), selected, [selected], 1, .10, lambda a,r:a, accepted)
        self.assertFalse(rejected[0]['success'])
        self.assertTrue(accepted[0]['success'])
        self.assertEqual(len(rejected), 1)
        self.assertEqual(selected.location.z, 0.)
        self.assertAlmostEqual(pose.location.z, .10)
        self.assertEqual(pose.location.x, selected.location.x)
        self.assertEqual(pose.rotation.yaw, selected.rotation.yaw)
        self.assertEqual(rejected[0]['selected_transform'], accepted[0]['selected_transform'])
        self.assertEqual(actor.id, 42)

    def test_v3_clearance_is_explicit_and_changes_provenance(self):
        a = FreshCarlaProvider({})
        b = FreshCarlaProvider(dict(ego_spawn_clearance=.05))
        self.assertEqual(a.configuration['spawn_clearance'], .05)
        self.assertEqual(a.configuration['ego_spawn_clearance'], .10)
        self.assertNotEqual(a.provenance['capture_configuration_sha256'], b.provenance['capture_configuration_sha256'])
        for value in (-.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError): FreshCarlaProvider(dict(ego_spawn_clearance=value))
        self.assertNotEqual(a.provenance['capture_configuration_sha256'],
                            FreshCarlaProvider(dict(max_spawn_attempts=9)).provenance['capture_configuration_sha256'])
        with self.assertRaisesRegex(ValueError, 'configuration'):
            FreshCarlaProvider(dict(max_spawn_attempts=9)).load_state_dict(a.state_dict())

    def test_collision_resampling_records_indices_without_extra_rng_draws(self):
        import carla
        from unittest.mock import Mock
        from av_rig_design.simulation.carla import _spawn_normal_ego
        poses=[carla.Transform(carla.Location(float(i),0,0)) for i in range(4)]
        road=SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(
            transform=poses[int(loc.x)], road_id=4, lane_id=1, section_id=0,
            s=3., is_junction=False, lane_width=3.5))
        attempts=[]
        def spawn(bp, pose):
            if pose.location.x != 3:
                raise RuntimeError('Spawn failed because of collision at spawn position')
            return SimpleNamespace(id=17)
        world=SimpleNamespace(get_map=lambda: road, spawn_actor=Mock(side_effect=spawn))
        class Blueprint:
            id='vehicle.fixture'
            def __iter__(self):return iter(())
        draws=[poses[2],poses[3]]
        with patch('numpy.random.choice', side_effect=draws) as choose:
            actor,_=_spawn_normal_ego(world,Blueprint(),poses[0],poses,3,.1,
                                      lambda actor,role:actor,attempts,initial_waypoint_index=0)
        self.assertEqual(actor.id,17)
        self.assertEqual([a['selected_waypoint_index'] for a in attempts],[0,2,3])
        self.assertEqual([a['failure_classification'] for a in attempts[:2]],['spawn_collision']*2)
        self.assertEqual(choose.call_count,2)
        self.assertEqual(world.spawn_actor.call_count,3)
        self.assertEqual(poses[0].location.z,0.)

    def test_collision_candidates_repeat_from_scene_seed_and_restore_global_rng(self):
        import carla
        from av_rig_design.simulation.carla import _spawn_normal_ego
        from av_rig_design.simulation.fresh import _scene_randomness
        poses = [carla.Transform(carla.Location(float(i), 0, 0)) for i in range(5)]
        road = SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(transform=poses[int(loc.x)]))
        def reject(bp, pose):
            raise RuntimeError('Spawn failed because of collision at spawn position')
        world = SimpleNamespace(get_map=lambda: road, spawn_actor=reject)
        class Blueprint:
            id = 'vehicle.fixture'
            def __iter__(self): return iter(())
        blueprint = Blueprint()
        outer = np.random.get_state()
        try:
            np.random.seed(987)
            before = np.random.get_state()
            sequences = []
            for _ in range(2):
                attempts = []
                with _scene_randomness(123):
                    with self.assertRaisesRegex(RuntimeError, 'bounded attempts'):
                        _spawn_normal_ego(world, blueprint, poses[0], poses, 4, .10,
                                          lambda actor, role: actor, attempts, initial_waypoint_index=0)
                sequences.append([a['selected_waypoint_index'] for a in attempts])
                after = np.random.get_state()
                self.assertTrue(np.array_equal(before[1], after[1]))
                self.assertEqual(before[2:], after[2:])
            expected = np.random.RandomState(123).randint(0, len(poses), size=3).tolist()
            self.assertEqual(sequences, [[0] + expected]*2)
        finally:
            np.random.set_state(outer)

    def test_exhaustion_and_noncollision_error(self):
        import carla
        from unittest.mock import Mock
        from av_rig_design.simulation.carla import _spawn_normal_ego
        class Blueprint:
            id='vehicle.fixture'
            def __iter__(self):return iter(())
        poses=[carla.Transform(carla.Location(float(i),0,0)) for i in range(2)]
        road=SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(transform=poses[int(loc.x)]))
        world=SimpleNamespace(get_map=lambda:road,spawn_actor=Mock(
            side_effect=RuntimeError('Spawn failed because of collision at spawn position')))
        records=[]
        with patch('numpy.random.choice',return_value=poses[1]) as choose:
            with self.assertRaisesRegex(RuntimeError,'bounded attempts'):
                _spawn_normal_ego(world,Blueprint(),poses[0],poses,3,.1,lambda actor,role:actor,
                                  records,initial_waypoint_index=0)
        self.assertEqual(len(records),3)
        self.assertEqual(choose.call_count,2)
        world.spawn_actor.side_effect=RuntimeError('RPC timeout')
        records=[]
        with patch('numpy.random.choice',side_effect=AssertionError('must not retry')):
            with self.assertRaisesRegex(RuntimeError,'RPC timeout'):
                _spawn_normal_ego(world,Blueprint(),poses[0],poses,10,.1,lambda actor,role:actor,
                                  records,initial_waypoint_index=0)
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]['failure_classification'],'other_spawn_error')


if __name__ == '__main__':
    unittest.main()
