"""Collision-tolerant replay of the immutable vehicle-layout bank.

Acquisition records the retained actor poses after physics has settled. CARLA
can reject a new spawn at that height, even in an empty world. This module is
runtime-only: it leaves the acquisition code and bank source hashes untouched.
"""

import hashlib
import sys
from time import monotonic

import numpy as np

from av_rig_design.simulation import vehicle_bank as bank


SPAWN_CLEARANCES_M = (0., 1., 2., 4.)


def _spawn_at_recorded_pose(context, record, label):
    """Spawn clear of the road, then restore the exact CARLA world transform."""
    from av_rig_design.data_collection.capture import _recorded_npc_transform, _register

    world = context['world']
    blueprint = world.get_blueprint_library().find(record['blueprint'])
    if record['color'] is not None:
        blueprint.set_attribute('color', record['color'])
    saved = _recorded_npc_transform(record['pose'])
    for clearance in SPAWN_CLEARANCES_M:
        trial = _recorded_npc_transform(record['pose'])
        trial.location.z += clearance
        try:
            actor = world.spawn_actor(blueprint, trial)
        except RuntimeError as error:
            if 'collision at spawn position' not in str(error).lower():
                raise
            if clearance == SPAWN_CLEARANCES_M[-1]:
                raise RuntimeError(
                    f'{label} cannot spawn at any recorded-pose clearance') from error
            continue
        # Register before either setter so cleanup owns an actor on partial failure.
        _register(context, actor, 'vehicle')
        actor.set_simulate_physics(False)
        actor.set_transform(saved)
        return actor, clearance
    raise AssertionError('The spawn-clearance sequence is nonempty')


def render_entry(client, entry, rig, *, timeout=120., owner):
    """Render exact recorded geometry with a temporary collision-free spawn."""
    import carla
    from av_rig_design.simulation import carla as sim
    from av_rig_design.simulation.provider import _empty_async, _light_records
    from av_rig_design.data_collection.capture import _register

    world = client.get_world()
    _empty_async(world)
    if (world.get_map().name.rsplit('/', 1)[-1] != entry['map_name'] or
            hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()
            != entry['map_fingerprint']):
        raise ValueError('Recorded map identity changed')
    context = sim._normal_context(world, client)
    lights = list(world.get_actors().filter('traffic.traffic_light'))
    original_lights = _light_records(world)
    if set(original_lights) != set(entry['lights']) or len({x['frozen'] for x in original_lights.values()}) > 1:
        raise ValueError('Traffic-light identities or restorable freeze flags differ')

    primary, result, lights_changed = None, None, False
    started = monotonic()
    try:
        # Match the captured weather and signal display before creating actors.
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = True, .05, False
        world.apply_settings(settings)
        weather = world.get_weather()
        for key, value in entry['weather'].items():
            setattr(weather, key, value)
        world.set_weather(weather)
        if lights:
            lights_changed = True
            lights[0].freeze(True)
            for light in lights:
                light.set_state(getattr(carla.TrafficLightState,
                    entry['lights'][str(light.get_opendrive_id())]['state']))

        ego, ego_clearance = _spawn_at_recorded_pose(context, entry['ego'], 'ego')
        npcs, npc_clearances = [], []
        for index, record in enumerate(entry['npcs']):
            npc, clearance = _spawn_at_recorded_pose(context, record, f'NPC {index}')
            npcs.append(npc)
            npc_clearances.append(clearance)
        cameras, _ = sim.get_cameras(rig, None, rig[0][-1], world, 400, 224, ego, None, False,
                                    on_spawn=lambda actor, role: _register(context, actor, role))
        frame = world.tick(timeout)
        wait_started = monotonic()
        rgb, _, measured = sim.render(cameras, None, 0, True, False, frame=frame, timeout=timeout,
                                     return_measurements=True, receive_deadline=wait_started + timeout)
        sensor_wait_seconds = monotonic() - wait_started
        snapshot = world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError('Another client advanced the vehicle-bank world')
        boxes, K, E, metadata = sim._normal_frame_record(ego, npcs, cameras, measured, snapshot)
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 8)
        mask = bank.assert_replayed_scene(entry, boxes, metadata['ego_world_pose_carla'],
            [snapshot.find(actor.id).get_transform().get_matrix() for actor in npcs],
            sim._scalar_attributes(world.get_weather()), _light_records(world))
        metadata.update(capture_seconds=monotonic()-started, sensor_wait_seconds=sensor_wait_seconds,
                        world_episode_id=int(world.id),
                        replay_spawn_clearances_m=dict(ego=ego_clearance, npcs=npc_clearances))
        result = dict(image=np.asarray(rgb, np.uint8).transpose(0, 3, 1, 2),
                      intrinsics=K.astype(np.float32), extrinsics=E.astype(np.float32),
                      bev=mask, metadata=metadata)
    except BaseException as error:
        primary = error
        raise
    finally:
        # Restore ambient world state and verify destruction of only our actors.
        if lights_changed:
            try:
                for light in lights:
                    light.set_state(getattr(carla.TrafficLightState,
                        original_lights[str(light.get_opendrive_id())]['state']))
            except BaseException as error:
                if primary is None:
                    primary = error
                print('Vehicle-bank light restoration failed: ' + repr(error), file=sys.stderr)
        try:
            report = sim._cleanup_normal_context(context, result is not None, primary, timeout)
        except BaseException as error:
            if primary is None:
                raise
            print('Native cleanup also failed: ' + repr(error), file=sys.stderr)
            report = dict(cleanup_errors=[repr(error)])
        errors = list(report.get('cleanup_errors', [])) + list(report.get('sensor_stop_errors', []))
        if lights_changed:
            try:
                owner._confirm_lights(world, {key: dict(value, frozen=True)
                    for key, value in original_lights.items()})
                lights[0].freeze(next(iter(original_lights.values()))['frozen'])
                owner._confirm_lights(world, original_lights, flags_only=True)
            except BaseException as error:
                owner.unverified, owner.last_cleanup_error = True, repr(error)
                errors.append('Light restoration: ' + repr(error))
        if errors or primary is not None and result is not None:
            if result is not None:
                raise RuntimeError('Vehicle-bank cleanup failed: ' + repr(errors)) from primary
            print('Vehicle-bank cleanup diagnostics: ' + repr(errors), file=sys.stderr)
    return result
