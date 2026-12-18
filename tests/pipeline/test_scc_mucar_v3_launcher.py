"""CPU checks for the SCC wrapper's profile and paired-result admission."""

import hashlib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from av_rig_design.pipeline.experiment import load_experiment_config
from scripts import scc_joint_ppo as joint


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/scc_mucar_v3.sh"
PROFILES = {
    "av_rig_design/configs/mucar_v3_vehicle.yaml": "mucar_v3_fresh_v1",
    "av_rig_design/configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml": "diser_aligned_vehicle_lane_v1",
    "av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml": "diser_aligned_vehicle_lane_v1",
}


class SccMucarV3LauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text()

    def test_bash_syntax_and_allowed_profiles(self):
        subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
        start = self.source.index("PROFILE=${EC518_PROFILE:-")
        end = self.source.index('[[ -x "$EC518_PYTHON" ]]', start)
        selection = self.source[start:end] + 'printf "%s %s" "$PROFILE" "$EXPECTED_PROTOCOL"\n'
        for profile, protocol in PROFILES.items():
            with self.subTest(profile=profile):
                env = dict(os.environ, EC518_PROFILE=profile)
                result = subprocess.run(["bash", "-c", selection], cwd=ROOT,
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, profile + " " + protocol)
        bad = subprocess.run(["bash", "-c", selection], cwd=ROOT,
                             env=dict(os.environ, EC518_PROFILE="../../unreviewed.yaml"),
                             capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)

    def test_port_admission_uses_selected_provider_and_yaml_scene(self):
        code = self.source.split("<<'PYFIELDS'\n", 1)[1].split("\nPYFIELDS", 1)[0]

        class FakeProvider:
            def __init__(self, scene):
                self.configuration = scene

            def close(self):
                pass

        for profile, protocol, train, dev, tm in (
                ("av_rig_design/configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml",
                 "diser_aligned_vehicle_lane_v1", 2070, 2080, 8070),
                ("av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml",
                 "diser_aligned_vehicle_lane_v1", 2090, 2100, 8090)):
            with self.subTest(profile=profile):
                scene = dict(protocol=protocol, host="127.0.0.1", port=train,
                             tm_port=tm, map_name="Town03_Opt",
                             development_map="Town05_Opt")
                settings = dict(fresh_scene="scene.yaml", server=dict(
                    host="127.0.0.1", validation_port=dev),
                    perception_device="cuda", policy_device="cuda",
                    stop_timesteps=18, resume=None, output="/tmp/arm/run")
                output = StringIO()
                with patch("av_rig_design.pipeline.fresh_experiment.load_settings",
                           return_value=settings), patch(
                           "av_rig_design.pipeline.fresh_experiment._provider_types",
                           return_value=(FakeProvider, None, None)), patch(
                           "av_rig_design.pipeline.fresh_experiment.read_scene_configuration",
                           return_value=scene) as read_scene, patch("socket.socket"), patch.object(
                           sys, "argv", ["-", "settings.json", profile, protocol]), redirect_stdout(output):
                    exec(code, {"__name__": "__main__"})
                read_scene.assert_called_once_with("scene.yaml")
                self.assertEqual(output.getvalue().splitlines(), [
                    str(train), str(dev), "Town03_Opt", "Town05_Opt",
                    "/tmp/arm/run", "18", str(tm)])

    def _verify_bundle(self, profile_path, receipt_profile=None, expected_protocol=None,
                       corrupt_payload=False, omit_payload_hash=False):
        """Execute the actual final verifier on a tiny completed-run fixture."""
        code = self.source.split("<<'PYVERIFY'\n", 1)[1].split("\nPYVERIFY", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, job = root / "run", root / "job"
            checkpoint = output / "checkpoint-00000018"
            checkpoint.mkdir(parents=True)
            job.mkdir()
            profile = load_experiment_config(receipt_profile or profile_path)
            payloads = {"policy.zip": b"policy fixture", "training.pt": b"training fixture"}
            hashes = {name: hashlib.sha256(payload).hexdigest()
                      for name, payload in payloads.items()}
            if omit_payload_hash:
                del hashes["training.pt"]
            for name, payload in payloads.items():
                (checkpoint / name).write_bytes(payload)
            if corrupt_payload:
                (checkpoint / "training.pt").write_bytes(b"corrupted")
            (checkpoint / "checkpoint.json").write_text(json.dumps({
                "timesteps": 18, "provenance": {"profile": profile}, "sha256": hashes}))
            (output / "summary.json").write_text(json.dumps({
                "status": "completed_bounded_run", "timesteps": 18,
                "distinct_train_targets": 2}))
            transition = {"pm_updates": 2, "information": {
                "requested_rig": [[1.7, 0, 1.5, 0, 0, 85]],
                "validation_scene_ids": []}}
            (output / "transitions.jsonl").write_text(
                "".join(json.dumps(transition) + "\n" for _ in range(18)))
            (output / "rollouts.jsonl").write_text(json.dumps({
                "ppo_optimization_epochs": 10, "ppo_optimizer_steps": 30}) + "\n")
            env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep +
                       str(ROOT / "av_rig_design/cross_view_transformers"))
            result = subprocess.run([sys.executable, "-B", "-c", code,
                                     str(output), str(job), "18",
                                     expected_protocol or PROFILES[profile_path], profile_path],
                                    cwd=ROOT, env=env, capture_output=True, text=True)
            receipt = job / "passed.json"
            return result, json.loads(receipt.read_text()) if receipt.is_file() else None

    def test_final_verifier_accepts_each_reviewed_profile(self):
        for path, protocol in PROFILES.items():
            with self.subTest(profile=path):
                result, receipt = self._verify_bundle(path)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(receipt["protocol"], protocol)
                self.assertEqual(receipt["profile"], path)

    def test_final_verifier_rejects_wrong_arm_and_bad_payload(self):
        vehicle = "av_rig_design/configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml"
        joint = "av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml"
        result, receipt = self._verify_bundle(joint, receipt_profile=vehicle)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(receipt)
        result, receipt = self._verify_bundle(joint, corrupt_payload=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(receipt)
        result, receipt = self._verify_bundle(joint, omit_payload_hash=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(receipt)

    def test_preflight_preserves_first_error_and_rejects_incomplete_cleanup(self):
        """Exercise the actual probe body without opening a simulator or any socket."""
        code = self.source.split("<<'PYRGB'\n", 1)[1].split("\nPYRGB", 1)[0]
        for lose_tick, destroy_ok in [(True, False), (False, False), (False, True)]:
            with self.subTest(lose_tick=lose_tick, destroy_ok=destroy_ok), tempfile.TemporaryDirectory() as tmp:
                carla = Mock()
                carla.__file__ = 'mock/carla/__init__.py'
                client = carla.Client.return_value
                client.get_client_version.return_value = client.get_server_version.return_value = '0.9.15'
                world = client.get_world.return_value
                road = world.get_map.return_value
                road.name = 'Town03_Opt'
                road.get_spawn_points.return_value = [SimpleNamespace(location=SimpleNamespace(z=1.))]
                world.get_actors.return_value = []
                world.get_settings.side_effect = lambda: SimpleNamespace(synchronous_mode=False)
                sensor = world.spawn_actor.return_value
                sensor.id = 12
                sensor.destroy.return_value = destroy_ok
                frame = SimpleNamespace(frame=17, height=224, width=400,
                                        raw_data=bytes(range(256)) * 1400)
                sensor.listen.side_effect = lambda callback: callback(frame)
                if lose_tick:
                    world.tick.side_effect = TimeoutError('original tick failed')
                else:
                    world.tick.return_value = 17
                space = {}
                # Substitute only the OS-specific PID/listener lookup.
                before, after = code.split('deadline = time.monotonic() + 180', 1)
                argv = ['-', '2090', road.name, tmp, '42']
                with patch.dict(sys.modules, carla=carla), patch.object(sys, 'argv', argv), \
                        redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                    exec(before, space)
                    space['owns_listener'] = lambda: True
                    body = 'deadline = time.monotonic() + 180' + after
                    if lose_tick:
                        with self.assertRaisesRegex(TimeoutError, 'original tick failed'):
                            exec(body, space)
                    elif not destroy_ok:
                        with self.assertRaisesRegex(RuntimeError, 'cleanup'):
                            exec(body, space)
                    else:
                        exec(body, space)
                sensor.stop.assert_called_once()
                sensor.destroy.assert_called_once()
                self.assertFalse(world.apply_settings.call_args.args[0].synchronous_mode)
                self.assertEqual((Path(tmp) / 'rgb-2090.json').exists(), destroy_ok and not lose_tick)

    def test_joint_stops_match_vehicle_boundaries_and_cumulative_budget(self):
        stops = (54,) + joint.STOPS
        self.assertEqual(stops[-1], 5004)
        self.assertIn(1998, stops)
        self.assertIn(4590, stops)
        for start, stop in zip(stops, stops[1:]):
            self.assertTrue(0 < stop - start <= 432 and stop % 18 == 0)

    def test_90_pair_requires_own_profile_donor_ports_and_recovery(self):
        """A new arm only changes the donor and its objective, with private servers."""
        for plan in joint.PAIR:
            cfg = load_experiment_config(plan.profile)
            donor = 'vehicle_lane_stage1_bc30k_90_10_v1'
            cfg['perception']['stage1_donor_protocol'] = donor
            settings = dict(donor_protocol=donor, stage1_checkpoint_sha256=plan.donor_sha,
                            server=dict(port=plan.train_port, validation_port=plan.train_port + 10),
                            pm_schedule=dict(total_steps=10008))
            with patch.dict(os.environ, EC518_PROFILE=plan.profile):
                joint.check_identity(plan, cfg, settings)
                for bad in (dict(stage1_checkpoint_sha256=joint.LEGACY.donor_sha),
                            dict(server=dict(port=2070, validation_port=2080))):
                    with self.assertRaises(RuntimeError):
                        joint.check_identity(plan, cfg, dict(settings, **bad))
                with self.assertRaises(RuntimeError):
                    joint.check_identity(next(p for p in joint.PAIR if p != plan), cfg, settings)
            stops = (18, 36) + joint.STOPS
            for start, stop in zip(stops, stops[1:]):
                joint.check_boundary(plan, start, stop)
            for start, stop in [(18, 432), (36, 864), (4590, 5022), (36, 55)]:
                with self.assertRaises(RuntimeError):
                    joint.check_boundary(plan, start, stop)
        with self.assertRaises(RuntimeError):
            joint.check_boundary(joint.LEGACY, 18, 36)

    def test_failed_or_unrelated_accounting_cannot_advance_chain(self):
        for values in ('42 0 1', '42 1 0', '43 0 0', '42 0 0'):
            job, failed, code = values.split()
            record = f'jobnumber {job}\nfailed {failed}\nexit_status {code}\n'
            with patch.object(joint, 'active_jobs', return_value=[]), patch.object(
                    joint.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=record)):
                if values == '42 0 0':
                    self.assertEqual(joint.wait_success('42')['jobnumber'], '42')
                else:
                    with self.assertRaises(RuntimeError):
                        joint.wait_success('42')

    def test_joint_successor_rejects_bad_parent_before_running_any_command(self):
        """A valid-looking stop number must never bypass the accepted checkpoint hashes."""
        for defect in ('manifest', 'policy.zip', 'training.pt', 'INCOMPLETE', 'failure.json'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pair = root / 'qualify36-54' / 'checkpoint-00000054'
                pair.mkdir(parents=True)
                hashes = {}
                for name in ('policy.zip', 'training.pt'):
                    (pair / name).write_bytes(name.encode())
                    hashes[name] = joint.digest(pair / name)
                manifest = pair / 'checkpoint.json'
                manifest.write_text(json.dumps(dict(timesteps=54, sha256=hashes)))
                pin = joint.digest(manifest)
                self.assertEqual(joint.check_payloads(pair, pin)['timesteps'], 54)
                if defect == 'manifest':
                    manifest.write_text(manifest.read_text() + '\n')
                elif defect in hashes:
                    (pair / defect).write_bytes(b'changed payload')
                else:
                    (pair.parent / defect).touch()
                previous = dict(stop=54, checkpoint=str(pair), checkpoint_manifest_sha256=pin)
                with patch.object(joint.subprocess, 'run') as command:
                    with self.assertRaisesRegex(RuntimeError, 'Incomplete|receipt changed|Corrupt'):
                        joint.submit(root / 'operator', root, root, previous, 432)
                    command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
