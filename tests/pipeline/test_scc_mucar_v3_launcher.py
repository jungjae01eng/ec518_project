"""CPU checks for the SCC wrapper's profile and paired-result admission."""

import hashlib
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from av_rig_design.pipeline.experiment import load_experiment_config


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


if __name__ == "__main__":
    unittest.main()
