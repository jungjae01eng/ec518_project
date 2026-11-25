"""Offline checks for the six independent camera slots and their replay contract."""

import hashlib
import unittest

import numpy as np

from av_rig_design.camera_design.space import validate_rig
from av_rig_design.data_collection.diser_rigs import CAMERA_SLOTS, PAPER_RIG
from av_rig_design.data_collection.diser_rigs import paper_rig_metadata, paper_rig_spec, paper_uniform_rig


class RandomCameraRigTest(unittest.TestCase):
    def test_seed_replays_the_complete_rig_in_its_original_order(self):
        rng_before = np.random.get_state()
        rig = paper_uniform_rig(42)
        other = paper_uniform_rig(43)
        self.assertFalse(np.any(np.all(rig == other, axis=1)))
        np.testing.assert_array_equal(rig, paper_uniform_rig(np.uint32(42)))
        digest = hashlib.sha256(rig.astype('<f8').tobytes()).hexdigest()
        self.assertEqual(digest, '33c0455f4b8aac0d1ab50dbd2727c7b4f4113de66f14f48d7288530f3ed1756c')
        metadata = paper_rig_metadata(42)
        self.assertEqual(metadata['camera_rig'], PAPER_RIG)
        self.assertEqual(metadata['camera_slots'], list(CAMERA_SLOTS))
        entropy = metadata['rig_rng']['seed_sequence_entropy']
        self.assertEqual(entropy, [42, paper_rig_spec()['stream']])
        self.assertEqual(metadata['rig_rng']['bit_generator'], 'PCG64')
        rng_after = np.random.get_state()
        self.assertEqual(rng_after[0], rng_before[0])
        np.testing.assert_array_equal(rng_after[1], rng_before[1])
        self.assertEqual(rng_after[2:], rng_before[2:])

    def test_all_six_slots_cover_both_ends_of_each_released_range(self):
        rigs = np.stack([paper_uniform_rig(seed) for seed in range(256)])
        self.assertEqual(rigs.shape, (256, 6, 6))
        bounds = np.asarray(paper_rig_spec()['uniform_bounds'])
        for rig in rigs:
            self.assertEqual(validate_rig(rig), rig.tolist())
        unit = (rigs - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        self.assertTrue((unit.min(axis=0) < .05).all() and (unit.max(axis=0) > .95).all())
        self.assertTrue(np.any(np.all(abs(rigs[:, :, 4]) > 90., axis=1)))

    def test_seeds_are_uint32_and_fixed_count_has_no_presence_draw(self):
        for bad in (-1, 2**32, 1.5, 42., True, np.bool_(False), None):
            with self.subTest(seed=bad), self.assertRaisesRegex(ValueError, 'uint32'):
                paper_uniform_rig(bad)
        for edge in (0, 2**32 - 1):
            self.assertEqual(paper_uniform_rig(edge).shape, (6, 6))
        self.assertEqual(paper_rig_spec()['roll_deg'], 0.)
