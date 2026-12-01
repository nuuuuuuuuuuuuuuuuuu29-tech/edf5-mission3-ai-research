import unittest

import numpy as np

from edf5_ranger_120s.mission3_building_pair import OutdoorBuildingPair


class BuildingPairTests(unittest.TestCase):
    def test_requires_both_landmarks_at_compatible_positions(self):
        rng = np.random.default_rng(123)
        roof = rng.integers(0, 256, (30, 52), dtype=np.uint8)
        mast = rng.integers(0, 256, (48, 20), dtype=np.uint8)
        detector = OutdoorBuildingPair.__new__(OutdoorBuildingPair)
        detector.templates = [(1.0, roof, mast)]
        frame = np.zeros((270, 480), np.uint8)
        frame[164:212, 160:180] = mast
        self.assertFalse(detector.supports(frame))
        frame[202:232, 10:62] = roof
        self.assertTrue(detector.supports(frame))
        frame[164:212, 160:180] = 0
        self.assertFalse(detector.supports(frame))
        frame[110:158, 160:180] = mast
        self.assertFalse(detector.supports(frame))
