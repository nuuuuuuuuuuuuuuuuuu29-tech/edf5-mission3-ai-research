import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from edf5_ranger_120s.mission3_clip_replay import OutdoorReferenceReplay, decode, evaluate
from edf5_ranger_120s.mission3_route import RouteView


class ScriptedRecognizer:
    def __init__(self, zones):
        self.zones = iter(zones)

    def inspect(self, rgb, *, capture_ns):
        return RouteView(capture_ns, next(self.zones), "CENTER", "0" * 64), {}


def compare(old, new, ms, **truth):
    frames = ((n, t * 1_000_000, None) for n, t in enumerate(ms))
    return evaluate(frames, {"old": ScriptedRecognizer(old), "new": ScriptedRecognizer(new)}, **truth)


class ReplayTests(unittest.TestCase):
    def test_same_frames_separate_state_and_timing(self):
        old = ["UNKNOWN", "UNKNOWN", "APPROACH", "OPEN_AREA", "OPEN_AREA"]
        new = ["APPROACH", "OPEN_AREA", "OPEN_AREA", "OPEN_AREA", "OPEN_AREA"]
        result = compare(old, new, [0, 120, 310, 600, 860], crossing_frame=3)
        self.assertEqual(result["old"]["summary"]["longest_unknown_ms"], 310)
        self.assertEqual(result["old"]["summary"]["detection_delay_ms"], 260)
        self.assertTrue(result["old"]["summary"]["crossing_detected"])
        self.assertFalse(result["new"]["summary"]["crossing_detected"])
        self.assertEqual(result["new"]["summary"]["premature_exit_count"], 1)
        self.assertEqual(len(result["new"]["frames"]), 5)

    def test_gap_and_unknown_interrupt_confirmation(self):
        zones = ["OPEN_AREA", "OPEN_AREA", "UNKNOWN", "OPEN_AREA", "UNKNOWN", "UNKNOWN"]
        summary = compare(zones, zones, [0, 510, 550, 630, 650, 900], no_crossing=True)["old"]["summary"]
        self.assertIsNone(summary["first_confirmation_frame"])
        self.assertEqual(summary["premature_exit_count"], 0)
        self.assertEqual(summary["first_unknown_frame"], 2)
        self.assertEqual(summary["longest_unknown_ms"], 250)

    def test_unlabelled_and_reviewed_negative_are_distinct(self):
        zones = ["OPEN_AREA", "OPEN_AREA", "OPEN_AREA"]
        self.assertIsNone(compare(zones, zones, [0, 40, 80])["old"]["summary"]["premature_exit_count"])
        self.assertEqual(compare(zones, zones, [0, 40, 80], no_crossing=True)
                         ["old"]["summary"]["premature_exit_count"], 1)

    def test_crossing_requires_both_sides(self):
        for boundary in (0, 2, 10):
            with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                compare(["UNKNOWN"] * 3, ["UNKNOWN"] * 3, [0, 50, 100], crossing_frame=boundary)

    def test_unknown_observations_remain_visible_after_exit_confirmation(self):
        zones = ["OPEN_AREA", "OPEN_AREA", "UNKNOWN", "UNKNOWN", "OPEN_AREA"]
        summary = compare(zones, zones, [0, 50, 100, 150, 200])["old"]["summary"]
        self.assertEqual(summary["first_confirmation_frame"], 1)
        self.assertEqual(summary["first_unknown_frame"], 2)
        self.assertEqual(summary["longest_unknown_ms"], 100)


class OutdoorReferenceTests(unittest.TestCase):
    def test_second_view_can_supply_its_own_match(self):
        rng = np.random.default_rng(99)
        with TemporaryDirectory() as temp:
            paths = []
            for name in ("level", "upward"):
                path = Path(temp) / f"{name}.png"
                gray = rng.integers(0, 256, (1080, 1920), dtype=np.uint8)
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                self.assertTrue(cv2.imwrite(str(path), rgb))
                paths.append(path)
            passage = Mock()
            passage.inspect.return_value = (RouteView(1, "UNKNOWN", "UNKNOWN", "0" * 64),
                                            {"reason": "NO_SUPPORTED_PLACE_MATCH"})
            candidate = OutdoorReferenceReplay(passage, *paths)
            cue, _ = candidate.inspect(rgb, capture_ns=1)
            self.assertEqual((cue.zone, cue.reference_id), ("OPEN_AREA", "reviewed-outdoor-2"))
            self.assertEqual(len(set(candidate.reference_hashes)), 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                OutdoorReferenceReplay(passage, paths[0], paths[0])

    def test_extra_view_only_resolves_an_unsupported_match(self):
        rgb = np.random.default_rng(42).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "reference.png"
            self.assertTrue(cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
            passage = Mock()
            candidate = OutdoorReferenceReplay(passage, path)
            for zone, reason in [("APPROACH", "PORTAL_AND_TWO_RAMP_BOUNDARIES"),
                                 ("UNKNOWN", "CONFLICTING_PLACE_MATCHES"),
                                 ("UNKNOWN", "PASSAGE_GEOMETRY_AMBIGUOUS"),
                                 ("OPEN_AREA", "SUPPORTED_REFERENCE_GEOMETRY")]:
                result = RouteView(1, zone, "UNKNOWN", "0" * 64), {"reason": reason}
                passage.inspect.return_value = result
                self.assertEqual(candidate.inspect(rgb, capture_ns=1), result)
            passage.inspect.return_value = (RouteView(1, "UNKNOWN", "UNKNOWN", "0" * 64),
                                            {"reason": "NO_SUPPORTED_PLACE_MATCH"})
            view, details = candidate.inspect(rgb, capture_ns=1)
            self.assertEqual((view.zone, details["method"]),
                             ("OPEN_AREA", "ADDITIONAL_OUTDOOR_REFERENCE"))
            self.assertEqual(candidate.inspect(np.zeros_like(rgb), capture_ns=1),
                             passage.inspect.return_value)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name) / "recording.mkv"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (1920, 1080))
        try:
            self.assertTrue(writer.isOpened())
            for level in (0, 50, 100, 150):
                pixels = np.full((1080, 1920, 3), level, dtype=np.uint8)
                writer.write(pixels)
        finally:
            writer.release()

    def sidecar(self, timestamps):
        path = self.video.with_suffix(".jsonl")
        path.write_text("".join(json.dumps(dict(segment_id=self.video.stem, global_sequence=i,
                                                sidecar_monotonic_ns=t)) + "\n"
                                for i, t in enumerate(timestamps)), encoding="utf-8")
        return path

    def test_full_pts_and_inclusive_subclip_keep_source_index(self):
        rows = list(decode(self.video))
        self.assertEqual([r[1] for r in rows], [0, 40_000_000, 80_000_000, 120_000_000])
        self.assertTrue(all(a[2].mean() < b[2].mean() for a, b in zip(rows, rows[1:])))
        clip = list(decode(self.video, self.sidecar([40, 60, 100, 150]), first=1, last=2))
        self.assertEqual([(i, t) for i, t, _ in clip], [(1, 20), (2, 60)])

    def test_incomplete_ranges_and_clock_rejected(self):
        with self.assertRaises(ValueError):
            list(decode(self.video, last=5))
        for times in ([50, 60], [50, 60, 55, 80], [10, 20, 30, 40, 50]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                list(decode(self.video, self.sidecar(times)))
