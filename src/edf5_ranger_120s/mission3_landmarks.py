"""Bounded ORB place/portal cue prototype from explicitly supplied references.

No file/capture/input APIs. References are AI-reviewed diagnostic anchors, not
human benchmark labels. OPEN_AREA needs broad current-frame support, not sky
brightness or seeing an exit through the tunnel. No metric map is inferred.
"""
from dataclasses import dataclass, asdict
import hashlib
import math
import re

import cv2
import numpy as np

from .mission3_route import RouteView


@dataclass(frozen=True)
class LandmarkConfig:
    maximum_references: int = 4
    maximum_features: int = 800
    ratio: float = 0.7
    minimum_matches: int = 16
    minimum_inlier_fraction: float = 0.65
    maximum_reprojection_px: float = 3.0  # 960x540 analysis coordinates
    heading_deadzone_normalized: float = 0.075
    open_minimum_x_span: float = 0.55
    open_minimum_y_span: float = 0.25
    open_minimum_area_fraction: float = 0.15

    def validate(self):
        if self != LandmarkConfig():
            raise ValueError("MISSION3_LANDMARK_PROTOTYPE_CONFIG_MISMATCH")


def _features(rgb, config):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (1080, 1920, 3):
        raise ValueError("MISSION3_RGB_FRAME_INVALID")
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
    mask = np.zeros_like(gray)
    mask[151:459, 48:749] = 255
    mask[280:459, 365:615] = 0  # player/weapon; HUD/radar lie outside the mask
    points, descriptors = cv2.ORB_create(nfeatures=config.maximum_features).detectAndCompute(gray, mask)
    xy = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
    return xy, descriptors


@dataclass(frozen=True)
class LandmarkReference:
    reference_id: str
    zone: str
    image_sha256: str
    exit_anchor: tuple | None
    points: object
    descriptors: object


class Mission3Landmarks:
    def __init__(self, config=LandmarkConfig()):
        config.validate()
        self.config = config
        self.references = []

    @classmethod
    def from_config(cls, config, images):
        if (config.get("schema_version") != "edf5-ranger-mission3-route-prototype-v1"
                or config.get("mission_number") != 3 or config.get("character_class") != "Ranger"
                or config.get("landmark_defaults") != asdict(LandmarkConfig())
                or config.get("exit_visible_is_exit_passed") is not False
                or config.get("open_area_confirmations") != 2
                or config.get("maximum_confirmation_gap_ms") != 500
                or config.get("navigation_target") != "PASSAGE_EXIT_NOT_RADAR_ENEMY"
                or config.get("travel_fire") != "FIRE_RELEASE"
                or config.get("travel_pitch_search") is not False
                or config.get("blind_timed_route") is not False
                or config.get("unknown_start") != "LOCALIZE_NO_INPUT"
                or type(config.get("references")) is not list or len(config["references"]) != 4
                or config.get("allowed_live_actions") != [] or config.get("input_enabled") is not False
                or config.get("production_selected") is not False):
            raise ValueError("MISSION3_MAP_CONFIG_MISMATCH")
        result = cls()
        for ref in config["references"]:
            anchor = ref["exit_anchor"]
            result.add_reference(reference_id=ref["reference_id"], zone=ref["zone"],
                                 rgb=images[ref["reference_id"]], source_sha256=ref["png_sha256"],
                                 exit_anchor=None if anchor is None else tuple(anchor))
            actual = hashlib.sha256(memoryview(np.ascontiguousarray(images[ref["reference_id"]]))).hexdigest()
            if actual != ref["rgb_sha256"]:
                raise ValueError("MISSION3_REFERENCE_PIXEL_HASH_MISMATCH")
        return result

    def add_reference(self, *, reference_id, zone, rgb, source_sha256, exit_anchor=None):
        if (len(self.references) >= self.config.maximum_references
                or any(r.reference_id == reference_id for r in self.references)
                or type(reference_id) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", reference_id) is None
                or zone not in {"APPROACH", "OPEN_AREA"}
                or type(source_sha256) is not str or len(source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in source_sha256)):
            raise ValueError("MISSION3_REFERENCE_INVALID")
        if zone == "APPROACH":
            if (not isinstance(exit_anchor, tuple) or len(exit_anchor) != 2
                    or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1
                               for x in exit_anchor)):
                raise ValueError("MISSION3_EXIT_ANCHOR_REQUIRED")
        elif exit_anchor is not None:
            raise ValueError("MISSION3_OPEN_REFERENCE_HAS_NO_EXIT_ANCHOR")
        xy, desc = _features(rgb, self.config)
        if desc is None or len(xy) < self.config.minimum_matches:
            raise ValueError("MISSION3_REFERENCE_FEATURES_INSUFFICIENT")
        self.references.append(LandmarkReference(reference_id, zone, source_sha256,
                                                  exit_anchor, xy.copy(), desc.copy()))

    def inspect(self, rgb, *, capture_ns):
        if type(capture_ns) is not int or capture_ns <= 0:
            raise ValueError("MISSION3_CAPTURE_TIMESTAMP_INVALID")
        xy, desc = _features(rgb, self.config)
        source = hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()
        candidates = []
        if desc is not None and len(xy) >= self.config.minimum_matches:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            for ref in self.references:
                neighbors = matcher.knnMatch(ref.descriptors, desc, k=2)
                matches = [a for pair in neighbors if len(pair) == 2
                           for a, b in [pair] if a.distance < self.config.ratio*b.distance]
                if len(matches) < self.config.minimum_matches:
                    continue
                before = np.array([ref.points[m.queryIdx] for m in matches], np.float32)
                after = np.array([xy[m.trainIdx] for m in matches], np.float32)
                transform, mask = cv2.findHomography(before, after, cv2.RANSAC,
                                                     self.config.maximum_reprojection_px)
                if transform is None or mask is None or not np.isfinite(transform).all():
                    continue
                accepted = mask.reshape(-1).astype(bool)
                count = int(accepted.sum())
                if (count < self.config.minimum_matches
                        or count/len(matches) < self.config.minimum_inlier_fraction):
                    continue
                current = after[accepted]
                span = np.ptp(current, axis=0)/np.array([960, 540])
                if ref.zone == "OPEN_AREA":
                    if (span[0] < self.config.open_minimum_x_span
                            or span[1] < self.config.open_minimum_y_span
                            or float(np.prod(span)) < self.config.open_minimum_area_fraction):
                        continue
                    heading = "UNKNOWN"
                else:
                    if span[0] < 0.2 or span[1] < 0.15:
                        continue
                    point = np.array([[np.array(ref.exit_anchor)*[960, 540]]], np.float32)
                    projected = cv2.perspectiveTransform(point, transform).reshape(2)
                    if (not np.isfinite(projected).all() or not -960 <= projected[0] <= 1920
                            or not -540 <= projected[1] <= 1080):
                        continue
                    offset = projected[0]/960-0.5
                    heading = ("CENTER" if abs(offset) <= self.config.heading_deadzone_normalized
                               else "LEFT" if offset < 0 else "RIGHT")
                candidates.append((count, ref, heading, span))
        candidates.sort(key=lambda x: (-x[0], x[1].reference_id))
        if not candidates:
            return RouteView(capture_ns, "UNKNOWN", "UNKNOWN", source), dict(reason="NO_SUPPORTED_PLACE_MATCH")
        best = candidates[0]
        if any(c[1].zone != best[1].zone and c[0] >= best[0]*0.85 for c in candidates[1:]):
            return RouteView(capture_ns, "UNKNOWN", "UNKNOWN", source), dict(reason="CONFLICTING_PLACE_MATCHES")
        return RouteView(capture_ns, best[1].zone, best[2], source, best[1].reference_id), dict(
            reason="SUPPORTED_REFERENCE_GEOMETRY", inliers=best[0],
            x_span=float(best[3][0]), y_span=float(best[3][1]),
            metric_position_known=False, production_selected=False)
