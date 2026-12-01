"""Input-free candidate: regional APPROACH consensus, never a new exit proof.

The frozen v1 global fit and thresholds are retained. Only when no global fit
survives may disjoint reference-image regions support an APPROACH fallback.
This is image registration, not metric localization or a traversability proof.
No capture, files, input backend, temporal prediction or live authority here.
"""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np

from .mission3_landmarks import LandmarkConfig, Mission3Landmarks, _features
from .mission3_route import RouteView


@dataclass(frozen=True)
class RegionalConfig:
    minimum_regions: int = 2
    maximum_projection_spread_normalized: float = 0.15

    def validate(self):
        if self != RegionalConfig():
            raise ValueError("MISSION3_REGIONAL_CONFIG_MISMATCH")


# Disjoint quadrants of the existing world-view mask, in 960x540 coordinates.
# These are spatial partitions, not claims that a region is one physical plane.
REGIONS = ((48, 151, 398, 305), (398, 151, 749, 305),
           (48, 305, 398, 459), (398, 305, 749, 459))


def _heading(x, config):
    offset = x / 960 - 0.5
    return ("CENTER" if abs(offset) <= config.heading_deadzone_normalized
            else "LEFT" if offset < 0 else "RIGHT")


def _fit(before, after, config):
    if len(before) < config.minimum_matches:
        return None
    transform, mask = cv2.findHomography(before, after, cv2.RANSAC,
                                         config.maximum_reprojection_px)
    if transform is None or mask is None or not np.isfinite(transform).all():
        return None
    accepted = mask.reshape(-1).astype(bool)
    count = int(accepted.sum())
    if count < config.minimum_matches or count / len(before) < config.minimum_inlier_fraction:
        return None
    return transform, accepted


def _project(anchor, transform):
    point = np.array([[[anchor[0] * 960, anchor[1] * 540]]], np.float32)
    return cv2.perspectiveTransform(point, transform).reshape(2)


def _global_candidate(ref, before, after, config):
    fit = _fit(before, after, config)
    if fit is None:
        return None
    transform, accepted = fit
    current = after[accepted]
    span = np.ptp(current, axis=0) / np.array([960, 540])
    if ref.zone == "OPEN_AREA":
        if (span[0] < config.open_minimum_x_span
                or span[1] < config.open_minimum_y_span
                or float(np.prod(span)) < config.open_minimum_area_fraction):
            return None
        heading = "UNKNOWN"
    else:
        if span[0] < 0.2 or span[1] < 0.15:
            return None
        projected = _project(ref.exit_anchor, transform)
        if (not np.isfinite(projected).all() or not -960 <= projected[0] <= 1920
                or not -540 <= projected[1] <= 1080):
            return None
        heading = _heading(projected[0], config)
    return dict(count=int(accepted.sum()), reference=ref, heading=heading, span=span)


def _regional_candidate(ref, before, after, config, regional):
    if ref.zone != "APPROACH":
        return None, "REGIONAL_OPEN_AREA_FORBIDDEN"
    supports = []
    for index, (left, top, right, bottom) in enumerate(REGIONS):
        # A floor fit cannot locate a portal point above that floor. Restrict
        # support to the anchor's row before looking at any fit/heading result.
        if not top <= ref.exit_anchor[1] * 540 < bottom:
            continue
        inside = ((before[:, 0] >= left) & (before[:, 0] < right)
                  & (before[:, 1] >= top) & (before[:, 1] < bottom))
        source, current = before[inside], after[inside]
        fit = _fit(source, current, config)
        if fit is None:
            continue
        transform, accepted = fit
        supported_source = source[accepted]
        anchor = np.array(ref.exit_anchor) * [960, 540]
        if not supported_source[:, 1].min() <= anchor[1] <= supported_source[:, 1].max():
            continue
        # Do not extrapolate through a projective pole or a folded region.
        corners = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        denominators = np.c_[corners, np.ones(4)] @ transform[2]
        anchor_denominator = float(np.r_[anchor, 1] @ transform[2])
        projected = _project(ref.exit_anchor, transform)
        quad = cv2.perspectiveTransform(corners.reshape(1, 4, 2), transform).reshape(4, 2)
        if (not np.isfinite(projected).all() or not np.isfinite(quad).all()
                or np.any(np.abs(denominators) < 1e-9)
                or not (np.all(denominators > 0) or np.all(denominators < 0))
                or anchor_denominator * denominators[0] <= 0
                or not cv2.isContourConvex(quad)
                or cv2.contourArea(quad, oriented=True) <= 0
                or not 0 <= projected[0] < 960 or not 0 <= projected[1] < 540):
            continue
        supports.append(dict(region=index, count=int(accepted.sum()),
                             projected=projected, points=current[accepted],
                             source_points=supported_source,
                             heading=_heading(projected[0], config)))
    if len(supports) < regional.minimum_regions:
        return None, "INSUFFICIENT_REGIONAL_SUPPORT"
    source_hull = cv2.convexHull(np.concatenate([s["source_points"] for s in supports]))
    if cv2.pointPolygonTest(source_hull, tuple(np.array(ref.exit_anchor) * [960, 540]), False) < 0:
        return None, "REGIONAL_ANCHOR_NOT_BRACKETED"
    if len({s["heading"] for s in supports}) != 1:
        return None, "REGIONAL_HEADING_CONFLICT"
    projections = np.array([s["projected"] for s in supports]) / np.array([960, 540])
    if np.any(np.ptp(projections, axis=0) > regional.maximum_projection_spread_normalized):
        return None, "REGIONAL_PROJECTION_CONFLICT"
    points = np.concatenate([s["points"] for s in supports])
    span = np.ptp(points, axis=0) / np.array([960, 540])
    if span[0] < 0.2 or span[1] < 0.15:
        return None, "REGIONAL_SPATIAL_SUPPORT_INSUFFICIENT"
    return dict(count=sum(s["count"] for s in supports), reference=ref,
                heading=supports[0]["heading"], span=span,
                regions=[dict(region=s["region"], inliers=s["count"]) for s in supports]), None


class Mission3LandmarksV2:
    """Use only four verified existing references; retain no raw pixels/paths."""

    def __init__(self, compiled, config=RegionalConfig()):
        config.validate()
        if type(compiled) is not Mission3Landmarks or compiled.config != LandmarkConfig():
            raise ValueError("MISSION3_FROZEN_COMPILED_REFERENCES_REQUIRED")
        if not 1 <= len(compiled.references) <= compiled.config.maximum_references:
            raise ValueError("MISSION3_COMPILED_REFERENCE_COUNT_INVALID")
        self.references = tuple(compiled.references)
        self.config, self.regional = compiled.config, config

    def inspect(self, rgb, *, capture_ns):
        if type(capture_ns) is not int or capture_ns <= 0:
            raise ValueError("MISSION3_CAPTURE_TIMESTAMP_INVALID")
        xy, descriptors = _features(rgb, self.config)
        source = hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()
        unknown = RouteView(capture_ns, "UNKNOWN", "UNKNOWN", source)
        if descriptors is None or len(xy) < self.config.minimum_matches:
            return unknown, dict(reason="NO_SUPPORTED_PLACE_MATCH", method="GLOBAL_AND_REGIONAL")
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        global_candidates, cache = [], []
        for ref in self.references:
            neighbors = matcher.knnMatch(ref.descriptors, descriptors, k=2)
            matches = [a for pair in neighbors if len(pair) == 2
                       for a, b in [pair] if a.distance < self.config.ratio * b.distance]
            before = np.array([ref.points[m.queryIdx] for m in matches], np.float32).reshape(-1, 2)
            after = np.array([xy[m.trainIdx] for m in matches], np.float32).reshape(-1, 2)
            candidate = _global_candidate(ref, before, after, self.config)
            if candidate is not None:
                global_candidates.append(candidate)
            cache.append((ref, matches))
        global_candidates.sort(key=lambda c: (-c["count"], c["reference"].reference_id))
        if global_candidates:
            best = global_candidates[0]
            if any(c["reference"].zone != best["reference"].zone and c["count"] >= best["count"] * 0.85
                   for c in global_candidates[1:]):
                return unknown, dict(reason="CONFLICTING_PLACE_MATCHES", method="GLOBAL_V1")
            return self._result(best, capture_ns, source, "GLOBAL_V1")
        regional_candidates, rejected = [], []
        for ref, matches in cache:
            if ref.zone != "APPROACH":
                continue
            # One current feature may support at most one reference point.
            unique = {}
            for match in sorted(matches, key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
                unique.setdefault(match.trainIdx, match)
            selected = sorted(unique.values(), key=lambda m: m.queryIdx)
            before = np.array([ref.points[m.queryIdx] for m in selected], np.float32).reshape(-1, 2)
            after = np.array([xy[m.trainIdx] for m in selected], np.float32).reshape(-1, 2)
            candidate, reason = _regional_candidate(ref, before, after, self.config, self.regional)
            if candidate is not None:
                regional_candidates.append(candidate)
            else:
                rejected.append(reason)
        if not regional_candidates:
            return unknown, dict(reason="NO_SUPPORTED_PLACE_MATCH", method="REGIONAL_REJECTED",
                                 regional_rejections=rejected)
        if len({c["heading"] for c in regional_candidates}) != 1:
            return unknown, dict(reason="REGIONAL_REFERENCE_CONFLICT", method="REGIONAL_REJECTED")
        regional_candidates.sort(key=lambda c: (-c["count"], c["reference"].reference_id))
        return self._result(regional_candidates[0], capture_ns, source, "REGIONAL_APPROACH_CONSENSUS")

    @staticmethod
    def _result(candidate, capture_ns, source, method):
        ref = candidate["reference"]
        cue = RouteView(capture_ns, ref.zone, candidate["heading"], source, ref.reference_id)
        metadata = dict(reason="SUPPORTED_REFERENCE_GEOMETRY", method=method,
                        inliers=candidate["count"], x_span=float(candidate["span"][0]),
                        y_span=float(candidate["span"][1]), metric_position_known=False,
                        production_selected=False, exit_crossing_proven=False)
        if "regions" in candidate:
            metadata["regions"] = candidate["regions"]
        return cue, metadata
