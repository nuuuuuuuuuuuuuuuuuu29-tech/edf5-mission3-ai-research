"""Current-frame Mission-3 APPROACH cue; no references, capture or actuation.

A bright bounded opening alone is insufficient. Its top/side edges and two
outward/downward ramp boundaries must agree in the current world-view mask.
This diagnostic shape cue proves neither free space nor physical exit crossing.
"""
from dataclasses import dataclass
import hashlib
import math

import cv2
import numpy as np

from .mission3_landmarks import LandmarkConfig
from .mission3_route import RouteView


@dataclass(frozen=True)
class PassageGeometryConfig:
    minimum_area_fraction: float = 0.01
    maximum_area_fraction: float = 0.25
    minimum_width_fraction: float = 0.15
    maximum_width_fraction: float = 0.75
    minimum_height_fraction: float = 0.05
    maximum_height_fraction: float = 0.4
    minimum_fill_fraction: float = 0.75
    minimum_aspect: float = 1.5
    maximum_aspect: float = 10.0
    minimum_top_edge_coverage: float = 0.6
    minimum_side_edge_coverage: float = 0.5
    edge_band_px: int = 5
    ramp_extension_px: int = 40
    maximum_components: int = 16
    maximum_lines: int = 128

    def validate(self):
        if self != PassageGeometryConfig():
            raise ValueError("M3_PASSAGE_GEOMETRY_CONFIG_MISMATCH")


def _world_mask(*, for_edges=False):
    # Same world-view outer bounds; Radar ROI unchanged. The edge mask excludes
    # the player silhouette without hiding the flanking ramp boundaries.
    mask = np.zeros((540, 960), np.uint8)
    mask[151:459, 48:749] = 255
    if for_edges:
        mask[300:459, 410:600] = 0
    else:
        mask[280:459, 365:615] = 0
    return mask


def _coverage(edges, x, y, width, height, band):
    top = edges[max(0, y-band):y+band+1, x:x+width]
    y0, y1 = y+max(1, height//10), y+height-max(1, height//10)
    left = edges[y0:y1, max(0, x-band):x+band+1]
    right = edges[y0:y1, x+width-band:x+width+band+1]
    return (float(np.any(top, axis=0).mean()), float(np.any(left, axis=1).mean()),
            float(np.any(right, axis=1).mean()))


def _ramp_pair(lines, x, y, width, height, config):
    bottom = y+height
    center = x+width/2
    sides = {-1: [], 1: []}
    for x1, y1, x2, y2 in lines:
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx, dy = x2-x1, y2-y1
        if (dy < config.ramp_extension_px or abs(dx) < max(24, width*0.15)
                or not 0.25 <= abs(dx/dy) <= 8
                or abs(y1-bottom) > height*0.25+12
                or y2 < bottom+config.ramp_extension_px):
            continue
        intersection = x1 + dx*(bottom-y1)/dy
        if dx < 0 and x-width*0.12 <= intersection <= center-width*0.1:
            sides[-1].append((x1, y1, x2, y2))
        if dx > 0 and center+width*0.1 <= intersection <= x+width*1.12:
            sides[1].append((x1, y1, x2, y2))
    best = None
    for left in sides[-1]:
        a0, a1 = left[1]-left[3], left[2]-left[0]
        a2 = left[0]*left[3]-left[1]*left[2]
        for right in sides[1]:
            b0, b1 = right[1]-right[3], right[2]-right[0]
            b2 = right[0]*right[3]-right[1]*right[2]
            denominator = a0*b1-a1*b0
            if abs(denominator) < 1e-9:
                continue
            vx = (a1*b2-a2*b1)/denominator
            vy = (a2*b0-a0*b2)/denominator
            if math.isfinite(vx) and math.isfinite(vy) and x <= vx < x+width and y <= vy < bottom:
                strength = sum((p[2]-p[0])**2+(p[3]-p[1])**2 for p in (left, right))
                key = (-strength, left, right)
                if best is None or key < best[0]:
                    best = (key, left, right, vx, vy)
    if best is not None:
        _, left, right, vx, vy = best
        return dict(left_ramp_line=list(left), right_ramp_line=list(right),
                    vanishing_x_normalized=vx/960, vanishing_y_normalized=vy/540)
    return None


class Mission3PassageGeometry:
    def __init__(self, config=PassageGeometryConfig()):
        config.validate()
        self.config = config

    def inspect(self, rgb, *, capture_ns):
        if (type(capture_ns) is not int or capture_ns <= 0
                or not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.shape != (1080, 1920, 3)):
            raise ValueError("M3_CURRENT_PASSAGE_FRAME_INVALID")
        source = hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()
        unknown = RouteView(capture_ns, "UNKNOWN", "UNKNOWN", source)
        config = self.config
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
        mask = _world_mask()
        values = gray[mask != 0].reshape(-1, 1)
        first, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        upper = values[values > first].reshape(-1, 1)
        if len(upper) < 16:
            return unknown, dict(reason="PASSAGE_CONTRAST_INSUFFICIENT")
        second, _ = cv2.threshold(upper, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        threshold = max(first, second)
        binary = np.uint8((gray > threshold) & (mask != 0))*255
        _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        boxes = []
        for x, y, width, height, area in stats[1:]:
            if (not config.minimum_area_fraction <= area/(960*540) <= config.maximum_area_fraction
                    or not config.minimum_width_fraction <= width/960 <= config.maximum_width_fraction
                    or not config.minimum_height_fraction <= height/540 <= config.maximum_height_fraction
                    or not config.minimum_aspect <= width/height <= config.maximum_aspect
                    or area/(width*height) < config.minimum_fill_fraction
                    or x <= 50 or y <= 153 or x+width >= 747 or y+height >= 457):
                continue
            boxes.append((int(x), int(y), int(width), int(height), int(area)))
        if len(boxes) > config.maximum_components:
            return unknown, dict(reason="PASSAGE_COMPONENT_CAP_EXCEEDED")
        if not boxes:
            return unknown, dict(reason="NO_SUPPORTED_PASSAGE_GEOMETRY", candidate_count=0,
                                 rejections=dict(edge_support=0, ramp_support=0))
        edges = cv2.Canny(gray, 50, 150)
        edges[_world_mask(for_edges=True) == 0] = 0
        detected = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=35, maxLineGap=8)
        lines = ([] if detected is None else
                 [tuple(int(v) for v in line) for line in np.asarray(detected).reshape(-1, 4)])
        lines.sort(key=lambda p: (-((p[2]-p[0])**2+(p[3]-p[1])**2), p))
        lines = lines[:config.maximum_lines]
        supported = []
        rejections = dict(edge_support=0, ramp_support=0)
        for x, y, width, height, area in sorted(boxes):
            top, left_edge, right_edge = _coverage(edges, x, y, width, height, config.edge_band_px)
            if (top < config.minimum_top_edge_coverage
                    or min(left_edge, right_edge) < config.minimum_side_edge_coverage):
                rejections["edge_support"] += 1
                continue
            ramp = _ramp_pair(lines, x, y, width, height, config)
            if ramp is None:
                rejections["ramp_support"] += 1
                continue
            supported.append(dict(center_x_normalized=(x+width/2)/960,
                width_normalized=width/960, height_normalized=height/540,
                fill_fraction=area/(width*height), top_edge_coverage=top,
                left_edge_coverage=left_edge, right_edge_coverage=right_edge,
                **ramp))
        if len(supported) != 1:
            return unknown, dict(reason="PASSAGE_GEOMETRY_AMBIGUOUS" if supported
                                 else "NO_SUPPORTED_PASSAGE_GEOMETRY",
                                 candidate_count=len(boxes), rejections=rejections)
        metadata = supported[0]
        offset = metadata["vanishing_x_normalized"]-0.5
        deadzone = LandmarkConfig().heading_deadzone_normalized
        heading = "CENTER" if abs(offset) <= deadzone else "LEFT" if offset < 0 else "RIGHT"
        return RouteView(capture_ns, "APPROACH", heading, source), dict(
            reason="PORTAL_AND_TWO_RAMP_BOUNDARIES", method="CURRENT_FRAME_PASSAGE_GEOMETRY",
            **metadata, exit_crossing_proven=False, traversability_proven=False,
            metric_position_known=False, production_selected=False)


class Mission3PassageRecognizer:
    """Current APPROACH geometry first; retain v2 for side views and outdoors.

This is an alternative diagnostic recognizer, not an extra permanent gate.
Reference matching is not repeated on a geometrically supported APPROACH.
An ambiguous current opening is never overridden by a reference result.
"""
    def __init__(self, fallback):
        from .mission3_landmarks_v2 import Mission3LandmarksV2
        if type(fallback) is not Mission3LandmarksV2:
            raise ValueError("M3_EXACT_REGIONAL_FALLBACK_REQUIRED")
        self.geometry = Mission3PassageGeometry()
        self.fallback = fallback

    def inspect(self, rgb, *, capture_ns):
        cue, metadata = self.geometry.inspect(rgb, capture_ns=capture_ns)
        if cue.zone == "APPROACH":
            return cue, {**metadata, "selection": "CURRENT_FRAME_PRIMARY"}
        if metadata["reason"] == "PASSAGE_GEOMETRY_AMBIGUOUS":
            return cue, {**metadata, "method": "CURRENT_FRAME_GEOMETRY_AMBIGUOUS",
                         "selection": "AMBIGUOUS_HOLD_NO_REFERENCE_OVERRIDE"}
        old, details = self.fallback.inspect(rgb, capture_ns=capture_ns)
        if old.capture_ns != capture_ns or old.source_sha256 != cue.source_sha256:
            raise ValueError("M3_FALLBACK_CURRENT_FRAME_MISMATCH")
        return old, {**details, "selection": "REFERENCE_FALLBACK",
                     "geometry_reason": metadata["reason"]}
