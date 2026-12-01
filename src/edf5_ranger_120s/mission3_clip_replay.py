"""Compare Mission 3 exit detectors on a local recording."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from edf5_ranger_120s.mission3_landmarks_v2 import Mission3LandmarksV2
from edf5_ranger_120s.mission3_landmarks import Mission3Landmarks
from edf5_ranger_120s.mission3_building_pair import OutdoorBuildingPair
from edf5_ranger_120s.mission3_sill_motion import Mission3SillMotion
from edf5_ranger_120s.mission3_passage_geometry import Mission3PassageRecognizer
from edf5_ranger_120s.mission3_reference_bundle import Mission3ReferenceBundle
from edf5_ranger_120s.mission3_route import Mission3RouteDirector, RoutePhase
from edf5_ranger_120s.replay_types import (
    HeadingAction, LocomotionAction, Stage1TrialObservation, TriggerAction,
)

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_IDS = ("ramp-centered", "ramp-sidewall", "outdoor-base", "outdoor-courtyard")


def decode(video, sidecar=None, *, first=0, last=None):
    """Yield display-order RGB and source-relative timestamps, never wall clock."""
    if not video.is_file():
        raise ValueError("Expected a local video file")
    if first < 0 or (last is not None and last < first):
        raise ValueError("Invalid inclusive frame range")
    if video.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise ValueError("Expected an MP4, MOV, MKV, WebM or AVI recording")
    with ExitStack() as resources:
        rows = resources.enter_context(sidecar.open(encoding="utf-8-sig")) if sidecar else None
        capture = cv2.VideoCapture(str(video.resolve()), cv2.CAP_FFMPEG)
        resources.callback(capture.release)
        if not capture.isOpened():
            raise ValueError("Video could not be opened by the FFmpeg file decoder")
        origin = previous = None
        count = 0
        index = -1
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            index += 1
            if rows is not None:
                line = rows.readline()
                if not line:
                    raise ValueError("Sidecar ended before video")
                row = json.loads(line)
                if (row["global_sequence"] != index or row["segment_id"] != video.stem
                        or type(row["sidecar_monotonic_ns"]) is not int):
                    raise ValueError("Sidecar sequence or timestamp mismatch")
                timestamp = row["sidecar_monotonic_ns"]
            else:
                ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(ms) or ms < 0:
                    raise ValueError("Missing video presentation timestamp")
                timestamp = round(ms * 1_000_000)
            if previous is not None and timestamp <= previous:
                raise ValueError("Frame times must increase strictly")
            if origin is None:
                origin = timestamp
            previous = timestamp
            if index < first:
                continue
            if bgr.shape != (1080, 1920, 3):
                raise ValueError(f"Invalid frame {index}, expected intact 1920x1080 gameplay")
            count += 1
            yield index, timestamp - origin, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if index == last:
                return
        if not count or last is not None:
            raise ValueError("Requested frames missing from video")
        if rows is not None and rows.readline():
            raise ValueError("Video ended before sidecar")


def summarize(trace, crossing_frame, no_crossing):
    """Durations cover [frame time, next frame time), ending at the last observation."""
    confirmation = next((r for r in trace if r["phase"] == RoutePhase.COMBAT.value), None)
    boundary = next((r for r in trace if r["frame"] == crossing_frame), None)
    if crossing_frame is not None and (boundary is None or boundary in (trace[0], trace[-1])):
        raise ValueError("Crossing needs both earlier and later frames in the selected clip")

    intervals = []
    start = None
    for row in trace:
        if row["zone"] == "UNKNOWN":
            if start is None:
                start = row
        elif start is not None:
            intervals.append((start, row))
            start = None
    if start is not None:
        intervals.append((start, trace[-1]))
    longest = max(intervals, key=lambda pair: pair[1]["time_ns"] - pair[0]["time_ns"], default=None)
    scoring = no_crossing or boundary is not None
    early = confirmation is not None and (no_crossing or (
        boundary is not None and confirmation["frame"] < crossing_frame))
    detected = boundary is not None and confirmation is not None and not early
    return dict(
        first_confirmation_frame=confirmation["frame"] if confirmation else None,
        premature_exit_count=int(early) if scoring else None,
        crossing_detected=detected if boundary is not None else None,
        detection_delay_ms=(confirmation["time_ns"] - boundary["time_ns"]) / 1e6 if detected else None,
        first_unknown_frame=intervals[0][0]["frame"] if intervals else None,
        longest_unknown_ms=(longest[1]["time_ns"] - longest[0]["time_ns"]) / 1e6 if longest else 0,
        longest_unknown_from_frame=longest[0]["frame"] if longest else None,
        longest_unknown_until_frame=longest[1]["frame"] if longest else None,
    )


def evaluate(frames, recognizers, crossing_frame=None, no_crossing=False):
    if crossing_frame is not None and no_crossing:
        raise ValueError("Conflicting crossing labels")
    directors = {name: Mission3RouteDirector(session_id=f"replay-{name}", mission_number=3,
                                            character_class="Ranger") for name in recognizers}
    traces = {name: [] for name in recognizers}
    for index, time_ns, rgb in frames:
        stamp = time_ns + 1  # The route director requires strictly positive observation times.
        observation = Stage1TrialObservation(
            observation_id=str(index), capture_monotonic_ns=stamp, received_monotonic_ns=stamp,
            gameplay_valid=True, foreground_valid=True, identity_valid=True, capture_valid=True,
            watchdog_valid=True, ledger_consistent=True, terminal=False,
            locomotion=LocomotionAction.HOLD_POSITION, heading=HeadingAction.HOLD_HEADING,
            trigger=TriggerAction.FIRE_RELEASE,
        )
        for name, recognizer in recognizers.items():
            cue, details = recognizer.inspect(rgb, capture_ns=stamp)
            decision = directors[name].apply(observation, cue)
            traces[name].append(dict(frame=index, time_ns=time_ns, zone=cue.zone, heading=cue.exit_heading,
                                     phase=decision.phase.value, reason=decision.reason,
                                     recognition_reason=details.get("reason"), method=details.get("method"),
                                     reference_id=cue.reference_id,
                                     desired_move=decision.observation.locomotion.value,
                                     desired_turn=decision.observation.heading.value))
    if not all(traces.values()):
        raise ValueError("No frames to evaluate")
    return {name: dict(summary=summarize(trace, crossing_frame, no_crossing), frames=trace)
            for name, trace in traces.items()}


class OutdoorReferenceReplay:
    """Offline candidate using reviewed outdoor views after a place-match rejection."""

    def __init__(self, passage, path, *extra_paths):
        self.passage = passage
        self.outdoor = Mission3Landmarks()
        self.reference_hashes = []
        paths = (path, *extra_paths)
        if len(paths) > self.outdoor.config.maximum_references:
            raise ValueError("Too many outdoor references")
        for reference_path in paths:
            self._add_reference(reference_path)

    def _add_reference(self, path):
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest in self.reference_hashes:
                raise ValueError("Duplicate outdoor reference")
            source.seek(0)
            with Image.open(source) as image:
                if (image.format, image.mode, image.size) != ("PNG", "RGB", (1920, 1080)):
                    raise ValueError("Expected one intact 1920x1080 RGB outdoor reference PNG")
                rgb = np.array(image)
        index = len(self.reference_hashes) + 1
        reference_id = "reviewed-outdoor" if index == 1 else f"reviewed-outdoor-{index}"
        self.outdoor.add_reference(reference_id=reference_id,
                                   zone="OPEN_AREA", rgb=rgb, source_sha256=digest)
        self.reference_hashes.append(digest)

    def inspect(self, rgb, *, capture_ns):
        view, details = self.passage.inspect(rgb, capture_ns=capture_ns)
        if view.zone == "UNKNOWN" and details.get("reason") == "NO_SUPPORTED_PLACE_MATCH":
            candidate, support = self.outdoor.inspect(rgb, capture_ns=capture_ns)
            if candidate.zone == "OPEN_AREA":
                return candidate, {**support, "method": "ADDITIONAL_OUTDOOR_REFERENCE"}
        return view, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--sidecar", type=Path, help="Single-segment recorder frames.jsonl starting at sequence 0")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, help="Inclusive, zero-based frame in the original video")
    truth = parser.add_mutually_exclusive_group()
    truth.add_argument("--crossing-frame", type=int, help="First frame the reviewer judges outside")
    truth.add_argument("--no-crossing", action="store_true", help="Reviewer verified no crossing throughout")
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    parser.add_argument("--outdoor-reference", type=Path, action="append",
                        help="Reviewed 1920x1080 RGB PNG for a third offline comparison (repeat up to four times)")
    for name in REFERENCE_IDS:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--building-pair-reference", type=Path,
                        help="Reviewed upward-view PNG for the warehouse and light pole comparison")
    parser.add_argument("--sill-motion", action="store_true", help="Compare the temporal ramp crossing cue")
    args = parser.parse_args()
    references = {name: getattr(args, name.replace("-", "_")) for name in REFERENCE_IDS}
    has_references = all(path is not None for path in references.values())
    if not has_references and (
        any(path is not None for path in references.values())
        or args.outdoor_reference or args.building_pair_reference or not args.sill_motion
    ):
        parser.error("supply the full four-image reference bundle or use --sill-motion alone")

    recognizers = {}
    if has_references:
        bundle = Mission3ReferenceBundle.preload(
            config_path=ROOT / "configs/ranger_120s/mission3-route-prototype-v1.json",
            expected_config_sha256="34cbde5cdc3facbe323a67726d070c21d5e4d93dbe6e155f00137e4c05c5bd71",
            private_files=references, repository_root=ROOT,
        )
        recognizers.update(
            regional_v2=Mission3LandmarksV2(bundle.landmarks),
            passage_geometry=Mission3PassageRecognizer(Mission3LandmarksV2(bundle.landmarks)),
        )
    if args.outdoor_reference:
        candidate = OutdoorReferenceReplay(recognizers["passage_geometry"], *args.outdoor_reference)
        recognizers["passage_plus_outdoor"] = candidate
    if args.building_pair_reference:
        base = recognizers.get("passage_plus_outdoor", recognizers["passage_geometry"])
        pair = OutdoorBuildingPair(base, args.building_pair_reference)
        recognizers["passage_plus_building_pair"] = pair
    if args.sill_motion:
        recognizers["sill_motion"] = Mission3SillMotion()
    with args.video.open("rb") as source:
        video_hash = hashlib.file_digest(source, "sha256").hexdigest()
    frames = decode(args.video, args.sidecar, first=args.first_frame, last=args.last_frame)
    try:
        results = evaluate(frames, recognizers, args.crossing_frame, args.no_crossing)
    finally:
        frames.close()
    report = dict(schema="mission3-clip-replay-v2", video_sha256=video_hash,
                  clock="sidecar_monotonic" if args.sidecar else "video_pts",
                  label="crossing" if args.crossing_frame is not None else
                        "no_crossing" if args.no_crossing else "unlabelled",
                  crossing_frame=args.crossing_frame, actual_input=0, variants=results)
    if args.outdoor_reference:
        report["outdoor_reference_sha256s"] = candidate.reference_hashes
        if len(candidate.reference_hashes) == 1:
            report["outdoor_reference_sha256"] = candidate.reference_hashes[0]
    if args.building_pair_reference:
        report["building_pair_reference_sha256"] = pair.reference_hash
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v["summary"] for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
