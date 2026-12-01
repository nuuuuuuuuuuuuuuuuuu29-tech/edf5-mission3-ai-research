"""Verify the four explicitly supplied private references before any permit.

No discovery, capture, network or image saving. PNG-file and decoded-pixel
hashes are different evidence and both are checked. Only descriptors/points
remain after preload; paths and raw images are not exported by this object.
"""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .mission3_landmarks import Mission3Landmarks


@dataclass(frozen=True)
class Mission3ReferenceBundle:
    landmarks: Mission3Landmarks
    config_sha256: str
    references: tuple[tuple[str, str, str], ...]

    @classmethod
    def preload(cls, *, config_path, expected_config_sha256, private_files, repository_root):
        root = Path(repository_root).resolve()
        raw = Path(config_path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_config_sha256:
            raise ValueError("MISSION3_REFERENCE_CONFIG_HASH_MISMATCH")
        config = json.loads(raw)
        refs = config.get("references", [])
        identifiers = [ref["reference_id"] for ref in refs]
        if (len(identifiers) != 4 or len(set(identifiers)) != 4
                or set(private_files) != set(identifiers)):
            raise ValueError("MISSION3_EXACT_REFERENCE_SET_REQUIRED")
        images = {}
        metadata = []
        for ref in refs:
            path = Path(private_files[ref["reference_id"]]).resolve()
            if path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 20_000_000:
                raise ValueError("MISSION3_PRIVATE_REFERENCE_FILE_REQUIRED")
            png = path.read_bytes()
            if hashlib.sha256(png).hexdigest() != ref["png_sha256"]:
                raise ValueError("MISSION3_REFERENCE_PNG_HASH_MISMATCH")
            with Image.open(io.BytesIO(png)) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != (1920, 1080):
                    raise ValueError("MISSION3_REFERENCE_IMAGE_CONTRACT_MISMATCH")
                image.load()
                rgb = np.array(image)
            if hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest() != ref["rgb_sha256"]:
                raise ValueError("MISSION3_REFERENCE_RGB_HASH_MISMATCH")
            images[ref["reference_id"]] = rgb
            metadata.append((ref["reference_id"], ref["png_sha256"], ref["rgb_sha256"]))
        landmarks = Mission3Landmarks.from_config(config, images)
        return cls(landmarks, digest, tuple(metadata))

    def sanitized_metadata(self):
        return dict(config_sha256=self.config_sha256, reference_count=len(self.references),
                    references=[dict(reference_id=i, png_sha256=p, rgb_sha256=r)
                                for i, p, r in self.references],
                    source_mission_number_confirmed=False,
                    reference_labels="CODEX_VISUAL_REVIEW_DIAGNOSTIC_ONLY",
                    raw_frames_included=False, private_paths_included=False)
