"""Offline Mission 3 comparison using a reviewed warehouse and light pole pair."""
import hashlib

import cv2
import numpy as np
from PIL import Image

from .mission3_route import RouteView


class OutdoorBuildingPair:
    """Match both fixed landmarks at a common scale and compatible displacement."""

    def __init__(self, passage, reference_path):
        self.passage = passage
        with reference_path.open("rb") as source:
            self.reference_hash = hashlib.file_digest(source, "sha256").hexdigest()
            if self.reference_hash != "f576df66709429d049575534a97811bca471f00ca810694208005445135f1df1":
                raise ValueError("The two annotated rectangles require their reviewed reference")
            source.seek(0)
            with Image.open(source) as image:
                gray = self.gray(np.asarray(image.convert("RGB")))
        # Coordinates in the 480 x 270 reference, clear of the player and HUD.
        warehouse = gray[202:232, 10:62]
        pole = gray[164:212, 160:180]
        self.templates = [(scale, self.resize(warehouse, scale), self.resize(pole, scale))
                          for scale in (0.8, 1.0, 1.25)]

    @staticmethod
    def gray(rgb):
        return cv2.cvtColor(cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY)

    @staticmethod
    def resize(image, scale):
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    def supports(self, gray):
        # The left side is free of the player and weapon overlay in these views.
        area = gray[76:270, :208]
        for scale, warehouse, pole in self.templates:
            scores = cv2.matchTemplate(area, warehouse, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.78:
                continue
            px = x + round(150 * scale)
            py = y + 76 - round(38 * scale)
            height, width = pole.shape
            patch = gray[max(76, py-8):min(270, py+height+8),
                         max(0, px-8):min(208, px+width+8)]
            if patch.shape[0] < height or patch.shape[1] < width:
                continue
            if cv2.matchTemplate(patch, pole, cv2.TM_CCOEFF_NORMED).max() >= 0.78:
                return True
        return False

    def inspect(self, rgb, *, capture_ns):
        view, details = self.passage.inspect(rgb, capture_ns=capture_ns)
        if (view.zone == "UNKNOWN" and details.get("reason") == "NO_SUPPORTED_PLACE_MATCH"
                and self.supports(self.gray(rgb))):
            return RouteView(capture_ns, "OPEN_AREA", "UNKNOWN", view.source_sha256,
                             "warehouse-and-light-pole"), dict(reason="TWO_STATIC_LANDMARKS",
                                                               method="BUILDING_PAIR")
        return view, details
