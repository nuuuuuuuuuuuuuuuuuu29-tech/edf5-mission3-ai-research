"""Offline visual event detector for the red ramp in Mission 3."""
from collections import deque
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np

from .mission3_route import RouteView


@dataclass(frozen=True)
class RampObservation:
    edge_rows: tuple
    floor: float
    sky: float
    texture: float


def measure(small):
    r, g, b = cv2.split(small.astype(np.float32))
    red = (r > 1.14*g + 3) & (r > 1.10*b + 3) & (r > 35)
    cols = np.r_[76:134:2, 185:243:2]
    floor = red[:, cols]
    green = g[:, cols]
    # A bright-to-red transition supported in several columns. Keep alternative
    # rows so a floor seam cannot pull the tracked upper edge down in one frame.
    boundary = (floor[25:171] & floor[28:174] & floor[31:177] & ~floor[20:166]
                & (green[20:166] - green[28:174] > 18))
    support = cv2.blur(boundary.astype(np.float32).sum(axis=1)[:, None], (1, 7)).ravel()*7
    peaks = (support >= 10) & (support >= np.r_[0, support[:-1]]) & (support > np.r_[support[1:], 0])
    sky = (b > 130) & (g > 123) & (r > 110) & (b > 0.95*r)
    texture = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))[136:174, cols] > 32
    return RampObservation(tuple(int(y+25) for y in np.flatnonzero(peaks)),
                           float(floor[125:175].mean()), float(sky[20:60, 75:245].mean()),
                           float(texture.mean()))


class RampPassageEvent:
    def __init__(self):
        self.track = deque(maxlen=90)
        self.motion_time = None
        self.outside_since = None
        self.last_time = None
        self.exposure = deque(maxlen=3)
        self.texture_time = None

    def reset(self):
        self.track.clear()
        self.motion_time = self.outside_since = None
        self.exposure.clear()
        self.texture_time = None

    def update(self, obs, now, *, cut=False):
        if self.last_time is not None and now <= self.last_time:
            raise ValueError("Expected increasing capture timestamps")
        if cut or (self.last_time is not None and now-self.last_time > 300_000_000):
            self.reset()
        self.last_time = now
        if self.motion_time is not None and now-self.motion_time > 1_500_000_000:
            self.reset()
        if self.track and now-self.track[-1][0] > 220_000_000:
            self.track.clear()
        if self.track:
            last = self.track[-1][1]
            rows = [y for y in obs.edge_rows if abs(y-last) <= 12]
            if rows:
                y = min(rows, key=lambda row: abs(row-last))
                self.track.append((now,y))
                while self.track and now-self.track[0][0] > 2_000_000_000:
                    self.track.popleft()
                if (len(self.track) >= 4 and y >= 110 and obs.floor < 0.65
                        and y-self.track[0][1] >= 18 and now-self.track[0][0] >= 150_000_000):
                    self.motion_time = now
        if not self.track and obs.floor >= 0.65:
            rows = [y for y in obs.edge_rows if 45 <= y <= 120]
            if rows:
                self.track.append((now,min(rows)))
        if self.motion_time is None or obs.floor >= 0.10 or obs.sky <= 0.45:
            self.texture_time = None
        elif obs.texture > 0.13:
            self.texture_time = now
        # A brief low-detail patch of pavement during a roll can interrupt
        # ground support. Require a recent textured sample throughout the exit.
        if self.texture_time is None or now-self.texture_time > 150_000_000:
            self.outside_since = None
            self.exposure.clear()
            return False
        self.exposure.append(obs.sky)
        if self.outside_since is None:
            self.outside_since = now
        return (now-self.outside_since >= 300_000_000 and len(self.exposure) == 3
                and self.exposure[-1] > self.exposure[0] + 0.025
                and self.exposure[-1] > self.exposure[-2])


def lacks_background_match(previous, current):
    # A fast camera movement can produce a large pixel difference. Seek
    # matching world features away from the fixed HUD and central character.
    mask = np.zeros((360,640), np.uint8)
    mask[70:330,16:564] = 255
    mask[166:330,244:382] = 0
    orb = cv2.ORB_create(1000, edgeThreshold=8, fastThreshold=10)
    points = []
    descriptors = []
    for frame in (previous, current):
        kp, desc = orb.detectAndCompute(frame,mask)
        if desc is None or len(desc) < 12:
            return True
        points.append(np.float32([p.pt for p in kp]))
        descriptors.append(desc)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(*descriptors,k=2)
    good = [a for a,b in pairs if a.distance < .75*b.distance]
    if len(good) < 12:
        return True
    src = np.float32([points[0][m.queryIdx] for m in good])
    dst = np.float32([points[1][m.trainIdx] for m in good])
    transform, inliers = cv2.findHomography(src,dst,cv2.RANSAC,6)
    if transform is None:
        return True
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 12 or keep.mean() < .45:
        return True
    span = np.ptp(dst[keep],axis=0)
    return bool(span[0] < 144 or span[1] < 48)


class Mission3SillMotion:
    """A short crossing cue only; the route director handles confirmation."""
    def __init__(self):
        self.event = RampPassageEvent()
        self.previous = None
        self.previous_gray = None

    def inspect(self, rgb, *, capture_ns):
        if rgb.dtype != np.uint8 or rgb.shape != (1080,1920,3):
            raise ValueError("Expected an intact gameplay frame")
        small = cv2.resize(rgb, (320,180), interpolation=cv2.INTER_AREA)
        obs = measure(small)
        gray = cv2.cvtColor(cv2.resize(rgb, (640,360)),cv2.COLOR_RGB2GRAY)
        cut = (self.previous is not None and cv2.absdiff(small,self.previous).mean() > 36
               and lacks_background_match(self.previous_gray, gray))
        found = self.event.update(obs,capture_ns,cut=cut)
        self.previous = small
        self.previous_gray = gray
        digest = hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()
        return (RouteView(capture_ns, "OPEN_AREA" if found else "UNKNOWN", "UNKNOWN", digest),
                dict(reason="RAMP_EDGE_PASSED" if found else "CROSSING_UNCONFIRMED", method="SILL_MOTION"))
