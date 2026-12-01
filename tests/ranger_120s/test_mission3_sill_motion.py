import unittest

import cv2
import numpy as np

from edf5_ranger_120s.mission3_sill_motion import RampObservation, RampPassageEvent, lacks_background_match


class RampPassageTests(unittest.TestCase):
    def run_sequence(self, rows, *, interrupt=None):
        event = RampPassageEvent()
        cue = []
        for i, (row, floor, sky, texture) in enumerate(rows):
            obs = RampObservation(() if row is None else (row,), floor, sky, texture)
            cue.append(event.update(obs, (i+1)*100_000_000, cut=i==interrupt))
        return cue

    def test_requires_motion_and_sustained_exterior(self):
        ascent = [(y,f,0.2,0.2) for y,f in [(88,.9),(94,.8),(101,.7),(112,.5),(121,.4)]]
        exterior = [(None,0,.55+.04*i,.25) for i in range(6)]
        self.assertTrue(any(self.run_sequence(ascent+exterior)))
        self.assertFalse(any(self.run_sequence(ascent+exterior[:2])))
        self.assertFalse(any(self.run_sequence([ascent[0]]*7+exterior)))
        self.assertFalse(any(self.run_sequence(ascent+exterior,interrupt=5)))
        self.assertFalse(any(self.run_sequence(ascent+[(None,0,.8,0)]*6)))
        self.assertFalse(any(self.run_sequence(ascent+[(None,0,.7,.25)]*6)))
        self.assertFalse(any(self.run_sequence(ascent+list(reversed(exterior)))))

    def test_long_gap_cancels_motion_and_rejects_stale_frames(self):
        e=RampPassageEvent()
        for i,y in enumerate([90,96,103,115,126]):
            e.update(RampObservation((y,),.9 if i<2 else .4,.1,.2),1+i*100_000_000)
        outside=RampObservation((),0,.7,.3)
        for t in range(1_100_000_000,2_000_000_000,100_000_000):
            self.assertFalse(e.update(outside,t))
        with self.assertRaises(ValueError):
            e.update(outside,t)

    def test_texture_grace_expires(self):
        ascent = [(90,.9,.1,.2),(98,.8,.2,.2),(106,.7,.3,.2),(114,.5,.4,.2)]
        exterior = [(None,0,.5+.04*i,.25 if i < 3 else 0) for i in range(6)]
        tail = self.run_sequence(ascent+exterior)[-6:]
        self.assertTrue(tail[3])
        self.assertFalse(any(tail[4:]))

    def test_background_geometry_survives_pan_but_rejects_unrelated_frame(self):
        rng = np.random.default_rng(12)
        frame = rng.integers(0,256,(360,640),np.uint8)
        shifted = cv2.warpAffine(frame, np.float32([[1,0,30],[0,1,-18]]), (640,360))
        self.assertFalse(lacks_background_match(frame,shifted))
        self.assertTrue(lacks_background_match(frame,rng.integers(0,256,frame.shape,np.uint8)))
