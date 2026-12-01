"""Synthetic landmark geometry, not a formal Mission-3 accuracy benchmark."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from edf5_ranger_120s.mission3_landmarks import Mission3Landmarks, LandmarkConfig


def scene(seed=51):
    rng=np.random.default_rng(seed)
    rgb=np.full((1080,1920,3),100,np.uint8)
    for _ in range(450):
        x,y=int(rng.integers(100,1450)),int(rng.integers(320,900))
        c=int(rng.integers(20,240))
        cv2.rectangle(rgb,(x,y),(x+int(rng.integers(5,25)),y+int(rng.integers(5,25))),
                      (c,c,c),-1)
    return rgb


class LandmarkTests(unittest.TestCase):
    def add(self, detector, rgb, zone="APPROACH", name="synthetic", anchor=(0.48,0.4)):
        detector.add_reference(reference_id=name,zone=zone,rgb=rgb,source_sha256="a"*64,
                               exit_anchor=anchor if zone=="APPROACH" else None)

    def test_same_approach_is_not_exit_passed(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a)
        cue,_=d.inspect(a,capture_ns=1)
        self.assertEqual((cue.zone,cue.exit_heading),("APPROACH","CENTER"))

    def test_portal_projection_routes_left_or_right(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a)
        for dx,expected in ((-256,"LEFT"),(256,"RIGHT")):
            b=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,0]]),(1920,1080))
            cue,_=d.inspect(b,capture_ns=1)
            self.assertEqual(cue.zone,"APPROACH")
            self.assertEqual(cue.exit_heading,expected)

    def test_open_area_requires_broad_feature_support(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a,"OPEN_AREA")
        self.assertEqual(d.inspect(a,capture_ns=1)[0].zone,"OPEN_AREA")
        # A portal-sized glimpse is not being outside, even if matches exist.
        b=np.full_like(a,100)
        b[330:600,620:1100]=cv2.resize(a,(480,270))
        self.assertNotEqual(d.inspect(b,capture_ns=2)[0].zone,"OPEN_AREA")

    def test_sky_brightness_alone_and_unrelated_scene_are_unknown(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a,"OPEN_AREA")
        for b in (np.full_like(a,220),scene(89)):
            self.assertEqual(d.inspect(b,capture_ns=1)[0].zone,"UNKNOWN")

    def test_hud_radar_weapon_changes_do_not_drive_place_match(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a)
        b=a.copy(); b[:280]=255; b[:,1500:]=0; b[560:920,730:1230]=0
        cue,_=d.inspect(b,capture_ns=1)
        self.assertEqual((cue.zone,cue.exit_heading),("APPROACH","CENTER"))

    def test_conflicting_zones_are_unknown(self):
        a=scene(); d=Mission3Landmarks()
        self.add(d,a,name="approach"); self.add(d,a,"OPEN_AREA",name="outside")
        self.assertEqual(d.inspect(a,capture_ns=1)[0].zone,"UNKNOWN")

    def test_reference_capacity_and_feature_memory_are_bounded(self):
        d=Mission3Landmarks()
        for i in range(4): self.add(d,scene(i),name=str(i))
        with self.assertRaises(ValueError): self.add(d,scene(5),name="extra")
        self.assertLessEqual(sum(r.points.nbytes+r.descriptors.nbytes for r in d.references),4*800*40)

    def test_bad_shapes_anchor_and_config_rejected(self):
        with self.assertRaises(ValueError): Mission3Landmarks(replace(LandmarkConfig(),ratio=0.9))
        d=Mission3Landmarks()
        with self.assertRaises(ValueError): self.add(d,scene(),anchor=None)
        with self.assertRaises(ValueError): d.inspect(np.zeros((4,4,3),np.uint8),capture_ns=1)

    def test_identical_frame_output_deterministic(self):
        a=scene(); d=Mission3Landmarks(); self.add(d,a)
        first=d.inspect(a,capture_ns=1)
        self.assertEqual(first,d.inspect(a,capture_ns=1))

    def test_map_config_and_decoded_reference_pixels_are_bound(self):
        config=json.loads((Path(__file__).resolve().parents[2]/
                           "configs/ranger_120s/mission3-route-prototype-v1.json").read_text("utf-8"))
        images={}
        for i,ref in enumerate(config["references"]):
            a=scene(i+15); images[ref["reference_id"]]=a
            ref["rgb_sha256"]=hashlib.sha256(memoryview(a)).hexdigest()
        self.assertEqual(len(Mission3Landmarks.from_config(config,images).references),4)
        config["travel_fire"]="FIRE_HOLD"
        with self.assertRaisesRegex(ValueError,"CONFIG"):
            Mission3Landmarks.from_config(config,images)
        config["travel_fire"]="FIRE_RELEASE"
        config["references"][0]["rgb_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"PIXEL_HASH"):
            Mission3Landmarks.from_config(config,images)


if __name__=="__main__":
    unittest.main()
