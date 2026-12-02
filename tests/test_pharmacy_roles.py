"""Step 3 (pharmacy rules): staff / customer roles. Times are seconds, so every case runs at 5, 9 and 15 fps."""

import numpy as np
import pytest

from pharmacy_scenarios import Actor, H, Seg, W, box_of, run_scene, skeleton, zone
from pharmaguard.config import PharmaGuardConfig, PharmacyConfig
from pharmaguard.detector import BaseDetector, DetectionResult

STAFF_AREA = zone("Behind_counter", "staff_area", 380, 0, 640, 480)
SHOP, BEHIND = 150.0, 510.0          # cx on the shop floor / behind the counter
FPS = (5.0, 9.0, 15.0)


@pytest.mark.parametrize("fps", FPS)
def test_person_in_staff_area_becomes_staff_after_3_seconds(fps):
    s = run_scene([Actor(1, BEHIND, [Seg(6.0)])], [STAFF_AREA], fps=fps)
    assert s.role_at(1, 2.0) == "pending"
    assert s.role_at(1, 3.4) == "staff"
    assert s.role_at(1, 6.0) == "staff"


@pytest.mark.parametrize("fps", FPS)
def test_customer_walking_into_staff_area_stays_customer(fps):
    s = run_scene([Actor(1, SHOP, [Seg(1.0), Seg(1.5, to=BEHIND), Seg(10.0)])], [STAFF_AREA], fps=fps)
    assert {r for _, r in s.roles[1]} == {"customer"}


def test_staff_keep_role_when_they_walk_onto_the_shop_floor():
    s = run_scene([Actor(1, BEHIND, [Seg(4.0), Seg(1.5, to=SHOP), Seg(5.0)])], [STAFF_AREA])
    assert s.role_at(1, 10.0) == "staff"


def test_staff_delay_is_configurable():
    s = run_scene([Actor(1, BEHIND, [Seg(6.0)])], [STAFF_AREA], pharmacy=PharmacyConfig(staff_after_sec=5.0))
    assert s.role_at(1, 4.0) == "pending" and s.role_at(1, 5.5) == "staff"


def test_without_a_staff_area_everyone_is_a_customer():
    s = run_scene([Actor(1, BEHIND, [Seg(5.0)])], [zone("Shelf", "shelf", 0, 0, 300, 250)])
    assert {r for _, r in s.roles[1]} == {"customer"}


def test_role_lives_and_dies_with_the_track():
    """A lost track is forgotten: the same person re-detected behind the counter is a new track (pending, then staff)."""
    staff = Actor(1, BEHIND, [Seg(4.0), Seg(1.0, present=False)])
    again = Actor(2, BEHIND, [Seg(5.0, present=False), Seg(4.0)])
    s = run_scene([staff, again], [STAFF_AREA])
    assert s.role_at(1, 4.0) == "staff" and 1 not in s.rules.tracks
    assert s.role_at(2, 6.0) == "pending" and s.role_at(2, 8.5) == "staff"


class _Scripted(BaseDetector):
    def __init__(self, kp):
        self.kp = kp

    def detect(self, frame):
        return DetectionResult(xyxy=box_of(self.kp)[None], confidence=np.array([0.9], np.float32),
                               class_id=np.zeros(1, np.int32), class_name=["person"], keypoints=self.kp[None])

    def get_model_info(self):
        return {"device": "cpu", "model_name": "scripted", "has_keypoints": True}


def test_role_is_shown_on_the_box_label_and_sent_to_the_phone():
    from pharmaguard.pipeline import PharmaGuardPipeline
    cfg = PharmaGuardConfig()
    cfg.objects.enabled = cfg.recording.enabled = False
    cfg.zones = [STAFF_AREA]
    p = PharmaGuardPipeline(cfg, detector=_Scripted(skeleton(BEHIND)))
    out = None
    for i in range(40):                                    # 4 s at 10 fps
        out = p.process_frame(np.zeros((H, W, 3), np.uint8), timestamp=i / 10)
    person = out.metadata["overlay"]["persons"][0]
    assert person["role"] == "staff"
    assert p.person_view(person["id"]).role == "staff"
