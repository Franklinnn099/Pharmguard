"""Step 8 (pharmacy rules): a normal stretch of a pharmacy day with every zone type drawn and every default rule on
must raise NOTHING; the same day with one staged incident must raise exactly that incident's alert."""

import numpy as np
import pytest

from pharmacy_scenarios import Actor, Seg, run_scene, zone
from pharmaguard.behavior import BehaviorEventType as E

LAYOUT = [zone("Door", "exit", 0, 0, 120, 480), zone("Shelf_A", "shelf", 60, 40, 260, 260),
          zone("Counter", "counter", 230, 0, 420, 480), zone("Behind_counter", "staff_area", 380, 0, 640, 480),
          zone("Till", "cash_drawer", 560, 300, 640, 380), zone("Cabinet", "controlled_cabinet", 560, 40, 640, 130)]
REACH = (230.0, 110.0)
CUST_HAND, STAFF_HAND = (400.0, 200.0), (410.0, 200.0)
IN_DRAWER = (600.0, 330.0)


def normal_day(extra_staff=()):
    # Staff: serves customer 2 (handover t 5.5-6.5, drawer 7.5-8.5, change 9.5-10.5), then stands by.
    staff = Actor(1, 510, [Seg(5.5), Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER), Seg(1.0),
                           Seg(1.0, lw=STAFF_HAND), Seg(24.0)] + list(extra_staff))
    # Customer 2 (with a bag): browses, walks to the counter, buys, waits, leaves through the door.
    buyer = Actor(2, 170, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0), Seg(2.0, to=300), Seg(1.0, rw=CUST_HAND),
                           Seg(5.0), Seg(2.5, to=50), Seg(1.5), Seg(1.0, present=False)], bag=True)
    # Customer 3: arrives after customer 2 has left (in this flat 2D script two people at the same spot overlap
    # completely; a bag swinging over someone's hand just after they touched a shelf counts as theirs - a known
    # limit of the grab-and-conceal rule, see the step 9 report), browses twice, leaves without buying.
    browser = Actor(3, 170, [Seg(16.0, present=False), Seg(1.0), Seg(1.5, rw=REACH), Seg(2.0),
                             Seg(1.5, rw=REACH), Seg(2.0), Seg(2.0, to=50), Seg(1.5), Seg(1.0, present=False)])
    return [staff, buyer, browser]


@pytest.mark.parametrize("fps", (5.0, 9.0, 15.0))
def test_normal_day_raises_nothing(fps):
    s = run_scene(normal_day(), LAYOUT, fps=fps)
    assert s.of(E.TRANSACTION_COMPLETED, 2) and s.of(E.SHELF_CONTACT, 3)     # the day really happened
    assert s.alerts() == [], [(e.event_type.value, e.reasons) for e in s.alerts()]


@pytest.mark.parametrize("fps", (5.0, 9.0, 15.0))
def test_same_day_with_one_staged_incident_raises_only_that(fps):
    """After the sale, the staff member takes from the drawer and puts the hand into their own bag."""
    bag = np.array([390, 300, 430, 380], np.float32)
    incident = [Seg(1.0, rw=IN_DRAWER), Seg(0.5), Seg(1.0, lw=(410.0, 340.0)), Seg(2.0)]
    s = run_scene(normal_day(extra_staff=incident), LAYOUT, fps=fps, static_bags=[bag])
    kinds = sorted({e.event_type.value for e in s.alerts()})
    # Drawer -> bag (ALARM) plus the two things that are genuinely also true: the drawer was opened with no
    # customer at the counter, and a bag stands in the staff area.
    assert kinds == ["BAG_IN_STAFF_AREA", "DRAWER_WITHOUT_CUSTOMER", "STAFF_DRAWER_TO_BAG"], kinds
    assert [e.severity for e in s.alerts() if e.event_type == E.STAFF_DRAWER_TO_BAG] == ["ALERT"]
