"""
Configuration module for PharmaGuard.
Defines typed schemas for detector, tracker, zones, alerts, and display settings.
"""

from typing import List, Tuple, Optional, Dict, Any, Literal, get_args
from pydantic import BaseModel, Field, field_validator, model_validator
import os
import yaml

# Pharmacy layout areas a zone can be. 'counter' = the customer side of the counter; 'ignore' = walkway (no events).
ZoneType = Literal["shelf", "counter", "staff_area", "cash_drawer", "controlled_cabinet", "exit", "ignore"]
ZONE_TYPES: Tuple[str, ...] = get_args(ZoneType)

# THE zone type table (TECHNICAL_DECISIONS §28): label drawn on the video, colour (video, editor, monitor legend), how
# it is tested and what it is for. Every view reads this; nothing else defines zone colours or labels.
#   kind: CONTACT = wrist keypoints only (a hand reaching in); PRESENCE = the person's foot point only (where they
#   stand); IGNORE = no events at all for points inside it. The whole person box is never used (§27).
ZONE_STYLES: Dict[str, Dict[str, str]] = {
    "shelf": {"label": "SHELF", "name": "Shelf", "color": "#22d3ee", "kind": "contact",
              "help": "Normal products. A hand (wrist) reaching in counts."},
    "counter": {"label": "CASHIER", "name": "Counter / cashier (customer side)", "color": "#a3e635", "kind": "presence",
                "help": "Where customers stand to pay. Judged by their feet."},
    "staff_area": {"label": "STAFF SIDE", "name": "Staff side (behind the counter)", "color": "#c084fc",
                   "kind": "presence", "help": "Behind the counter. Anyone who stays here becomes staff. Judged by feet."},
    "cash_drawer": {"label": "DRAWER", "name": "Cash drawer", "color": "#fbbf24", "kind": "contact",
                    "help": "The till drawer. A hand (wrist) reaching in counts."},
    "controlled_cabinet": {"label": "CONTROLLED", "name": "Controlled-drug cabinet", "color": "#f87171",
                           "kind": "contact", "help": "Locked / controlled drugs. A hand (wrist) reaching in counts."},
    "exit": {"label": "EXIT", "name": "Exit / door", "color": "#f472b6", "kind": "presence",
             "help": "The way out. Reaching it ends a person's visit and decides the verdict. Judged by feet."},
    "ignore": {"label": "IGNORE", "name": "Ignore / walkway", "color": "#94a3b8", "kind": "ignore",
               "help": "Walkway or area to leave alone: no events at all for hands or feet inside it."},
}
ZONE_KINDS: Dict[str, str] = {t: s["kind"] for t, s in ZONE_STYLES.items()}

# Words in a zone NAME that suggest its type, for zone files saved before types existed (the editor asks to confirm).
_TYPE_HINTS = (("ignore", ("ignore", "walkway", "aisle", "corridor", "passage")),
               ("cash_drawer", ("drawer", "till", "cash_d", "cashbox")),   # not "cash": "Cashier" is the counter
               ("controlled_cabinet", ("cabinet", "controlled", "cd_", "dda", "locked")),
               ("staff_area", ("staff", "behind", "pharmacist", "dispens")),
               ("exit", ("exit", "door", "entrance", "way_out")),
               ("counter", ("counter", "cashier", "checkout", "desk", "pay")),
               ("shelf", ("shelf", "rack", "display", "gondola")))


def zone_kind(zone_type: str) -> str:
    return ZONE_KINDS.get(zone_type, "contact")


def guess_zone_type(name: str) -> str:
    """Best guess of a zone's type from its name (old zone files have no type). Unknown names are shelves, which is
    what every zone was before types existed."""
    n = (name or "").lower().replace(" ", "_").replace("-", "_")
    for ztype, words in _TYPE_HINTS:
        if any(w in n for w in words):
            return ztype
    return "shelf"


def zone_label(name: str, zone_type: str) -> str:
    """Label drawn on the live view: the type's label plus what is left of the name once a type word is removed,
    e.g. Shelf_A -> "SHELF A", Counter_1 -> "CASHIER 1", Door -> "EXIT", Painkillers -> "SHELF PAINKILLERS"."""
    rest = (name or "").replace("_", " ").replace("-", " ").strip()
    hints = [h.split("_")[0] for h in dict(_TYPE_HINTS).get(zone_type, ()) + (zone_type,) if h.split("_")[0]]
    if zone_type == "staff_area":
        hints += ["area", "side", "counter"]   # "Behind_counter" is the staff side, not a second cashier
    words = [w for w in rest.split() if not any(w.lower().startswith(h) for h in hints)]
    label = ZONE_STYLES.get(zone_type, ZONE_STYLES["shelf"])["label"]
    return (label + " " + " ".join(words).upper()).strip()
KNIFE_CLASS = 43                     # COCO 'knife'


class ShelfZone(BaseModel):
    """A monitored shelf region, drawn on the camera image (normalised [0,1] polygon).

    For the webcam-facing-shelf setup, interaction is judged by HAND (wrist keypoint) entry into this
    polygon, not by feet position. Draw the polygon around the shelf front the camera sees.
    """
    name: str = "Prescription_Shelf_A"
    polygon_normalized: List[List[float]] = Field(
        default_factory=lambda: [
            [0.15, 0.10],
            [0.85, 0.10],
            [0.85, 0.55],
            [0.15, 0.55]
        ]
    )
    prolonged_presence_sec: float = Field(
        default=20.0, gt=0.0,
        description="Standing at this shelf longer than this adds weak (browsing-capped) evidence."
    )
    zone_type: ZoneType = Field(
        default="shelf",
        description="What this area is (see ZONE_STYLES). Only 'shelf' zones take part in the shelf-contact / "
                    "concealment rules; the others drive the pharmacy rules; 'ignore' silences everything inside it. "
                    "Zones saved before types existed have no type: it is guessed from the name (the editor asks "
                    "to confirm).")

    @model_validator(mode="before")
    @classmethod
    def _guess_missing_type(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("zone_type"):
            data = {**data, "zone_type": guess_zone_type(str(data.get("name", "")))}
        return data


class DetectorConfig(BaseModel):
    """Object detection configuration."""
    model_name: str = Field(
        default="yolov8n-pose.pt",
        description="Person model. A *-pose model also returns 17 COCO keypoints (wrists, hips, shoulders) "
                    "which the behaviour engine needs for hand-to-shelf / hand-to-bag analysis. "
                    "A plain detector (yolov8n.pt, rtdetr-l.pt) still tracks people but disables hand analysis."
    )
    confidence_threshold: float = Field(
        default=0.10, ge=0.05, le=1.0,
        description="Detector output floor. Must be <= tracker.track_low_threshold so ByteTrack's "
                    "low-confidence recovery stage receives partially occluded people. "
                    "Display/new-track confidence is governed by the tracker thresholds."
    )
    iou_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
    dedupe_poses: bool = Field(
        default=True,
        description="Drop a pose detection whose skeleton coincides with another's (same keypoints within "
                    "dedupe_kp_dist of box height on >= dedupe_min_shared joints): one body reported twice, e.g. "
                    "an upper-body box inside a full-body box close to the webcam. Two real people overlapping "
                    "have different skeletons and are kept.")
    dedupe_kp_dist: float = Field(default=0.08, gt=0.0, le=1.0)
    dedupe_min_shared: int = Field(default=3, ge=1, le=17)
    target_classes: Optional[List[int]] = Field(
        default_factory=lambda: [0],
        description="Class 0 in COCO corresponds to 'person'. None = every class (display-only object scan)."
    )
    device: str = Field(
        default="auto",
        description="'auto', 'cuda', 'cpu', or 'mps'."
    )
    imgsz: Optional[int] = Field(
        default=None, ge=160, le=1280,
        description="Model inference size (letterboxed). None = auto: 640 on GPU, 480 on CPU. "
                    "Measured on the dev CPU (pose model): 640 -> 90 ms, 480 -> 61 ms per frame, same people found."
    )
    half_precision: bool = Field(
        default=True,
        description="Use FP16 inference when running on CUDA (ignored on CPU)."
    )


class TrackerConfig(BaseModel):
    """ByteTrack multi-object tracking configuration (Zhang et al., ECCV 2022).

    Defaults follow the published ByteTrack / Ultralytics settings, with time-based (not frame-based)
    lifetimes because tunnel-delivered frame rates vary between ~3 and ~25 FPS.
    """
    tracker_type: str = "bytetrack"
    track_high_threshold: float = Field(default=0.45, ge=0.05, le=1.0,
        description="Detections at/above this join the first association stage.")
    track_low_threshold: float = Field(default=0.10, ge=0.01, le=1.0,
        description="Detections in [low, high) are only used to keep EXISTING tracks alive (stage 2).")
    new_track_threshold: float = Field(default=0.50, ge=0.05, le=1.0,
        description="Minimum confidence for an unmatched detection to start a candidate track.")
    match_iou_threshold: float = Field(default=0.20, ge=0.0, le=1.0,
        description="Stage 1 minimum IoU between Kalman-predicted box and detection (ByteTrack: 1-0.8).")
    low_match_iou_threshold: float = Field(default=0.50, ge=0.0, le=1.0,
        description="Stage 2 minimum IoU for low-confidence detections (stricter: they are less reliable).")
    unconfirmed_match_iou_threshold: float = Field(default=0.30, ge=0.0, le=1.0,
        description="Minimum IoU to confirm a candidate track on its next detection.")
    max_center_speed: float = Field(default=2.0, ge=0.0,
        description="Fallback gate when IoU is too low (low FPS / fast motion): accept a match if the box centre "
                    "moved <= this many body-heights per second of elapsed time (walking ~0.8, brisk ~1.2). "
                    "0 disables the fallback (pure ByteTrack IoU gating).")
    center_gate_slack: float = Field(default=0.1, ge=0.0,
        description="Constant allowance (body heights) added to the motion gate for detector box jitter.")
    max_height_ratio: float = Field(default=1.35, ge=1.0,
        description="Fallback gate: detection height must be within this ratio of the predicted height.")
    min_confirm_hits: int = Field(default=2, ge=1,
        description="Consecutive detections before a track gets a visible ID (suppresses 1-frame false positives).")
    lost_track_seconds: float = Field(default=2.0, gt=0.0,
        description="How long an unseen (occluded) track is kept for re-association before removal.")
    lost_velocity_decay: float = Field(default=0.85, gt=0.0, le=1.0,
        description="Per nominal frame decay of predicted velocity while lost, so a person who stops "
                    "behind an occluder is not extrapolated off-screen.")
    frame_rate: int = Field(default=30, ge=1,
        description="Nominal rate the Kalman noise model is tuned for; real time gaps are scaled to it.")
    max_trace_points: int = 30


class ObjectDetectorConfig(BaseModel):
    """Secondary detector for carried containers (bags) used as concealment targets."""
    enabled: bool = True
    model_name: str = "yolov8n.pt"
    target_classes: List[int] = Field(default_factory=lambda: [24, 26, 28],
        description="COCO: 24 backpack, 26 handbag, 28 suitcase.")
    confidence_threshold: float = Field(default=0.30, ge=0.05, le=1.0)
    interval_sec: float = Field(default=0.3, ge=0.0,
        description="Run at most once per this many seconds of frame time; bags move slowly, results are reused "
                    "in between. Time-based so a phone and the webcam (different fps) refresh bags equally often. "
                    "0.3 s = the old every-3rd-frame at the measured ~9-10 fps on the laptop CPU.")
    on_demand: bool = Field(default=True,
        description="Only run while a hand is at / has just left a shelf (when bag positions can affect the "
                    "score). Saves ~100 ms every Nth frame on CPU. False = run continuously (also reports "
                    "informational 'hand at own bag' events with no shelf contact).")


class ItemDetectorConfig(BaseModel):
    """Open-vocabulary object scan for the operator display ("every object"). DISPLAY ONLY: item boxes never reach
    the behaviour engine or alerts.

    Default backend is YOLOE prompt-free (``*-pf.pt``, ~4,585 built-in category names). It is too slow on CPU to run
    on every frame (measured 350-570 ms at 640 px on the dev laptop), so it runs in a background thread on the newest
    frame and its boxes refresh as fast as the model allows, without slowing person tracking. A plain YOLO model
    (e.g. yolov8n.pt) can be used instead, restricted to ``target_classes``.
    """
    enabled: bool = False
    model_name: str = "yoloe-11s-seg-pf.pt"
    target_classes: Optional[List[int]] = Field(default=None,
        description="Only for plain YOLO models; None = every class the model knows.")
    confidence_threshold: float = Field(default=0.20, ge=0.05, le=1.0, description="Box shown at/above this.")
    name_confidence: float = Field(default=0.45, ge=0.05, le=1.0,
        description="Below this the box is labelled 'object' (open-vocabulary names are unreliable when unsure).")
    imgsz: int = Field(default=640, ge=320, le=1920,
        description="Scan resolution. Higher finds smaller objects but is slower (960 measured ~2-3x slower on CPU).")
    max_box_area: float = Field(default=0.6, gt=0.0, le=1.0,
        description="Drop boxes covering more than this fraction of the frame (scene labels like 'room', 'gym').")
    max_items: int = Field(default=40, ge=1)
    min_interval_sec: float = Field(default=1.0, ge=0.0,
        description="At most one scan per this many seconds. The scan shares the CPU with person tracking; measured "
                    "on the dev laptop CPU, scanning continuously cut tracking from ~3.0 to ~2.0 frames/s. 0 = no limit.")
    exclude_names: List[str] = Field(default_factory=lambda: [
        "person", "man", "woman", "boy", "girl", "child", "baby", "people", "human face", "face", "human head",
        "head", "human body", "human hand", "hand", "human arm", "arm", "leg", "human leg", "human hair", "hair"],
        description="People and body parts are handled by the pose model.")
    aliases: Dict[str, str] = Field(default_factory=lambda: {
        "smartphone": "mobile phone", "phone": "mobile phone", "cell phone": "mobile phone",
        "mobile phone": "mobile phone", "telephone": "mobile phone",
        # Measured on iPhone footage: a phone seen from above was called "tablet computer" at 86% confidence.
        "tablet computer": "phone/tablet", "tablet": "phone/tablet",
        "bookshelf": "shelf", "shelves": "shelf",
        "office chair": "chair", "armchair": "chair", "folding chair": "chair",
        "handbag": "bag", "backpack": "bag", "plastic bag": "bag", "cardboard box": "box",
        "water bottle": "bottle", "pill bottle": "bottle", "coffee cup": "cup", "mug": "cup"},
        description="Merge synonyms into one display name.")
    show: str = Field(default="key", pattern="^(key|all|off)$",
        description="What the operator sees: 'key' = only key_names (uncluttered), 'all' = every box incl. 'object', "
                    "'off' = none. Clients may switch locally; every scanned box is still sent with a 'key' flag.")
    key_names: List[str] = Field(default_factory=lambda: [
        "shelf", "chair", "mobile phone", "phone/tablet", "laptop", "bottle", "box", "bag", "cup", "medicine"],
        description="Display labels shown in 'key' mode.")


class BehaviorConfig(BaseModel):
    """Suspicious-interaction scoring. All times are in seconds of FRAME time.

    The output is a suspicion score for STAFF REVIEW. It does not establish theft or intent.
    """
    keypoint_min_conf: float = Field(default=0.35, ge=0.0, le=1.0)
    contact_debounce_sec: float = Field(default=0.3, ge=0.0,
        description="A wrist must stay OUTSIDE a shelf zone this long for a contact to end (to start one, see "
                    "zone_tests.contact_min_sec).")
    carry_window_sec: float = Field(default=3.0, gt=0.0,
        description="After a hand leaves the shelf, reaching a pocket/bag within this window counts as a transfer.")
    pocket_hold_sec: float = Field(default=0.4, ge=0.0,
        description="Wrist must stay in the waist/pocket region this long (filters arms swinging past).")
    bag_hold_sec: float = Field(default=0.3, ge=0.0)
    pocket_radius_torso: float = Field(default=0.40, gt=0.0,
        description="Pocket region half-width around each hip keypoint, in torso lengths (shoulder-hip).")
    pocket_max_below_hip_torso: float = Field(default=0.25, ge=0.0,
        description="Wrist may be at most this far BELOW the hip keypoint to count as pocket.")
    pocket_straight_arm_deg: float = Field(default=160.0, ge=90.0, le=180.0,
        description="A hand only counts as in a pocket if the elbow is bent: shoulder-elbow-wrist angle below this. "
                    "A relaxed hanging arm is straight (~170-180 deg) with the wrist only a few cm below the hip "
                    "joint, so position alone cannot tell it from a hand in a pocket. Skipped if the elbow or "
                    "shoulder is not visible.")
    pocket_wrist_min_conf: float = Field(default=0.20, ge=0.0, le=1.0,
        description="Wrist confidence accepted for the pocket/bag test only. A hand going into a pocket or bag is "
                    "partly hidden, so its wrist confidence drops below keypoint_min_conf. Shelf contact stays strict.")
    hip_min_conf: float = Field(default=0.25, ge=0.0, le=1.0,
        description="Hip keypoint confidence needed to place a pocket region (hips are often covered by clothing).")
    pocket_max_above_hip_torso: float = Field(default=0.15, ge=0.0,
        description="Wrist may be at most this far ABOVE the hip line to count as pocket (holding a product "
                    "in front of the belly/chest is higher and must not count).")
    torso_exclusion_torso: float = Field(default=0.20, ge=0.0,
        description="A wrist inside the person's own body column (shoulders to knees, widened by this many torso "
                    "lengths) is NOT a shelf contact even if the shelf polygon is behind it: hands held at chest "
                    "height or hanging at the side would otherwise 'touch' a shelf drawn behind the person.")
    return_cancels_pocket_sec: float = Field(default=15.0, ge=0.0,
        description="If the same hand touches the shelf again within this time after a pocket-like movement, "
                    "that evidence is cancelled (item examined at waist and put back).")
    bag_box_expand: float = Field(default=0.10, ge=0.0, description="Bag box expansion (fraction) for wrist hits.")
    exit_window_sec: float = Field(default=8.0, gt=0.0,
        description="Leaving the shelf area / camera view within this time after a concealment adds evidence.")
    repeated_contacts: int = Field(default=3, ge=2)
    repeated_contacts_window_sec: float = Field(default=30.0, gt=0.0)

    w_contact: float = 0.10
    w_repeated_contacts: float = 0.15
    w_prolonged_presence: float = 0.15
    w_hand_to_pocket: float = 0.45
    w_hand_to_bag: float = 0.70
    w_exit_after_concealment: float = 0.30
    keep_confirm_sec: float = Field(default=2.5, gt=0.0,
        description="After shelf -> pocket/bag, if that hand does not touch the shelf again within this time "
                    "(or the person leaves view), the item counts as kept and w_item_kept is added.")
    w_item_kept: float = Field(default=0.55,
        description="Weight for 'item not returned'. contact + pocket + kept ~1.05 and contact + bag + kept ~1.3 (after decay) "
                    "both reach the ALERT threshold without the person having to walk away.")
    browsing_cap: float = Field(default=0.35,
        description="Maximum score obtainable from browsing signals alone (contacts, repeats, presence). "
                    "Kept below review_threshold so ordinary browsing can never raise a review/alert.")
    decay_half_life_sec: float = Field(default=30.0, gt=0.0)

    review_threshold: float = Field(default=0.60, description="Visual REVIEW warning (no audible alarm).")
    alert_threshold: float = Field(default=1.00, description="ALERT (audible alarm in Priority 4).")
    reset_threshold: float = Field(default=0.25,
        description="An incident closes (and a new one may trigger later) once its CONCEALMENT evidence "
                    "(bag/pocket transfers, exit) has decayed below this; browsing evidence is ignored here.")


# A pharmacy rule's level: "off", "REVIEW" (visual warning for staff review) or "ALARM" (siren).
RuleLevel = Literal["off", "REVIEW", "ALARM"]


class PharmacyConfig(BaseModel):
    """Pharmacy layout rules (zone types other than 'shelf'). All times are seconds of FRAME time, never frames.

    These rules flag behaviour for STAFF REVIEW. They do not establish theft or intent.
    """
    staff_after_sec: float = Field(default=3.0, ge=0.0,
        description="A person becomes STAFF after this long in the staff area, but only if they were never seen as a "
                    "customer first (on the shop floor, at a shelf, at the exit). Staff keep the role for the life "
                    "of their track; everyone else is a customer.")
    # --- Transactions (never raise alerts)
    wrist_debounce_sec: float = Field(default=0.3, ge=0.0,
        description="A wrist must stay OUTSIDE the cash drawer / cabinet this long to count as out, and on the counter "
                    "this long for the change step (going IN to the drawer / cabinet: zone_tests.contact_min_sec).")
    handover_max_dist: float = Field(default=0.06, gt=0.0, le=1.0,
        description="HANDOVER: a customer wrist and a staff wrist this close, as a fraction of the frame WIDTH "
                    "(0.06 = 38 px at 640 wide), with the meeting point over the counter. A fraction, not pixels, "
                    "so it means the same at 640 and 960 px uploads.")
    handover_hold_sec: float = Field(default=0.3, ge=0.0,
        description="The two wrists must stay that close this long to count as a handover.")
    payment_window_sec: float = Field(default=20.0, gt=0.0,
        description="PAYMENT: after a handover, the same staff member's wrist must reach the cash drawer within "
                    "this time. Otherwise the transaction is abandoned (e.g. a card payment) and nobody is 'paid'.")
    change_window_sec: float = Field(default=15.0, gt=0.0,
        description="CHANGE (optional): after payment, the staff wrist coming back to the counter within this "
                    "time completes the transaction. If it does not, the transaction completes when this time "
                    "runs out or the customer leaves the counter.")
    counter_leave_sec: float = Field(default=1.0, ge=0.0,
        description="A customer counts as having left the counter after being away from it this long "
                    "(box jitter at the edge of the counter zone must not end a sale).")
    paid_grace_sec: float = Field(default=120.0, ge=0.0,
        description="After a completed transaction, the customer may put items into a bag or pocket for this long "
                    "without the grab-and-conceal rule firing - for items picked up BEFORE paying. A new shelf "
                    "contact after paying re-arms the rule, so one payment does not cover everything taken later.")
    # --- Customer rules. Each fires once per person; level "off" / "REVIEW" / "ALARM".
    exit_without_paying: RuleLevel = Field(default="REVIEW",
        description="Customer enters an exit zone with no completed transaction after taking an item from a shelf "
                    "to a bag or pocket.")
    exit_requires_concealment: bool = Field(default=True,
        description="True: 'exit without paying' needs a shelf -> bag/pocket movement first. False: ANY shelf contact "
                    "counts - this flags every customer who browses and buys nothing, so keep True unless staged "
                    "footage shows it is needed.")
    customer_in_staff_area: RuleLevel = Field(default="ALARM",
        description="A customer (seen on the shop floor first) is in the staff area.")
    customer_staff_area_sec: float = Field(default=1.0, ge=0.0,
        description="How long a customer must be in the staff area before the rule fires.")
    customer_hand_in_drawer: RuleLevel = Field(default="ALARM", description="A customer's wrist enters the cash drawer.")
    customer_hand_in_cabinet: RuleLevel = Field(default="ALARM",
        description="A customer's wrist enters the controlled cabinet.")
    loitering: RuleLevel = Field(default="REVIEW",
        description="A customer stays at the shelves for loiter_sec without visiting the counter.")
    loiter_sec: float = Field(default=300.0, gt=0.0,
        description="Time at the shelves (added up, reset by a counter visit) before 'loitering' fires. 5 minutes.")
    @field_validator("*", mode="before")
    @classmethod
    def _rule_level(cls, v: Any, info: Any) -> Any:
        """YAML reads a bare `off` as false: accept it (and review / alarm in any case) for rule levels."""
        if cls.model_fields[info.field_name].annotation is RuleLevel:
            if v is False:
                return "off"
            if isinstance(v, str) and v.strip().upper() in ("REVIEW", "ALARM"):
                return v.strip().upper()
            if isinstance(v, str) and v.strip().lower() == "off":
                return "off"
        return v

    rule_rearm_sec: float = Field(default=120.0, gt=0.0,
        description="The same rule can fire again for the same person after this long (staff are in view all day; "
                    "a second drawer-to-bag hours later must still alarm). Within it, a rule fires once.")
    # --- Staff rules
    staff_conceal_window_sec: float = Field(default=3.0, gt=0.0,
        description="After a staff hand leaves the cash drawer or controlled cabinet, reaching a bag or pocket "
                    "within this time counts as drawer/cabinet -> bag/pocket.")
    staff_pocket_hold_sec: float = Field(default=0.6, ge=0.0,
        description="Staff hand at the hip must stay this long, with the elbow visible and bent, to count as pocket. "
                    "Stricter than for customers: the drawer is at hip height, so closing it looks like a reach "
                    "for the pocket.")
    drawer_to_bag: RuleLevel = Field(default="ALARM",
        description="Staff hand: cash drawer -> handbag/backpack within staff_conceal_window_sec, no sale in progress.")
    drawer_to_pocket: RuleLevel = Field(default="REVIEW",
        description="Staff hand: cash drawer -> hip/pocket, no sale in progress. REVIEW by default: the least "
                    "reliable rule (closing the drawer looks similar).")
    drawer_without_customer: RuleLevel = Field(default="REVIEW",
        description="Staff hand enters the cash drawer while no customer is at the counter.")
    cabinet_to_bag: RuleLevel = Field(default="ALARM",
        description="Staff hand: controlled cabinet -> handbag/backpack within staff_conceal_window_sec.")
    cabinet_to_pocket: RuleLevel = Field(default="ALARM",
        description="Staff hand: controlled cabinet -> hip/pocket within staff_conceal_window_sec.")
    handover_without_drawer: RuleLevel = Field(default="off",
        description="Staff handed something to a customer and never went to the cash drawer (possible "
                    "sweethearting). OFF by default: card and phone payments never touch the drawer, so it would "
                    "flag every card sale. Turn on only where nearly all payments are cash.")
    # --- Area rules (whole camera view)
    no_staff_present: RuleLevel = Field(default="REVIEW",
        description="Customers are in view but nobody is in the staff area for no_staff_sec. Fires falsely when "
                    "the staff member is behind the counter but out of the camera's view.")
    no_staff_sec: float = Field(default=60.0, gt=0.0, description="How long before 'no staff present' fires.")
    bag_in_staff_area: RuleLevel = Field(default="REVIEW",
        description="A handbag/backpack (its centre) stays inside the staff area for bag_in_staff_sec. Staff's own "
                    "bags trigger it unless kept out of view.")
    bag_in_staff_sec: float = Field(default=5.0, ge=0.0, description="How long a bag must stay in the staff area.")
    bag_scan_sec: float = Field(default=2.0, gt=0.0,
        description="While a staff area is drawn, the bag detector also runs at least this often (otherwise it "
                    "only runs around shelf, drawer and cabinet visits). About 50 ms of CPU per scan.")
    staff_area_crowded: RuleLevel = Field(default="ALARM",
        description="More than max_people_in_staff_area people in the staff area for crowded_sec.")
    max_people_in_staff_area: int = Field(default=2, ge=1, description="Allowed number of people in the staff area.")
    crowded_sec: float = Field(default=1.0, ge=0.0, description="How long the staff area must be over the limit.")
    # --- More customer rules
    repeated_shelf_touches: RuleLevel = Field(default="off",
        description="The same customer touches the same shelf repeat_touches times within repeat_window_sec, with no "
                    "counter visit. OFF by default (owner decision 8): it turns browsing into a REVIEW, which the "
                    "project only allows after staged footage shows it is needed.")
    repeat_touches: int = Field(default=3, ge=2, description="Shelf touches that count as repeated.")
    repeat_window_sec: float = Field(default=120.0, gt=0.0, description="Window for the repeated touches (2 min).")
    crouching: RuleLevel = Field(default="off",
        description="A customer at a shelf with the hips dropped close to the knees for crouch_sec. OFF by default: "
                    "from the camera, SITTING DOWN looks the same (owner run 2026-12-02: a person sitting down was "
                    "flagged). Needs the knees in view. Turn on only where nobody sits near the shelves.")
    crouch_knee_hip_torso: float = Field(default=0.30, gt=0.0,
        description="Crouching = knee-to-hip height under this many torso lengths (standing ~0.6).")
    crouch_sec: float = Field(default=2.0, ge=0.0, description="How long the crouch must last.")


class SceneConfig(BaseModel):
    """Whole-camera and safety rules: camera tampering, after-hours presence, knife, person on the floor.
    Times are seconds. Each fires once per episode (again after it clears, at most every rearm_sec)."""
    rearm_sec: float = Field(default=120.0, gt=0.0, description="The same scene rule fires at most this often.")
    # --- Camera tampering (checked on a small grey copy of the frame)
    tampering: RuleLevel = Field(default="ALARM",
        description="The camera view is dark, covered, blurred or moved for tamper_hold_sec.")
    tamper_check_sec: float = Field(default=0.5, gt=0.0, description="How often the picture is checked (< 2 ms each).")
    tamper_hold_sec: float = Field(default=3.0, ge=0.0,
        description="The problem must last this long (iPhone auto-exposure changes and a hand passing the lens "
                    "must not alarm).")
    tamper_settle_sec: float = Field(default=10.0, ge=0.0,
        description="After start-up and after zones are saved, tampering checks pause this long, then the current "
                    "view becomes the reference (owner decision 11: redrawing zones must not alarm).")
    tamper_min_visible: float = Field(default=0.30, gt=0.0, le=1.0,
        description="People in view are left out of the blur / moved checks (someone close to the camera is not "
                    "'camera moved'). If people hide more than 70% of the picture, those checks wait.")
    tamper_adapt_sec: float = Field(default=30.0, gt=0.0,
        description="The reference view slowly follows the scene (about this memory) while it looks normal, so "
                    "people coming and going and slow light changes are not 'tampering'.")
    dark_mean: float = Field(default=25.0, ge=0.0, le=255.0, description="Average brightness (0-255) below this = dark.")
    covered_std: float = Field(default=8.0, ge=0.0, description="Brightness spread below this = lens covered (no detail).")
    blur_ratio: float = Field(default=0.25, gt=0.0, lt=1.0,
        description="A grid cell 'lost its detail' when its sharpness falls below this fraction of the reference's.")
    blur_cells_frac: float = Field(default=0.80, gt=0.0, le=1.0,
        description="Blurred = at least this fraction of the comparable cells lost their detail. A smeared lens "
                    "blurs everything; a person walking out of view changes only the cells where they were.")
    blur_cell_mean_tol: float = Field(default=6.0, ge=0.0,
        description="Cells whose brightness changed by more than this (0-255) are skipped for the blur test: "
                    "someone came or went there, so sharpness is not comparable.")
    move_shift_frac: float = Field(default=0.08, gt=0.0, lt=1.0,
        description="The whole picture shifted by more than this fraction of its width since the reference = moved.")
    move_min_response: float = Field(default=0.30, ge=0.0, le=1.0,
        description="How confidently the shift must match (0-1) to call it 'moved': a real shift measured 0.84-0.94, "
                    "an unrelated view 0.04-0.11, a person walking past the lens 0.42 (with no shift).")
    move_min_corr: float = Field(default=0.20, ge=-1.0, le=1.0,
        description="Similarity to the reference view (-1..1) below this = camera pointed somewhere else.")
    # --- After hours (live clock of this PC; not used for recorded video)
    after_hours: RuleLevel = Field(default="ALARM", description="Anyone in view outside opening hours.")
    opening_hours: Optional[str] = Field(default=None,
        description="Opening hours as HH:MM-HH:MM in this PC's local time, e.g. 08:00-20:00 (overnight like 22:00-06:00 "
                    "works). Empty = rule not active.")
    staff_grace_min: float = Field(default=30.0, ge=0.0,
        description="Staff are not flagged this many minutes before opening and after closing (owner decision 10).")
    # --- Knife (COCO class 43 from the bag detector; the small model is weak at knives)
    knife: RuleLevel = Field(default="off",
        description="A knife seen knife_sightings times within knife_window_sec, at knife_conf or more, near a "
                    "person's wrist (owner decision 9). OFF by default: it needs an object-detector scan every "
                    "knife_scan_sec, measured at 88 ms per scan on the laptop CPU = about 24 ms per frame on "
                    "average, which drops the phone from ~9 to ~7 frames/s. Set ALARM to use it.")
    knife_conf: float = Field(default=0.50, ge=0.05, le=1.0, description="Minimum detector confidence for a knife.")
    knife_sightings: int = Field(default=3, ge=1, description="Sightings needed within knife_window_sec.")
    knife_window_sec: float = Field(default=1.5, gt=0.0, description="Window for the knife sightings.")
    knife_scan_sec: float = Field(default=0.4, gt=0.0,
        description="While the knife rule is on, the object detector runs this often (knife_sightings scans must "
                    "fit inside knife_window_sec).")
    knife_wrist_expand: float = Field(default=0.5, ge=0.0,
        description="A wrist counts as 'near' when inside the knife box grown by this fraction on each side.")
    # --- Person on the floor
    lying: RuleLevel = Field(default="ALARM", description="A person lying on the floor for lying_sec.")
    lying_sec: float = Field(default=10.0, ge=0.0, description="How long before 'person on the floor' fires.")
    lying_aspect: float = Field(default=1.2, gt=0.0,
        description="Lying = person box at least this much wider than tall, and the shoulder-hip line within "
                    "35 degrees of horizontal when visible.")

    @field_validator("*", mode="before")
    @classmethod
    def _rule_level(cls, v: Any, info: Any) -> Any:
        return PharmacyConfig._rule_level.__func__(cls, v, info)

    @field_validator("opening_hours")
    @classmethod
    def _hours(cls, v: Optional[str]) -> Optional[str]:
        if v in (None, ""):
            return None
        parse_hours(v)
        return v.strip()


def parse_hours(text: str) -> Tuple[int, int]:
    """'08:00-20:00' -> (480, 1200) minutes after midnight. Raises ValueError on bad input."""
    try:
        a, b = [p.strip() for p in str(text).split("-")]
        mins = []
        for p in (a, b):
            hh, mm = p.split(":")
            h, m = int(hh), int(mm)
            if not (0 <= h < 24 and 0 <= m < 60):
                raise ValueError
            mins.append(h * 60 + m)
    except ValueError:
        raise ValueError(f"opening_hours must look like 08:00-20:00, got {text!r}") from None
    return mins[0], mins[1]


class AlertConfig(BaseModel):
    """Alert generation and throttling configuration."""
    cooldown_seconds: float = Field(
        default=10.0,
        description="Safety net: minimum seconds before repeating the same alert type for the same track. "
                    "Primary duplicate prevention is the behaviour engine's per-incident latch."
    )
    max_history_entries: int = 100
    # Overridable via env so automated tests never write into the operational audit log.
    alert_log_file: Optional[str] = Field(
        default_factory=lambda: os.environ.get("PHARMAGUARD_ALERT_LOG", "logs/pharmaguard_alerts.jsonl")
    )


class AlarmConfig(BaseModel):
    """Operator alarm behaviour. Only ALERT-level events sound; REVIEW is visual only."""
    sound_enabled: bool = True
    max_sound_sec: float = Field(default=60.0, gt=0.0,
        description="Unacknowledged alarms stop sounding after this long; the banner stays until reset.")
    test_duration_sec: float = Field(default=5.0, gt=0.0, description="Length of the manual test alarm.")
    review_banner_sec: float = Field(default=20.0, ge=0.0,
        description="How long a REVIEW (warning) stays in the banner when no alarm is active.")
    poll_interval_sec: float = Field(default=0.5, gt=0.0,
        description="Dashboard alarm refresh period (alarm reaches the browser within ~this + network).")
    volume: float = Field(default=0.25, ge=0.0, le=1.0, description="Browser siren gain.")


class PacketConfig(BaseModel):
    """Alert packets for the GenAI reasoning stage (pharmaguard/packets.py): for every recorded REVIEW / ALARM a folder
    ``<data_dir>/packets/<alert_id>/`` with 4 and 8 evenly spaced frames plus history.json. Needs ``recording.enabled``.
    Packets contain faces: ``data/`` is git-ignored."""
    enabled: bool = True
    frame_source: Literal["raw", "annotated"] = Field(default="raw",
        description="raw = camera frames without overlays (buffered as JPEG, ~50 KB each); annotated = what the clip shows.")
    frame_counts: List[int] = Field(default_factory=lambda: [4, 8], description="One frames_<n>/ folder per entry.")
    width: int = Field(default=640, ge=64, description="Frames are resized to this width.")
    jpeg_quality: int = Field(default=90, ge=30, le=100)
    purge_old: bool = Field(default=True,
        description="Delete packet folders older than recording.retention_days at startup (faces). "
                    "tools/build_packets.py turns this off: experiment folders are never purged.")


class RecordingConfig(BaseModel):
    """Persistent event store (SQLite) and evidence clips.

    The database and clips are written to ``data_dir`` on fast local disk. If ``mirror_dir`` is set
    (e.g. a Google Drive folder in Colab) the database is copied there with SQLite's backup API and
    finished clips are copied there too. SQLite is never opened directly on a Drive/FUSE mount
    (locking and corruption risk).
    """
    enabled: bool = True
    camera_id: str = Field(default="webcam-01", description="Recorded with every event.")
    data_dir: str = Field(default_factory=lambda: os.environ.get("PHARMAGUARD_DATA_DIR", "data"),
        description="Local directory for pharmaguard.db and clips/ (env PHARMAGUARD_DATA_DIR overrides).")
    mirror_dir: Optional[str] = Field(default=None,
        description="Optional durable copy target, e.g. /content/drive/MyDrive/PharmaGuard.")
    record_severities: List[str] = Field(default_factory=lambda: ["WARNING", "ALERT"])
    pre_event_sec: float = Field(default=5.0, ge=0.0, description="Evidence kept from before the alert.")
    post_event_sec: float = Field(default=5.0, ge=0.0, description="Evidence recorded after the alert.")
    max_clip_fps: float = Field(default=15.0, gt=0.0,
        description="Ring buffer keeps at most this many frames per second (bounds memory).")
    retention_days: float = Field(default=7.0, gt=0.0,
        description="Events and clips older than this are deleted at startup (clips show people's faces).")


class StreamConfig(BaseModel):
    """Browser <-> server video transport settings (the real-time critical path)."""
    capture_width: int = Field(default=640, description="Ideal webcam capture width requested from the browser.")
    capture_height: int = Field(default=480, description="Ideal webcam capture height requested from the browser.")
    max_process_width: int = Field(
        default=640, ge=160,
        description="Frames wider than this are downscaled server-side before processing and return."
    )
    output_format: str = Field(
        default="jpeg",
        description="Encoding of the annotated frame sent back to the browser. "
                    "Measured: webp 527 ms vs jpeg 13 ms per 1280x720 frame (CPU) - keep jpeg."
    )
    stream_every_sec: float = Field(
        default=0.04, gt=0.0,
        description="Browser capture poll interval. Gradio skips capture while a frame is pending, "
                    "so this is a minimum spacing, not a queue rate."
    )
    signal_timeout_sec: float = Field(
        default=2.0, gt=0.0,
        description="No frame for this long => camera/connection reported as NO SIGNAL."
    )
    telemetry_window: int = Field(default=60, ge=5, description="Frames used for rolling FPS/latency stats.")
    fast_jpeg_quality: int = Field(
        default=80, ge=30, le=95,
        description="JPEG quality of annotated frames returned on the fast stream (POST /pg/frame)."
    )


class DisplayConfig(BaseModel):
    """Visual rendering settings for annotated stream."""
    show_boxes: bool = True
    show_labels: bool = True
    show_track_traces: bool = True
    show_shelf_zones: bool = True
    show_status_hud: bool = True
    trace_length: int = 30
    box_thickness: int = 2
    hud_bg_color: List[int] = Field(default_factory=lambda: [20, 24, 30])  # Dark slate


class ZoneTestConfig(BaseModel):
    """How zones are tested (TECHNICAL_DECISIONS §27). CONTACT zones (shelf, cash drawer, controlled cabinet) are
    tested with wrist keypoints only; PRESENCE zones (counter, staff area, exit) with the person's foot point only:
    the midpoint of the ankle keypoints when visible, else the bottom-centre of the person box."""
    contact_keypoint_min_conf: float = Field(default=0.35, ge=0.0, le=1.0,
        description="A wrist counts for a contact zone only at or above this keypoint confidence.")
    foot_keypoint_min_conf: float = Field(default=0.35, ge=0.0, le=1.0,
        description="Ankles at or above this confidence give the foot point; otherwise the box bottom-centre.")
    contact_min_sec: float = Field(default=0.5, ge=0.0,
        description="A wrist must stay inside a contact zone (shelf, cash drawer, cabinet) this long to count as "
                    "contact. A hand flicking past a shelf is not a contact.")
    presence_min_sec: float = Field(default=1.0, ge=0.0,
        description="The foot point must stay inside a presence zone (counter, exit) this long to count as being "
                    "there; also how long before 'zone entered / left' goes into the visit history.")
    pass_through_speed: float = Field(default=0.5, ge=0.0,
        description="Pass-through filter: while a person's foot point moves faster than this (body heights per "
                    "second; walking is ~0.8-1.2, browsing < 0.3) and they have not dwelled, shelf contacts are "
                    "ignored - someone walking past a shelf with a swinging arm is not touching it. 0 = off.")
    pass_through_dwell_sec: float = Field(default=1.0, ge=0.0,
        description="Dwell: slower than pass_through_speed for this long. A person who dwelled within the last "
                    "this-many seconds is not filtered, even if they then move off quickly.")
    debug_overlay: bool = Field(default=False,
        description="Draw each person's foot point and wrist points on the video and label every zone event with the "
                    "point that triggered it (dashboard switch; for checking zone placement).")
    max_contact_zone_frac: float = Field(default=0.30, gt=0.0, le=1.0,
        description="Zone editor warning: a contact zone (shelf, cash drawer, cabinet) covering more than this share "
                    "of the picture is too large to judge hands reliably - split it or draw it tighter.")


class PersonScoreConfig(BaseModel):
    """Per-person event history and score (cross-zone reasoning, pharmaguard/ledger.py). Each event in a person's
    visit adds or subtracts points; the verdict (OK / REVIEW / ALARM) is decided when the score crosses a threshold
    or when the person exits. Alerts show the person's event history as the reason (TECHNICAL_DECISIONS §26).
    Pharmacy rules not listed in ``points`` count at their configured level: ALARM = alarm_threshold,
    REVIEW = review_threshold, so they still alarm / show at once and appear in the history."""
    enabled: bool = Field(default=True,
        description="Per-person score decides REVIEW/ALARM. Off = the older per-rule alerts (each rule on its own).")
    review_threshold: float = Field(default=3.0, gt=0, description="Score at which the person is shown for review.")
    alarm_threshold: float = Field(default=6.0, gt=0, description="Score at which the alarm sounds.")
    browsing_cap: float = Field(default=2.0, ge=0,
        description="Shelf contacts alone add at most this much. Must stay below review_threshold (CLAUDE.md 4.5).")
    points: Dict[str, float] = Field(default_factory=lambda: {
        "zone_entered": 0.0, "zone_left": 0.0,
        "shelf_contact": 1.0,              # browsing: capped by browsing_cap
        "item_returned": -1.0,             # hand went back to the shelf after taking something
        "hand_to_pocket": 2.0,             # shelf -> pocket
        "hand_to_bag": 3.0,                # shelf -> bag near the shelf
        "handover": 0.0,                   # hands met over the counter (a sale starting)
        "transaction_completed": -4.0,     # handover + cash drawer step finished
        "exit": 0.0,                       # leaving decides the verdict
        "exit_after_concealment_unpaid": 3.0,
        # former instant ALARM rules: worth the alarm threshold on their own, so they still alarm at once
        "customer_in_staff_area": 6.0, "customer_hand_in_drawer": 6.0, "customer_hand_in_cabinet": 6.0,
        "staff_drawer_to_bag": 6.0, "staff_cabinet_to_bag": 6.0,
        "drawer": 0.0, "transaction_abandoned": 0.0,
    }, description="Points per event kind (negative = reassuring). Unknown kinds count 0.")
    relink_window_sec: float = Field(default=10.0, ge=0,
        description="A new ID may inherit a lost person's history if it appears within this many seconds after "
                    "the tracker drops them. The verdict for someone who leaves view is decided when the tracker "
                    "drops them (the clip still shows them); the visit stays open this long for a re-link.")
    reid_model: str = Field(default="yolo11n-cls.pt",
        description="Appearance model for the re-link (BoT-SORT's ReID encoder). Missing file = clothing-colour "
                    "histogram instead.")
    reid_refresh_sec: float = Field(default=3.0, gt=0,
        description="How often a visible person's appearance is re-measured (only people with a history; at most "
                    "one person per frame). ReID costs ~33 ms per person on the laptop CPU.")
    relink_min_similarity: float = Field(default=0.80, ge=0, le=1,
        description="Minimum appearance (ReID) similarity for a new ID to inherit a lost person's history.")

    @model_validator(mode="after")
    def _check(self) -> "PersonScoreConfig":
        if not self.browsing_cap < self.review_threshold < self.alarm_threshold:
            raise ValueError("need browsing_cap < review_threshold < alarm_threshold")
        return self


class PharmaGuardConfig(BaseModel):
    """Root configuration for PharmaGuard application."""
    app_name: str = "PharmaGuard Pharmacy Security Monitor"
    version: str = "0.1.0"
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    zones: List[ShelfZone] = Field(default_factory=lambda: [ShelfZone()])
    objects: ObjectDetectorConfig = Field(default_factory=ObjectDetectorConfig)
    items: ItemDetectorConfig = Field(default_factory=ItemDetectorConfig)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    pharmacy: PharmacyConfig = Field(default_factory=PharmacyConfig)
    scene: SceneConfig = Field(default_factory=SceneConfig)
    score: PersonScoreConfig = Field(default_factory=PersonScoreConfig)
    zone_tests: ZoneTestConfig = Field(default_factory=ZoneTestConfig)
    alert: AlertConfig = Field(default_factory=AlertConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    alarm: AlarmConfig = Field(default_factory=AlarmConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    packets: PacketConfig = Field(default_factory=PacketConfig)

    @model_validator(mode="after")
    def _knife_class(self) -> "PharmaGuardConfig":
        """The knife rule reads COCO class 43 from the bag detector: add it when the rule is on."""
        if self.scene.knife != "off" and KNIFE_CLASS not in self.objects.target_classes:
            self.objects.target_classes = list(self.objects.target_classes) + [KNIFE_CLASS]
        return self

    @classmethod
    def load_from_yaml(cls, path: str) -> "PharmaGuardConfig":
        """Load configuration from a YAML file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found at: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def save_to_yaml(self, path: str) -> None:
        """Save configuration to a YAML file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(mode="json"), f, default_flow_style=False)
