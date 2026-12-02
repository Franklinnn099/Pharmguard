"""
Visual annotation module for PharmaGuard.
Renders professional security overlays, shelf ROI boundaries, person bounding boxes,
tracking traces, dwell badges, and security status HUD.
"""

from typing import Any, Callable, List, Dict, Tuple, Optional
import numpy as np
import cv2

from pharmaguard.config import ZONE_STYLES, DisplayConfig, ShelfZone, zone_label
from pharmaguard.tracker import TrackingResult, TrackedPerson


def _bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# BGR colour per zone type, from the one zone type table (config.ZONE_STYLES): video, editor and legend all match.
TYPE_COLORS = {t: _bgr(s["color"]) for t, s in ZONE_STYLES.items()}
CONTACT_COLOR = (50, 50, 255)        # a hand is in a shelf right now (red)


class SecurityAnnotator:
    """Renders professional pharmacy monitoring overlays on video frames."""

    def __init__(self, config: Optional[DisplayConfig] = None):
        self.config = config or DisplayConfig()

    def _denormalize_polygon(self, norm_poly: List[List[float]], width: int, height: int) -> np.ndarray:
        pts = [[int(pt[0] * width), int(pt[1] * height)] for pt in norm_poly]
        return np.array(pts, dtype=np.int32)

    def draw_shelf_zones(self, frame: np.ndarray, zones: List[ShelfZone],
                         activity: Dict[str, object]) -> np.ndarray:
        """Semi-transparent shelf zones. ``activity`` maps zone -> 'CONTACT' | 'PRESENCE' | 'IDLE'
        (a bool is accepted as legacy: True = CONTACT)."""
        if not self.config.show_shelf_zones:
            return frame

        h, w = frame.shape[:2]
        overlay = frame.copy()

        for zone in zones:
            pts = self._denormalize_polygon(zone.polygon_normalized, w, h)
            state = activity.get(zone.name, "IDLE")
            if isinstance(state, bool):
                state = "CONTACT" if state else "IDLE"
            ztype = getattr(zone, "zone_type", "shelf")
            color = TYPE_COLORS.get(ztype, TYPE_COLORS["shelf"])
            hand_in = ztype == "shelf" and state == "CONTACT"
            border_color = CONTACT_COLOR if hand_in else color

            if ztype == "ignore":     # walkway: thin outline only, nothing happens here
                cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_4)
            else:
                cv2.fillPoly(overlay, [pts], border_color)
                cv2.polylines(frame, [pts], isClosed=True, color=border_color, thickness=2 if hand_in else 1,
                              lineType=cv2.LINE_AA)

            # Type label ("SHELF A", "CASHIER", "EXIT") inside the zone's top-left corner, in the type's colour.
            status_text = zone_label(zone.name, ztype) + (" - HAND IN" if hand_in else "")
            text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            badge_x = max(4, min(w - text_size[0] - 8, int(pts[:, 0].min()) + 4))
            badge_y = max(40, int(pts[:, 1].min()) + text_size[1] + 6)
            cv2.rectangle(frame, (badge_x - 3, badge_y - text_size[1] - 3),
                          (badge_x + text_size[0] + 3, badge_y + 3), border_color, -1)
            cv2.putText(frame, status_text, (badge_x, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (15, 15, 15), 1, lineType=cv2.LINE_AA)

        alpha = 0.15
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return frame

    def draw_transactions(self, frame: np.ndarray, transactions: List[Tuple[int, int, str]]) -> np.ndarray:
        """Green 'TRANSACTION' strip while a sale is in progress (information only, never an alert)."""
        if not transactions:
            return frame
        text = "TRANSACTION: " + "; ".join(f"customer #{c} / staff #{s} - {st}" for c, s, st in transactions)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        y = frame.shape[0] - 12
        cv2.rectangle(frame, (6, y - size[1] - 8), (14 + size[0], y + 6), (40, 110, 30), -1)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        return frame

    def draw_bags(self, frame: np.ndarray, bag_boxes: List[np.ndarray], label: str = "bag",
                  color: Tuple[int, int, int] = (200, 60, 200)) -> np.ndarray:
        if not self.config.show_boxes:
            return frame
        for b in bag_boxes:
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)
            cv2.putText(frame, label, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, lineType=cv2.LINE_AA)
        return frame

    def draw_items(self, frame: np.ndarray, items: List[Any]) -> np.ndarray:
        """Display-only scanned objects (normalized boxes): thin teal boxes with label and confidence."""
        if not self.config.show_boxes:
            return frame
        h, w = frame.shape[:2]
        for o in items:
            x1, y1, x2, y2 = int(o.box[0] * w), int(o.box[1] * h), int(o.box[2] * w), int(o.box[3] * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 40), 1, lineType=cv2.LINE_AA)
            cv2.putText(frame, f"{o.label} {o.conf:.0%}", (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (200, 200, 40), 1, lineType=cv2.LINE_AA)
        return frame

    def draw_tracked_persons(self, frame: np.ndarray, tracking_result: TrackingResult,
                             views: Optional[Callable[[int], object]] = None) -> np.ndarray:
        """Person boxes coloured by suspicion level, ID + score label, wrist markers, motion traces."""
        level_colors = {0: (255, 180, 40), 1: (0, 190, 255), 2: (0, 0, 255)}   # BGR: blue, amber, red
        for tid, person in tracking_result.tracked_persons.items():
            if person.frames_lost > 0:
                self._draw_occluded(frame, tid, person)
                continue

            view = views(tid) if views else None
            level = getattr(view, "level", 0)
            box_color = level_colors.get(level, level_colors[0])
            if level == 0 and person.in_shelf_zone:
                box_color = (0, 140, 255)
            label_bg = (40, 40, 50) if level == 0 else tuple(int(c * 0.7) for c in box_color)

            x1, y1, x2, y2 = [int(v) for v in person.current_box]

            if self.config.show_track_traces and len(person.trajectory) > 1:
                pts = np.array(person.trajectory[-12:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=box_color, thickness=1, lineType=cv2.LINE_AA)

            if self.config.show_boxes:
                thick = self.config.box_thickness + (2 if level == 2 else 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thick, lineType=cv2.LINE_AA)

            # Wrists: green = free, orange = in shelf, magenta = at pocket/bag.
            # A hollow marker is a low-confidence wrist used only for the pocket/bag test.
            for hand in getattr(view, "hands", []) or []:
                if hand.point is None:
                    rp = getattr(hand, "reach_point", None)
                    if rp is not None:
                        col = (255, 0, 255) if (hand.in_pocket or hand.in_bag) else (80, 220, 80)
                        cv2.circle(frame, (int(rp[0]), int(rp[1])), 6, col, 2, lineType=cv2.LINE_AA)
                    continue
                color = (80, 220, 80)
                if hand.shelf_zone:
                    color = (0, 140, 255)
                if hand.in_pocket or hand.in_bag:
                    color = (255, 0, 255)
                cv2.circle(frame, (int(hand.point[0]), int(hand.point[1])), 6, color, -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, (int(hand.point[0]), int(hand.point[1])), 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)

            if self.config.show_labels:
                role = getattr(view, "role", "")
                label_text = f"#{tid} {role}".strip() + {1: "  REVIEW", 2: "  ALERT"}.get(level, "")
                font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
                t_size = cv2.getTextSize(label_text, font, scale, thickness)[0]
                lbl_y1 = max(35, y1)
                cv2.rectangle(frame, (x1, lbl_y1 - t_size[1] - 8), (x1 + t_size[0] + 10, lbl_y1), label_bg, -1)
                cv2.rectangle(frame, (x1, lbl_y1 - t_size[1] - 8), (x1 + t_size[0] + 10, lbl_y1), box_color, 1)
                cv2.putText(frame, label_text, (x1 + 5, lbl_y1 - 4), font, scale, (255, 255, 255), thickness,
                            lineType=cv2.LINE_AA)

        return frame

    def _draw_occluded(self, frame: np.ndarray, tid: int, person: TrackedPerson) -> None:
        """Dashed grey box at the Kalman-predicted position of a temporarily unseen person."""
        if not self.config.show_boxes:
            return
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in person.current_box]
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return
        color = (150, 150, 150)
        dash = 8
        for x in range(x1, x2, dash * 2):
            cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, 1)
            cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, 1)
        for y in range(y1, y2, dash * 2):
            cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, 1)
            cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, 1)
        if self.config.show_labels:
            cv2.putText(frame, f"ID #{tid} (occluded)", (x1 + 4, max(14, y1 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, lineType=cv2.LINE_AA)

    def draw_debug(self, frame: np.ndarray, tracking_result: TrackingResult,
                   views: Optional[Callable[[int], object]], labels: Dict[int, List[str]]) -> np.ndarray:
        """Zone debug overlay (§27): foot point (presence zones) as a cross with its source, wrist points (contact
        zones) with keypoint confidence, and each person's recent zone events with the point that triggered them."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        for tid, person in tracking_result.tracked_persons.items():
            if person.frames_lost > 0:
                continue
            view = views(tid) if views else None
            obs = getattr(view, "observation", None)
            foot = getattr(obs, "foot", None)
            if foot is not None:
                fx, fy = int(foot[0]), int(min(foot[1], frame.shape[0] - 3))
                cv2.drawMarker(frame, (fx, fy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
                cv2.putText(frame, f"foot:{obs.foot_source}", (fx + 8, max(12, fy - 6)), font, 0.4, (0, 255, 255), 1,
                            cv2.LINE_AA)
            for hand in getattr(obs, "hands", []) or []:
                if hand.point is None:
                    continue
                hx, hy = int(hand.point[0]), int(hand.point[1])
                cv2.circle(frame, (hx, hy), 9, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(frame, f"{hand.side} {hand.confidence:.2f}", (hx + 10, hy + 4), font, 0.38, (255, 255, 0), 1,
                            cv2.LINE_AA)
            x1, y1 = int(person.current_box[0]), int(person.current_box[1])
            for k, text in enumerate(reversed(labels.get(tid, [])[-3:])):
                y = max(14, y1 - 26 - 15 * k)
                size = cv2.getTextSize(text, font, 0.42, 1)[0]
                cv2.rectangle(frame, (x1, y - size[1] - 4), (x1 + size[0] + 6, y + 3), (20, 20, 20), -1)
                cv2.putText(frame, text, (x1 + 3, y), font, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        return frame

    def draw_alarm_border(self, frame: np.ndarray, alarm, frame_index: int) -> np.ndarray:
        """Flashing border in the video itself so the alarm is visible even if the panel is off-screen."""
        state = getattr(alarm, "state", "IDLE")
        if state == "ACTIVE":
            color, flash = (0, 0, 255), True
        elif state == "ACKNOWLEDGED":
            color, flash = (0, 0, 160), False
        elif state == "TEST":
            color, flash = (220, 60, 200), True
        else:
            return frame
        if flash and frame_index % 2:
            return frame
        h, w = frame.shape[:2]
        t = max(6, w // 80)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, t)
        label = {"ACTIVE": "ALARM - REVIEW NOW", "ACKNOWLEDGED": "ALARM ACKNOWLEDGED",
                 "TEST": "ALARM TEST"}[state]
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        x, y = (w - size[0]) // 2, h - 14
        cv2.rectangle(frame, (x - 8, y - size[1] - 8), (x + size[0] + 8, y + 6), color, -1)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        return frame

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        latency_ms: float,
        active_tracks: int,
        alert_count: int,
        connection_status: str = "LIVE"
    ) -> np.ndarray:
        """Render security dashboard header HUD with operational telemetry."""
        if not self.config.show_status_hud:
            return frame

        h, w = frame.shape[:2]
        hud_h = 32

        # Draw HUD bar background
        sub_img = frame[0:hud_h, 0:w]
        dark_rect = np.full(sub_img.shape, self.config.hud_bg_color, dtype=np.uint8)
        cv2.addWeighted(sub_img, 0.25, dark_rect, 0.75, 0, sub_img)

        # Border separator line
        cv2.line(frame, (0, hud_h), (w, hud_h), (60, 70, 80), 1)

        # Status text elements
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1

        # Left: Brand & Status dot
        status_color = (0, 220, 0) if connection_status == "LIVE" else (0, 0, 220)
        cv2.circle(frame, (14, 16), 4, status_color, -1, lineType=cv2.LINE_AA)
        left_text = f"PHARMAGUARD [{connection_status}]"
        cv2.putText(frame, left_text, (26, 21), font, font_scale, (230, 230, 230), thickness, lineType=cv2.LINE_AA)
        left_end = 26 + cv2.getTextSize(left_text, font, font_scale, thickness)[0][0]

        # Middle: Active Tracks & Alerts (never overlapping the left block on narrow frames)
        stats_text = f"TRACKED: {active_tracks} | ALERTS: {alert_count}"
        t_size = cv2.getTextSize(stats_text, font, font_scale, thickness)[0]
        mid_x = max((w - t_size[0]) // 2, left_end + 14)
        cv2.putText(frame, stats_text, (mid_x, 21), font, font_scale, (200, 200, 200), thickness, lineType=cv2.LINE_AA)

        # Right: FPS & Latency
        # fps = delivered end-to-end frame rate; latency_ms = server processing time only.
        telemetry_text = f"FPS: {fps:.1f}  |  PROC: {latency_ms:.0f}ms"
        tel_size = cv2.getTextSize(telemetry_text, font, font_scale, thickness)[0]
        tel_x = max(mid_x + t_size[0] + 20, w - tel_size[0] - 15)
        cv2.putText(frame, telemetry_text, (tel_x, 21), font, font_scale, (0, 220, 220), thickness, lineType=cv2.LINE_AA)

        return frame
