"""
Zone editor helpers (TECHNICAL_DECISIONS §27 step 4): how much of the picture a zone covers, a warning for contact
zones drawn too large, and splitting a shelf into several narrow sections.

Large contact zones are the main source of false shelf contacts: a shelf drawn over the whole picture makes every
reach anywhere count. Several small zones, one per shelf section, are judged more accurately.
"""

from typing import Any, Dict, List, Sequence

from pharmaguard.config import zone_kind

Poly = List[List[float]]


def area_fraction(poly: Sequence[Sequence[float]]) -> float:
    """Share of the picture a normalized polygon covers (shoelace formula, 0..1)."""
    n = len(poly)
    return 0.5 * abs(sum(poly[k][0] * poly[k - 1][1] - poly[k - 1][0] * poly[k][1] for k in range(n)))


def oversized_contact_zones(zones: Sequence[Dict[str, Any]], max_frac: float) -> List[str]:
    """Plain-English warnings for contact zones (shelf, cash drawer, cabinet) larger than ``max_frac`` of the picture."""
    out = []
    for z in zones:
        ztype = z.get("zone_type", "shelf")
        frac = area_fraction(z["polygon_normalized"])
        if zone_kind(ztype) == "contact" and frac > max_frac:
            out.append(f"'{z['name']}' covers {frac:.0%} of the picture (limit {max_frac:.0%}). A {ztype.replace('_', ' ')} "
                       f"zone should cover only where hands reach in; split it into sections or redraw it tighter.")
    return out


def _clip(poly: Poly, x: float, keep_left: bool) -> Poly:
    """Sutherland-Hodgman: keep the part of ``poly`` left (or right) of the vertical line at ``x``."""
    inside = (lambda p: p[0] <= x) if keep_left else (lambda p: p[0] >= x)
    out: Poly = []
    for k in range(len(poly)):
        cur, prev = poly[k], poly[k - 1]
        if inside(cur):
            if not inside(prev):
                out.append(_cross(prev, cur, x))
            out.append(list(cur))
        elif inside(prev):
            out.append(_cross(prev, cur, x))
    return out


def _cross(a: Sequence[float], b: Sequence[float], x: float) -> List[float]:
    t = (x - a[0]) / (b[0] - a[0])
    return [x, a[1] + t * (b[1] - a[1])]


def split_polygon(poly: Sequence[Sequence[float]], parts: int) -> List[Poly]:
    """Cut a polygon into ``parts`` side-by-side sections of equal width (shelf sections), following its outline."""
    if parts < 2:
        return [[list(p) for p in poly]]
    x0, x1 = min(p[0] for p in poly), max(p[0] for p in poly)
    out = []
    for i in range(parts):
        a, b = x0 + (x1 - x0) * i / parts, x0 + (x1 - x0) * (i + 1) / parts
        piece = _clip(_clip([list(p) for p in poly], a, keep_left=False), b, keep_left=True)
        if len(piece) >= 3 and area_fraction(piece) > 0:
            out.append([[round(p[0], 4), round(p[1], 4)] for p in piece])
    return out


def split_zone(zone: Dict[str, Any], parts: int) -> List[Dict[str, Any]]:
    """A zone split into ``parts`` sections named <name>_1.._n, same type and settings."""
    pieces = split_polygon(zone["polygon_normalized"], parts)
    if len(pieces) < 2:
        return [zone]
    return [{**zone, "name": f"{zone['name']}_{i + 1}", "polygon_normalized": p} for i, p in enumerate(pieces)]


def layout_warnings(zones: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Required zones that are missing, and what each gap breaks (zone editor, TECHNICAL_DECISIONS §28)."""
    have = {z.get("zone_type", "shelf") for z in zones}
    out: List[Dict[str, str]] = []

    def warn(problem: str, breaks: str) -> None:
        out.append({"problem": problem, "breaks": breaks})

    if not zones:
        warn("No zones drawn.", "Nothing on this camera is watched: no reviews or alarms can be raised.")
        return out
    if "shelf" not in have:
        warn("No shelf zone.", "Shelf contact, hand-to-bag / pocket and the visit score from products can't work.")
    if "exit" not in have:
        warn("No exit zone.", "The walk-out rule can't work without an exit zone: leaving through the door is not seen "
                              "as an exit, so a visit is only judged when the camera loses the person.")
    if "counter" in have and "staff_area" not in have:
        warn("Cashier zone without a staff side.", "Nobody can become staff, so no sale (handover, payment) can be "
                                                   "recognised and paid customers are never marked as paid.")
    if "staff_area" in have and "counter" not in have:
        warn("Staff side without a cashier zone.", "Sales can't be recognised: a customer must stand at the cashier "
                                                   "zone for a handover to count.")
    if "counter" not in have and "staff_area" not in have and "shelf" in have:
        warn("No cashier zone or staff side.", "Paying can't be seen, so a customer who takes an item and pays "
                                               "still counts as unpaid at the exit.")
    if "cash_drawer" in have and "staff_area" not in have:
        warn("Cash drawer without a staff side.", "Everyone is a customer, so ANY hand in the drawer raises an alarm "
                                                  "and the payment step of a sale is never recognised.")
    if "controlled_cabinet" in have and "staff_area" not in have:
        warn("Controlled-drug cabinet without a staff side.", "Everyone is a customer, so ANY hand in the cabinet, "
                                                              "including the pharmacist's, raises an alarm.")
    return out


def zone_type_table() -> List[Dict[str, str]]:
    """The zone types for the editor dropdown and the monitor legend (from config.ZONE_STYLES)."""
    from pharmaguard.config import ZONE_STYLES
    return [{"type": t, **s} for t, s in ZONE_STYLES.items()]
