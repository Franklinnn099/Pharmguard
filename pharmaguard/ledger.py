"""
Per-person event history and score (cross-zone reasoning).

Each tracked person keeps a timestamped list of what they did during the visit (zone entered/left, shelf contact,
hand to bag/pocket, handover, transaction, exit...). Every event adds or subtracts configurable points
(``PersonScoreConfig.points``). The verdict is OK / REVIEW / ALARM:

* during the visit, the first time the score reaches REVIEW or ALARM, that level is raised once (``add`` returns it);
* when the person exits, the final verdict is returned (``exit``), unless that level was already raised.

The reason shown to staff is the person's own event history. ``relink`` moves a lost person's history to their new
track ID (ReID re-link layer), so a short ID loss does not reset the visit.

Wording rule (CLAUDE.md 4.5): verdicts are "for staff review", never theft or intent.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pharmaguard.config import PersonScoreConfig

OK, REVIEW, ALARM = "OK", "REVIEW", "ALARM"
_RANK = {OK: 0, REVIEW: 1, ALARM: 2}


@dataclass
class PersonEvent:
    t: float                 # frame timestamp, seconds
    kind: str
    detail: str = ""
    points: float = 0.0      # points actually counted (after the browsing cap)
    zone: Optional[str] = None   # zone the event happened in, when known (GenAI packets)


@dataclass
class Verdict:
    track_id: int
    level: str               # OK / REVIEW / ALARM
    score: float
    history: List[PersonEvent]
    final: bool              # True = decided at exit

    def reasons(self) -> List[str]:
        """The person's history, one line per event, times relative to the first event."""
        t0 = self.history[0].t if self.history else 0.0
        out = []
        for e in self.history:
            pts = f" ({e.points:+g})" if e.points else ""
            out.append(f"t+{e.t - t0:.1f}s {e.kind.replace('_', ' ')}{': ' + e.detail if e.detail else ''}{pts}")
        return out


@dataclass
class _Person:
    events: List[PersonEvent] = field(default_factory=list)
    score: float = 0.0
    browsing: float = 0.0
    raised: str = OK          # highest level already raised during the visit


class PersonLedger:
    def __init__(self, config: Optional[PersonScoreConfig] = None):
        self.config = config or PersonScoreConfig()
        self._people: Dict[int, _Person] = {}

    def history(self, track_id: int) -> List[PersonEvent]:
        p = self._people.get(track_id)
        return list(p.events) if p else []

    def score(self, track_id: int) -> float:
        p = self._people.get(track_id)
        return p.score if p else 0.0

    def _level(self, score: float) -> str:
        c = self.config
        return ALARM if score >= c.alarm_threshold else REVIEW if score >= c.review_threshold else OK

    def is_open(self, track_id: int) -> bool:
        """True while this person has a visit in progress (any recorded event)."""
        return track_id in self._people

    def raised(self, track_id: int) -> str:
        p = self._people.get(track_id)
        return p.raised if p else OK

    def add(self, track_id: int, kind: str, t: float, detail: str = "",
            points: Optional[float] = None, zone: Optional[str] = None) -> Optional[Verdict]:
        """Record an event. Returns a Verdict the first time the visit reaches REVIEW or ALARM, else None.
        ``points`` overrides the configured points for this event."""
        p = self._people.setdefault(track_id, _Person())
        pts = float(self.config.points.get(kind, 0.0) if points is None else points)
        if kind == "shelf_contact":           # browsing alone can never reach REVIEW
            pts = max(0.0, min(pts, self.config.browsing_cap - p.browsing))
            p.browsing += pts
        p.score += pts
        p.events.append(PersonEvent(t, kind, detail, pts, zone or None))
        level = self._level(p.score)
        if _RANK[level] > _RANK[p.raised]:
            p.raised = level
            return Verdict(track_id, level, p.score, list(p.events), final=False)
        return None

    def exit(self, track_id: int, t: float, detail: str = "", close: bool = True,
             zone: Optional[str] = None) -> Verdict:
        """The person left: record the exit and return the final verdict for the visit, then forget them.
        ``close=False`` keeps the visit open (left the view: they may come back under a new ID) and marks the verdict
        level as raised, so it is not raised twice.
        ``Verdict.level`` is the final level; callers raise an alert only if it is above what was already raised
        (see ``needs_alert``)."""
        p = self._people.setdefault(track_id, _Person())
        # An item put in a bag/pocket is paid for if a sale completed after the shelf contact it came from
        # (bagging at the counter after paying is a normal purchase).
        sales = [e.t for e in p.events if e.kind == "transaction_completed"]
        unpaid = False
        for c in (e for e in p.events if e.kind in ("hand_to_pocket", "hand_to_bag")):
            source = max((e.t for e in p.events if e.kind == "shelf_contact" and e.t <= c.t), default=float("-inf"))
            unpaid |= not any(s >= source for s in sales)
        raised_before = p.raised             # what staff already saw during the visit
        self.add(track_id, "exit", t, detail, zone=zone)
        if unpaid:
            self.add(track_id, "exit_after_concealment_unpaid", t)
        v = Verdict(track_id, self._level(p.score), p.score, list(p.events), final=True)
        v.already_raised = raised_before  # type: ignore[attr-defined]
        if close:
            del self._people[track_id]
        else:
            p.raised = max(p.raised, v.level, key=_RANK.get)
        return v

    @staticmethod
    def needs_alert(v: Verdict) -> bool:
        """At exit, alert only if the final level is above what was raised during the visit."""
        return _RANK[v.level] > _RANK[getattr(v, "already_raised", OK)]

    def relink(self, old_id: int, new_id: int) -> bool:
        """Give a re-identified person's history to their new track ID (merging anything the new ID already has)."""
        old = self._people.pop(old_id, None)
        if old is None:
            return False
        new = self._people.get(new_id)
        if new is not None:
            old.events = sorted(old.events + new.events, key=lambda e: e.t)
            old.score += new.score
            old.browsing += new.browsing
            old.raised = max(old.raised, new.raised, key=_RANK.get)
        self._people[new_id] = old
        return True

    def forget(self, track_id: int) -> None:
        self._people.pop(track_id, None)
