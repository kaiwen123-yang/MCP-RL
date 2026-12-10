"""W63 A/R4. Pure route scoring and the causal support clock.

The absolute mission clock, home and farthest progress come from the parent.
A model fork must not replace them with its local branch origin.
"""
from dataclasses import dataclass
import math
import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
FAR = .70
RADIUS = .12
DWELL = .10
TURN = 11.
END = 24.
SPEED = .215
HEADING_WEIGHT = .03  # W59 original r12_configuration.task.orientation_cost_weight


@dataclass(frozen=True)
class RouteState:
    elapsed: float
    xy: tuple
    yaw: float
    outbound_peak: float
    turning: bool
    stable_span: float

    def deficit(self, home):
        far_debt = max(0., FAR - self.outbound_peak)
        d = math.dist(self.xy, home)
        if self.elapsed >= TURN:
            # Reaching the home radius must never erase the missing outbound part.
            return d + 2. * far_debt
        # Retain Mission's 2.0 m world-coordinate turn target. The 0.70 m
        # acceptance boundary is not a replacement for the turnaround reference.
        return math.dist(self.xy, (2., 0.)) + math.dist((2., 0.), home)

    def yaw_error(self):
        ref = math.pi if self.turning and self.elapsed < TURN else 0.
        return abs(math.remainder(self.yaw - ref, 2.*math.pi))

    def reference_time(self, home):
        # Optimistic commanded translation at the Shuttle component bounds.
        # Actual body velocity is NOT hard-clamped by these commands.
        dx, dy = (abs(a-b) for a, b in zip(self.xy, home))
        return max(max(dx-RADIUS, 0.) / SPEED,
                   max(dy-RADIUS, 0.) / .12) + max(0., DWELL - self.stable_span)

    def terminal_possible(self):
        # No guessed body speed limit, no rejection from a slow reference alone.
        return END-self.elapsed + 1.e-8 >= max(0., DWELL-self.stable_span)

    def terminal_success(self, home):
        return (self.elapsed >= END - 1.e-8 and self.outbound_peak >= FAR
                and math.dist(self.xy, home) <= RADIUS and self.stable_span >= DWELL-1.e-8)


def directed(start, end, home, shared_terms):
    """Same predicted work, time, slip, material terms. Replace only the route terms."""
    progress = (end.deficit(home)-start.deficit(home)) / FAR
    heading = HEADING_WEIGHT * (end.yaw_error()-start.yaw_error()) / math.pi
    # Stable margin is only credited once a valid home/velocity span has begun.
    stability = (min(DWELL, start.stable_span)-min(DWELL, end.stable_span)) / END
    return float(shared_terms + progress + heading + stability)


def next_support(commits, contacts):
    """First re-issuable boundary AND effective support following that boundary.

    A repeated 2 ms touch flag does not establish a new handover. Match the
    backend's actual touchdown IDs for both legs of the next lifted diagonal,
    then require the native readiness check using those feet as support.
    """
    if len(commits) < 2:
        return None
    next_commit = commits[1]
    pair = set(next_commit["pair"])
    lift = None
    outstanding = set()
    for e in contacts:
        if e["time_s"] < next_commit["t"] - 1.e-8:
            continue
        if e["kind"] == "liftoff_committed":
            if lift is None:
                if set(LEGS[i] for i in pair) != set(e["legs"]):
                    return None
                lift = e["time_s"]
                outstanding = set(e["target_event_ids"])
            elif (not outstanding and e["handover"]["ready"]
                  and set(e["handover"]["support_legs"]) == pair):
                return float(e["time_s"])
        elif e["kind"] == "actual_touchdown" and lift is not None:
            outstanding.discard(e.get("target_event_id"))
    return None


class EventClock:
    """Interfaces used by prediction and issue. No physical branch is created here."""
    def __init__(self, start, pending, active_until):
        self.start = start
        self.pending = pending
        self.active_until = active_until
        self.assigned = None
        self.commits = []
        self.contacts = []

    def issue(self, t, choice, *, legal_handover):
        # Until the original pending choice has been executed the upstream runner
        # owns the command. A frozen in-flight endpoint is never rewritten.
        if self.pending or not legal_handover or t < self.active_until-1.e-9:
            return None
        if self.assigned is not None:
            raise ValueError("Candidate already assigned to this decision")
        self.assigned = (t, choice)
        return choice

    def commit(self, event):
        if self.pending:
            self.pending = False
            if event["option"] == 2:
                self.active_until = event["t"] + event["action"][3]
            return
        if self.assigned is not None:
            self.commits.append(event)

    def observe(self, contact):
        self.contacts.append(contact)

    def end(self):
        return next_support(self.commits, self.contacts)


def legal_choice(rows, clock):
    """Do not promote a partial comparison when one candidate was censored."""
    if clock == "event" and any(r["event_end"] is None for r in rows):
        return None
    legal = [r for r in rows if r["complete"] and r["possible"]]
    return min(legal, key=lambda r: r["directed"])["mode"] if legal else None
