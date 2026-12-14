"""Separate the two activation conditions without changing the J6 brake or transfer."""
from p06j.impact import landing
from p04.native_review import check
from .design import GRID


class Grid(landing.Landing):
    def _swing_reference(self, t, leg):
        # The two masks act only on the extra WBC acceleration objective.
        # The estimator, native ground model and contact supervisor are unchanged.
        if self.impact_context is not None:
            _, mask = self.rule
            if self.j6_lifts < self.rule[0] or (mask and self.impact_context[4][leg]):
                return super(landing.Landing, self)._swing_reference(t, leg)
        return super()._swing_reference(t, leg)


def configure(w, spec, card, arm, tr, a, b):
    w.ctl.rule = GRID.get(arm, GRID['base'])
    landing.ARMS[arm] = (True, True, True)
    landing.configure(w, spec, card, arm, tr, a, b)
    # Twin is an independent full inference path, never memoized.
    if arm == 'twin':
        w.ctl.engine.memo = None
        w.ctl.engine.meta.pop('memo_receipt', None)
    return evaluate


def evaluate(w, spec, doc, *args):
    v = landing.evaluate(w, spec, doc, *args)
    start, mask = w.ctl.rule
    edits = w.ctl.impact_edits
    check(all(e[2] >= start and (not mask or e[3] == 0) for e in edits), 'activation condition')
    v['j7'] = dict(first_allowed=start, exclude_soft=mask,
                   soft_edits=sum(int(e[3]) for e in edits),
                   first_tick=v['impact']['first_tick'])
    return v
