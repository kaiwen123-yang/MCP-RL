"""Account for observed return progress over unequal legal commitments. No dynamics rollout."""
from math import hypot
from w63.next.route import END,TURN,FAR,RADIUS,DWELL

def release_tail_s(commits,absolute_end_s):
    """Only the unexpired portion of a committed B0 hold is a booked delay."""
    return max([0.]+[float(e['t']+e['action'][3]-absolute_end_s) for e in commits
        if e['b0_mode']==1 and e['t']<=absolute_end_s+1.e-8])

def progress_terms(t0,r0,t1,r1,unserved=0.):
    """A soft pace cost, not a speed limit or an assertion of physical infeasibility.

    Only use where the observation starts on the return leg. Reserve 100 ms at
    home. Spending fraction f of the remaining motion time calls for fraction
    f of the original outstanding distance. No reward for waiting inside home.
    A still active hold is charged once at the registered time price; it is
    never counted as observed progress, or added twice after an event closes.
    """
    if t0<TURN-1.e-8 or t1<=t0:
        return dict(owed_m=0.,made_m=0.,late_m=0.,unserved_s=0.,penalty=0.)
    due=max(0.,r0-RADIUS)
    remaining=max(0.,END-DWELL-t0)
    owed=due*(min(1.,(t1-t0)/remaining) if remaining>0. else 1.)
    made=due-max(0.,r1-RADIUS)
    late=max(0.,owed-made)
    tail=min(max(0.,unserved),max(0.,END-t1)) if due>0. else 0.
    return dict(owed_m=owed,made_m=made,late_m=late,unserved_s=tail,penalty=late/FAR+tail/END)

def live_terms(start,end,home,commits,absolute_end_s):
    distance=lambda p:hypot(p.xy[0]-home[0],p.xy[1]-home[1])
    return progress_terms(start.elapsed,distance(start),end.elapsed,distance(end),
                          release_tail_s(commits,absolute_end_s))
