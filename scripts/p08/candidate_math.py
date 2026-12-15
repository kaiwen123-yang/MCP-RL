"""P08 native intervention definitions and relief-window clock. No plant imports."""
import numpy as np

# (onset clearance m, WBC descent correction gain, landing penalty, support preference)
# Force amplitudes parameterize objective gradients, not applied force edits.
MENU = {
    'base':  (.014, 1., 0., 0.),
    'onset': (.018, 1., 0., 0.),
    'gain':  (.014, .8, 0., 0.),
    'load':  (.014, 1., 8., 0.),
    'share': (.014, 1., 0., 4.),
    'joint': (.018, .8, 8., 4.),
}
ORDER = ['base', 'twin', 'onset', 'gain', 'load', 'share', 'joint']
RULES = dict(menu=MENU, order=ORDER, twin='complete independent base replay',
    units=['onset_m', 'brake_gain', 'new_loading_cost_N', 'old_balance_cost_N'],
    eligibility='Every applicable post-release lift. Unobserved descending swing for WBC; '
                'confirmed old pair and forecast joint arrival of the new pair for MPC.',
    timing='release-relative ms; command at beginning, force at end of 0.2 ms physical substep',
    risk='first post-release lift, >180 N strictly before 40 ms confirmation capped at 450 ms, confirmed events only',
    primary='worst old-foot 4 ms impulse among first 4 and 10 confirmed-in-order handovers; '
            'missing if any required confirmation is missing. Keep original failure and completion flags.')


def correction(h, v, slip, az, normal, tangent, onset):
    """J6 objective with the same width, acceleration caps and braking law."""
    d = np.zeros(3)
    if h <= 0. or h >= onset or v >= -.055:
        return d
    ramp = min(1., (onset-h)/.004)
    if normal:
        need = max(0., (v*v-.085**2)/(2.*max(.00035,h-.00055)))
        d[2] = ramp*min(22.,max(0.,need-az))
    if tangent:
        norm = float(np.linalg.norm(slip))
        d[:2] = -ramp*slip*min(18.,14./max(norm,1.e-12))
    return d


def gradient(q, contact, old, new, arrival, estimates, weight, loading, share):
    """Use J7 force cost coordinates, holding state costs and hard rows fixed."""
    n = len(contact)
    if len(q) != 12*(2*n+1) or not 0 < arrival < n or weight <= 0:
        raise ValueError('unrecognized force horizon')
    if not (contact[:arrival+1,old].all() and not contact[:arrival,new].any()
            and contact[arrival,new].all()):
        raise ValueError('unregistered contact overlap')
    g = q.copy()
    f = g[12*(n+1):].reshape(n,4,3)
    if share:
        sign = np.tanh((estimates[old[0]]-estimates[old[1]])/20.)
        for j in range(min(2,arrival)):
            f[j,old,2] += 2*weight*share*sign*np.array([1.,-1.])
    if loading:
        for j in range(arrival,min(arrival+2,n)):
            if contact[j,new].all():
                f[j,new,2] += 2*weight*loading*(1-.5*(j-arrival))
    if not np.isfinite(g).all():
        raise ValueError('non-finite objective')
    return g


def first_event(events, post):
    """Physical sample 0 is the end of the first post-release substep."""
    if not events or events[0]['confirmed_ms'] is None:
        return None
    e = events[0]
    start, end = (round(e[k]*5) for k in ('lift_ms','confirmed_ms'))
    if not 0 <= start < end <= len(post):
        raise ValueError('handover time bounds')
    stop = min(end-1,start+2250)  # strict pre-confirmation, S7 prediction convention
    if stop<=start:
        return None
    force = post[start:stop,e['old']]
    k,j = np.unravel_index(np.argmax(force),force.shape)
    peak = float(force[k,j])
    return dict(peak_N=peak, peak_ms=(start+int(k)+1)/5., old_foot=int(e['old'][j]),
                old=e['old'], lift_ms=e['lift_ms'], confirmed_ms=e['confirmed_ms'],
                risk_gt180_N=bool(peak>180.))


def compare_clock(ref, alt, proof, hold_ticks):
    """Compare signed effects only when both original first events exist."""
    diff = proof.get('observed_differences',{})
    def when(k):
        x = diff.get(k,{}).get('first_ms')
        return None if x is None else round(x-2*hold_ticks,8)
    cmd, fz = when('applied_ctrl'), when('raw_fz')
    wbc = when('force')
    if any(v is not None and v < 0 for v in (cmd,fz,wbc)):
        raise ValueError('difference before release')
    row = dict(command_ms=cmd, reaction_ms=fz, wbc_force_ms=wbc,
               joint_difference_rad=diff.get('applied_ctrl',{}).get('max_abs'),
               identical_observed_commands=cmd is None if 'applied_ctrl' in diff else None,
               same_length=ref['observed']==alt['observed'],
               both_completed=ref['completed'] and alt['completed'])
    for key in ('worst_first4_Ns','worst_first10_Ns','full_slip_m','post_work_J','net_m','at_60cm_ms'):
        if ref.get(key) is not None and alt.get(key) is not None:
            row['delta_'+key]=alt[key]-ref[key]
    a,b = ref['first_event'],alt['first_event']
    row['first_event_pair'] = bool(a and b and a['old']==b['old'])
    if row['first_event_pair']:
        peak = min(a['peak_ms'],b['peak_ms'])
        row.update(earlier_peak_ms=peak, command_before_both=cmd is not None and cmd<peak,
                   reaction_before_both=fz is not None and fz<peak,
                   first_peak_delta_N=b['peak_N']-a['peak_N'],
                   risk_changed=a['risk_gt180_N']!=b['risk_gt180_N'])
    return row
