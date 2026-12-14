"""Native centroidal MPC candidates and causal delayed-contact sensitivity.

The nominal plan uses the original dynamics and hard rows. The short alternate
paths are predictions, with a common prefix and the same recourse law until a
contact is observed. They cannot certify future articulated feasibility.
"""
import numpy as np
from p04.native_review import check

# (vertical speed offset [m/s], signed balancing amplitude [N], gradual loading
# amplitude [N], fractional terminal swing acceleration correction).
LIBRARY = ((0.,0.,0.,1.), (-.014,0.,4.,1.), (0.,4.,8.,.9), (-.014,4.,8.,.9))


def costs(q, config, old, new, contact, arrival, estimate):
    n = len(contact)
    m = config['mpc']
    check(len(q)==12*(2*n+1) and m['intervals']==n, 'MPC layout')
    # Recenter the existing velocity cost. The force and loading biases act
    # through linear terms, without any independent edit of total force.
    weight = m['force_regularization'] + m['force_difference_weight']
    sign = np.tanh((estimate[old[0]]-estimate[old[1]])/20.)
    for k,(vz,share,loading,gain) in enumerate(LIBRARY):
        g = q.copy()
        block = g[:12*(n+1)].reshape(n+1,12)
        block[1:3,11] -= 2*m['state_weights'][11]*vz*np.array([1.,.5])
        grad = g[12*(n+1):].reshape(n,4,3)
        for j in range(min(2,arrival)):
            grad[j,old,2] += 2*weight*share*sign*np.array([1.,-1.])
        for j in range(arrival,min(arrival+2,n)):
            if contact[j,new].all():
                grad[j,new,2] += 2*weight*loading*(1-.5*(j-arrival))
        yield k, g, gain


def scenarios(A, hi, contact, old, new, start):
    """Use the exact state propagator from the assembled MPC equality rows."""
    n = len(contact)
    end = next((k for k in range(start,n) if not contact[k,old].all()),n)
    stop = min(end,start+5)
    stages = []
    for j in range(start,stop):
        r = 12+40*j
        inds = list(range(12*j,12*(j+1))) + list(range(12*(n+1+j),12*(n+2+j)))
        AB = -A[r:r+12,inds].toarray()
        caps = hi[r+28+old*3+2]
        stages.append((AB,caps))
    return stages


def predict(z, stages, contact, old, new, start, gain):
    """Only suppress unobserved new contacts. Old feet absorb missing load
    within the original caps, without reducing an already planned tangential
    component. Remaining uncompensated wrench propagates through the SRB.
    """
    n = len(contact)
    f = z[12*(n+1):].reshape(n,4,3)
    states = z[:12*(n+1)].reshape(n+1,12)
    initial = f[:start,old,2]
    initial_peak = float(initial.max())
    paths = []
    for delay in (0,1,2,None):
        dev = np.zeros(12)
        peaks = [initial_peak]
        trace = []
        for j,(AB,caps) in enumerate(stages):
            u = f[start+j].copy()
            if delay is None or j<delay:
                missing = max(0.,float(u[new,2].sum()))
                u[new] = 0.
                # Water fill between two old supports with known finite caps.
                room = np.maximum(0.,caps-u[old,2])
                add = np.minimum(room,missing*.5)
                add += np.minimum(room-add,max(0.,missing-add.sum()))
                u[old,2] += add
            dev = AB @ np.r_[dev,(u-f[start+j]).ravel()]
            peaks.append(float(u[old,2].max()))
            trace.append(dict(old=u[old,2], new=u[new,2], deviation=dev.copy()))
        paths.append(dict(delay_nodes=delay, stages=trace, peak_N=max(peaks),
                          vz_error=abs(dev[11]), omega_error=np.linalg.norm(dev[6:9])))
    # End of common old support is explicit. No extrapolation across its next lift.
    risk = max(p['peak_N']+12*p['vz_error']+1.5*p['omega_error'] for p in paths)
    nominal = .4*initial[0].max()+.3*initial.mean(axis=0).max()+.3*risk
    cost = nominal + 12*abs(states[2,11]) + .5*(1-gain)
    return dict(paths=paths, common_stages=start, overlap_stages=len(stages),
                model_cost=cost, first_old_peak=initial[0].max())


def selection(rows):
    # Both controllers see identical candidate counts and enforce hard rejection.
    # Only return_cost enters the two-way ranking.
    possible = [r for r in rows if r['ok']]
    if not possible:
        return 0, 0, 'no_feasible_preview_native_recheck'
    one = min(possible,key=lambda r:(r['model_cost'],r['id']))['id']
    two = min(possible,key=lambda r:(r['model_cost']+r['return_cost'],r['id']))['id']
    return one,two,None
