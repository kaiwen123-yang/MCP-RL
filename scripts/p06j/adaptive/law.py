"""Causal analytic gain scheduling using a frozen Transformer. Not an end-to-end trained controller."""
from collections import deque
import numpy as np
from .design import METHODS

def clip(t):return max(0.,min(1.,float(t)))
def gains(arm,exited,entering,force_ratio,spread,continuous,work,slip,impulse):
    switch_only,network,cost,load,brake=METHODS[arm]
    if arm=='base':return 1.,0.,0.
    if arm=='fixed':return 1.,1.,1.
    if switch_only and not exited:return 1.,0.,0.
    # Cost inputs are increments from past 60 ms. Nominal BW is the
    # controller's own constant. No future contacts, scenario tags or clock.
    spent=(.40*clip((work-1.5)/2.5)+.35*clip((slip-.0006)/.0024)+
           .25*clip((impulse-.025)/.30)) if cost else 0.
    confidence=clip(1.-spread/.35)
    support=clip(force_ratio/.85)
    quality=(.45*confidence+.35*clip(continuous)+.20*support) if network else .65
    # Do not push load around when the new support is uncertain or costly.
    participation=.62+.38*quality
    transfer=(participation*(1.-.25*spent)*(.91 if entering else 1.)) if load else 1.
    if not brake:return transfer,0.,0.
    # Vertical braking remains strong on a transition to rigid ground.
    # Tangential correction is much more expensive under slip.
    z=(.82+.18*quality if exited else .15+.24*quality)*(1.-.23*spent)
    xy=(.22+.25*quality if exited else .04+.05*quality)*(1.-.9*spent)
    return transfer,z,xy
