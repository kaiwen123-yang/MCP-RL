"""Equal nominal duration. The two coefficients never change B0 due, contact or the hard rows."""
from math import isfinite

def phi(x):
    return 64*x**3*(1-x)**3 if 0. < x < 1. else 0.

def shape(s, d, a, b):
    if not (0 < d < 1 and abs(a)<=.12 and abs(b)<=.12 and isfinite(s)):
        raise ValueError('out of contract')
    s=min(max(s,0.),1.)
    u=s+a*d*phi(s/d)+b*(1-d)*phi((s-d)/(1-d))
    return u*u*u*(10.-15.*u+6.*u*u)

def route(seconds, bend):
    from math import sin, cos, pi
    speed=.18+.02*cos(pi*seconds/5.)
    # Smooth heading excursion followed by a return to the initial direction.
    heading=bend*.16*sin(pi*seconds/10.)**2
    yaw_rate=bend*.016*pi*sin(pi*seconds/5.)
    return speed,heading,yaw_rate
