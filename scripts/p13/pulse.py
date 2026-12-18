"""Additional lateral COM force, applied only to the simulated trunk after release."""

import math
from p07.common import check, put
import numpy as np

START = {"early": 50, "late": 700}  # 5 kHz, from release
LENGTH = 300


def waveform(when, sign, amplitude):
    check(when in START and sign in (-1, 1) and amplitude in (16, 28), "pulse")
    return sign * amplitude * np.sin(np.pi * (np.arange(LENGTH) + 0.5) / LENGTH)


def attach(w, a, b, when, sign, amplitude):
    check(w.ticks == a and b - a in (250, 750), "release clock")
    wave = waveform(when, sign, amplitude)
    lo = (b - a) * 10 + START[when]
    joint = w.joint
    before, after = joint.before_physics, joint.after_physics
    index = w.model.body("trunk").id
    records = []
    count = 0
    prior = None

    def begin(dt, phase):
        nonlocal prior
        if not before(dt, phase):
            return False
        if lo <= count < lo + LENGTH:
            check(
                abs(dt - 0.0002) < 1e-12 and abs(w.data.time - (a * 0.002 + count * dt)) < 1e-8,
                "pulse time",
            )
            prior = float(w.data.xfrc_applied[index, 1])
            w.data.xfrc_applied[index, 1] = prior + wave[count - lo]
        return True

    def end(dt, actual):
        nonlocal count, prior
        if lo <= count < lo + LENGTH:
            force = float(w.data.xfrc_applied[index, 1]) - prior
            check(abs(force - wave[count - lo]) < 1e-8, "lateral force readback")
            records.append(force)
            w.data.xfrc_applied[index, 1] = prior
            prior = None
        count += 1
        after(dt, actual)

    joint.before_physics = begin
    joint.after_physics = end

    def receipt(doc):
        check(
            doc["steps"] == count and len(records) == max(0, min(count - lo, LENGTH)), "pulse coverage"
        )
        put(
            w.out / "pulse.json",
            dict(
                release=b,
                onset_tick5k=lo,
                clock="substep since branch entry",
                physical=count,
                applied_samples=len(records),
                direction=sign,
                amplitude_N=amplitude,
                impulse_Ns=math.fsum(records) * 0.0002,
                samples_N=records,
                early_truncation=len(records) < LENGTH,
            ),
        )

    return receipt
