"""Independent causal material states, with only the selected sole admitted to each bank."""
import numpy as np

from w62.material.belief import WorldBelief


class PrivateHistories:
    def __init__(self, spectrum, tau):
        self.banks=[WorldBelief(spectrum,tau) for _ in range(4)]
        self.indices=np.arange(4)
        self.time=0.

    def observe(self,row):
        for leg,bank in enumerate(self.banks):
            bank.observe(dict(row,soft=np.asarray(row['soft']) & (self.indices==leg)))
        self.time=self.banks[0].time

    def response(self,xy,depth,dt,leg,**kw):
        return self.banks[leg].response(xy,depth,dt,leg,visibility='shared')

    def for_foot(self,leg):
        return self.banks[leg]
