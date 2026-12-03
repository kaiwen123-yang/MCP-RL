"""Select the physical source registry before the first step; never replace a running controller."""
from w63.ab_physics import acquire as base_acquire
from w63.ef_generation import GENERATION,EPOCH,active,registry_type

def acquire(out,case,specimen,seed,**kw):
    if active():return base_acquire(out,case,specimen,seed,registry_factory=registry_type(GENERATION),source_epoch_version=EPOCH,**kw)
    return base_acquire(out,case,specimen,seed,**kw)
