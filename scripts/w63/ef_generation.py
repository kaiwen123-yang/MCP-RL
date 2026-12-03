"""Resolve each legacy logical E/F unit to exactly one physical job in the selected run generation."""
import os
from pathlib import Path

GENERATION='source-stance-v3'
EPOCH='w63-source-stance-clearance-v3'
ROOT=Path(__file__).resolve().parents[2]
JOBS_ROOT=ROOT/'work/w63/jobs'

def active():
    return os.environ.get('W63_EF_GENERATION')==GENERATION

def physical(name):
    lane,sep,body=name.partition('-')
    if not sep or lane not in ('E','F'):raise ValueError('Unknown E/F logical unit '+name)
    return lane+'3-'+body

def predecessor(name):
    return physical(name) if active() else name

def job_path(name):
    return JOBS_ROOT/predecessor(name)

def activate():
    os.environ['W63_EF_GENERATION']=GENERATION

def registry_type(generation):
    from w63.ab_target import Footprint
    if generation==GENERATION:
        from w63.fr_causal_epoch import FlightFootprint
        return FlightFootprint
    if generation not in ('legacy',None):raise ValueError('Unknown E/F event generation '+str(generation))
    return Footprint

def checkpoint_identity():
    if not active():return {}
    return dict(generation=GENERATION,source_epoch=EPOCH,registration_sha256=os.environ['W63_EF_REGISTRATION_SHA256'],
                source_commit=os.environ['W63_SOURCE_COMMIT'])

def validate_checkpoint(record):
    identity=checkpoint_identity()
    if any(record.get(key)!=value for key,value in identity.items()):
        raise ValueError('Frozen E/F checkpoint or receipt is from a different generation, source or registration')
