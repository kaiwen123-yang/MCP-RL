"""Incremental outbox scoped to the E05 interim evaluations and N01 replay."""
from pathlib import Path
from p03 import evidence as e
if __name__=='__main__':
    e.SOURCE=['ef0d5af348f1','692bc0d7dae3']
    e.PLAN={'N01':(1,'P03-dev-N01')}
    e.PLAN.update({'E05-'+name:(0,'P03-dev-E05-'+name) for name in e.PPO})
    e.STORE=Path.cwd()/'work/p03/P03-dev-late'
    e.main()
