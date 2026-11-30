"""Run the registered 6s support and 16s history shuttle, with fixed or endogenous actions."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from w62.motion.world import make_world, run_query, run_support

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--case',choices=['A','B'],required=True)
    p.add_argument('--specimen',type=int)
    p.add_argument('--history',choices=['short','recovered'],default='short')
    args=p.parse_args()
    world=make_world(args.out/'support',args.case,args.specimen)
    run_support(world)
    if world.stop:
        print(world.stop,world.error,flush=True)
        sys.exit(3)
    res=run_query(world,args.out/'query',history=args.history)
    print(res['reason'],res['query_steps'],res['history']['matches'],res['progress_m'],res['home_error_m'],flush=True)
