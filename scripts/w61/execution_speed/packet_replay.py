"""Alternate v1 and bounded core counts on independent A/B packets saved by the real collectors."""
import ctypes as ct,json,statistics,time,sys
from pathlib import Path
import numpy as np
from column_build import ROOT,W,OLD,digest
sys.path.insert(0,str(ROOT/'scripts/w61/cpu_sampling'))
from replay import execute,SIG,DATA
def main():
    old=ct.CDLL(str(OLD/'exact-material.so'))
    new=ct.CDLL(str(W/('history/build/exact-history.so' if '--history' in sys.argv else 'build/exact-material-v2.so')))
    old.w57_packet.argtypes=new.w57_packet.argtypes=SIG
    new.w61_column_workers.argtypes=[ct.c_int]
    types=(0,1,2,3);rows=[]
    for campaign in ('prefix12-cpu-a02','full0-cpu','full1-cpu'):
        for case in ('A','B'):
            with np.load(DATA/campaign/case/'parity-samples.npz') as z:
                model=z['model']
                for seq in sorted(int(k.split('_')[0][1:]) for k in z.files if k.endswith('_n')):
                    pref=f'p{seq}_';inp={k[len(pref):]:z[k] for k in z.files if k.startswith(pref)}
                    times={k:[] for k in types};equal=True
                    expected=[inp[k] for k in ('end_state','end_settled','end_loaded','forces','stats','trace','diagnostics')]
                    for rep in range(4):
                        for i in [types[(j+rep)%4] for j in range(4)]:
                            if i:new.w61_column_workers(i)
                            v,ms=execute(new if i else old,model,inp)
                            equal&=(v[0]==int(inp['bad']) and all(a.tobytes()==b.tobytes() for a,b in zip(v[1:],expected)))
                            times[i].append(ms)
                    rows.append(dict(campaign=campaign,case=case,seq=seq,n=int(inp['n']),equal=equal,ms={i:statistics.median(v) for i,v in times.items()}))
    sums={i:sum(r['ms'][i] for r in rows) for i in types}
    result=dict(packets=len(rows),all_bitwise=all(r['equal'] for r in rows),sum_ms=sums,ratio={i:sums[0]/v for i,v in sums.items()},rows=rows)
    (W/('history/core-comparison.json' if '--history' in sys.argv else 'core-comparison.json')).write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
