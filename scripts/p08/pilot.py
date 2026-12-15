"""Strictly confined to 7911-now. Pass the rigid work/p04 directory on D57."""
import json,hashlib,sys
from pathlib import Path
from statistics import median
def main(w):
    read=lambda f:json.loads(f.read_bytes())
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    state=read(w/'P08-rigid/status.json')
    out={}
    for i in range(5):
        job=f'P04-dev-P8-r-{i:02d}'
        f=w/job/'cases.json'
        r=read(f.parent/'result.json')
        assert state['tasks'][job]['result']==sha(f.parent/'result.json') and r['files']['cases.json']==sha(f)
        doc=read(f);rows=doc['rows'];assert doc['plan']['seed']==7911 and doc['plan']['panel']=='now'
        table={}
        for j in range(1,6):
            arm=rows[64*j:64*(j+1)]
            pairs=list(zip(rows[:64],arm,doc['comparable']))
            assert all(a['world']==b['world']for a,b,_ in pairs)
            if i<3:
                fall=[(a,b)for a,b,ok in pairs if ok and a['fall12'] and a['entered']]
                delta=[round(b['first_termination_s']-a['first_termination_s'],4) for a,b in fall if b['fall12']]
                def diff(k):
                    v=[b[k]-a[k] for a,b in fall if b.get(k) is not None and a.get(k) is not None]
                    return [len(v),median(v) if v else None]
                def example(x):
                    return {key:x[59][key]for key in ('first_termination_s','window_front_share','window_front_arm_mm','world')}
                entry=dict(n=len(fall),fall_both=len(delta),later=sum(x>0 for x in delta),
                    earlier=sum(x<0 for x in delta),median_seconds=median(delta) if delta else None,
                    median_arm_mm=diff('window_front_arm_mm'),median_front_share=diff('window_front_share'),
                    example379=example(arm),baseline379=example(rows))
            else:
                entry=dict(paired_strict_flips=[[a['world'],a['strict'],b['strict'],ok,a['settled'],b['settled'],
                    a['window_com_peak_mps'],b['window_com_peak_mps']] for a,b,ok in pairs if a['strict']!=b['strict']])
            table[arm[0]['arm']]=entry
        out[i]=table
    print(json.dumps(out,allow_nan=False,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
