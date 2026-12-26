"""Auditable force history for fixed-command and closed-loop examples / V2."""
from .common import *
from . import rate_video as source,v2
from .report_round import DEST,save_csv
import numpy as np
def traces(i,h):
    m=source.SRC/v2.job(i)
    q,z=verified_job(v2.job(i))
    check(q==m and z['digest']==sha(m/'data.json'),'V2 stream')
    data=read(m/'data.json')
    records=[]
    for a in data['arms']:
        if a['field']!=h or a['mode']==3:continue
        f=m/(a['key']+'.npz')
        check(sha(f)==a['trajectory_sha256'],'example hash')
        with np.load(f)as t:
            start=a['original_event'];w=a['target'];r=t['actual'][:,w];sub=t['substeps'].reshape(-1,10,4)[:,:,w]
            end=start+60
            mean=sub.astype('f8').mean(1)
            cnt=sum(r[k]<1 and mean[k-1]>15 for k in range(start,end))
            check(cnt==a['discord'],'measured conflict')
            for k in range(start-5,end):
                records.append(dict(parent=i,field=h,model=a['variant'],forced=a['forced'],original_trigger=start,
                       t_ms=(k-start)*2,source_tick=k,actual_N=float(r[k]),preceding_mean_N=float(mean[k-1]),
                       low=int(r[k]<1),conflict=int(r[k]<1 and mean[k-1]>15),
                       depth_end_mm=1000*float(t['patch'][k,21]),foot=w,command_sha=a['ctrl_hash']))
    return records
def main():
    allrows=[a for i,h in [(16200,2),(16204,2),(16205,3)]for a in traces(i,h)]
    check(len(allrows)==975,'force histories')
    save_csv(DEST/'v2/load_traces.csv',allrows)
if __name__=='__main__':main()
