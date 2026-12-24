"""Same-age per-foot force and extension evidence. Timestamps are in controller ticks."""
from collections import defaultdict
from statistics import median
from math import cos
from .trajectory import shape

def features(tick,start,packet,stamps,frame,base,pair):
    # Relative leg extension is a kinematic proxy. No simulated height, GRF or hidden ID.
    source=packet[1]
    if .002*source < start:return None
    def leg(j,row):
        abd,hip,knee=row[3*j:3*j+3]
        return .213*cos(abd)*(cos(hip)+cos(hip+knee))
    phase=(source*.002-start)/.05
    age=2*(tick-source)
    index=(min(4,int(phase*5)),min(2,int(age//6)))
    nominal=sum(.2+.17*shape((s*.002-start)/.05,.52,0.,0.)for s in stamps)/len(stamps)
    return [dict(key='%d-%d-%d'%(*index,i),force=nominal-packet[3+i],
                 extension=1000*(leg(f,frame)-leg(f,base))) for i,f in enumerate(pair)]

def extract(arm,packets,obs,received,origin):
    start=arm['start']
    by_time=[]
    last=None
    for row in packets:
        k,to=row[:2]
        if last==to:continue
        j=k-origin
        last=to
        frame=received[j+65]
        anchor=int(max(0,min(len(received)-1,round(start*500)-origin+65)))
        if j+65<anchor:continue
        v=features(k,start,row,obs[j-8:j+1],frame,received[anchor],[arm['foot'],3-arm['foot']])
        if v is not None:by_time.append(dict(tick=k,source=to,feet=v))
    return by_time

def fit_normal(traces):
    pool=defaultdict(list)
    for tr in traces:
        for row in tr:
            for i,d in enumerate(row['feet']):
                pool[d['key']].append(d)
                pool[str(i)].append(d)
    def estimate(items):
        values=[]
        for field,floor in [('force',.01),('extension',.15)]:
            a=[v[field]for v in items];mid=median(a)
            values.extend([mid,max(floor,1.4826*median(abs(t-mid)for t in a))])
        return values
    return {k:estimate(g)for k,g in pool.items()if len(g)>=4}

def instantaneous(feet,model):
    vals=[]
    for i,x in enumerate(feet):
        mu,sd,dx,dscale=model.get(x['key'],model[str(i)])
        vals.append(min((x['force']-mu)/sd,(x['extension']-dx)/dscale))
    return vals

def alarm(trace,model,threshold=2.5):
    prev=None
    for pkt in trace:
        y=instantaneous(pkt['feet'],model)
        if prev is not None and any(min(a,b)>threshold for a,b in zip(y,prev)):
            return dict(tick=pkt['tick'],source=pkt['source'])
        prev=y
    return None
