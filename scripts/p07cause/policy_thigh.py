"""Shift the two front thigh angular measurements together, keeping other inputs frozen."""
from policy_compare import *
def run():
    nowrite()
    nets=[model(s)[0]for s in SEEDS]
    rows=[]
    for panel in PANELS:
        logs=[dict(np.load(OUT/f'in-{s}-{panel}.npz'))for s in SEEDS]
        sub=list(cases(logs,'fall',panel))
        for offset in (20,80):
            xx=[];bb=[]
            for r in sub:
                j=r['si'];w=r['wi'];a=r['origin']+offset
                assert a+19 <=logs[j]['first'][w]
                xx.append(logs[j]['obs'][a:a+20,w]);bb.append(logs[j]['bias'][a:a+20,w])
            x=np.asarray(xx);b=np.asarray(bb);neutral=logs[0]['q0'][0,7:]
            joint=[1,4]
            for shift in (.01,.02,.04):
                xp=x.copy();xp[...,joint]+=shift
                signals=[]
                for m in nets:
                    u=target(forward(m,x),neutral,b)
                    v=target(forward(m,xp),neutral,b)
                    xv=foot(v)[0];xu=foot(u)[0]
                    current=x[...,:12]+neutral
                    thigh_delta=avg(mean2((v-u)[...,joint]))
                    uth=u.copy();uth[...,joint]=v[...,joint]
                    ucf=u.copy();ucf[...,[2,5]]=v[...,[2,5]]
                    xth=foot(uth)[0];xcf=foot(ucf)[0]
                    thigh_dx=avg(mean2((.5*((xth-xu)+(xv-xcf)))[...,:2]))
                    calf_dx=avg(mean2((.5*((xcf-xu)+(xv-xth)))[...,:2]))
                    assert abs(thigh_dx+calf_dx-avg(mean2((xv-xu)[...,:2]))).max()<1e-4
                    signals.append(np.stack([thigh_dx,calf_dx,thigh_delta,avg(mean2((v-u)[...,[2,5]])),avg(mean2((xv-xu)[...,:2])),
                        avg(mean2(u[...,joint])),avg(mean2(xu[...,:2])),avg(mean2(current[...,joint])),
                        avg(mean2(foot(current)[0][...,:2])),avg(mean2((foot(xp[...,:12]+neutral)[0]-foot(current)[0])[...,:2]))],axis=1))
                signals=np.array(signals)
                for i,r in enumerate(sub):
                    f=signals[r['si'],i]
                    ok=np.median(signals[r['passes'],i],axis=0)
                    record=dict(id=r['id'],seed=r['seed'],world=r['world'],start_ms=offset*20,shift_rad=shift)
                    for label,t in [('F',f),('S',ok),('D',f-ok)]:
                        for k,z in zip(['thigh_dx_mm','calf_dx_mm','thigh_rad','calf_rad','foot_x_mm','base_target_thigh_rad','base_target_x_mm','joint_rad','actual_x_mm','input_dx_mm'],t):
                            record[k+'_'+label]=round(float(z),8)
                    for j,s in enumerate(SEEDS):
                        record[f'thigh_rad_{s}']=round(float(signals[j,i,2]),8)
                        record[f'foot_x_mm_{s}']=round(float(signals[j,i,4]),8)
                    rows.append(record)
    assert len(rows)==2*3*367
    writecsv('thigh.csv',rows)
    for offset in (400,1600):
        for shift in (.01,.02,.04):
            g=[r for r in rows if r['start_ms']==offset and r['shift_rad']==shift]
            for k in ['thigh_dx_mm','calf_dx_mm','thigh_rad','foot_x_mm','calf_rad','input_dx_mm']:
                if shift!=.02 and k not in ('thigh_rad','foot_x_mm'):continue
                print(offset,shift,k,*[(round(float(np.median([r[k+'_'+t]for r in g])),6),sum(r[k+'_'+t]>0 for r in g))for t in ('F','S','D')])
                if shift==.02:
                    print([(s,round(float(np.median([r[k+'_F'] for r in g if r['seed']==s])),6),round(float(np.median([r[k+'_S'] for r in g if r['seed']==s])),6))for s in (7911,7913,7914)])
if __name__=='__main__':run()
