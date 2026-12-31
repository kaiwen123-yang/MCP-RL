"""Read only. Check the first four R9 mirror entries, or print all after completion."""
from p14 import r9 as p
from p14.common import *
import csv,io,argparse,numpy as np
from p14.r9_forecast import REV
w=p.ct.root(REV)
def paired(ids):
 tasks=read(w/p.LABEL/'status.json')['tasks'];rows=[]
 for i in ids:
  states=set();material={};ctrl={}
  for cell in range(4):
     k=p.key(i,cell);assert tasks[k]['stage']=='done'
     data=p.ct.verified(REV,p.LABEL,k);states.add(data['state'])
     for g in data['groups']:
         d=g['mission'];h=g['field'];l=g['layout']
         assert (d['bend'],d['phase'])==((-1 if cell<2 else 1),cell%2)
         assert material.setdefault((l,h),(g['material'],d['frac']))==(g['material'],d['frac'])
         for r in g['rows']:
             assert ctrl.setdefault(cell%2,r['input_sha'])==r['input_sha']
             rows.append(dict(parent=i,cell=cell,bend=d['bend'],phase=d['phase'],layout=l,material=g['material']['name'],dynamics=g['dynamics'],variant=r['variant'],qualified=int(r['qualified']),all_pass=int(r['all_pass']),range_failure=int(r['stop']=='joint_range'),return_limit=int(r['return_limit']),missing=int(r['return_missing']),rl_zero=int(r['rl_zero']),rr_zero=int(r['rr_zero']),ctrl_sha256=r['ctrl_hash']))
  assert len(states)==1 and ctrl[0]!=ctrl[1]
 assert len(rows)==160*len(ids)
 return rows

def clock_pairs(ids):
 data=[]
 for i in ids:
  arr={}
  for cell in range(4):
   k=p.key(i,cell);d=p.ct.verified(REV,p.LABEL,k)
   for idx in (0,5,10,15):
    g=d['groups'][idx];r=next(x for x in g['rows']if x['variant']=='rule')
    assert g['layout']=='bare'
    f=w/k/f'field-{idx}'/(r['saved_as']+'.npz')
    assert sha(f)==r['trajectory_sha256']
    with np.load(f)as z:arr[cell,idx]=(z['command'],z['loads'])
  for cell in range(4):
   for j in (0,5,10,15):
    a,l=arr[cell,0 if j!=15 else 15];b,r=arr[3-cell,j]
    n=min(len(a),len(b))
    bm=b[:n].reshape(n,4,3)[:,[1,0,3,2],:].copy();bm[:,:,0]*=-1
    dif=np.max(abs(a[:n]-bm.reshape(n,12)),1);load=np.max(abs(l[:n]-r[:n,[1,0,3,2]]),1)
    first=lambda t: int(np.argmax(dif>t))*2 if (dif>t).any() else -1
    data.append(dict(parent=i,cell=cell,mirror_cell=3-cell,common_ticks=int(n),ref='symmetric'if j==15 else 'original',dynamics=p.sim.DYN[j//5],
                     force_0_N=float(load[0]),command_0_rad=float(dif[0]),command_2ms_rad=float(dif[1]),command_4ms_rad=float(dif[2]),
                     first_over_1mrad_ms=first(.001),first_over_10mrad_ms=first(.01)))

 return data

def work():
 check(sys.flags.optimize==0,"run without -O for identity checks")
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--all',action='store_true',help='require every registered mirror job to be accepted')
 args=parser.parse_args()
 ids=list(p.sim.BLOCKS['mirror']);ids=ids if args.all else ids[:4]
 for name,records in [('mirror-first4.csv',paired(ids)),('mirror-clock.csv',clock_pairs(ids))]:
    if args.all:
        print(json.dumps(dict(kind=name.split('.')[0].removesuffix('-first4'),parents=ids,records=records)))
        continue
    target=ROOT/'docs/research/20261231-r9'/name
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(records)
    check(buf.getvalue()==target.read_text(),'changed evidence '+name)
    print('verified',name,len(records),'rows',sha(target))
if __name__=='__main__':work()
