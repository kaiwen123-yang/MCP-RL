"""Build the local single-file evidence reader from signed traces and summary tables."""
from pathlib import Path
import csv,json,base64,hashlib
from .common import *
from . import w2,j2,walk_video,contact_status as status
from .motion_export import OUT,SOURCES
import numpy as np
from scipy.spatial.transform import Rotation

DOC=ROOT/'docs/research/20261227-motion'
OLD=OUT.parent/'contact-20261226'
D=ROOT/'work/study28'
GH='https://github.com/kaiwen123-yang/MCP-RL'


def csvread(f):
    with f.open(encoding='utf-8')as s:return list(csv.DictReader(s))


def encode(v,scale=1.):
    x=np.rint(np.array(v,dtype=float)*scale)
    check(abs(x).max()<32766,'signal bounds')
    return base64.b64encode(x.astype('<i2').tobytes()).decode('ascii')


def track(i,surface,arm):
    data=walk_video.track(i,surface,arm)
    r=data['row']
    f=walk_video.SRC/data['job']/(r['key']+'.npz')
    with np.load(f)as z:
        p=z['state']
        forces=z['loads'];seen=z['estimate'][:,4:8];h=z['history'];e=z['events']
        air=(e[:,3:7]!=0)
        angle=Rotation.from_quat(p[:,[4,5,6,3]]).as_euler('xyz',degrees=True)
        bits=(air.astype('i4')@[1,2,4,8])+(h[:,2].astype('i4')<<4)
        bits+=32*(h[:,6]>.5)+64*(h[:,7]>.5)+128*(h[:,8]>.5)+256*(h[:,9]>.5)+512*(h[:,10]>.5)
        lifts=[[int(a[0]),int(a[1]),round(float(a[2]),4),round(float(a[3]),4),int(a[7])]for a in z['lifts']]
        pose=np.column_stack([p[:,19]*1000,p[:,2]*1000,angle[:,:2]*100,z['ref'][:len(p),0]*1000])
    check(sum(1-a[-1] for a in lifts)==r['unverified_lifts'],'release')
    return dict(name=arm,surface=surface,job=data['job'],asset=data['asset'][0],frames=len(forces),
        loads=encode(forces.flatten(),10),estimated=encode(seen.flatten(),10),phase=encode(bits),lifts=lifts,
        slip=encode(data['slip'],10000),pose=encode(pose.flatten()),qualified=r['qualified'],completed=r['completed'],
        stop=r['stop'],rmse=r['rmse'],work=r['work_J'],distance=r['progress_m'],hash=r['ctrl_hash'])


def pack():
    cases=[]
    for i,a,b,when in [(16277,'t4w','t4w',1994),(16277,'t1w','t1w',2168),
                      (16294,'t1d','t1w',3499),(16279,'plain','plain',2589)]:
        cases.append(dict(id=i,at=when,clip=f'{i}-{a}-{b}.mp4',
            tracks=[track(i,a,'both' if a==b else 'period'),track(i,b,'period')]))
    obj={}
    obj['guide']=[]
    obj['guard']=read(OUT/'u5/early/guard.json')
    signed=csvread(OUT/'u5/early/trajectories.csv')
    for r in csvread(OUT/'u5/early/screen.csv'):
        seq=[v for v in signed if all(r[k]==v[k]for k in ['parent','profile','pre'])]
        check([i['assigned_post']for i in seq]==list('012345'),'U5 order')
        obj['guide'].append(dict(id=r['parent'],surface=r['profile'],pre=r['pre'],allowed=json.loads(r['allowed']),
          entries=[[i['qualified']=='True',float(i['rmse']),float(i['slip_m']),int(i['unverified_lifts']),
           i['body']or i['stop']] for i in seq]))
    check(len(obj['guide'])==36,'prefix menus')
    obj['u5films']=read(OUT/'u5/early/video-links.json')if (OUT/'u5/early/video-links.json').is_file()else []
    obj['cases']=cases
    obj['assets']={r['name']:r['browser_download_url'] for r in read(OUT/'walk-videos.json')['assets']}
    obj['rows']=[]
    for r in csvread(OLD/'w2-rows.csv'):
        obj['rows'].append([int(r['parent']),float(r['speed']),r['layout'],r['mission'],r['profile'],r['variant'],
            int(r['qualified']=='True'),int(r['completed']=='True'),int(r['unverified_lifts']),
            round(float(r['slip_m']),6),round(float(r['progress_m']),6),round(float(r['rmse']),6),
            round(float(r['work_J']),1),int(r['max_wait_ms']),r['stop']])
    obj['bands']=csvread(OUT/'gait/bands.csv')
    obj['release']=[[r['tag'],r['created'][:10],int(r['uploaded']),int(r['starter']),int(r['bytes']),r['commit']]
           for r in csvread(DOC/'releases.csv')]
    obj['movies']=[[r['tag'],r['name'],int(r['bytes']),r['sha256'],r['id']]for r in csvread(DOC/'video-assets.csv')]
    check(len(obj['movies'])==1599 and len({q[0]for q in obj['movies']})==52,'release inventory')
    obj['w63']=[[r['parent'],r['arm'],r['reason'],float(r['home_error_m']),int(r['frames']),r['last_physical_s'],
       r['last_pts_s'],r['release_asset_ids']] for r in csvread(OUT/'history/w63-p2-paths.csv')]
    check(len(obj['w63'])==64 and sum(q[4]for q in obj['w63'])==56140,'W63 query and support')
    obj['plans']=[[r['path'],r['title']]for r in csvread(DOC/'plans.csv')]
    obj['replay']=[[r['lane'],r['study'],r['parent'],r['original_key'],r['material'],r['cause'],r['body'],
      round(1000*float(r['depth']),2),round(float(r['time']),4),r['job']]for r in csvread(OUT/'d4/terminal.csv')]
    obj['proof']=read(DOC/'coverage.json')
    obj['margin']=csvread(OUT/'c6/margins-8.csv')
    check(len(obj['margin'])==192 and all(r['legal']=='True'and r['nominal']=='True'for r in obj['margin']),'rule measurements')
    obj['external']=external_measurements()
    obj['stamp']=now()
    status.REVS.update(SOURCES)
    obj['opening']=[r for r in csvread(OUT/'opening/counts.csv')if r['split']=='all'or r['split'].startswith('speed=')]
    obj['e4']=csvread(OUT/'e4/comparison.csv')
    check(len(obj['e4'])==70,'observer grid')
    obj['lanes']=[]
    for lane,rev in SOURCES.items():
        a=status.status(lane)
        obj['lanes'].append(dict(lane=lane.upper(),source=rev,done=a['counts'].get('done',0),
             jobs=a['total'],signed=a['registered_release_jobs'],physical=a['physical'],registered=a['positions'],
             skipped=a['counts'].get('not_selected',0),issues=len(a['issues'])+len(a['holds']),
             upload=len(a['upload_issues']),backlog=a['backlog_MiB'],running=a['counts'].get('running',0),
             queued=a['counts'].get('waiting',0),error=a['counts'].get('error',0),blocked=a['counts'].get('blocked',0),
             stamp=a['snapshot'],phase=a['phase'],verified=(OUT/'receipts'/(lane+'.json')).is_file()))
    obj['result']=read(OUT/'reader.json') if (OUT/'reader.json').exists() else []
    return obj


def external_measurements():
    # Include only derived window speeds and candidate counts. Preserve the original epoch of missing windows.
    def load(path):
        values=csvread(path)
        return {(int(r['trial']),int(r['ticks']),int(r['start_tick'])):r for r in values}
    root=OUT/'k6'
    metrics=csvread(root/'trials.csv')
    rows=load(root/'windows.csv')
    methods=['right','balance','force_only','highpass','center_knee','center_pressure','center_gait','leg_right','zero']
    preferred='force_only'
    if (OUT/'k7/trials.csv').is_file():
        extra=load(OUT/'k7/windows.csv')
        check(rows.keys()==extra.keys(),'same reference')
        for key,v in extra.items():rows[key].update(v)
        metrics+=csvread(OUT/'k7/trials.csv')
        methods+=['force_pair','force_dwell','force_all','force_center','force_dwell_center','right_pair']
        preferred='force_pair'
    recorded={}
    for item in metrics:
        if item['case']!='as_recorded'or int(item['phase_ns'])!=0 or item['method']not in methods:continue
        duration=int(item['ticks']);i=int(item['trial']);n=int(item['candidates'])
        case=str(i)+'-'+str(duration)
        q=recorded.setdefault(case,dict(n=n,valid=int(item['valid']),gait=item['gait'],terrain=item['terrain'],rmse={}))
        check(n==q['n'] and q['valid']==int(item['valid']),'same window counts')
        q['rmse'][item['method']]=float(item['rmse'])if item['rmse']else None
    check(len(recorded)==18,'nine logs')
    for label,o in recorded.items():
        i,duration=map(int,label.split('-'))
        columns=['marker_mps',*methods]
        values=np.full((o['n'],len(columns)),-1,dtype='<i4')
        for idx in range(o['n']):
            key=i,duration,500+idx*duration
            if key in rows:
                v=np.array([float(rows[key][name])for name in columns])
                check(np.all(np.isfinite(v))and min(v)>=0. and max(v)<20000.,'speed scale')
                values[idx]=np.rint(v*1.e5)
        active=values[:,0]>=0
        check(active.sum()==o['valid']and set(o['rmse'])==set(methods),'all visible windows')
        if not active.any():
            check(i==7 and duration==1000 and not any(o['rmse'].values()),'all missing')
        else:
            error=values[active,1:].astype('f8')-values[active,:1]
            scores=np.sqrt(np.mean(error**2,axis=0))*.00001
            check(np.max(abs(scores-np.asarray([o['rmse'][name]for name in methods])))<=1.01e-5,'reader scores')
        o['data']=base64.b64encode(values.tobytes()).decode('ascii')
    return dict(fields=methods,recorded=recorded,preferred=preferred)


def build():
    boot=(ROOT/'scripts/p14/report-template.html').read_text()
    check(boot.count('@@DATA@@')==1,'template')
    check(boot.count('@@W63@@')==1,'history chart')
    chart=(OUT/'history/w63-returns.svg').read_text().replace('width="1040" height="528"','style="width:100%;height:auto;display:block"')
    boot=boot.replace('@@W63@@',chart)
    obj=pack()
    js=json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    dst=DOC/'report-zh.html'
    dst.write_text(boot.replace('@@DATA@@',js))
    print(dst.stat().st_size,sha(dst),obj['stamp'])


if __name__=='__main__':build()
