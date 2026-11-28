"""Test the exact physics backend on one complete native E30 before pinning a new frozen head."""
import json,os,sys,time,subprocess,zipfile,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'scripts/w61'),str(ROOT/'scripts/w61/learning'),str(ROOT/'scripts'),str(ROOT/'src')]
import entry
W=ROOT/'work/w61/learning/execution-speed-v2'
RUN=ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01'
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2'
BASE=ROOT/'work/w61/learning/cpu-exact-v1'
GOLD='w61-e-cpu-exact-v1-native-a-e30';ID='w61-e-execution-speed-v2-native-a-e30'
LEASE=ROOT.parent/'MCP-RL-w61-joint/scripts/w61/lease.py'
def read(p):return json.loads(p.read_bytes())
def save(p,obj):
    tmp=p.with_name(p.name+'.pending');p.parent.mkdir(exist_ok=True,parents=True);tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def physical():
    import evaluation_physics as frozen
    native=frozen.native;native.RUN=W/'native-root'
    path=native.RUN/'ppo-s6001/policy-000.pt';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.symlink_to(RUN/'ppo-s6001/policy-000.pt')
    native.DATA=W/'native-originals';native.LEDGER=W/'native-ledger';native.ident=lambda *args:ID
    frozen.INTENTS=W/'native-diagnostic-render-intent'
    m=read(W/'build/identity.json')
    entry.install(dict(name='W61 exact parallel columns and shared support inversion',binary=m['binary'],sha256=m['sha256'],
                       registered_build=str(W/'build/identity.json'),source_wrapper_sha256=entry.sha(HERE/'entry.py'),base_collector_sha256=entry.sha(entry.SOURCE)))
    old=native.case_identity
    def identity(*args,**kwargs):
        data,_=old(*args,**kwargs)
        data.update(w61_material_execution=dict(implementation='W61 exact parallel columns and shared support inversion',
            binary_sha256=m['sha256'],physics_sha256=m['physics_sha256']))
        return data,native.stable_digest(data)
    native.case_identity=identity
    r=frozen.physical_native('PPO',6001,0,'A','E30','nominal')
    print(r['stage_status'],r['physical_s'],flush=True)
def grade():
    a=BASE/'native-originals'/GOLD;b=W/'native-originals'/ID
    first=read(BASE/'native-ledger/ppo-s6001'/(GOLD+'.json'));last=read(W/'native-ledger/ppo-s6001'/(ID+'.json'))
    def names(p):return {'trajectory.npz','material-final.npz'}|{f.name for pat in ('physical-*.npz','material-[0-9]*.npz') for f in p.glob(pat)}
    na=names(a);nb=names(b);differences={name:['missing_or_extra'] for name in na^nb};count=0
    for name in sorted(na&nb):
        with zipfile.ZipFile(a/name) as l,zipfile.ZipFile(b/name) as r:
            ignore={'planner_s.npy','feedback_s.npy','sync_s.npy'} if name=='trajectory.npz' else set()
            keys=(set(l.namelist())|set(r.namelist()))-ignore
            for k in keys:
                count+=1
                if k not in l.namelist() or k not in r.namelist():differences.setdefault(name,[]).append(k);continue
                with l.open(k) as lf,r.open(k) as rf:
                    if hashlib.file_digest(lf,'sha256').digest()!=hashlib.file_digest(rf,'sha256').digest():differences.setdefault(name,[]).append(k)
    events=entry.sha(a/'material-events.jsonl')==entry.sha(b/'material-events.jsonl')
    speed=first['wall_s']/last['wall_s']
    result=dict(original=GOLD,diagnostic=ID,v1_wall_s=first['wall_s'],v2_wall_s=last['wall_s'],wall_speedup=speed,
        scalar_arrays=count,scientific_differences=differences,material_events_byte_identical=events,
        both_pass=first['stage_status']==last['stage_status']=='passed',physical_s=[first['simulation_s'],last['simulation_s']],
        whole_reference='Previously published complete v1 A/E30; all scientific array members, retained material events, identical terminal time and status.')
    result['production_eligible']=not differences and events and result['both_pass'] and first['simulation_s']==last['simulation_s'] and speed>1.025
    save(OUT/'native.json',result);print(result,flush=True)
def watch():
    file=OUT/'v2-historical-parity.json'
    while not file.exists():
        if (OUT/'full.json').exists():return
        time.sleep(5)
    if not read(file)['exact']:return
    env=dict(os.environ,W61_EXACT_ROOT=str(ROOT),W61_EXACT_BUILD=str(W/'build/identity.json'),W61_COLUMN_WORKERS='3',OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='1000')
    cmd=[sys.executable,str(LEASE),'--runtime',str(ROOT),'--job',ID,'--slots','1','--cores','3','--ram-gib','3','--gpu-mib','800',
        '--scratch-gib','1.5','--',sys.executable,'-u',str(Path(__file__).resolve()),'physical']
    subprocess.run(cmd,check=True,env=env);grade()
if __name__=='__main__':
    (physical if sys.argv[1:]==['physical'] else grade if sys.argv[1:]==['grade'] else watch)()
