"""Publish measured speed work from D57; recoverables reuse their verified immutable source bytes."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
from column_build import ROOT,HERE,W,digest
from register import E,read,save
sys.path[:0]=[str(ROOT/'scripts/w61/learning'),str(ROOT/'scripts/w61'),str(ROOT/'scripts')]
from publish_learning import setup,publisher,DELIVERY

def commit(paths,title):
    rel=[str(p.relative_to(ROOT)) for p in paths if p.is_file()]
    if not rel:return
    subprocess.run(['git','add','--sparse','--',*rel],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet','--',*rel],cwd=ROOT).returncode:
        subprocess.run(['git','commit','--only','-qm',title,'--',*rel],cwd=ROOT,check=True)

def delivery(label,files):
    final=E/('release-'+label+'.json')
    if final.is_file():return
    ident='w61-e-execution-speed-v2-'+label
    setup();publisher.publish(ident,files)
    source=DELIVERY/(ident+'.json');receipt=read(source)
    if receipt['status']!='verified':raise ValueError(ident)
    save(final,dict(id=ident,status='verified',assets=receipt['assets'],original_receipt=str(source),verified_unix=time.time()))
    commit([source,final,*E.glob('*.json'),*(E/'vector').glob('*.json')],'Deliver checked W61 acceleration '+label+' originals')
    print(label,'verified',[(a['name'],a['size']) for a in receipt['assets']],flush=True)

def objects(label,roots,reference=None):
    if (E/('release-'+label+'.json')).is_file():return []
    entries={};objs={}
    for prefix,root in roots:
        if not root.exists():continue
        for f in sorted(root.rglob('*')):
            if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts:continue
            rel=f.relative_to(root);key=str(Path(prefix)/rel);h=digest(f)
            data=dict(sha256=h,bytes=f.stat().st_size)
            if reference is not None and prefix=='episode':
                original=reference[0]/rel
                if original.is_file() and original.stat().st_size==f.stat().st_size and digest(original)==h:
                    entries[key]=dict(data,verified_source=reference[1],reference_index='original-index.json',reference_key=rel.as_posix())
                    continue
            data['object']='objects/'+h;entries[key]=data;objs.setdefault(h,f)
    index=W/(label+'-objects.json');save(index,dict(files=entries))
    return [('original-index.json',index),*[(f'objects/{h}',f) for h,f in objs.items()]]

def prior_native_lookup(label):
    if (E/('release-'+label+'-lookup.json')).exists():return
    report=W/(label+'-objects.json')
    if not report.is_file():return
    base=ROOT/'work/w61/learning/cpu-exact-v1/native-original-map.json'
    previous=read(base);mapping={}
    for key,item in read(report)['files'].items():
        if 'verified_source' not in item:continue
        rel=key.removeprefix('episode/')
        prior=previous['files'][rel]
        if prior['sha256']!=item['sha256'] or prior['size']!=item['bytes']:raise ValueError('Prior native content identity differs')
        mapping[key]=dict(lookup=rel,sha256=prior['sha256'],size=prior['size'],
                          **{k:v for k,v in prior.items() if k in ('member','original_bundle_member')})
    index=E/(label+'-prior-native-index.json')
    save(index,dict(source_release_receipt=str(E.parent/'w61-e-cpu-exact-v1/release-native-e30.json'),
                    source_index_member='original-index.json',indices=mapping,prior_index_sha256=digest(base)))
    delivery(label+'-lookup',[('resolved-native-keys.json',index),('verified-prior-original-index.json',base)])


def main():
    selection=read(E/'media-selection.json')
    files=[('media-selection.json',E/'media-selection.json'),('same-frames.json',E/'video-same-input.json'),('full-quality-by-size.json',E/'video-cq-results.json'),
           ('complete-offslot-replay.json',E/'production-media-proof.json'),('separate-graphics-contexts.json',W/'video-isolated.json'),
           ('source/media.py',HERE/'media.py'),('source/production.py',ROOT/'scripts/w61/evaluation_media.py')]
    for k,v in selection['kinds'].items():
        if v['selected']!='h264_nvenc':continue
        p=W/'video-isolated'/k/f"chosen-cq{v['cq']}"
        measured=read(p/'measurement.json')
        files.extend([(k+'/selected-complete.mp4',Path(measured['movie'])),(k+'/selected-clock.json',p/'measurement.json'),
                      (k+'/original-complete.mp4',Path(read(W/'video-isolated'/k/'old/measurement.json')['movie']))])
    delivery('media',files)
    inputs=[(f.name,f) for f in sorted(HERE.iterdir()) if f.is_file() and f.suffix in ('.hh','.py')]
    inputs.extend([(k,W/k) for k in ['build/identity.json','build/exact-material-v2.so','world-column-A.npz','world-column-B.npz','v1-live-stacks.json','core-comparison.json','direct-cuda.json','direct-cuda-v2.json','history/core-comparison.json','history/build/exact-history.so','vector/identity.json','vector/physics.py','vector/entry.py']])
    inputs.append(('protocol.json',ROOT/'experiments/terrain_memory/w61/learning/execution-speed-v2.json'))
    delivery('runtime',inputs)
    delivery('parallel-pair',[('result.json',E/'full.json'),*objects('parallel-pair',[('pair',W/'full')])])
    baseline=ROOT/'work/w61/learning/cpu-exact-v1/native-originals/w61-e-cpu-exact-v1-native-a-e30'
    base_receipt=E.parent/'w61-e-cpu-exact-v1/release-native-e30.json'
    if read(base_receipt)['status']!='verified':raise ValueError('Original native E30 not verified')
    def native_dirs(w,id):return [('episode',w/'native-originals'/id),('ledger',w/'native-ledger')]
    delivery('parallel-native',[('result.json',E/'native.json'),('reused-source.json',base_receipt),
        *objects('parallel-native',native_dirs(W,'w61-e-execution-speed-v2-native-a-e30'),(baseline,str(base_receipt)))])
    prior_native_lookup('parallel-native')
    while not (E/'vector/full.json').exists():time.sleep(10)
    delivery('vector-pair',[('result.json',E/'vector/full.json'),*objects('vector-pair',[('pair',W/'vector-full')])])
    if read(E/'vector/full.json').get('production_eligible'):
        while not (E/'vector/native.json').exists():time.sleep(10)
        delivery('vector-native',[('result.json',E/'vector/native.json'),('reused-source.json',base_receipt),
            *objects('vector-native',native_dirs(W/'vector-run','w61-e-vector-physics-native-a-e30'),(baseline,str(base_receipt)))])
        prior_native_lookup('vector-native')
    commit([E/'selected-physics.json',*(E/'vector').glob('*.json')],'Record final W61 speed selections and original references')
if __name__=='__main__':main()
