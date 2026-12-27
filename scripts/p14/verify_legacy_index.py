"""Cross-check the historical map locally. No network or extraction, no server state needed."""
from collections import Counter
import csv,hashlib,subprocess
from pathlib import Path
from .recover_legacy import require,STORE,ROOT,source


def rows(f):
    with (STORE/f).open(encoding='utf-8',newline='')as h:return list(csv.DictReader(h))


def verify():
    records=rows('locations.csv')
    saved={q['sha256']:q for q in rows('recovery.csv')}
    used=set()
    require(len(records)==2863 and len(saved)==55,'record counts')
    seen=set();blobs=set();checked=0
    for r in records:
        k=(r['scope'],r['location'],r['path'])
        require(k not in seen,'repeated record')
        seen.add(k)
        if r['method']=='link-or-nonfile':
            require(not r['bytes'] and not r['sha256'],'link')
            continue
        require(len(r['sha256'])==64 and len(r['blob'])==40,'digest format')
        if r['scope']=='prior-object':blobs.add(r['blob'])
        if r['method']=='git':
            if r['blob'] in used:continue
            used.add(r['blob'])
            data=source(r['blob'])
            require(hashlib.sha256(data).hexdigest()==r['sha256']and len(data)==int(r['bytes']),'git')
            checked+=1
        elif r['method']=='delta':
            ref=saved[r['sha256']]
            require((r['location'],r['path'],r['bytes'])==(ref['location'],ref['path'],ref['bytes']),'delta')
        elif r['method']in ('asset-digest','range-sha256','w41-member'):
            require(int(r['asset_id'])>0 and r['asset_name']and len(r['archive_sha256'])==64 and r['tag'],'asset')
            if r['method']=='asset-digest':require(r['sha256']==r['archive_sha256'],'asset digest')
            else:require(r['member'],'member')
            if r['method']=='range-sha256':
                require(0<=int(r['lo'])<int(r['hi']),'range')
        else:raise ValueError('unexpected method')
    changed=rows('commits.csv')
    require(len(changed)==567 and len({q['commit']for q in changed})==7,'changes')
    require(blobs=={q['after_blob']for q in changed if q['in_prior_inventory']=='True'},'subset')
    more=[r for r in {q['after_blob']for q in changed}-blobs]
    data=subprocess.check_output(['git','-C',str(ROOT),'cat-file','--batch-check=%(objecttype)'],
                                 input=('\n'.join(more)+'\n').encode())
    require(len(more)==238 and data.splitlines()==[b'blob']*238,'non-inventory objects')
    require({q['sha256']for q in records if q['method']=='delta'}==set(saved),'missing delta')
    print('Index, local Git, and delta cross-references only. No new asset downloads.')
    print(len(records),'entries',checked,'distinct Git blobs',len(changed),'prior path changes')
    for kind in ('working-tree','prior-object'):
        print(kind,dict(Counter(r['method']for r in records if r['scope']==kind)))


if __name__=='__main__':verify()
