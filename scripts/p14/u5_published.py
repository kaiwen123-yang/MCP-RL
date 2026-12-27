"""Link the five U5 movies to immutable raw control archives for the first three training starts."""
from .common import ROOT,POOL,PUB,read,sha,check
from . import u5_early as u
from .motion_export import OUT,write
from .certify import github,closed,verify_publication,verify_group


def audit():
    dest=OUT/'u5/early'
    films=read(dest/'video-receipts.json')
    record=read(ROOT.parent/('MCP-RL-p04-'+films['commit'][:12])/'work/u5_media/u5-video-evidence.json')
    check(record['source']==u.REV and record['renderer']==films['commit'],'movie source')
    rows=[];assets={}
    for i in u.PREFIX:
        data=u.prior(i)
        job=u.m.panel(i);ticket=POOL/(job+'.json')
        source,files=closed(ticket)
        ids=verify_publication(job,u.REV,sha(ticket))
        check(source==u.REV and len(ids)==1,'source')
        proof=read(PUB/'complete'/ticket.name)['assets'][0]
        m=github('releases/assets/'+str(ids[0]))
        check(m['state']=='uploaded'and m['id']==proof['id']and m['name']==proof['name']
              and m['size']==proof['size'] and m['digest']=='sha256:'+proof['sha256'],'raw')
        verify_group(files,proof)
        total=0
        for h,g in enumerate(data['groups']):
            for r in g['rows']:
                f=u.ROOT5/job/('field-'+str(h))/(r['saved_as']+'.npz')
                check(f in files and sha(f)==r['trajectory_sha256'],'trajectory')
                uses=[q['name']for q in record['clips']for t in q['tracks']if t['job']==job and
                      t['row']['field']==h and t['row']['key']==r['key']]
                rows.append(dict(parent=i,field=h,program=r['key'],source=source,job=job,asset=m['id'],
                       url=m['browser_download_url'],archive_sha256=proof['sha256'],archive_bytes=proof['size'],
                       filename=str(f.relative_to(u.ROOT5/job)),trace_sha256=r['trajectory_sha256'],movies=uses))
                total+=len(uses)
        assets[i]=total
    check(len(rows)==216 and sum(assets.values())==10,'evidence')
    write('u5/early/published-traces.csv',rows)
    print(len(rows),'assigned',assets,'movie sides')


if __name__=='__main__':audit()
