"""Read-only status. Run on D57 in the development checkout after sourcing scripts/p14/env.sh."""
from . import contact_status as cs
from .motion_export import SOURCES
from .common import *
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lanes',nargs='*')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    cs.REVS.update(SOURCES)
    cs.REVS['o8']='1a568d9038743bb0eb9e9a1d900f8479b45c6a65'
    cs.REVS['p8']='0cfa62ba21ffda2b547d4a022cb415715027df6b'
    cs.REVS['q8']='c803d63af28f8fe42d49ddb6e37f6b0d8cec0cdd'
    cs.REVS['r9']='c22acddabdc78aec2a058d6027679e743298bca4'
    if 't9' in (x.lower() for x in args.lanes):
        paths=list(BASE.glob('MCP-RL-p04-*/work/p04/P14T9/boundary.json'))
        check(len(paths)==1,'T9 needs one frozen owner')
        cs.REVS['t9']=read(paths[0])['source']
    chosen=args.lanes or list(SOURCES)
    if 'j8' in (x.lower() for x in chosen):
        found=list(BASE.glob('MCP-RL-p04-*/work/p04/P14J8/boundary.json'))
        check(len(found)==1,'J8 needs one frozen boundary')
        cs.REVS['j8']=read(found[0])['source']
    rows=[]
    for lane in chosen:
        try:
            a=cs.status(lane.lower())
            r=BASE/('MCP-RL-p04-'+a['source'][:12])/'work/p04'/a['lane']
            col=read(r/'collection.json') if (r/'collection.json').exists()else {}
            a['peak_observed_workers']=col.get('high_water')
            a['phase_note']='waiting for upstream or resources' if len(a['counts'])==1 and a['counts'].get('new')else ''
            if lane.lower() in ('r9','t9'):
                from .r9_progress import inspect
                if lane.lower()=='t9':
                    from . import t9
                    from p09.reward import scoped
                    inspect=scoped(inspect,r9=t9)
                info=inspect(r,a['source'])
                a['admission']=info
                a['phase_note']=info['activity']
                if info['admission_limits'] and info['activity'] not in ('complete','settling'):
                    a['phase_note']+=' ['+','.join(info['admission_limits'])+']'
            if (a['phase']=='complete' and not a['issues'] and not a['upload_issues'] and
                a['counts'].get('done',0)==a['registered_release_jobs'] and
                a['counts'].get('done',0)+a['counts'].get('not_selected',0)==a['total'] and
                (r/'complete.json').exists()):a['ready_for_review']=True
            rows.append(a)
        except Exception as err:
            rows.append(dict(lane=lane,error=str(err)[:350]))
    if args.json:
        print(json.dumps(rows,ensure_ascii=False,indent=1))
        return
    for a in rows:
        if 'error' in a:
            print(a['lane'],'inspect',a['error'])
            continue
        c=a['counts']
        print(a['lane'],a['snapshot'],a['phase_note']or a['phase'],
              'done',c.get('done',0),'/',a['total'],'actual',a['physical'],'/ ceiling',a['positions'],
              'signed',a['registered_release_jobs'],'running',c.get('running',0),'queued',c.get('waiting',0),
              'skipped',c.get('not_selected',0),'MiB',a['backlog_MiB'])
        if 'admission' in a:
            d=a['admission']
            print('  free GiB',d['free_GiB'],'floor',d['minimum_GiB'],'gap',d['shortfall_GiB'],
                  'last finish',d['last_finish'],'new with explicit dependencies done',d['new_with_explicit_dependencies_done'])
        for k in ('issues','upload_issues','holds'):
            if a[k]:print(' ',k,a[k])
        if a['ready_for_review']:print(' ',a['release'])


if __name__=='__main__':main()
