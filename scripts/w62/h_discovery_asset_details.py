"""Index independently accepted release asset details for read-only H batch discovery."""
import json
import os
from pathlib import Path


BASE = Path('/root/autodl-tmp')
WORK = BASE/'MCP-RL-w62/work/w62'
CACHE = WORK/'production/h-discovery-asset-details'
REL = Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')


def main():
    catalog = json.loads((WORK/'release-volumes/inventory.json').read_bytes())
    accepted = {r['id']:r for r in catalog['assets'].values() if r['state']=='uploaded'}
    CACHE.mkdir(exist_ok=True)
    added = 0
    for branch in ('learning','control','value','motion','f-mixed'):
        root=BASE/('MCP-RL-w62-'+branch)
        for path in (root/REL).glob('**/delivery/*.json'):
            doc=json.loads(path.read_bytes())
            if doc.get('status')!='verified':
                continue
            for item in doc.get('assets',[]):
                identity=item.get('asset_id')
                row=accepted.get(identity)
                if row is None or not item.get('verified_unix_s'):
                    continue
                detail={'id':identity,'state':'uploaded','size':item['size'],'name':item['name'],
                        'digest':item['digest'],'browser_download_url':item['url']}
                if any(row[key]!=value for key,value in detail.items()):
                    continue
                target=CACHE/(str(identity)+'.json')
                if target.exists():
                    continue
                detail['h_discovery_source']='prior_individual_github_receipt'
                detail['owner_receipt']=str(path.relative_to(root))
                tmp=target.with_suffix('.tmp-'+str(os.getpid()))
                tmp.write_text(json.dumps(detail,separators=(',',':'))+'\n')
                tmp.replace(target)
                added+=1
    print('New independently accepted H discovery detail records:',added)


if __name__=='__main__':
    main()
