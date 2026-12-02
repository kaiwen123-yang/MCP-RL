"""Fetch a W62 Release asset inventory in ordered pages using the caller's authenticated D57 route."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlsplit

GH = '/usr/local/bin/gh'
WORK = Path('/root/autodl-tmp/MCP-RL-w62/work/w62/release-volumes/page-inventory')
FIELDS = ('id','name','state','size','digest','browser_download_url','updated_at')
PROJECTION = '.[] | {id,name,state,size,digest,browser_download_url,updated_at,uploader:.uploader.login} | @json'


def link_pages(header):
    pages = {}
    for url, relation in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', header):
        values = parse_qs(urlsplit(url).query).get('page',[])
        if values and values[0].isdigit():
            pages[relation] = int(values[0])
    return pages


def fetch(endpoint, folder, page, conditional):
    file = folder/f'page-{page:04d}.json'
    prior = json.loads(file.read_bytes()) if conditional and file.is_file() else {}
    args = [GH,'api','--include','-H','Cache-Control: no-cache']
    if prior.get('etag'):
        args.extend(['-H','If-None-Match: '+prior['etag']])
    result = subprocess.run([*args,endpoint+'&page='+str(page)],capture_output=True)
    raw = result.stdout
    boundary = b'\r\n\r\n' if b'\r\n\r\n' in raw else b'\n\n'
    head, split, body = raw.partition(boundary)
    lines = head.decode('latin1').splitlines()
    status = lines[0].split() if lines else []
    code = int(status[1]) if len(status)>1 and status[1].isdigit() else 0
    headers = {k.lower(): v.strip() for row in lines[1:] if ':' in row for k,v in [row.split(':',1)]}
    links = link_pages(headers.get('link',''))
    if code==304 and prior.get('etag'):
        return prior['rows'], links, True
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace').strip() or 'GitHub page request failed')
    if not split or code!=200:
        raise RuntimeError('unexpected EOF in GitHub page headers')
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise RuntimeError('unexpected EOF in GitHub page body') from exc
    rows = [dict({k:row.get(k) for k in FIELDS}, uploader=(row.get('uploader') or {}).get('login')) for row in data]
    if conditional and headers.get('etag'):
        temporary = file.with_suffix('.writing-'+str(os.getpid()))
        temporary.write_text(json.dumps(dict(etag=headers['etag'],rows=rows),separators=(',',':')))
        temporary.replace(file)
    return rows, links, False


def main(args):
    parsed=re.fullmatch(r'repos/kaiwen123-yang/MCP-RL/releases/([0-9]+)/assets\?per_page=100',args[3])
    if not parsed or args[6]!=PROJECTION:
        os.execv(GH,[GH,*args])
    folder=WORK/parsed.group(1)
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    first, links, _ = fetch(args[3],folder,1,False)
    count=links.get('last',1)
    # A fresh first and last page establish membership and pagination on every scan.
    # Interior rows are reused only on GitHub's own HTTP 304 for that exact page.
    if 'next' in links and count<=1:
        os.execv(GH,[GH,*args])
    with ThreadPoolExecutor(max_workers=int(os.environ.get('W62_GH_PAGE_CONCURRENCY','5'))) as pool:
        reads=[pool.submit(fetch,args[3],folder,page,page<count) for page in range(2,count+1)]
        rest=[job.result() for job in reads]
    pages=[first]+[values for values,_,_ in rest]
    rows=[row for values in pages for row in values]
    ids={row['id'] for row in rows}
    # Asset creation/removal during an enumeration can change the last page.
    if (rest and 'next' in rest[-1][1]) or len(ids)!=len(rows) or any(len(v)!=100 for v in pages[:-1]):
        os.execv(GH,[GH,*args])
    for row in rows:
        print(json.dumps(row,separators=(',',':'),ensure_ascii=False))
    with (WORK/'observations.jsonl').open('a') as log:
        log.write(json.dumps(dict(at=time.time(),release_id=int(parsed.group(1)),pages=count,
                    http_304=sum(int(cached) for _,_,cached in rest),assets=len(rows),wall_s=time.monotonic()-start))+'\n')


if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except RuntimeError as error:
        print(error,file=sys.stderr)
        sys.exit(1)

