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
    from official_release_metadata import get
    headers={'If-None-Match':prior['etag']} if prior.get('etag') else {}
    reply=get(endpoint+'&page='+str(page),headers)
    links=link_pages(reply.headers.get('Link',''))
    if reply.status_code==304:
        return prior['rows'],links,True
    data=reply.json()
    headers={key.lower():value for key,value in reply.headers.items()}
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
    # Each of the two page streams keeps its own TLS connection. Assemble by page
    # number so enumeration and the final membership checks keep their original order.
    def page_stream(numbers):
        return {number:fetch(args[3],folder,number,number<count) for number in numbers}
    if count > 2:
        with ThreadPoolExecutor(max_workers=1) as pool:
            odd=pool.submit(page_stream,range(3,count+1,2))
            numbered=page_stream(range(2,count+1,2))
            numbered.update(odd.result())
        rest=[numbered[number] for number in range(2,count+1)]
    else:
        rest=list(page_stream(range(2,count+1)).values())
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

