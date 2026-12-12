"""Validate P03 manifests against GitHub JSON on D57. No asset body or write path."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import requests
from p03.official_resume import official
from p03.evidence import GH, REPO


def check(v,name):
    if not v:
        raise ValueError(name)


def route():
    proxy,ca=official()
    s=requests.Session()
    s.verify=ca
    s.trust_env=False
    s.proxies={"https":proxy}
    try:
        with s.head("https://api.github.com/",allow_redirects=False,timeout=(5,10)) as r:
            if r.status_code==200:
                return s
    except (requests.ConnectionError,requests.Timeout):
        pass
    s.proxies={}
    s.verify="/etc/ssl/certs/ca-certificates.crt"
    return s


def api(session,key):
    with session.get("https://api.github.com/repos/"+REPO+"/"+key,stream=True,
                     allow_redirects=False,timeout=(12,60)) as response:
        check(response.status_code==200,"GitHub status "+str(response.status_code))
        check("json" in response.headers.get("content-type","").lower(),"expected JSON")
        return response.json()


def validate(local,remote):
    check(remote["state"]==local["state"]=="uploaded","state")
    check(remote["id"]==local["asset_id"] and remote["name"]==local["name"],"asset identity")
    check(remote["size"]==local["size"]>0,"size")
    check(re.fullmatch("sha256:[0-9a-f]{64}",local["digest"]) and remote.get("digest")==local["digest"],"digest")


def verify(rows):
    s=route()
    tok=subprocess.check_output([GH,"auth","token","--hostname","github.com"],
            stderr=subprocess.DEVNULL,text=True).strip()
    s.headers.update({"Authorization":"Bearer "+tok,"Accept":"application/vnd.github+json","Cache-Control":"no-cache"})
    seen=set()
    tags={}
    results=[]
    for row in rows:
        entry={"asset_id":row["asset_id"],"name":row["name"]}
        try:
            tag=row["tag"]
            check(re.fullmatch("[0-9a-f]{40}",row["source"]) and tag=="p03-dev-"+row["source"][:12],"tag")
            rid,aid=row["release_id"],row["asset_id"]
            check(type(rid) is int and type(aid) is int and aid not in seen,"duplicate or invalid id")
            seen.add(aid)
            if tag not in tags:
                rel=api(s,"releases/tags/"+tag)
                check(not rel["draft"] and rel["tag_name"]==tag and rel["id"]==rid,"release")
                src=api(s,"commits/"+tag)["sha"]
                catalog={}
                page=1
                while True:
                    batch=api(s,f"releases/{rid}/assets?per_page=100&page={page}")
                    catalog.update({z["id"]:z for z in batch})
                    if len(batch)<100:break
                    page+=1
                tags[tag]=rid,src,catalog
            observed,src,catalog=tags[tag]
            check(observed==rid and src==row["source"],"release binding")
            validate(row,catalog[aid])
            validate(row,api(s,"releases/assets/"+str(aid)))
            entry["state"]="metadata_digest_verified"
        except Exception as ex:
            entry.update(state="needs_review",error=str(ex)[:100] if type(ex) is ValueError else type(ex).__name__)
        results.append(entry)
    s.close()
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",nargs="+",type=Path)
    args=parser.parse_args()
    check(os.getenv("CODEX_HOOK")=="0" and Path("/root/autodl-tmp").is_dir(),"D57 only")
    rows=[]
    for p in args.manifest:
        d=json.loads(p.read_bytes())
        check(d.get("volumes",len(d["assets"]))==len(d["assets"])>0,"volume count")
        rows.extend(d["assets"])
    statuses=verify(rows)
    bad=[x for x in statuses if x["state"]!="metadata_digest_verified"]
    print(json.dumps(dict(volumes=len(rows),verified=len(rows)-len(bad),issues=bad,downloads=0,uploads=0)))
    if bad:raise SystemExit(1)


if __name__=="__main__":
    main()
