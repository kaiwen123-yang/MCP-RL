from transport import *
META=DIR/'metadata'; META.mkdir(exist_ok=True)
def receipt(catalog,api,plan,posted,name,rid):
    check(plan['rid']==rid and posted['name']==name and posted['digest']=='sha256:'+plan['sha256'],'preflight_identity')
    check(catalog['id']==posted['id']==api['id'],'wrong_id')
    for row in (catalog,api):
        check(row['state']=='uploaded' and row['name']==name and row['size']==plan['size'],'bad_asset')
        check(row.get('digest')=='sha256:'+plan['sha256'],'missing_or_different_digest')
def audit_group(src,items,proxy):
    c=Client(proxy)
    tag='p03-dev-'+src[:12]
    check(c.call('commits/'+tag)['sha']==src,'unexpected_source')
    rel=c.call('releases/tags/'+tag)
    check(rel['tag_name']==tag and not rel['draft'],'wrong_release')
    rid=rel['id'];live=c.listing(rid);rows=[]
    for name,v in items:
        plan=read(PL/(name+'.json'));posted=read(DIR/(name+'.posted'))
        check(plan['members']==v['count'] and plan['source']==src,'incorrect_scope')
        check(name in live,'missing_asset')
        api=c.call('releases/assets/'+str(posted['id']))
        receipt(live[name],api,plan,posted,name,rid)
        obj=dict(verification='metadata_digest_verified',at=now(),name=name,batch=v['key'],source=src,
                 tag=tag,release_id=rid,asset_id=api['id'],state=api['state'],size=api['size'],source_bytes=v['bytes'],
                 digest=api['digest'],member_count_from_plan=v['count'],url=api['browser_download_url'],route=c.route,
                 prior_full_readback=False)
        if (OK/(name+'.json')).exists():
            orig=read(OK/(name+'.json'))
            check(orig['stage']=='verified' and orig['readback_sha256']==plan['sha256'] and
                  orig['readback_bytes']==api['size'] and orig['id']==api['id'] and
                  orig['verified_members']==plan['members'],'old_proof_mismatch')
            obj.update(prior_full_readback=True,prior_proof_sha256=e.sha(OK/(name+'.json')))
        save(META/(name+'.json'),obj);rows.append(obj)
    return rows
