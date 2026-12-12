"""Repair the offline CPU-only XML import. Never issue the old job again."""
from p03.next_pool import *
def ready(k,z,r):
    original=job('contact-7321-'+z['args'][0])
    t=lease(original)
    if t.get('state')!='ended':return 'pending',None
    if not t['exit_code']:return 'blocked','original completed'
    old=Path(t['runtime'])/'work/p03'/original
    if 'mjMINAWAKE' not in read(old/'interruption.json')['error'] or (old/'summary.json').exists():
        return 'blocked','unrelated error'
    return 'ready',dict(interrupted=original,error_kind='CPU import',old=sha(old/'interruption.json'))
if __name__=='__main__':
    serve('contactFix',{job(f'contactFix-7321-{i}'):spec('contact_quality',[i],ram=3) for i in [512,128]},ready,1)
