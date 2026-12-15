"""Additional arms after observing the independent J6I blind results.
IDs 105/149 are administrative slots, not new physical parents.
"""
from . import design as primary
import json
EXTRA=(93,94,96,99)
INDEX=[5,49,92,149,105,*range(93,104)]
def name(n):
    return f'P04-dev-J6A-early-{n-100:02d}' if n>104 else primary.name(n)
def spec(n):
    if n not in INDEX:raise ValueError('unknown slot')
    i=n-100 if n>104 else n
    cfg=primary.spec(i)
    if n>104:
        cfg.update(protocol='P04-dev-J6A-early',arms=['early'],batches=[('early',cfg['batches'][0][1])],planned=2)
        cfg['domain']['id']=name(n)
    elif n in EXTRA:
        cfg['arms'].extend(['early','early_fixed'])
        cfg['batches'].extend([(k,list(primary.CARDS)) for k in ['early','early_fixed']])
        cfg['planned']+=4
    return cfg
def encoded():
    rows=[spec(k) for k in INDEX]
    assert sum(x['planned']for x in rows)==172
    return json.dumps(dict(primary=160,extra=24,registered=184,new=172,reuse=12,
        diagnostic='After viewing J6I blind. Adaptive versus fixed descending from the first release swing. First four confirmations must be measured, not assumed.',
        extra_parents=[5,49,*EXTRA],arms=['early','early_fixed'],order=INDEX,positions=rows),
        separators=(',',':'),sort_keys=True,allow_nan=False).encode()
