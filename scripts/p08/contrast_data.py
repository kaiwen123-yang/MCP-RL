"""P08 J6 supervision. Future command differences are labels, never network inputs."""
from p07.common import BASE, PREFIX, complete, read, sha, check
from p07 import corpus
import hashlib
import numpy as np
from collections import Counter

BATCH, NPAIR, STEPS = 1536, 192, 2048
ARMS = ('ref','null','delta','joint')
SEEDS = (7661,7662,7663)


def audit(a,pairs,info,bank):
    # f.data has already verified split, parent, tick, and the received 65-frame
    # prefix. The older 16 packets used by the delay augmentation have to agree too.
    i,j = pairs.T
    check(np.array_equal(a['group'][i],a['group'][j]) and
          np.array_equal(a['split'][i],a['split'][j]),'pair identity')
    for k in ('x','pd','age','repeat'):
        for lo in range(0,len(pairs),512):
            x = bank[k][i[lo:lo+512]]
            y = bank[k][j[lo:lo+512]]
            check(x.equal(y),'expanded 81-packet history mismatch '+k)
    path,r = complete(PREFIX+'corpus')
    check(sha(path/'meta.json')==info['metadata']==r['files']['meta.json'],'corpus binding')
    meta = read(path/'meta.json')
    trials = meta['trials']
    data = {}
    for t in np.unique(a['trial'][pairs]):
        tr = trials[int(t)]
        folder = BASE/tr['source']
        check(folder.resolve()==folder and BASE in folder.parents and
              sha(folder/'result.json')==tr['sha256'],'receipt')
        row = read(folder/'result.json')
        check(sha(folder/'signals.npz')==row['clock_sha256']==tr['signals']
              and row['arm']==tr['arm'] and row['duration']==tr['card'],'J6 signal identity')
        with np.load(folder/'signals.npz',allow_pickle=False) as z:
            ctrl = z['applied_ctrl']
        check(np.isfinite(ctrl).all() and ctrl.shape[1]==12,'command trace')
        data[int(t)] = (int(row['window'][0]),ctrl)
    def trajectory(u):
        t = int(a['trial'][u])
        tr = trials[t]
        check(int(tr['parent'])==a['parent'][u] and np.array_equal(corpus.action(tr),a['action'][u]),'configuration')
        first,ctrl = data[t]
        k = int(a['tick'][u])-first
        check(0<=k<len(ctrl),'query timing')
        return ctrl[k:k+int(a['horizon_ms'][u])//2]
    first,full,before = [],[],[]
    for u,v in pairs:
        x,y = trajectory(u),trajectory(v)
        n = min(len(x),len(y))
        full.append(2*n==a['horizon_ms'][u])
        hits = np.flatnonzero((x[:n]!=y[:n]).any(1))
        when = 2*int(hits[0]) if len(hits) else -1
        first.append(when)
        # A change must precede both outcomes' common pre-confirmation endpoint.
        before.append(0<=when<min(a['pre_valid_ms'][u],a['pre_valid_ms'][v]))
    first = np.array(first,dtype='int32')
    zero = np.array(full,bool)&(first<0)
    effective = np.array(before,bool)
    high = abs(a['pre_peak'][i]-a['pre_peak'][j])>=1.
    # Zero commands alone do not prove equal outcomes in different hidden worlds.
    # Use the equivalence penalty only on rows with independently equal marks.
    same = zero&(a['pre_peak'][i]==a['pre_peak'][j])&(a['pre_impulse'][i]==a['pre_impulse'][j])
    flags = dict(identical_commands=zero,verified_null=same,early_change=effective,
                 early_informative=effective&high,early_small=effective&~high,
                 delta_ge_1N=high,first_command_difference_ms=first)
    stats = {k:int(mask.sum()) for k,mask in flags.items() if k!='first_command_difference_ms'}
    stats.update(n=len(pairs),parents=len(set(a['parent'][i])),groups=len(set(a['group'][i])),
                 null_disagreement=int((zero&~same).sum()),
                 effective_parents=len(set(a['parent'][i[effective&high]])),
                 fingerprint=hashlib.sha256(np.column_stack((pairs,*flags.values())).tobytes()).hexdigest())
    return flags,stats


def schedule(a,ids,pairs,labels,seed):
    check(np.isin(pairs,ids).all() and not a['split'][ids].any(),'S7 train parents only')
    rng = np.random.default_rng(850100+seed)
    def draw(mask):
        which = np.flatnonzero(mask)
        check(len(which)>0,'empty stratum')
        group = a['group'][pairs[which,0]]
        _,inv,n = np.unique(group,return_inverse=True,return_counts=True)
        prob = 1./n[inv]
        return rng.choice(which,(STEPS,NPAIR//3),p=prob/prob.sum())
    order = np.concatenate([draw(labels[k]) for k in
                            ('verified_null','early_small','early_informative')],axis=1)
    paired = pairs[order]
    # Randomize orientation symmetrically without changing the outcome label.
    swap = rng.integers(0,2,size=order.shape,dtype='int8').astype(bool)
    paired[swap] = paired[swap][:,::-1]
    other = rng.choice(ids,size=(STEPS,BATCH-2*NPAIR))
    picks = np.concatenate((paired.reshape(STEPS,2*NPAIR),other),1)
    noise = rng.random((STEPS,BATCH,8),dtype=np.float32)
    noise[:,1:2*NPAIR:2] = noise[:,:2*NPAIR:2]
    check(np.isin(picks,ids).all(),'held-out id')
    return picks,noise

