"""Read-only check of all supplementary starts. Compare directly to early fixed braking."""
import csv
import json
from pathlib import Path
import subprocess
import sys

DEST = Path(__file__).resolve().parents[3] / 'results/terrain_memory/p06j/adaptive'
QUERY = r"""
import json
import numpy as np
from pathlib import Path
from p04.closed_audit import native
from p04.native_review import packet, read
from p06j.adaptive import measure, design as d
out = {}
for parent, card in CASES:
    key = f'{parent:02d}-{card}'
    root = Path.cwd() / 'work/p04'
    if parent in d.ANCHORS:
        f = d.FIXED / f'P04-dev-J6I-r1-{parent:02d}' / (card+'-blind')
        g = root / f'P04-dev-J6A-early-{parent:02d}' / (card+'-early')
    else:
        f = root / d.name(parent) / (card+'-early_fixed')
        g = root / d.name(parent) / (card+'-early')
    assert read(f.parent/'parent.json')['stamp'] == read(g.parent/'parent.json')['stamp']
    fixed, adaptive = measure.profile(f), measure.profile(g)
    check = measure.confirm(g)
    pair = measure.contrast(f, g, fixed, adaptive)
    assert check['full'] and pair['common_valid'] and not pair['matches_base']
    assert pair['grf_after_onset_ms'] is not None
    for path, row in ((f,fixed), (g,adaptive)):
        act, = packet(path, 'actuation-*.npz', ['signal'])
        work = np.abs(act[:,1:13].astype(float)*act[:,13:25]).sum()*.0002
        assert abs(work-row['work_J']) < .001
        row['rebuilt_work_J'] = work
    pair['delta_post_peak_N'] = adaptive['post_peak_N']-fixed['post_peak_N']
    out[key] = dict(fixed=fixed, adaptive=adaptive, replay=check, contrast=pair)
print(json.dumps(out, default=native, allow_nan=False))
"""

def main():
    with (DEST/'positions.csv').open(encoding='utf-8-sig') as fp:
        rows = {(int(x['parent']), x['card'], x['arm']): x
                for x in csv.DictReader(fp) if x['registration']=='supplement'}
    assert len(rows)==24
    cases = sorted({(p,c) for p,c,_ in rows})
    valid, excluded = [], {}
    for p,c in cases:
        statuses = [rows[p,c,v]['status'] for v in ('early_fixed','early')]
        if statuses == ['full','full']:
            valid.append((p,c))
        else:
            excluded[f'{p:02d}-{c}'] = statuses
    target = DEST/'early-pairs.json'
    if '--offline' in sys.argv:
        data = json.loads(target.read_bytes())['pairs']
    else:
        cmd = ('set -e; cd /root/autodl-tmp/MCP-RL-p04-b250c5a01e46; '
               'export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; '
               'source scripts/autodl_d57_env.sh; export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/scripts:$PYTHONPATH; '
               'nice -n 15 python -B -')
        code = 'CASES='+repr(valid)+'\n'+QUERY
        data = json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],
                                                   input=code.encode()))
    assert len(data)==len(valid)
    for p,c in valid:
        key = f'{p:02d}-{c}'
        for arm,kind in (('early_fixed','fixed'),('early','adaptive')):
            observed = data[key][kind]
            for field in ('peak_N','post_peak_N','max_4ms_Ns','max_20ms_Ns','impulse_Ns',
                          'work_J','post_work_per_m','slip_m','directed_progress_m'):
                assert abs(observed[field]-float(rows[p,c,arm][field])) < 1.e-7, (key,arm,field)
        pair = data[key]['contrast']
        print(key, *(round(pair[k],5) for k in ('cmd_after_onset_ms','grf_after_onset_ms',
              'delta_peak_N','delta_post_peak_N','delta_max_4ms_Ns','delta_max_20ms_Ns',
              'delta_work_J','delta_post_work_per_m','delta_slip_m','delta_directed_progress_m')))
    if '--offline' not in sys.argv:
        result = dict(reference='early_fixed', trial='early', excluded=excluded, pairs=data)
        target.write_bytes((json.dumps(result, indent=1, sort_keys=True, allow_nan=False)+'\n').encode())

if __name__=='__main__':
    main()
