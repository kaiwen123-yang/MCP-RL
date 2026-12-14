"""Small CPU-only integration test of real S7 weights, candidate sharing and archive readback."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from p07 import menu
from p07.common import read,check,sha


def check_one(arm,seed=7661):
    with TemporaryDirectory(prefix='s7-menu-test-',dir='/dev/shm') as tmp:
        out=Path(tmp)
        rec=menu.evaluate(out,'read-only-test',arm,seed,device='cpu',limit=4)
        check(rec['cpu_sample']==4 and rec['roundtrip'] and rec['prediction_sha']==sha(out/'predictions.npz'),
              'test receipt')
        record=read(out/'scores.json')
        rows=read(out/'groups.json')
        with np.load(out/'predictions.npz',allow_pickle=False) as z:
            check('time_ms' not in z and z['predicted_time_ms'].shape==z['observed_time_ms'].shape,
                  'clock name collision')
            check(len(rows)==len(z['menu_view'])==rec['unique_histories'] and
                  len(z['candidate_row'])==rec['queries'],'menu extent')
            for i,row in enumerate(rows):
                sel=z['menu']==i
                check(sel.sum()==row['n'] and z['candidate_row'][sel].tolist()==row['corpus_rows'],
                      'row mapping')
                peak=z['pre_peak'][sel].astype(float)
                predicted=z['peak_hat_N'][sel].astype(float)
                best=predicted<=predicted.min()+menu.EPS['peak_hat_N']
                regret=float(peak[best].mean()-peak.min())
                check(abs(regret-row['peak_regret_N'])<1.e-6,'regret')
                if arm in ('plain','role'):
                    check(abs(regret-row['uniform_peak_regret_N'])<1.e-6,'blind tie bias')
        check(all(k in record['views'] for k in ('val_same','test_same','test_lag08','test_lag12','test_lag20')),
              'delay schedule')
        print(arm,rec['unique_histories'],rec['queries'],record['nominal_drift'],flush=True)


if __name__=='__main__':
    for arm in ('tiny','plain','joint','independent'):
        check_one(arm)
