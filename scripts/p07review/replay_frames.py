"""CPU-only cached frames for local projection. See replay_render.py for usage."""
from pathlib import Path
import sys,numpy as np,hashlib,json,time
from replay_geometry import Replay
from PIL import Image

YAW=(-36,-70,-25,20,24)
def main():
    path=Path(sys.argv[1])
    z=np.load(path/'pairs.npz')
    meta=json.loads(z['manifest'].item())
    r=Replay(Path(sys.argv[2]))
    start=time.time()
    for i,h in enumerate(YAW,1):
        r.view(h)
        for side in ['failure','reference']:
            label=f'{i}_{side}'
            d=path/label;d.mkdir(exist_ok=True)
            series=z[label+'_trace']
            assert len(series)==meta[label]['valid_samples']
            for k in range(0,len(series),20):
                current=min(k+20,len(series))
                rgb=r.draw(series[current-1])
                Image.fromarray(rgb).save(d/f'{current:04d}.png',compress_level=1)
            print(label,len(series),round(time.time()-start,1),flush=True)

if __name__=='__main__':
    main()
