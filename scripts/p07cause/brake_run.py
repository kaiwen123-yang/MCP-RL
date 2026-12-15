"""PC driver for the P07 brake audit. Run with --fetch to pull existing outputs.
The default runs the full read-only analysis in its dedicated D57 scratch directory.
"""
import sys,subprocess as sp,hashlib,os
from pathlib import Path
DIR=Path(__file__).resolve().parent
OUT=DIR.parents[1]/'results/terrain_memory/p07/cause/brake'
ROOT='/root/autodl-tmp/P07-brake-cpu-1215'
PY='/root/autodl-tmp/MCP-RL-p04-ed55f192dd8e/work/envs/d57/bin/python'
CMD='export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; exec taskset -c 35,36,37 nice -n 15 ionice -c 3 '+PY+' -B -'
def remote(s):
 return sp.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','autodl-d57',CMD],input=s.encode())
if __name__=='__main__':
 OUT.mkdir(exist_ok=True,parents=True)
 init=f"from pathlib import Path\nimport sys,hashlib,subprocess\nwd=Path({ROOT!r})\nassert wd.resolve()==wd\n"
 if '--fetch' not in sys.argv:
  for name in ['brake_extract.py','brake_momentum.py','brake_metrics.py']:
   src=(DIR/name).read_text('utf8')
   print(remote(init+f"wd.mkdir(exist_ok=True)\nf=wd/{name!r}\nassert f.resolve()==f\nf.write_text({src!r})\nsubprocess.run([sys.executable,'-B',str(f)],check=True,cwd=wd)").decode(),flush=True)
 for name in ['cases.csv','windows.csv','touch.csv','joints.csv.gz','impact.csv','contact-comparison.csv']:
  data=remote(init+f"f=wd/{name!r}\nassert f.resolve()==f\nraw=f.read_bytes()\nsys.stdout.buffer.write(hashlib.sha256(raw).digest()+raw)")
  assert hashlib.sha256(data[32:]).digest()==data[:32]
  (OUT/name).write_bytes(data[32:])
  print(name,len(data)-32,data[:32].hex(),flush=True)
