"""Stage a small reproducible audit from 26 pinned Release assets, never from live jobs.
Run inside a new scratch directory. A full local set of 26 tar files also works.
A remote slice checks TAR headers and NPZ CRCs but cannot authenticate a whole raw tar.
"""
import argparse, hashlib, json, os, re, subprocess, tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE=Path(__file__).resolve().parent
ASSETS=json.loads((HERE/'assets.json').read_bytes())
PREFIX='https://github.com/kaiwen123-yang/MCP-RL/releases/download/p01-dev-079d3e18ee6d/'
VERSION='079d3e18ee6d'
def check(ok, message):
 if not ok:raise ValueError(message)

def digest(data):return hashlib.sha256(data).hexdigest()
def save(p,data):
 p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists():check(p.read_bytes()==data,'existing file differs: '+str(p))
 else:p.write_bytes(data)

def interval(asset,start,stop):
 file=Path(asset['name'])
 check(0<=start<stop<=asset['size'],'bad interval')
 if file.exists():
  with file.open('rb')as stream:
   stream.seek(start)
   data=stream.read(stop-start)
 else:
  data=subprocess.check_output(['curl','--fail','--silent','--show-error','--location','--proto','=https',
     '--retry','3','--retry-all-errors','--range',f'{start}-{stop-1}','--max-filesize',str(stop-start),
     PREFIX+file.name])
 check(len(data)==stop-start,'length '+file.name)
 return data

def header(block):return tarfile.TarInfo.frombuf(block,'utf8','strict')
def stage(a):
 name=a['name']
 match=re.fullmatch(r'(video-)?(p01-v1-m63080[123]-s6309[12]-A)-'+VERSION+r'-p[0-9]{4}\.tar',name)
 check(match and a['browser_download_url']==PREFIX+name,'asset ID')
 base=Path(match.group(2));base.mkdir(exist_ok=True)
 file=Path(name)
 if file.exists():check('sha256:'+digest(file.read_bytes())==a['digest'],name)
 if match.group(1):
  if not file.exists():
   n=a['size'];chunk=5_000_000
   data=b''.join(interval(a,i,min(i+chunk,n)) for i in range(0,n,chunk))
   check('sha256:'+digest(data)==a['digest'],name)
   save(file,data)
  with tarfile.open(file)as tar:
   rec=tar.extractfile('job/receipt.json').read()
   check(json.loads(rec)['parent']==str(base),'wrong movie parent')
   save(Path(name+'.json'),rec)
   for item in tar.getmembers():
    if re.fullmatch(r'job/(loaded|fresh)-[013]\.(mp4|pts\.npz)',item.name):
     check(item.isfile(),'non-file')
     save(base/Path(item.name).name,tar.extractfile(item).read())
  return
 n=a['size'];tail=interval(a,n-262144,n)
 at=tail.rindex(b'W63-members.json\x00')
 raw=header(tail[at:at+512]);meta=json.loads(tail[at+512:at+512+raw.size])
 check(meta['job']==str(base)and meta['source_commit'].startswith(VERSION),'bad raw manifest')
 wanted=[];offset=0
 for item in meta['members']:
  nm=item['member'];size=item['bytes']
  if len(nm)>100:offset+=1024
  if re.fullmatch(r'job/((receipt|split)\.json|(common|support)/trajectory\.npz|(loaded|fresh)-[013]/(result\.json|trajectory\.npz|actuation-0004[05]000\.npz|material-000[12]\.npz))',nm):
   check(item['offset']==0 and item['original_bytes']==size,'split member')
   p=base/nm[4:]
   if not p.exists():wanted.append((p,nm,offset,size))
   else:check(p.stat().st_size==size,'truncated cached file '+str(p))
  offset+=512+((size+511)//512*512)
 check(offset==n-262144+at,'raw member offset '+name)
 for p,nm,offset,size in wanted:
  data=interval(a,offset,offset+512+size);info=header(data[:512])
  check(info.name==nm and info.size==size and info.isfile(),'bad raw member '+nm)
  save(p,data[512:])
 print('staged',name,flush=True)

def decode(movie):
 record=json.loads(Path(movie['name']+'.json').read_bytes());root=Path(record['parent'])
 for m in record['movies']:
  label=Path(m['path']).stem
  check(re.fullmatch('(loaded|fresh)-[013]',label),'unexpected video name')
  p=root/(label+'.mp4');side=root/(label+'.pts.npz')
  check(digest(p.read_bytes())==m['sha256'],'movie hash')
  frames=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]))['frames']
  pts=np.array([float(e['best_effort_timestamp_time'])for e in frames])
  clocks=np.load(side);t=clocks['physical_s']
  check(np.array_equal(pts,clocks['ffprobe_pts_s'])and len(pts)==m['frame_count'],'video PTS')
  check(np.max(abs(pts-np.arange(len(t))/30.))<1.e-6 and np.all(np.diff(t)>0) and np.max(np.abs(clocks['trajectory_row']/500.-t))<1e-5,'video clock')
  times=[0,2,5.73,6.13,6.35,6.57,6.8,7,7.1,7.2,7.233,7.27,7.30,7.333,7.4,7.6,7.7,7.77,7.8,7.833,7.87,7.9,7.967,8.,8.10,8.2,8.3,8.5,9.,10.,13.,16.72,18.,22.,23.,24.,27.,t[-1]]
  ix=sorted(set(int(np.argmin(abs(t-v)))for v in times));out=root/(label+'-frames');out.mkdir(exist_ok=True)
  filt='select='+'+'.join(f'eq(n\\,{i})'for i in ix)
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-threads','1','-xerror','-i',str(p),'-filter_threads','1','-vf',filt,'-vsync','0','-q:v','2','-start_number','0','-y',str(out/'%03d.jpg')],check=True)
  check(len(list(out.glob('*.jpg')))==len(ix),'frame sample count')
  stats=dict(label=label,sha256=m['sha256'],pts_sha256=digest(side.read_bytes()),duration=pts[-1],frames=len(pts),last_time=float(t[-1]),subset=ix,subset_t=t[ix].tolist(),lag=float(np.max(np.abs(pts-t))))
  save(out/'stats.json',json.dumps(stats).encode())
  print('decoded',root,label,len(pts),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--workers',type=int,default=4)
 ap.add_argument('--decode-only',action='store_true',help='Existing raw job trees and four video tar files')
 args=ap.parse_args()
 with ThreadPoolExecutor(args.workers)as pool:
  list(pool.map(stage,[a for a in ASSETS if not args.decode_only or a['name'].startswith('video-')]))
  list(pool.map(decode,[a for a in ASSETS if a['name'].startswith('video-')]))
