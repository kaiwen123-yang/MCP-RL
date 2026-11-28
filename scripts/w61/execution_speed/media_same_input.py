"""Verify both encoders on the identical complete playback RGB stream and all presentation timestamps."""
import hashlib,json,math,re,subprocess,tempfile
from pathlib import Path
import numpy as np
from media_bench import ROOT,WORK,RUN,E,media,read

def encoder(filename,w,h,fps,options):
    return subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-threads','1','-filter_threads','1',*options,str(filename)],stdin=subprocess.PIPE)

def scores(reference,candidate):
    ans={}
    for key,regex in [('psnr',r'average:([\d.]+)'),('ssim',r'All:([\d.]+)')]:
        args=['ffmpeg','-nostdin','-hide_banner','-threads','1','-i',str(candidate),'-threads','1','-i',str(reference),
              '-filter_complex_threads','1','-filter_complex',f'[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]{key}','-f','null','-']
        r=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,check=True)
        ans[key]=float(re.findall(regex,r.stderr)[-1])
    return ans

def verify(kind,item,trial_rates=False):
    w,h,fps=(1280,720,30) if kind=='native' else (640,360,25)
    f=WORK/('video-cq' if trial_rates else 'video-common-rgb')/kind;f.mkdir(parents=True,exist_ok=True)
    cpu_dir=f/'cpu';cpu_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=f,prefix='measurement-') as t:
        temp=Path(t);lossless=temp/'uncompressed-colors.mkv';gpu=f/'matched-nvenc.mp4'
        gpuenc=encoder(gpu,w,h,fps,['-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','12','-b:v','0','-pix_fmt','yuv420p'])
        refenc=encoder(lossless,w,h,fps,['-c:v','ffv1','-level','3','-pix_fmt','bgr0'])
        class Tee:
            def __init__(self):self.digest=hashlib.sha256();self.frames=0
            def frame(self,image):
                buf=memoryview(image).cast('B');self.digest.update(buf)
                gpuenc.stdin.write(buf);refenc.stdin.write(buf);self.frames+=1
        stream=Tee()
        try:
            movie,_,_,pts=media.encode(item,cpu_dir,media.AdaptivePace(),False,stream)
        finally:
            gpuenc.stdin.close();refenc.stdin.close()
            codes=(gpuenc.wait(),refenc.wait())
        if any(codes):raise RuntimeError(f'Full RGB branch failed {codes}')
        matched=media.base.metadata(gpu,stream.frames,fps)[1]
        ff=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1','-filter_threads','1','-i',str(lossless),'-pix_fmt','rgb24','-f','hash','-hash','sha256','-'],check=True,stdout=subprocess.PIPE,text=True)
        lossless_hash=ff.stdout.strip().split('=')[-1].lower()
        common=lossless_hash==stream.digest.hexdigest()
        qold=scores(lossless,movie);qnew=scores(lossless,gpu)
        rates={}
        if trial_rates:
            for cq in ((18,21,23) if kind=='curve' else (13,15,17)):
                path=f/f'cq-{cq}.mp4'
                args=['ffmpeg','-nostdin','-hide_banner','-v','error','-threads','1','-filter_threads','1','-i',str(lossless),
                      '-vf','format=rgb24,format=yuv420p','-an','-threads','1','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq',str(cq),'-b:v','0',str(path)]
                subprocess.run(args,check=True)
                m=media.base.metadata(path,stream.frames,fps)[1]
                score=scores(lossless,path)
                rates[cq]=dict(cq=cq,quality=score,bytes=path.stat().st_size,pts=m,full_source_matches=common,
                               passed=common and m['sha256']==pts['sha256'] and score['psnr']>=qold['psnr'] and score['ssim']>=qold['ssim'])
        return dict(kind=kind,alternatives=rates,source=str(Path(item['raw'])/'trajectory.npz'),source_sha256=media.base.file_digest(Path(item['raw'])/'trajectory.npz'),
            raw_rgb_sha256=stream.digest.hexdigest(),lossless_decoded_rgb_sha256=lossless_hash,whole_frames=stream.frames,
            both_encoded_from_same_buffer=common,all_pixels_scored=True,old=qold,nvenc=qnew,
            old_pts=pts,new_pts=matched,all_frame_clocks_match=(pts['sha256']==matched['sha256']),
            fidelity_passed=(common and pts['sha256']==matched['sha256'] and qnew['psnr']>=qold['psnr'] and qnew['ssim']>=qold['ssim']),
            cpu_movie=str(movie),gpu_movie=str(gpu))
def main():
    import sys
    rates='--rates' in sys.argv
    name='w61-e-final-ppo-s6001-v000-a-e30-nominal'
    jobs={'curve':read(RUN/'render-queue/items/e61-hybrid-m1-01-ppo-s6001-evaluate-v016-A-e000.json'),
          'native':dict(kind='native',id=name,raw=str(RUN/'final-originals'/name),physical_result=str(E/'final-evaluation/ppo-s6001'/(name+'.json')))}
    out={}
    for kind,item in jobs.items():
        out[kind]=verify(kind,item,rates)
        (WORK/('video-cq-results.json' if rates else 'video-same-input.json')).write_text(json.dumps(out,indent=2)+'\n')
        print(kind,out[kind]['whole_frames'],out[kind]['old'],out[kind]['nvenc'],out[kind]['fidelity_passed'],flush=True)
if __name__=='__main__':main()
