"""Resource-aware rendering and hardware encoding of the original W61 RGB24 frames."""
from contextlib import contextmanager
import hashlib,json,os,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import evaluation_media as base

class AdaptivePace(base.Pace):
    def __init__(self):
        super().__init__()
        self.duty=1.;self.minimum=1.;self.paced_sleep_s=0.
        self.last_cpu=None
    def resources(self):
        if time.monotonic()<self.next_measure:return
        super().resources()
        r=self.samples[-1]
        file=Path('/sys/fs/cgroup')
        cpu=int(dict(line.split() for line in (file/'cpu.stat').read_text().splitlines())['usage_usec'])
        t=time.monotonic()
        user=0. if self.last_cpu is None else (cpu-self.last_cpu[1])/1e6/max(.001,t-self.last_cpu[0])
        self.last_cpu=(t,cpu)
        quota,period=(file/'cpu.max').read_text().split()
        spare=int(quota)/int(period)-user
        stat=dict(line.split() for line in (file/'memory.stat').read_text().splitlines())
        ram=(int((file/'memory.max').read_text())-int((file/'memory.current').read_text())+int(stat['inactive_file']))/2**30
        duty=max(base.DRAW_DUTY,min(1.,(100-r['gpu_utilization_percent'])/35.,(spare-2.)/2.,(ram-2.)/2.))
        self.duty=duty;self.minimum=min(self.minimum,duty)
        r.update(duty=duty,remaining_cpu_cores=spare,available_ram_gib=ram)
    def after_draw(self):
        dt=time.monotonic()-self.begin;self.frames+=1;self.draw_s+=dt
        delay=dt*(1/self.duty-1)
        if delay>0:time.sleep(delay);self.paced_sleep_s+=delay
    def facts(self):
        return dict(super().facts(),draw_duty_limit=1.,minimum_selected_duty=self.minimum,
                    pacing_sleep_s=self.paced_sleep_s,pacing='shared GPU/CPU/RAM headroom at each resource sample')

class Measurement:
    def __init__(self):
        self.hash=hashlib.sha256();self.frames=0;self.sample={}
    def frame(self,value):
        data=memoryview(value).cast('B')
        self.hash.update(data)
        if self.frames%45==0:self.sample[self.frames]=bytes(data)
        self.frames+=1

@contextmanager
def writers(kind,hardware,capture=None):
    cq=str(12 if hardware is True else int(hardware))
    if kind=='native':
        import render_s1_go2_r12 as renderer
        original=renderer.imageio
        old=os.environ.get('IMAGEIO_FFMPEG_EXE')
        if hardware:os.environ['IMAGEIO_FFMPEG_EXE']='/usr/bin/ffmpeg'
        def writer(uri,**kw):
            if hardware:
                kw.update(codec='h264_nvenc',quality=None,ffmpeg_params=['-filter_threads','1','-threads','1','-preset','p4','-rc','vbr','-cq',cq,'-b:v','0'])
            w=original.get_writer(uri,**kw)
            if capture:
                push=w.append_data
                def append(frame,*args,**kwargs):
                    capture.frame(frame);return push(frame,*args,**kwargs)
                w.append_data=append
            return w
        renderer.imageio=SimpleNamespace(get_writer=writer)
        try:yield
        finally:
            renderer.imageio=original
            if old is None:os.environ.pop('IMAGEIO_FFMPEG_EXE',None)
            else:os.environ['IMAGEIO_FFMPEG_EXE']=old
    else:
        import render as renderer
        original=renderer.subprocess
        def popen(cmd,*args,**kw):
            if hardware:
                idx=cmd.index('-c:v')
                cmd=[*cmd[:idx],'-filter_threads','1','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq',cq,'-b:v','0',*cmd[cmd.index('-pix_fmt',idx):]]
            p=original.Popen(cmd,*args,**kw)
            if capture:
                stream=p.stdin
                class Sink:
                    def write(self,data):capture.frame(data);return stream.write(data)
                    def close(self):return stream.close()
                p.stdin=Sink()
            return p
        renderer.subprocess=SimpleNamespace(Popen=popen,PIPE=original.PIPE,check_output=original.check_output)
        try:yield
        finally:renderer.subprocess=original


def encode(item,dest,pace,hardware,capture=None):
    with writers(item['kind'],hardware,capture):return base.encode(item,dest,pace)
