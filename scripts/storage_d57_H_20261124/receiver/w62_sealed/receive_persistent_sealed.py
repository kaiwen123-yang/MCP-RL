"""Reuse authenticated physical-WLAN SSH sessions across sealed archive packs."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import contextmanager
import json
import msvcrt
import subprocess
from threading import Lock,local
import time
from types import SimpleNamespace

from receive_sealed_window import MASTER,PREFIX,SSH,REMOTE,DIRECT,pending_formal,physical_archive_writer,setup,finish
from h_direct_ssh import direct_transport,official_command
from h_readback_pack import receive_pack

class PhysicalSessions:
    def __init__(self):
        self.thread=local()
        self.lock=Lock()
        self.open={}
        self.channels=0

    def close(self):
        with self.lock:
            for transport,ctx in self.open.values():ctx.__exit__(None,None,None)
            self.open.clear()

    @contextmanager
    def source(self,engine):
        pair=getattr(self.thread,'pair',None)
        if pair is None or not pair[0].is_active():
            ctx=direct_transport()
            transport=ctx.__enter__()
            pair=(transport,ctx)
            self.thread.pair=pair
            with self.lock:self.open[id(transport)]=pair
        transport,_=pair
        with transport.open_session(window_size=8*1024**2) as ch:
            ch.exec_command(official_command(engine.TOOL+'stream'))
            with self.lock:self.channels+=1
            stdin=ch.makefile_stdin('wb')
            stdout=ch.makefile('rb')
            stderr=ch.makefile_stderr('rb')
            try:
                yield SimpleNamespace(stdin=stdin,stdout=stdout,stderr=stderr,wait=ch.recv_exit_status)
            finally:
                stdin.close();stdout.close();stderr.close()

    def pack(self,engine,name,group):
        receive_pack(engine,name,group,lambda:self.source(engine))

def run(plans,network,disk,sessions):
    active=[item for plan in plans if (item:=setup(plan)) is not None]
    if not active:return
    print(active[0][0].now(),'persistent-window-start',len(active),sum(len(x[-1]) for x in active),flush=True)
    counts={x[3]:len(x[-1]) for x in active}
    futures={}
    for item in active:
        engine,_,_,key,_,jobs=item
        if not jobs:finish(item)
        for kind,action,args in jobs:
            future=network.submit(sessions.pack,engine,*args) if kind=='net' else disk.submit(action,*args)
            futures[future]=item
    failures=set()
    for future in as_completed(futures):
        engine,_,_,key,nbytes,_=item=futures[future]
        counts[key]-=1
        try:future.result()
        except (OSError,EOFError) as error:
            print(engine.now(),'interrupted physical pack',key,repr(error),flush=True);failures.add(key)
        engine.status('sealed-transferring',new_transfer_bytes=nbytes)
        if not counts[key] and key not in failures:
            finish(item)
            print(engine.now(),'physical-sessions',sum(v[0].is_active() for v in sessions.open.values()),'data-channels',sessions.channels,flush=True)

def main():
    with (MASTER/'sealed-persistent-owner.lock').open('a+b') as guard:
        guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        subprocess.run(SSH+[f'cd {REMOTE} && touch h-sealed-persistent.enabled'],stdin=subprocess.DEVNULL,check=True)
        sessions=PhysicalSessions()
        network = None
        width = None
        with ThreadPoolExecutor(1) as disk:
            try:
                while True:
                    if pending_formal():
                        sessions.close()
                        time.sleep(3);continue
                    with physical_archive_writer():
                        if pending_formal():
                            sessions.close();continue
                        requested=json.loads((MASTER/'transfer-width.json').read_text())['workers']
                        if requested != width:
                            if network is not None:
                                network.shutdown(wait=True)
                                sessions.close()
                            network=ThreadPoolExecutor(requested)
                            width=requested
                        catalogs=list(MASTER.parent.glob(PREFIX+'*'))
                        known=[c.name[len(PREFIX):] for c in catalogs]
                        pending=[json.loads((c/'sealed-source.json').read_text()) for c in catalogs if (c/'sealed-source.json').is_file() and not (c/'final.json').is_file()]
                        input_data={'known':known,'pending':[[v[3] for v in group['files'] if v[2]] for group in pending]}
                        more=json.loads(subprocess.check_output(SSH+[DIRECT+'prepare-persistent'],input=json.dumps(input_data).encode())) if len(pending)<4 else []
                        plans=(pending+more)[:4]
                        if plans:run(plans,network,disk,sessions)
                        if pending_formal() or not plans:sessions.close()
                    time.sleep(1 if plans else 15)
            finally:
                if network is not None:
                    network.shutdown(wait=True)
                sessions.close()
if __name__=='__main__':main()

