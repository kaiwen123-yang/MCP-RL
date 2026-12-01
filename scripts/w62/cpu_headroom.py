"""Measure non-W62 activity before allowing new W62 requests to use idle D57 CPU margin."""
import fcntl
import json
import os
from pathlib import Path
import time

from w61.lease import POOL,stamp,write
from w62.pool_workload import BASE,settled

WORK=BASE/'work/w62/dedicated-gpu'
OUTPUT=POOL/'w62-measured-cpu-margin.json'


def counts():
    items={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            r=(p/'stat').read_text().rsplit(')',1)[1].split()
            cwd=os.readlink(p/'cwd')
            cmd=(p/'cmdline').read_bytes()
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        project='MCP-RL' in cwd or '.mcp-rl-' in cwd or b'MCP-RL' in cmd or b'.mcp-rl-' in cmd
        items[(p.name,r[19])]=(int(r[11])+int(r[12]),project)
    stat=dict(r.split() for r in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    return time.monotonic(),items,int(stat['usage_usec']),int(stat['nr_periods']),int(stat['nr_throttled'])


def main():
    ticks=os.sysconf('SC_CLK_TCK')
    with (WORK/'cpu-activity.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=counts();rec=[]
        while True:
            time.sleep(7)
            cur=counts();dt=cur[0]-prev[0]
            all_cpu=(cur[2]-prev[2])/1e6/dt
            known=sum(cur[1][key][0]-prev[1][key][0] for key in cur[1].keys()&prev[1].keys() if cur[1][key][1])/ticks/dt
            # Exits/starts not attributable to W62 count against outside headroom.
            outside=max(0.,all_cpu-known)
            pressure=float(Path('/sys/fs/cgroup/cpu.pressure').read_text().splitlines()[0].split()[1].split('=')[1])
            throttled=(cur[4]-prev[4])/max(1,cur[3]-prev[3])
            rec=(rec+[(outside,pressure,throttled)])[-6:]
            default=float(json.loads((POOL/'capacity.json').read_text())['spare_cpu'])
            quiet=len(rec)==6 and max(v[0] for v in rec)<=1.2 and max(v[1] for v in rec)<2 and max(v[2] for v in rec)<.10
            margin=min(default,2.) if quiet else default
            write(OUTPUT,dict(at=stamp(),wall=time.time(),margin=margin,ordinary_margin=default,
                  total_cores=all_cpu,non_W62_cores_upper_estimate=outside,maximum_recent_non_W62=max(v[0] for v in rec),
                  cgroup_cpu_PSI_avg10=pressure,throttled_period_fraction=throttled,
                  rule='Only newly registered W62 tickets use 2 spare cores after 6 quiet cgroup windows; historical tickets keep the normal margin.'))
            prev=cur
            if settled():return


if __name__=='__main__':main()
