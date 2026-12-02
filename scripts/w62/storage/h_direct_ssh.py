"""Direct H receiver connection to the registered AutoDL D57 SSH host on the physical WLAN."""
import os
from pathlib import Path
import socket
import struct
import sys
from threading import Thread

import paramiko


def run(command):
    if '/root/autodl-tmp/.mcp-rl-w62-closed-20261130' not in command:
        raise ValueError('Expected the W62 H receiver command')
    host='connect.westb.seetacloud.com'
    cfg=paramiko.SSHConfig.from_path(Path.home()/'.ssh/config').lookup('autodl-d57')
    if cfg['hostname']!=host or int(cfg['port'])!=46076:
        raise ValueError('The registered D57 host changed')
    local=os.environ['W62_H_DIRECT_IP']
    interface=int(os.environ['W62_H_DIRECT_IFINDEX'])
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.settimeout(15)
        # IP_UNICAST_IF takes the interface index in network byte order on Windows.
        sock.setsockopt(socket.IPPROTO_IP,31,struct.pack('!I',interface))
        sock.bind((local,0))
        sock.connect(('116.172.66.188',46076))
        with paramiko.SSHClient() as client:
            client.load_system_host_keys()
            client.connect(host,port=46076,username=cfg.get('user','root'),sock=sock,
                key_filename=[str(Path(p).expanduser()) for p in cfg['identityfile']],
                look_for_keys=False,allow_agent=False,timeout=15,banner_timeout=15,auth_timeout=15)
            transport=client.get_transport()
            transport.set_keepalive(15)
            with transport.open_session(window_size=8*1024**2) as ch:
                # Remote retirement helpers may query GitHub for exact asset receipts.
                # Give those checks the same official-only environment as the publishers.
                ch.exec_command('source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh && '
                                'export PATH=/root/autodl-tmp/MCP-RL/work/envs/d57/bin:$PATH && '+command)
                request=sys.stdin.buffer.read()
                if request:ch.sendall(request)
                ch.shutdown_write()
                def stderr():
                    while msg:=ch.recv_stderr(65536):
                        sys.stderr.buffer.write(msg)
                err=Thread(target=stderr)
                err.start()
                while data:=ch.recv(1024*1024):
                    sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                err.join()
                return ch.recv_exit_status()


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('One H receiver operation is required')
    try:
        sys.exit(run(sys.argv[1]))
    except (OSError,paramiko.SSHException) as e:
        print('D57 direct SSH connection closed:',e,file=sys.stderr)
        sys.exit(255)

