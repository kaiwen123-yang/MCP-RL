"""Run the second saved D57 Release node on a separate loopback listener."""
import os
import tempfile
from pathlib import Path

import yaml


def main():
    source = Path('/root/.config/mihomo/config.yaml')
    profile = yaml.safe_load(source.read_bytes())
    node = profile['proxies'][1]
    profile['proxies'] = [node]
    group = profile['proxy-groups'][0]
    group['proxies'] = [node['name']]
    profile['proxy-groups'] = [group]
    profile.update({'mixed-port': 17962, 'bind-address': '127.0.0.1', 'allow-lan': False,
                    'tun': {'enable': False}, 'profile': {'store-selected': False}})
    state = Path('/root/.cache/w62-local-release-alternate')
    state.mkdir(mode=0o700, exist_ok=True)
    config = tempfile.TemporaryFile(dir=state)
    fd = config.fileno()
    os.write(fd, yaml.safe_dump(profile, allow_unicode=True).encode())
    os.lseek(fd, 0, os.SEEK_SET)
    os.set_inheritable(fd, True)
    binary = '/usr/local/bin/mihomo'
    os.execv(binary, [binary, '-d', str(state), '-f', f'/proc/self/fd/{fd}'])


if __name__ == '__main__':
    main()
