"""Read fixed W62 GitHub release metadata using the official AutoDL HTTPS connection."""
import ssl
import os
import subprocess
from threading import local

import requests

_state = local()


def get(endpoint, headers=None):
    if os.environ.get('W62_EFFECTIVE_EGRESS')!='autodl-academic' or not os.environ.get('https_proxy'):
        raise RuntimeError('Official AutoDL academic route is required')
    if not endpoint.startswith('repos/kaiwen123-yang/MCP-RL/releases/'):
        raise ValueError('Unexpected Release metadata endpoint')
    if not hasattr(_state,'session'):
        token=subprocess.check_output(['/usr/local/bin/gh','auth','token','--hostname','github.com'],text=True).strip()
        session=requests.Session()
        session.trust_env=False
        # Use the same D57-managed CA store as the authenticated GitHub CLI.
        # This keeps full certificate and hostname checks on the official route.
        system_ca=ssl.get_default_verify_paths().cafile
        if not system_ca:
            raise RuntimeError('D57 system TLS trust store is unavailable')
        session.verify=system_ca
        session.proxies.update({'http':os.environ['http_proxy'],'https':os.environ['https_proxy']})
        session.headers.update({'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json',
                                'Cache-Control':'no-cache','User-Agent':'MCP-RL-D57-release-metadata'})
        _state.session=session
    try:
        reply=_state.session.get('https://api.github.com/'+endpoint,headers=headers or {},timeout=(12,40),allow_redirects=False)
    except requests.RequestException as error:
        raise RuntimeError('Official AutoDL GitHub metadata connection failed: '+type(error).__name__+' (connection timeout or reset)') from None
    if reply.status_code not in (200,304):
        raise RuntimeError('Official GitHub metadata HTTP '+str(reply.status_code))
    return reply

