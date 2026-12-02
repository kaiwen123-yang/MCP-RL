"""Fetch W62 Release metadata from GitHub, with the AutoDL academic route available."""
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
        session.headers.update({'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json',
                                'Cache-Control':'no-cache','User-Agent':'MCP-RL-D57-release-metadata'})
        _state.session=session
    request=dict(headers=headers or {},allow_redirects=False)
    url='https://api.github.com/'+endpoint
    try:
        reply=_state.session.get(url,timeout=(4,10),**request)
    except requests.RequestException:
        reply=None
    if reply is None or reply.status_code in (500,502,503,504):
        proxy={'http':os.environ['http_proxy'],'https':os.environ['https_proxy']}
        try:
            reply=_state.session.get(url,proxies=proxy,timeout=(12,40),**request)
        except requests.RequestException as error:
            raise RuntimeError('GitHub Release metadata connection failed: '+type(error).__name__) from None
    if reply.status_code not in (200,304):
        raise RuntimeError('Official GitHub metadata HTTP '+str(reply.status_code))
    return reply

