"""Later OD01 and E04 only. No overlap with the first release writer."""
from pathlib import Path
from p03 import evidence as e
if __name__=='__main__':
    e.SOURCE=['e5fc39d52c77','edcf2e5c85fb']
    e.PLAN={'OD01':(0,'P03-dev-OD01'),'E04':(1,'P03-dev-E04')}
    e.STORE=Path.cwd()/'work/p03/P03-dev-extra'
    e.main()
