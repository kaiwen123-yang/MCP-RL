"""Check the isolated marker handoff without modifying D57's live queues."""
from pathlib import Path
from tempfile import TemporaryDirectory
from p08 import priority as p

def run():
    base={'issues':{},'held':False,'tasks':{k:{'stage':'running'} for k in p.INITIAL}}
    g={'issues':{}}
    r={'issues':{}}
    both=('gpu','rigid')
    def decision(x=base,y=g,z=r,alive=True):
        return p.decide(x,y,z,alive)[0]
    assert not decision()
    assert decision(alive=False)==both
    assert decision(x=dict(base,held=True))==both
    assert decision(y=dict(g,issues={'error':'exit'}))==both
    assert decision(z=dict(r,issues={'error':'exit'}))==both
    for k in p.INITIAL:
        assert not decision()
        base['tasks'][k]['stage']='done'
    assert decision()==('gpu',)
    assert decision(y=dict(g,compute_finished='recorded'))==both
    assert decision(y=dict(g,finished='recorded'))==both
    old=p.B,p.D,p.INODES
    try:
        with TemporaryDirectory() as tmp:
            p.B=p.D=Path(tmp)
            p.INODES={}
            for k in both:
                q=p.q(k)
                q.mkdir(parents=True)
                marker=q/'HOLD'
                marker.write_bytes(p.OWNER)
                p.INODES[k]=marker.stat().st_ino
                assert p.owned(k)
            p.release('gpu','isolated test')
            assert not (p.q('gpu')/'HOLD').exists() and p.owned('rigid')
            marker=p.q('rigid')/'HOLD'
            marker.write_text('operator intervention')
            p.release('rigid','must leave changed marker alone')
            assert marker.read_text()=='operator intervention'
            replacement=p.q('rigid')/'alternate'
            replacement.write_bytes(p.OWNER)
            replacement.replace(marker)
            p.release('rigid','must leave replacement inode alone')
            assert marker.read_bytes()==p.OWNER
    finally:
        p.B,p.D,p.INODES=old
    print('All priority controls passed.')
if __name__=='__main__':run()
