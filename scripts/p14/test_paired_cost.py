from . import paired_cost as pc
import unittest,itertools
class Costs(unittest.TestCase):
    def test_flips(self):
        for gaps in [[1]+[-1]*7,[2,-1,0,1,-3],[0],[2,1]]:
            cases=[]
            for i,d in enumerate(gaps):
                cases.extend([(dict(parent=i,qualified=d>0),dict(parent=i,qualified=d<0))]*max(1,abs(d)))
            exact=pc.sign_flip_by_parent(cases)
            possibilities=list(itertools.product([-1,1],repeat=len(gaps)))
            p=sum(abs(sum(g*s for g,s in zip(gaps,z)))>=abs(sum(gaps))for z in possibilities)/len(possibilities)
            self.assertEqual(p,exact['two_sided'])
    def test_unmatched(self):
        g=[dict(parent=1,variant='a',terrain='hard'),dict(parent=3,variant='b',terrain='hard')]
        with self.assertRaises(ValueError):pc.paired(g,'a','b')
