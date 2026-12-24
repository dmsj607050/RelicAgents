import unittest
from learning.fit import fit
from learning.credit import *
class Test(unittest.TestCase):
    def test_credit(self):
        np.testing.assert_allclose(contrast([[1,1],[1,1],[3,1]],[5,0]),[0,0,1.90398538989])
        np.testing.assert_allclose(contrast([[0,2],[2,0]],[10,10]),0,atol=1e-10)
    def test_split(self):
        with self.assertRaises(ValueError):fit([dict(domain='artifact',split='dev_val')],'artifact')
    def test_price(self):
        rows=[dict(rank=i,cost=0 if i==0 else .15,x=[i]) for i in range(4)]
        h=dict(weights=[1])
        self.assertEqual(select(rows,h)[0],3)
        self.assertEqual(select(rows,h,primary=True)[0],1)
        self.assertEqual(select(rows,h,price=100)[0],0)
    def test_real_views(self):
        c=next(c for c in cases() if c['case_id']=='everyday_dev_train_011')
        if not (RUNS/'cache'/(c['case_id']+'.pkl')).exists():prepare(c)
        e,o,_,_=readcase(c);s=e.state
        q=queries(s)
        self.assertEqual(len(q),11)
        before=copy.deepcopy(s.incumbent.poses)
        hashes=set()
        for a,r,_,m in q[1:]:
            e,o,_,_=readcase(c)
            out,*_=e.step(a,render_next_obs=False)
            if r:self.assertEqual(tuple(out['focus_pair']),tuple(s.conflict_map.seam_conflicts[r-1]['pair']))
            hashes.add(hashlib.sha256(out['action_image'].tobytes()).hexdigest())
            for k,v in before.items():np.testing.assert_array_equal(e.state.incumbent.poses[k],v)
        self.assertEqual(len(hashes),10)
        self.assertEqual(len(queries(s,{(s.incumbent_id,q[2][0].signature)})),10)
    def test_replay(self):
        files=list((ROOT/'datasets/feedback').glob('*.json'))
        self.assertEqual(len(files),19)
        for f in files:
            d=json.loads(f.read_text())
            by_action={a['action']:a['verified'] for a in d['rewards']}
            for r in d['rows']:self.assertAlmostEqual(by_action[r['repair']],r['pa'])
if __name__=='__main__':unittest.main()
