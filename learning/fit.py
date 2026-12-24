"""Case-balanced ridge for paired observation lift. No intercept for skip."""
from agents.observer import *
from configs.paths import FEEDBACK
def fit(data,domain):
    if not data or any(d['domain']!=domain or d['split']!='dev_train' for d in data):raise ValueError('train-only, single domain')
    xx=np.eye(40);xy=np.zeros(40)
    for d in data:
        rows=d['rows'][1:]
        X=np.array([r['x'] for r in rows]);y=np.array([r['verified'] for r in rows])
        xx+=X.T@X/len(y);xy+=X.T@y/len(y)
    return dict(domain=domain,weights=np.linalg.solve(xx,xy).tolist(),parents=sorted(set(d['parent'] for d in data)),cases=[d['case'] for d in data],target='post-verifier softmax expected PA lift in pp',ridge=1.0)
def train(domain):
    data=[json.loads(f.read_text()) for f in sorted(FEEDBACK.glob(domain+'*.json'))]
    head=fit(data,domain)
    diag=[]
    for d in data:
        loo=fit([s for s in data if s['parent']!=d['parent']],domain)
        rows=d['rows'];i,_=select(rows,loo)
        diag.append(dict(case=d['case'],queries=len(rows),repairs=len(d['rewards']),different_choices=len(set(r['repair'] for r in rows)),hard=max(abs(r['delta']) for r in rows),soft=max(abs(r['verified']) for r in rows),rank=rows[i]['rank'],query=rows[i]['query'],gain=rows[i]['verified'],cost=rows[i]['cost']))
    HEADS.mkdir(parents=True,exist_ok=True)
    (HEADS/f'{domain}.json').write_text(json.dumps(head))
    (RUNS/f'{domain}_loo.json').write_text(json.dumps(diag,indent=2))
    print(domain,len(data),sum(d['queries'] for d in diag),sum(d['repairs'] for d in diag),sum(d['soft']>1e-6 for d in diag),sum(d['hard']>1e-6 for d in diag),sum(d['different_choices']>1 for d in diag),sum(d['cost']>0 for d in diag),np.mean([d['gain']-d['cost'] for d in diag]))
if __name__=='__main__':train(sys.argv[1])
