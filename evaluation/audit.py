from learning.fit import *
from collections import Counter
def audit():
    root=RUNS;out={}
    for domain in ['artifact','everyday']:
        head=json.loads((HEADS/(domain+'.json')).read_text())
        data=[json.loads((FEEDBACK/(cid+'.json')).read_text()) for cid in head['cases']]
        rec=[]
        for d in data:
            rows=d['rows']
            raw,_=select(rows);trained,_=select(rows,head)
            best=max(rows,key=lambda r:r['verified']-r['cost'])
            record=dict(case=d['case'],n=len(rows),raw=rows[raw]['query'],fit=rows[trained]['query'],best=best['query'],raw_rank=rows[raw]['rank'],fit_rank=rows[trained]['rank'],best_rank=best['rank'],best_net=best['verified']-best['cost'],novel=sum(r['novel']>0 for r in d['rewards']),accepted=sum(r['accepted'] for r in d['rewards']))
            rec.append(record)
        out[domain]=rec
        print(domain,{k:dict(Counter(r[k] for r in rec)) for k in ['raw_rank','fit_rank','best_rank']},sum(r['novel'] for r in rec),sum(r['accepted'] for r in rec))
    (root/'train_audit.json').write_text(json.dumps(out,indent=2))
    if not (root/'pilot').exists():return
    for folder in sorted((root/'pilot').iterdir()):
        for f in sorted(folder.glob('*.json')):
            d=json.loads(f.read_text());print(d['mode'],d['case'],d['pa'],d['calls'],[r['selected'] for r in d['queries']])
if __name__=='__main__':audit()
