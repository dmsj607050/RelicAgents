import os,sys,json,hashlib,pickle,time
from pathlib import Path
from configs.paths import ROOT, RUNS, BASE, DEV, HEADS
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
from evaluation.brb_eval import load_case_meshes,scramble_case,sample_part_points,evaluate_assembly
from relicworld import RelicWorldConfig,RelicWorldEnv
from concurrent.futures import ProcessPoolExecutor
DATA=DEV
def cases():
    m=json.loads((DATA/'manifest.json').read_text())
    assert m['official_split_only']=='train' and not m['val_overlap']
    rows=m['cases']
    assert not {c['parent'] for c in rows if c['split']=='dev_train'} & {c['parent'] for c in rows if c['split']=='dev_val'}
    return rows
def seed(c):
    return int(hashlib.sha256(c['case_id'].encode()).hexdigest()[:7],16)
def prepare(c):
    fn=RUNS/'cache'/(c['case_id']+'.pkl')
    fn.parent.mkdir(parents=True,exist_ok=True)
    if fn.exists():return fn.name
    n=c['num_parts'];s=seed(c)
    meshes,gt,_=scramble_case(load_case_meshes(DATA,c['files']),seed=s)
    pts=sample_part_points(meshes,n_points=1000,seed=s+1)
    e=RelicWorldEnv(RelicWorldConfig(seed=s+2,max_steps=5 if n<=12 else 4,beam_width=6 if n<=10 else 4,keep=5 if n<=10 else 4,refine_steps=3))
    o,_=e.reset(meshes,render_initial_obs=True)
    tmp=fn.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump((e,o,pts,gt),f,protocol=5)
    tmp.replace(fn)
    return (fn.name,n,o['route'],len(e.state.diagnostic.worst_pairs))
if __name__=='__main__':
    (RUNS/'cache').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv('RELIC_WORKERS','6'))) as ex:
        for x in ex.map(prepare,sorted([c for c in cases() if not sys.argv[1:] or c['case_id'] in sys.argv[1:]],key=lambda c:c['num_parts'])):print(x,flush=True)
