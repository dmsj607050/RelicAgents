"""Execute all repair menu items independently once. No GT in generation or selection."""
from learning.mine import *
def job(task):
    c,i=task
    folder=RUNS/'matrix'/c['case_id'];folder.mkdir(parents=True,exist_ok=True)
    target=folder/f'{i}.pkl'
    if target.exists():return
    env,o,_,_=readcase(c)
    if o['done']:return
    ops=repair_menu(env)
    if i>=len(ops):return
    s=seed(c);random.seed(s);np.random.seed(s)
    env.state.step_count+=1
    action=ops[i]
    obs,*_=env.step(action)
    ids=obs['new_candidates']
    best=max((env.state.pool[j] for j in ids),key=lambda h:h.physics['utility'],default=None)
    with target.with_suffix('.tmp').open('wb') as f:pickle.dump((action.signature,len(ids),best),f)
    target.with_suffix('.tmp').replace(target)
    return (c['case_id'],i,len(ids))
if __name__=='__main__':
    max_parts=int(sys.argv[1]) if len(sys.argv)>1 else 8
    data=sorted([c for c in cases() if c['split']=='dev_train' and c['num_parts']<=max_parts and (RUNS/'cache'/(c['case_id']+'.pkl')).exists()],key=lambda c:c['num_parts'])
    with ProcessPoolExecutor(12) as ex:
        for r in ex.map(job,[(c,i) for c in data for i in range(6)]):
            if r:print(r,flush=True)
