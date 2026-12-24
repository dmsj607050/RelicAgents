from scripts.prepare import *
from agents.observer import *
import random,traceback
def solve(agent,env,act):
    st=env.state
    obs,_,done,_=env.step(act)
    ids=obs['new_candidates']
    if not ids or done or st.vlm_calls_used>=env.config.max_vlm_calls:return 'unchanged'
    cid=max(ids,key=lambda j:st.pool[j].physics['utility'])
    dec=agent._compare_two_branches_vlm(env,st.incumbent_id,cid,st.diagnostic.worst_pairs[0],visual_mode='relicworld')
    h=st.pool[cid].physics; b=st.incumbent.physics
    if dec['switch'] or (h['outlier_penalty']-b['outlier_penalty']<=.12 and h['utility']-b['utility']>=.45 and dec['ans_fwd']=='B' and dec['ans_rev']=='A'):
        env.step(ActionSpec('ADOPT_BRANCH',{'cand_id':cid}))
        return 'accepted'
    return 'rejected'

def branch(agent,env,obs,folder,s):
    # All interventions differ only in query evidence. Charge one slot even to the no-view control.
    st=env.state
    views=[obs['overview_image']]
    acts,rows=survey(agent.backend,st,views)
    menu=repair_menu(env)
    frozen=pickle.dumps(env,protocol=5)
    choices=[]
    folder.mkdir(exist_ok=True,parents=True)
    views[0].save(folder/'global.png')
    for j,(act,row) in enumerate(zip(acts,rows)):
        e=pickle.loads(frozen); imgs=list(views);notes=[]
        if act:
            o,_,_,info=e.step(act);image=o['action_image']
            assert image is not None
            image.save(folder/f'q{j}.png')
            imgs.append(image);notes.append(info['note'])
        else:e.state.step_count+=1
        choice,detail=agent._choose_action_vlm(e,menu,imgs,notes)
        row.update(repair=choice.signature,repair_logits=detail['logits'])
        choices.append(choice)
    # The repair only consumes geometry/cache, the step and the chosen operation.
    # Common random numbers and identical snapshots make duplicate actions reusable.
    results={}
    for choice in choices:
        if choice.signature in results:continue
        e=pickle.loads(frozen);e.state.step_count+=1
        random.seed(s);np.random.seed(s)
        outcome=solve(agent,e,choice)
        results[choice.signature]=(outcome,e.state.incumbent.poses)
    return rows,results

def readcase(c):
    with (RUNS/'cache'/(c['case_id']+'.pkl')).open('rb') as f:return pickle.load(f)
def mine(domain,limit):
    import torch
    torch.cuda.set_per_process_memory_fraction(.44,0)
    torch.set_num_threads(2)
    model=backend(domain)
    print('loaded',model.loaded_roles)
    agent=Frozen8BAgent(model,AblationMode.RELICWORLD_FULL)
    out=RUNS/'mined';out.mkdir(parents=True,exist_ok=True)
    for c in sorted([c for c in cases() if c['split']=='dev_train' and c['domain']==domain],key=lambda c:c['num_parts'])[:limit]:
        cid=c['case_id'];fn=out/(cid+'.json')
        if fn.exists():continue
        if not (RUNS/'cache'/(cid+'.pkl')).exists():continue
        t=time.time()
        env,obs,pts,gt=readcase(c)
        if obs['done']:continue
        rows,results=branch(agent,env,obs,out/cid,seed(c))
        # Freeze decisions and poses before any evaluation.
        with (out/cid/'poses.json').open('w') as f:
            json.dump(results,f,default=lambda x:x.tolist())
        scores={k:float(evaluate_assembly(pts,p,gt,anchor_key=env.state.anchor)['pa']) for k,(_,p) in results.items()}
        for r in rows:
            r['outcome']=results[r['repair']][0];r['pa']=scores[r['repair']]
            r['delta']=r['pa']-rows[0]['pa']
        tmp=fn.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(case=cid,parent=c['parent'],domain=domain,split=c['split'],rows=rows,seconds=time.time()-t)))
        tmp.replace(fn)
        print(cid,len(rows),len(results),min(x['delta'] for x in rows),max(x['delta'] for x in rows),round(time.time()-t,1),flush=True)
if __name__=='__main__':mine(sys.argv[1],int(sys.argv[2]))
