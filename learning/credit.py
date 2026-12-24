"""Train-only expected one-step return. Factor views x repairs, holding verifier fixed."""
from learning.mine import *
def probs(logits):
    z=np.asarray(logits,float);p=np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)
def contrast(logits,rewards):
    p=probs(logits)
    return (p-p[0])@np.asarray(rewards,float)
def credit(domain):
    import torch
    torch.cuda.set_per_process_memory_fraction(.44,0);torch.set_num_threads(2)
    agent=Frozen8BAgent(backend(domain),AblationMode.RELICWORLD_FULL)
    out=RUNS/'isolated';out.mkdir(exist_ok=True)
    for c in cases():
        if c['split']!='dev_train' or c['domain']!=domain:continue
        cid=c['case_id'];target=out/(cid+'.json');src=RUNS/'mined'/target.name
        if target.exists() or not src.exists():continue
        d=json.loads(src.read_text());rows=d['rows']
        env,obs,pts,gt=readcase(c);st=env.state;ops=repair_menu(env)
        files=[RUNS/'matrix'/cid/f'{i}.pkl' for i in range(len(ops))]
        if not all(f.exists() for f in files):continue
        results=[]
        for a,f in zip(ops,files):
            signature,n,h=pickle.loads(f.read_bytes());assert signature==a.signature
            ok=False
            if h is not None:
                branch=copy.copy(env);bs=branch.state=copy.copy(st);bs.pool=copy.deepcopy(st.pool)
                h.cand_id=len(bs.pool);bs.pool.append(h)
                dec=agent._compare_two_branches_vlm(branch,st.incumbent_id,h.cand_id,st.diagnostic.worst_pairs[0],visual_mode='relicworld')

                b=st.incumbent.physics;p=h.physics
                ok=bool(dec['switch'] or (p.get('outlier_penalty',0)-b.get('outlier_penalty',0)<=.12 and p['utility']-b['utility']>=.45 and dec['ans_fwd']=='B' and dec['ans_rev']=='A'))
            results.append((signature,n,ok,h.poses if h else st.incumbent.poses))
        def pa(p):return float(evaluate_assembly(pts,p,gt,anchor_key=st.anchor)['pa'])
        base=pa(st.incumbent.poses)
        rewards=[]
        for k,n,ok,p in results:
            raw=pa(p)
            rewards.append(dict(action=k,novel=n,accepted=ok,raw=raw,verified=raw if ok else base))
        logits=[r['repair_logits'] for r in rows]
        for key in ('verified','raw'):
            for r,v in zip(rows,contrast(logits,[x[key]-base for x in rewards])):r[key]=float(v)
        d.update(rewards=rewards,base=base)
        target.write_text(json.dumps(d))
        print(cid,base,[(k,round(max(abs(r[k]) for r in rows),4)) for k in ('verified','raw')],flush=True)
if __name__=='__main__':credit(sys.argv[1])
