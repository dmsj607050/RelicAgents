from learning.mine import *
def pilot(domain,modes,count):
    if not set(modes.split(',')) <= {'v2.0','v3.0-dev','primary','direct'}:raise ValueError('Invalid mode')
    import torch
    torch.cuda.set_per_process_memory_fraction(.44,0);torch.set_num_threads(2)
    model=backend(domain)
    calls=[];fn=model.decide_options
    def counter(*a,**k):
        calls.append(k.get('adapter_role'))
        return fn(*a,**k)
    model.decide_options=counter
    val=sorted([c for c in cases() if c['split']=='dev_val' and c['domain']==domain and c['num_parts']>=3],key=lambda c:(c['num_parts'],c['case_id']))
    for mode in modes.split(','):
        head=None
        if mode in ['v3.0-dev','primary']:
            head=json.loads((HEADS/f'{domain}.json').read_text())
            assert head['domain']==domain and not set(head['parents']) & {v['parent'] for v in val}
        agent=Frozen8BAgent(model,AblationMode.RELICWORLD_FULL) if mode=='v2.0' else ActiveObserverAgent(model,head,primary=mode=='primary')
        folder=RUNS/'pilot'/mode;folder.mkdir(parents=True,exist_ok=True)
        n=0
        for c in val:
            if n>=count:break
            e,o,pts,gt=readcase(c)
            if o['done']:continue
            n+=1
            cid=c['case_id'];file=folder/(cid+'.json')
            if file.exists():continue
            calls.clear();model.images_viewed_count=0
            random.seed(seed(c));np.random.seed(seed(c))
            t=time.time()
            print('start',mode,cid,c['num_parts'],flush=True)
            out=agent.run(e,o)
            elapsed=time.time()-t
            poses=e.state.incumbent.poses
            file.with_suffix('.poses').write_text(json.dumps(poses,default=lambda x:x.tolist()))
            res=evaluate_assembly(pts,poses,gt,anchor_key=e.state.anchor)
            log=out.get('observation_queries',[])
            row=dict(case=cid,domain=domain,n=c['num_parts'],mode=mode,pa=res['pa'],seconds=elapsed,calls=len(calls),images=model.images_viewed_count,queries=log,attempts=e.state.memory.attempts,steps=e.state.step_count)
            # Publish only complete runs, including their matching pose files.
            tmp=file.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,default=str));tmp.replace(file)
            print(cid,res['pa'],len(calls),[z['rank'] for z in log],round(elapsed,2),flush=True)
if __name__=='__main__':pilot(sys.argv[1],sys.argv[2],int(sys.argv[3]))
