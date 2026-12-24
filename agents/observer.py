"""Inference only. The observer cannot read reference poses or post-action scores."""
from pathlib import Path
import sys, json, copy
import numpy as np
from configs.paths import ROOT, RUNS, BASE, DEV, HEADS
from relicworld.agent import Frozen8BAgent, LocalQwen3VLBackend, AblationMode
from relicworld.actions import ActionSpec,select_diverse_op_menu,generate_legal_actions
from relicworld.pomdp import ACTION_COSTS
from relicworld.renderer import render_global_multiview

def backend(domain):
    w=ROOT/'checkpoints/v2'
    paths=[w/(domain+'_'+k) for k in ('policy','verifier')]
    if not all((p/'adapter_model.safetensors').is_file() for p in paths): raise FileNotFoundError(paths)
    return LocalQwen3VLBackend(BASE,
        policy_adapter_path=paths[0],verifier_adapter_path=paths[1])

def queries(st,seen=()):
    out=[(None,0,{},'skip')]
    for rank,c in enumerate(st.conflict_map.seam_conflicts[:3],1):
        p=tuple(c['pair'])
        for m in ('zoom','normal','orthogonal'):
            a=ActionSpec('OBSERVE_SEAM_ZOOM',{'pair':p}) if m=='zoom' else ActionSpec('OBSERVE_CROSS_SECTION',{'pair':p,'plane_mode':m})
            a.description=f'{m} pair {p}'
            if (st.incumbent_id,a.signature) not in seen:out.append((a,rank,c,m))
    a=ActionSpec('OBSERVE_CONFLICT_MAP',{},'global conflicts')
    if (st.incumbent_id,a.signature) not in seen:out.append((a,0,{},'global'))
    return out

def survey(model,st,images,seen=()):
    opts=queries(st,seen)
    desc=[]
    for a,r,c,m in opts:
        if not a:desc.append('不追加观察，直接决策');continue
        desc.append(f'{a.description}  '+(f"穿插={c['intrusion']:.3f} 未接触={c['unsealed_mean']:.3f} 支持={c['frac_support']:.3f}" if c else '全局冲突图'))
    z=np.zeros(len(opts));letters='ABCDEFGHIJK'[:len(opts)]
    for order in [range(len(opts)),range(len(opts)-1,-1,-1)]:
        prompt=f'子目标 {st.subgoal.phase}。选择最有助于下一次修复的观测，已有足够证据则跳过。zoom 放大，normal 常规截面，orthogonal 正交截面。\n'
        prompt+='\n'.join(ch+'. '+desc[i] for ch,i in zip(letters,order))
        res=model.decide_options('根据碎片图和接缝诊断选择一个选项，只输出字母。',prompt,images=images[-2:],options=letters,adapter_role='policy')
        z[list(order)]+=np.array(res['logits'])/2
    z-=z[0]
    rows=[]
    for (a,r,c,m),prior in zip(opts,z):
        row=dict(query=a.signature if a else 'skip',rank=r,mode=m,prior=float(prior),cost=ACTION_COSTS[a.action_type] if a else 0.)
        f=[1.,float(prior),float(r==2),float(r==3),float(c.get('intrusion',0)),float(c.get('unsealed_mean',0)),float(c.get('frac_support',0)),float(st.incumbent.physics['sealed_ratio']),float(st.incumbent.physics['intrusion']),len(st.analyses)/20]
        row['x']=[x*int(m==k) for k in ('zoom','normal','orthogonal','global') for x in f]
        rows.append(row)
    return [v[0] for v in opts],rows

def repair_menu(env):
    st=env.state
    legal=generate_legal_actions(st,cost_lambda=env.config.cost_lambda)
    return select_diverse_op_menu(legal,max_ops=5,deprioritize_types=st.memory.rejected_families)+[ActionSpec('COMMIT_AND_STOP',{},'Accept current incumbent layout and finish episode')]

def select(rows,head=None,price=1.0,primary=False):
    # Outputs are in PA percentage points. Null observation has exactly zero utility.
    if head is None: vals=[r['prior'] for r in rows]
    else: vals=[float(np.dot(head['weights'],r['x']))-price*r['cost'] for r in rows]
    return max((i for i,r in enumerate(rows) if not primary or r['rank']<=1),key=vals.__getitem__),vals

class ActiveObserverAgent(Frozen8BAgent):
    def __init__(self,model,head=None,price=1.,primary=False):
        super().__init__(model,AblationMode.RELICWORLD_FULL)
        self.head=head;self.price=price;self.primary=primary
    def run(self,env,obs):
        self.seen=set();self.pending=False;self.log=[];self.last=None
        out=super().run(env,obs)
        out['observation_queries']=self.log
        return out
    def _choose_action_vlm(self,env,menu,obs_images,obs_notes):
        st=env.state
        if self.last!=st.incumbent_id:
            obs_images[:]=[render_global_multiview(st.analyses,st.incumbent.poses,views=((0.,82.),(65.,24.)),size=280,show_ids=True)]
            self.last=st.incumbent_id
        if not self.pending and env.config.max_steps-st.step_count>=3 and st.vlm_calls_used<env.config.max_vlm_calls:
            acts,rows=survey(self.backend,st,obs_images,self.seen)
            idx,v=select(rows,self.head,self.price,self.primary)
            self.log.append(dict(step=st.step_count,selected=rows[idx]['query'],rank=rows[idx]['rank'],scores=v,menu=[r['query'] for r in rows]))
            if idx:
                self.pending=True;self.seen.add((st.incumbent_id,acts[idx].signature))
                return acts[idx],{}
        self.pending=False
        return super()._choose_action_vlm(env,repair_menu(env),obs_images,obs_notes)
