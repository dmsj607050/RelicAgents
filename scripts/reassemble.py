"""Local deployment. Only explicit fragment files are loaded. No evaluation module."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,random
from agents.observer import *
from relicworld import RelicWorldConfig,RelicWorldEnv
def main():
    import trimesh
    ap=argparse.ArgumentParser()
    ap.add_argument('--domain',required=True,choices=['artifact','everyday'])
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--mode',default='v2.0',choices=['geometry','v2.0','direct','v3.0-dev','primary'])
    ap.add_argument('--seed',type=int,default=41)
    ap.add_argument('files',nargs='+',type=Path)
    a=ap.parse_args()
    if len(set(f.resolve() for f in a.files))!=len(a.files) or len(a.files)<2:ap.error('Specify distinct fragment meshes')
    meshes={str(i+1):trimesh.load(str(f),force='mesh',process=False) for i,f in enumerate(a.files)}
    if any(not isinstance(m,trimesh.Trimesh) or not len(m.faces) for m in meshes.values()):ap.error('Triangular meshes required')
    a.out.mkdir(parents=True,exist_ok=False)
    n=len(meshes);random.seed(a.seed);np.random.seed(a.seed)
    env=RelicWorldEnv(RelicWorldConfig(seed=a.seed,max_steps=5 if n<=12 else 4,beam_width=6 if n<=10 else 4,keep=5 if n<=10 else 4,refine_steps=3))
    obs,_=env.reset(meshes,render_initial_obs=True)
    log=[]
    if a.mode!='geometry' and not obs['done']:
        import torch
        torch.cuda.set_per_process_memory_fraction(.44,0);torch.set_num_threads(2)
        m=backend(a.domain)
        head=json.loads((HEADS/(a.domain+'.json')).read_text()) if a.mode in ['v3.0-dev','primary'] else None
        agent=Frozen8BAgent(m,AblationMode.RELICWORLD_FULL) if a.mode=='v2.0' else ActiveObserverAgent(m,head,primary=a.mode=='primary')
        log=agent.run(env,obs).get('observation_queries',[])
    poses=env.state.incumbent.poses
    (a.out/'poses.json').write_text(json.dumps({k:v.tolist() for k,v in poses.items()}))
    (a.out/'trace.json').write_text(json.dumps(dict(files=a.files,mode=a.mode,seed=a.seed,domain=a.domain,route=obs['route'],queries=log,attempts=env.state.memory.attempts),default=str,indent=2))
    parts=[]
    for k,m in meshes.items():
        m=m.copy();m.apply_transform(poses[k]);m.visual.face_colors=np.random.default_rng(int(k)).integers(60,245,size=3,dtype=np.uint8)
        parts.append(m)
    trimesh.util.concatenate(parts).export(str(a.out/'model.ply'))
if __name__=='__main__':main()
