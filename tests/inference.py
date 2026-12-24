"""Run both local policies on the exact same slow-path dev_train snapshot."""
from learning.mine import readcase,cases,backend,seed
from agents.observer import ActiveObserverAgent,Frozen8BAgent,AblationMode
from configs.paths import RUNS,HEADS
import random,numpy as np,json,torch
def main():
    c=next(x for x in cases() if x['case_id']=='everyday_dev_train_011' and x['split']=='dev_train')
    torch.cuda.set_per_process_memory_fraction(.44,0)
    torch.set_num_threads(2)
    model=backend(c['domain'])
    head=json.loads((HEADS/'everyday.json').read_text())
    assert {'policy','verifier'}<=set(model.loaded_roles)
    for mode,agent in [('v2.0',Frozen8BAgent(model,AblationMode.RELICWORLD_FULL)),('v3.0-dev',ActiveObserverAgent(model,head))]:
        e,o,_,_=readcase(c)
        assert not o['done']
        random.seed(seed(c));np.random.seed(seed(c))
        model.images_viewed_count=0
        out=agent.run(e,o)
        row=dict(mode=mode,images=model.images_viewed_count,steps=e.state.step_count,choices=out.get('observation_queries',[]))
        assert row['images']>0 and row['steps']<=e.config.max_steps
        (RUNS/(mode+'_check.json')).write_text(json.dumps(row))
        print(mode,row['images'],row['steps'],len(row['choices']),flush=True)
if __name__=='__main__':main()
