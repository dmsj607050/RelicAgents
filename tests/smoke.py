from scripts.prepare import *
import subprocess,tempfile
from learning.mine import readcase
with tempfile.TemporaryDirectory(dir=RUNS) as t:
    path=Path(t)
    c=next(c for c in sorted(cases(),key=lambda c:c['num_parts']) if c['split']=='dev_train' and (RUNS/'cache'/(c['case_id']+'.pkl')).is_file() and readcase(c)[1]['done'])
    e,*_=readcase(c)
    files=[]
    for k,m in e.state.meshes.items():
        f=path/(k+'.ply');m.export(str(f));files.append(str(f))
    out=path/'deploy'
    subprocess.run([sys.executable,'-B','-m','scripts.reassemble','--domain',c['domain'],'--out',str(out),*files],check=True)
    assert len(json.loads((out/'poses.json').read_text()))==len(files)
    print(c['case_id'],(out/'model.ply').stat().st_size,json.loads((out/'trace.json').read_text())['route'])
