"""RelicAgents single entry point. Run from the project root."""
from pathlib import Path
import sys,os,subprocess,json
from configs.paths import ROOT,BASE,DEV,BREAKING_BAD,RUNS
COMMANDS={
 'assemble':'scripts.reassemble','prepare':'scripts.prepare','matrix':'learning.matrix',
 'mine':'learning.mine','credit':'learning.credit','fit':'learning.fit',
 'pilot':'evaluation.pilot','audit':'evaluation.audit','train':'learning.train_policy',
 'trajectories':'learning.trajectories','train-static':'learning.train_static',
 'build-kb':'learning.build_kb','check':'tests.check','smoke':'tests.smoke','test':'unittest','test-model':'tests.inference'}
EVAL={'geometry':'evaluation.geometry_baseline','v1.0':'evaluation.static','v2.0':'evaluation.stable'}
def main():
    args=sys.argv[1:]
    if not args or args[0] in ['help','-h','--help']:
        print('python relic.py COMMAND [options]\n'+', '.join(COMMANDS)+'\nevaluate {geometry,v1.0,v2.0} {artifact,everyday} [options]\npilot DOMAIN v2.0,direct,v3.0-dev COUNT\nversions')
        return 0
    name=args.pop(0)
    if name=='versions':
        for k,v in json.loads((ROOT/'configs/releases.json').read_text()).items():print(k,v['name'],v['role'])
        return 0
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1')
    RUNS.mkdir(parents=True,exist_ok=True)
    if name=='evaluate':
        if len(args)<2 or args[0] not in EVAL or args[1] not in ['artifact','everyday']:raise SystemExit('evaluate {geometry,v1.0,v2.0} {artifact,everyday} [options]')
        version,domain,*args=args
        module=EVAL[version]
        ck=ROOT/'checkpoints';data=ROOT/'datasets/geometry'/(domain+'.jsonl')
        base=['--weights',str(BASE),'--use-nf4']
        if version=='geometry':opts=['--subset',domain,'--kb',str(ck/'geometry'/(domain+'.json')),'--skip-vlm']
        elif version=='v1.0':opts=base+['--adapter',str(ck/'v1'/domain),'--cpu-jsonl',str(data),'--prefix',domain+'_v1']
        else:opts=base+['--subset',domain,'--geometry-jsonl',str(data),'--policy-adapter',str(ck/'v2'/(domain+'_policy')),'--verifier-adapter',str(ck/'v2'/(domain+'_verifier'))]
        args=opts+['--out-dir',str(RUNS/version/domain)]+args
    else:
        if name not in COMMANDS:raise SystemExit('Unknown command. See python relic.py --help')
        module=COMMANDS[name]
        if name=='test':args=['discover','-s',str(ROOT/'tests'),'-v']+args
        if name in ['train','train-static'] and '--weights' not in args:args+=['--weights',str(BASE)]
        if name=='trajectories':args=['--data-root',str(BREAKING_BAD),'--dev-manifest',str(DEV/'manifest.json')]+args
        if name=='fit':env.setdefault('RELIC_HEADS',str(RUNS/'trained_heads'))
    return subprocess.call([sys.executable,'-B','-u','-m',module,*args],env=env)
if __name__=='__main__':sys.exit(main())
