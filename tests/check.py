"""Validate standalone release files and print a reproducible tree digest."""
import json,hashlib,sys
from configs.paths import ROOT,BASE,BREAKING_BAD,DEV,HEADS
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def check():
    docs=json.loads((DEV/'manifest.json').read_text())
    assert docs['official_split_only']=='train' and not docs['val_overlap']
    for c in docs['cases']:
        for f in c['files']:assert (DEV/f).is_file(),f
    n=0
    for d,num in [('artifact',3651),('everyday',7679)]:
        for rel in ['v1/'+d,'v2/'+d+'_policy','v2/'+d+'_verifier']:
            for name in ('adapter_config.json','adapter_model.safetensors'):
                p=ROOT/'checkpoints'/rel/name
                assert p.stat().st_size>0,p
        head=json.loads((HEADS/(d+'.json')).read_text())
        assert head['domain']==d and len(head['weights'])==40
        kb=json.loads((ROOT/'checkpoints/geometry'/(d+'.json')).read_text())
        for k,h in kb['code_version'].items():
            assert digest(ROOT/'geometry'/(k.split('.')[-1]+'.py')).startswith(h),k
        folder=ROOT/'datasets/geometry'
        rows=[json.loads(x) for x in (folder/(d+'.jsonl')).read_text().splitlines()]
        assert len(rows)==num==len(set(r['sample_key'] for r in rows))
        for r in rows:
            for val in r.values():
                if isinstance(val,dict):
                    for k in ['iso_img_fwd','iso_img_rev']:
                        if k in val:
                            path=folder/val[k]
                            assert path.is_file() and path.resolve().is_relative_to(folder.resolve()),path
                            n+=1
    assert n==12882,n
    print('dev',len(docs['cases']),'static images',n)
    base=BASE/'model.safetensors.index.json'
    if base.is_file():
        shards=set(json.loads(base.read_text())['weight_map'].values())
        for f in [*shards,'config.json','tokenizer.json']:assert (BASE/f).stat().st_size>0,f
        print('base shards',len(shards))
        if '--weights' in sys.argv:
            for line in (ROOT/'docs/base.sha256').read_text().splitlines():
                sha,name=line.split();assert digest(BASE/name)==sha,name
            print('Base SHA256 verified')
    else:print('base not installed. Set RELIC_BASE for 8B inference.')
    print('official data', (BREAKING_BAD/'data_split').is_dir())
    paths=[ROOT/'relic.py',ROOT/'requirements.txt',ROOT/'README.md']
    for folder in ['geometry','learning','agents','scripts','tests','relicworld','configs','evaluation','models','checkpoints','docs','datasets']:
        paths.extend(f for f in (ROOT/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts and not (ROOT/'models/Qwen3-VL-8B-Instruct') in f.parents and not (ROOT/'datasets/breaking_bad_original') in f.parents)
    h=hashlib.sha256()
    for p in sorted(paths,key=lambda p:p.relative_to(ROOT).as_posix()):
        h.update((p.relative_to(ROOT).as_posix()+' '+digest(p)+'\n').encode())
    print('common tree',len(paths),h.hexdigest())
    if '--strict' in sys.argv and not base.is_file():raise SystemExit('Base required')
if __name__=='__main__':check()
