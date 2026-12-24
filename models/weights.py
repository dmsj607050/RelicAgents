"""Discover and hash local, single-file or indexed sharded safetensors."""
import hashlib
import json
from pathlib import Path

def weight_files(directory):
    root=Path(directory)
    single=root/'model.safetensors'
    if single.is_file():return [single]
    index=root/'model.safetensors.index.json'
    data=json.loads(index.read_text(encoding='utf8'))
    mapping=data.get('weight_map')
    if not isinstance(mapping,dict) or not mapping:raise ValueError('empty weight map')
    names=sorted(set(mapping.values()))
    if any(not isinstance(n,str) or Path(n).name!=n or not n.endswith('.safetensors') for n in names):
        raise ValueError('invalid shard name')
    result=[root/n for n in names]
    if not all(p.is_file() for p in result):raise FileNotFoundError('missing model shard')
    return result

def weights_sha256(directory):
    files=weight_files(directory)
    # Preserve the established single-file digest. For shards include names to
    # make the digest independent of directory while binding the sequence.
    h=hashlib.sha256()
    for p in files:
        if len(files)>1:h.update((p.name+'\0').encode('utf8'))
        with p.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
