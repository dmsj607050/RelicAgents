from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
def path(key,default):
    return Path(os.environ.get('RELIC_'+key,default)).expanduser().resolve()
BASE=path('BASE',ROOT/'models/Qwen3-VL-8B-Instruct')
BREAKING_BAD=path('BREAKING_BAD',ROOT/'datasets/breaking_bad_original')
DEV=path('DEV',ROOT/'datasets/dev')
RUNS=path('RUNS',ROOT/'outputs')
HEADS=path('HEADS',ROOT/'checkpoints/v3-dev')
FEEDBACK=path('FEEDBACK',RUNS/'isolated')
