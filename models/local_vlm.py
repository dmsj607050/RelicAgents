"""Fresh chat per decision. Local weights only. No network client."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
import time, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from models.fonts import bold
from models.weights import weight_files, weights_sha256
C = np.array([[88, 119, 156], [213, 68, 37], [0, 145, 102], [0, 153, 229], [245, 167, 29], [134, 80, 175], [171, 112, 84]])

def render(P, az=0, el=30, origin=None, radius=None, size=248, shaded=None):
    x = np.vstack(list(P.values()))
    if origin is None:
        origin = (x.min(0) + x.max(0)) / 2
    if radius is None:
        radius = np.linalg.norm(x - origin, axis=1).max()
    (a, b) = np.radians([az, el])
    u = np.array([-np.sin(a), np.cos(a), 0])
    w = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    proj = (x - origin) @ np.array([u, -np.cross(w, u), w]).T
    xy = np.rint((0.5 + 0.46 * proj[:, :2] / radius) * size).astype(int)
    rgb = np.repeat([C[(int(k) - 1) % len(C)] for k in P], [len(v) for v in P.values()], axis=0)
    if shaded is not None:
        n = np.vstack([shaded[k] for k in P])
        rgb = np.uint8(rgb * (0.57 + 0.43 * abs(n @ w))[:, None])
    im = np.full((size, size, 3), 248, np.uint8)
    ids = proj[:, 2].argsort()
    ids = ids[(xy[ids].min(1) > 0) & (xy[ids].max(1) < size - 1)]
    (x, y) = xy[ids].T
    for (i, j) in [(1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)]:
        im[y + j, x + i] = rgb[ids]
    return Image.fromarray(im)

def board(layouts, views=((0, 85), (75, 30), (210, -30)), size=220, labels=None, shades=None):
    labels = labels or 'ABCDEFGHIJK'
    points = np.vstack([p for P in layouts for p in P.values()])
    mu = (points.min(0) + points.max(0)) * 0.5
    r = np.linalg.norm(points - mu, axis=1).max()
    im = Image.new('RGB', (size * len(views) + 54, size * len(layouts)), 'white')
    font = bold(32)
    for (j, p) in enumerate(layouts):
        ImageDraw.Draw(im).text((8, j * size + size // 2 - 22), labels[j], font=font, fill='#142c4d')
        for (k, v) in enumerate(views):
            im.paste(render(p, *v, mu, r, size, None if shades is None else shades[j]), (54 + k * size, j * size))
    return im

class Model:

    def __init__(self):
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch
        self.torch = torch
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(489)
        torch.set_num_threads(2)
        d = Path(os.environ['BRONZE_WEIGHTS'])
        # Hash once per loaded model so repeated cases can be traced to the
        # exact local weights without re-reading the file on every decision.
        shards=weight_files(d)
        self.weights_hash=weights_sha256(d)
        self.p = AutoProcessor.from_pretrained(str(d), local_files_only=True)
        adapter=os.environ.get('BRONZE_CRITIC_ADAPTER')
        self.has_adapter=bool(adapter)
        self.adapter_info=None
        if adapter:
            if self.device.type!='cuda':
                raise RuntimeError('The experimental NF4 critic adapter currently requires CUDA; omit the adapter for CPU inference.')
            from transformers import BitsAndBytesConfig
            from peft import PeftModel
            quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
            base=Qwen3VLForConditionalGeneration.from_pretrained(str(d),local_files_only=True,
                quantization_config=quant,device_map={'':0},torch_dtype=torch.bfloat16,attn_implementation='sdpa')
            self.m=PeftModel.from_pretrained(base,adapter,is_trainable=False).eval()
            weights=Path(adapter)/'adapter_model.safetensors'
            self.adapter_info=dict(path=str(Path(adapter).resolve()),sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                                   scope='visual blind critic only',quantization='nf4')
            return
        if self.device.type=='cpu':
            # Full-precision CPU fallback avoids a CUDA requirement. It can be
            # significantly slower and needs enough host RAM for the model.
            self.m=Qwen3VLForConditionalGeneration.from_pretrained(str(d),local_files_only=True,
                dtype=torch.float32,device_map={'':'cpu'},attn_implementation='sdpa').eval()
            self.m.tie_weights()
            return
        if len(shards)>1:
            self.m=Qwen3VLForConditionalGeneration.from_pretrained(str(d),local_files_only=True,
                torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
            return
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(str(d), local_files_only=True)
        cfg._attn_implementation = 'sdpa'
        with init_empty_weights():
            self.m = Qwen3VLForConditionalGeneration(cfg)
        state = {}
        with (d / 'model.safetensors').open('rb') as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
            offset = f.tell()
            for (k, t) in header.items():
                if k == '__metadata__':
                    continue
                (a, b) = t['data_offsets']
                assert t['dtype'] == 'BF16'
                f.seek(offset + a)
                x = torch.empty(t['shape'], dtype=torch.bfloat16, device='cuda').view(-1)
                for s in range(0, b - a, 1 << 24):
                    buf = bytearray(f.read(min(1 << 24, b - a - s)))
                    x[s // 2:(s + len(buf)) // 2].copy_(torch.frombuffer(buf, dtype=torch.bfloat16))
                state[k] = x.view(t['shape'])
        r = self.m.load_state_dict(state, strict=False, assign=True)
        print('load', r, flush=True)
        assert not r.unexpected_keys and set(r.missing_keys) <= {'lm_head.weight'}
        self.m.tie_weights()
        self.m = self.m.to('cuda').eval()

    def decide(self, role, images, question, options='AB',use_adapter=False):
        t = time.perf_counter()
        msg = [dict(role='system', content=[dict(type='text', text=role)]), dict(role='user', content=[*[dict(type='image', image=im) for im in images], dict(type='text', text=question + '仅回答一个选项字母。')])]
        data = self.p.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(self.device)
        ids = [self.p.tokenizer.encode(c, add_special_tokens=False) for c in options]
        assert all((len(x) == 1 for x in ids))
        from contextlib import nullcontext
        context=self.m.disable_adapter() if self.has_adapter and not use_adapter else nullcontext()
        with context,self.torch.inference_mode():
            logits = self.m(**data, use_cache=False, logits_to_keep=1).logits[0, -1, [x[0] for x in ids]].float().tolist()
        return dict(role=role, question=question, options=options, logits=logits, answer=options[int(np.argmax(logits))], tokens=data.input_ids.shape[1], seconds=time.perf_counter() - t,
                    adapter_used=bool(self.has_adapter and use_adapter))
