"""Memorize one image from pixel coordinates (lecture 9, positional encoding; an old exam task).

The network gets the coordinates (x, y) of a pixel and must output its colour (r, g, b). Same MLP (3 hidden layers of
256, ReLU), same training (full batch, Adam, 3000 steps); only the input representation changes:
  * raw:        (x, y) ∈ [0, 1]², two numbers;
  * sinusoidal: for each coordinate sin(2^k π x), cos(2^k π x), k = 0…7 (32 numbers): the transformer's
                positional encoding idea, frequencies in a geometric progression;
  * learned:    a trainable vector of 16 numbers for each of the 128 x values and each of the 128 y values
                (an embedding table per coordinate, like learned position embeddings).
Image: Chelsea the cat (scikit-image sample data, CC0; assets/lecture06/chelsea.jpg), centre crop, 128 × 128.

Output: assets/lecture09/posenc/{target,raw,sinusoidal,learned}.png, assets/lecture09/data/posenc_image.json (PSNR)
Run:    .venv/bin/python experiments/posenc_image.py      (a few minutes on a laptop CPU)
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from lecture08_common import ROOT

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
OUT = ROOT / 'assets/lecture09'
(OUT / 'posenc').mkdir(parents=True, exist_ok=True)
(OUT / 'data').mkdir(parents=True, exist_ok=True)
N, STEPS, K = 128, 3000, 8

img = Image.open(ROOT / 'assets/lecture06/chelsea.jpg').convert('RGB')
w, h = img.size
s = min(w, h)
img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((N, N), Image.LANCZOS)
target = torch.tensor(np.asarray(img), dtype=torch.float32).reshape(-1, 3) / 255
img.save(OUT / 'posenc/target.png')
iy, ix = torch.meshgrid(torch.arange(N), torch.arange(N), indexing='ij')
ix, iy = ix.reshape(-1), iy.reshape(-1)
xy = torch.stack([ix, iy], 1).float() / (N - 1)


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'learned':
            self.ex, self.ey = nn.Embedding(N, 16), nn.Embedding(N, 16)
        d_in = {'raw': 2, 'sinusoidal': 4 * K, 'learned': 32}[kind]
        self.mlp = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3), nn.Sigmoid())

    def features(self):
        if self.kind == 'raw':
            return xy
        if self.kind == 'learned':
            return torch.cat([self.ex(ix), self.ey(iy)], 1)
        f = (2.0 ** torch.arange(K)) * math.pi                                   # K frequencies
        a = xy[:, :, None] * f                                                   # pixels × 2 × K
        return torch.cat([a.sin(), a.cos()], 2).reshape(len(xy), -1)

    def forward(self):
        return self.mlp(self.features())


res = {'size': N, 'steps': STEPS, 'K': K}
for kind in ['raw', 'sinusoidal', 'learned']:
    torch.manual_seed(0)
    net = Net(kind)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    curve = []
    for step in range(STEPS + 1):
        loss = ((net() - target) ** 2).mean()
        if step % 100 == 0:
            curve.append({'step': step, 'psnr': -10 * math.log10(loss.item())})
        if step == STEPS:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (100, 500):
            Image.fromarray((net().detach().reshape(N, N, 3).numpy() * 255).round().astype(np.uint8)).save(OUT / f'posenc/{kind}_{step}.png')
    out = net().detach().reshape(N, N, 3).numpy()
    Image.fromarray((out * 255).round().astype(np.uint8)).save(OUT / f'posenc/{kind}.png')
    res[kind] = {'psnr': curve[-1]['psnr'], 'curve': curve, 'params': sum(p.numel() for p in net.parameters())}
    print(kind, f"PSNR {curve[-1]['psnr']:.1f} dB")
(OUT / 'data/posenc_image.json').write_text(json.dumps(res, indent=1))
