"""How long can a recurrent network remember? Recall the first symbol after a delay of N steps.

Each sequence: one of 8 symbols to remember, then N random distractor symbols (8 others), then a query token;
the target is the first symbol (chance: 1/8 = 12.5%). A vanilla RNN and two LSTMs (hidden size 64, same training
budget: Adam with learning rate 1e-3, 2000 steps of 128 sequences, gradient clipping at 1) are trained for each N;
we report the accuracy on 2000 new sequences (3 seeds, mean and min/max).
The two LSTMs differ only in the initial forget-gate bias: 0 (PyTorch's default) and 2 (the forget gate starts at
σ(2) ≈ 0.88: keep the memory by default; Gers et al. 2000, Jozefowicz et al. 2015). With 0 it fails already at N = 20.

Output: assets/lecture08/data/long_memory.json
Run:    .venv/bin/python experiments/long_memory.py   (about 10 minutes on a laptop CPU)
"""
import json
import time

import torch
import torch.nn as nn

from lecture08_common import ROOT

OUT = ROOT / 'assets/lecture08/data/long_memory.json'
DELAYS, SEEDS, STEPS, H = [5, 10, 20, 40, 80, 160], [0, 1, 2], 2000, 64
MODELS = {'rnn': ('rnn', 0), 'lstm0': ('lstm', 0), 'lstm': ('lstm', 2)}   # name: (cell, forget-gate bias at init)
torch.set_num_threads(12)


def make(n, bs, g):
    first = torch.randint(0, 8, (bs, 1), generator=g)
    noise = torch.randint(8, 16, (bs, n), generator=g)
    query = torch.full((bs, 1), 16)
    return torch.cat([first, noise, query], 1), first[:, 0]


class Net(nn.Module):
    def __init__(self, kind, forget_bias=0):
        super().__init__()
        self.emb = nn.Embedding(17, 16)
        self.rnn = (nn.LSTM if kind == 'lstm' else nn.RNN)(16, H, batch_first=True)
        self.out = nn.Linear(H, 8)
        if kind == 'lstm':   # gate order i, f, g, o; PyTorch adds bias_ih and bias_hh
            with torch.no_grad():
                for b in (self.rnn.bias_ih_l0, self.rnn.bias_hh_l0):
                    b[H:2 * H] = forget_bias / 2

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        return self.out(h[:, -1])


res = {'delays': DELAYS, 'seeds': SEEDS, 'steps': STEPS, 'hidden': H, 'models': MODELS, 'acc': {}}
for name, (kind, fb) in MODELS.items():
    res['acc'][name] = []
    for n in DELAYS:
        accs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            net = Net(kind, fb)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            t0 = time.time()
            for step in range(STEPS):
                x, y = make(n, 128, g)
                loss = nn.functional.cross_entropy(net(x), y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                x, y = make(n, 2000, torch.Generator().manual_seed(1000 + seed))
                accs.append((net(x).argmax(1) == y).float().mean().item())
        res['acc'][name].append({'delay': n, 'mean': sum(accs) / len(accs), 'min': min(accs), 'max': max(accs)})
        print(f'{name} N={n}: {[f"{a:.2f}" for a in accs]} ({time.time() - t0:.0f}s per seed)', flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1))
print('wrote', OUT)
