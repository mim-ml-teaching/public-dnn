"""Induction heads in a toy (lecture 9), after Olsson et al. (2022), "In-context learning and induction heads".

Attention-only transformers (no MLPs: embeddings + position embeddings, attention blocks on a residual stream,
unembedding), 1 layer and 2 layers, 4 heads each, d = 64, trained on toy sequences that contain a repeat:
    [noise of length P] [s] [s] [noise …]      s: L random symbols (a–z, A–Z), L = 10…30, P = 0…20,
total length 80. Only the second copy of s is predictable, and only by copying: find the earlier occurrence of the
current symbol and predict the symbol that followed it ([A][B] … [A] → [B]). P and L vary, so a fixed offset learned
from the position embeddings does not work.

Why a toy: on our book a small character model trained for 2000 steps (16M characters) did not form an induction head
(checked: repeated random letters and repeated real passages were not predicted better the second time); Olsson et al.
see them form after far more training tokens.

Records the loss per position on test sequences (P = 0, L = 30), the loss on the second copy during training (the
sudden drop), per-head scores (attention to the previous position; attention to the position just after the earlier
occurrence of the current symbol) and the attention maps of all heads on one example.

Output: assets/lecture09/data/induction.json
Run:    .venv/bin/python experiments/induction_heads.py      (a few minutes on a laptop CPU)
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from char_transformer import Block
from lecture08_common import ROOT

OUT = ROOT / 'assets/lecture09/data'
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
SYM = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
V, T, D, HEADS, STEPS, BATCH, LTEST = len(SYM), 80, 64, 4, 6000, 64, 30
LN2 = math.log(2)


class AttnOnly(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block(D, HEADS, mlp=False) for _ in range(layers)])
        self.ln = nn.LayerNorm(D)
        self.out = nn.Linear(D, V)

    def forward(self, x, weights=None):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        for b in self.blocks:
            h = b(h, weights)
        return self.out(self.ln(h))


def make(n, g, P=None, L=None):
    x = torch.randint(0, V, (n, T), generator=g)
    for i in range(n):
        p = int(torch.randint(0, 21, (1,), generator=g)) if P is None else P
        l = int(torch.randint(10, 31, (1,), generator=g)) if L is None else L
        x[i, p + l:p + 2 * l] = x[i, p:p + l]
    return x


TEST = make(500, torch.Generator().manual_seed(123), P=0, L=LTEST)


@torch.no_grad()
def per_position(model):
    model.eval()
    loss = F.cross_entropy(model(TEST[:, :-1]).transpose(1, 2), TEST[:, 1:], reduction='none') / LN2
    model.train()
    return loss.mean(0).tolist()    # entry j = loss of predicting position j + 2 (1-based)


@torch.no_grad()
def head_scores(model):
    ws = []
    model.eval()
    model(TEST[:100], ws)
    model.train()
    i = torch.arange(LTEST, 2 * LTEST)                         # queries in the second copy (0-based positions)
    out = [{'prev': a[:, :, i, i - 1].mean((0, 2)).tolist(), 'induction': a[:, :, i, i - LTEST + 1].mean((0, 2)).tolist()} for a in ws]
    n = 2 * LTEST + 4
    example = {'text': ''.join(SYM[c] for c in TEST[0, :n].tolist()),
               'maps': [[[[round(v, 3) for v in row[:n]] for row in a[0, h, :n].tolist()] for h in range(HEADS)] for a in ws]}
    return out, example


def run(layers):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = AttnOnly(layers)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    curve = []
    for step in range(STEPS + 1):
        if step % 50 == 0:
            pp = per_position(model)
            curve.append({'step': step, 'first': float(np.mean(pp[2:LTEST - 1])), 'second': float(np.mean(pp[LTEST:2 * LTEST - 1]))})
            if step % 1000 == 0:
                print(f'{layers} layer(s), step {step}: first copy {curve[-1]["first"]:.2f}, second {curve[-1]["second"]:.2f} bits', flush=True)
        if step == STEPS:
            break
        x = make(BATCH, g)
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores, example = head_scores(model)
    return {'layers': layers, 'params': sum(p.numel() for p in model.parameters()), 'curve': curve,
            'repeat': per_position(model), 'scores': scores, 'example': example}


if __name__ == '__main__':
    res = {'L': LTEST, 'T': T, 'vocab': V, 'steps': STEPS, 'uniform': math.log2(V)}
    res['one'] = run(1)
    res['two'] = run(2)
    for k in ['one', 'two']:
        print(k, 'scores', [[round(v, 2) for v in s['prev']] for s in res[k]['scores']], [[round(v, 2) for v in s['induction']] for s in res[k]['scores']])
    (OUT / 'induction.json').write_text(json.dumps(res, ensure_ascii=False))
    print('wrote', OUT / 'induction.json')
