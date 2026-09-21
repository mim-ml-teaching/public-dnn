"""Mixture of experts: more parameters, the same compute per token (lecture 10).

The 0.83M character transformer of experiments/scaling_data.py (d = 128, 4 layers, 4 heads) on the Doyle corpus, with
every MLP replaced by 8 experts of the same size and a router that sends each token to one of them (top-1, Switch
Transformer style, Fedus et al. 2021): output = g_i(x) * expert_i(x) for the chosen i, with g = softmax(W_r x).
Load-balancing loss: 0.01 * E * sum_i f_i P_i (f_i: fraction of tokens sent to expert i, P_i: its mean router
probability), added to the language-modelling loss.
Same data, steps, batch, schedule, learning rate and dropout as the dense run doyle-0.83M of scaling_data.py, which is
the baseline (read from its cache, experiments/data/scaling/doyle-0.83M.json); also compared with doyle-4.8M (dense,
about 6x the compute per token).

Records: validation bits/char; parameters (total and active per token); for each layer, which expert the characters of
the validation text go to, by kind of character (lowercase, uppercase, space, line break, punctuation, quotes, digits),
and for each expert its most frequent characters.

Output: assets/lecture10/data/moe.json
Run:    .venv/bin/python experiments/moe.py    (about 30-40 minutes on a laptop CPU)
"""
import json
import math
import os
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

import char_transformer as ct
import scaling_data as sd
from lecture08_common import ROOT, DATA

OUT = ROOT / 'assets/lecture10/data'
E, ALPHA = 8, 0.01
D, LAYERS, HEADS, DROP, LR, STEPS = 128, 4, 4, 0.05, 3e-3, 4000
torch.set_num_threads(int(os.environ.get('THREADS', 8)))


class MoE(nn.Module):
    def __init__(self, d, experts=E):
        super().__init__()
        self.router = nn.Linear(d, experts, bias=False)
        self.fc1 = nn.Parameter(torch.randn(experts, d, 4 * d) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(experts, 4 * d))
        self.fc2 = nn.Parameter(torch.randn(experts, 4 * d, d) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(experts, d))
        self.aux = torch.tensor(0.0)
        self.last_choice = None

    def forward(self, x):
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        p = self.router(flat).softmax(-1)                  # tokens x E
        gate, idx = p.max(-1)
        out = torch.zeros_like(flat)
        for e in range(self.fc1.shape[0]):
            sel = (idx == e).nonzero(as_tuple=True)[0]
            if len(sel) == 0:
                continue
            h = F.gelu(flat[sel] @ self.fc1[e] + self.b1[e], approximate='tanh')
            out[sel] = (h @ self.fc2[e] + self.b2[e]) * gate[sel, None]
        f = torch.bincount(idx, minlength=p.shape[1]).float() / len(idx)
        self.aux = p.shape[1] * (f * p.mean(0)).sum()
        self.last_choice = idx.view(B, T)
        return out.view(B, T, d)


class MoEBlock(ct.Block):
    def __init__(self, d, heads, drop):
        super().__init__(d, heads, mlp=False, drop=drop)
        self.ln2 = nn.LayerNorm(d)
        self.moe = MoE(d)

    def forward(self, x, weights=None):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.moe(self.ln2(x)))


def make():
    torch.manual_seed(ct.SEED)
    m = ct.TransformerLM(d=D, layers=LAYERS, heads=HEADS, drop=DROP)
    m.blocks = nn.ModuleList([MoEBlock(D, HEADS, DROP) for _ in range(LAYERS)])
    m.blocks.apply(m._init)
    return m


def kind(c):
    if c == ' ':
        return 'space'
    if c == '\n':
        return 'line break'
    if c in '“”’‘':
        return 'quotes'
    if c.islower():
        return 'lowercase'
    if c.isupper():
        return 'uppercase'
    if c.isdigit():
        return 'digit'
    return 'punctuation'


def main():
    data = sd.corpus('doyle')
    model = make()
    total = sum(p.numel() for p in model.parameters())
    per_expert = 2 * D * 4 * D + 4 * D + D
    active = total - LAYERS * (E - 1) * per_expert
    print(f'MoE: {total} parameters, {active} active per token', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05, anneal_strategy='cos')
    curve, t0 = [], time.time()
    for step in range(STEPS + 1):
        if step % 250 == 0:
            v, _ = ct.val_eval(model, 24000)
            curve.append({'step': step, 'val_bpc': v})
            print(f'step {step}: val {v:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if step == STEPS:
            break
        xb = ct.batch(data)
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, ct.V), xb[:, 1:].reshape(-1))
        aux = sum(b.moe.aux for b in model.blocks) / LAYERS
        opt.zero_grad()
        (loss + ALPHA * aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    seconds = time.time() - t0
    val, _ = ct.val_eval(model)
    print(f'MoE: val {val:.3f} bits/char ({seconds:.0f}s)', flush=True)

    # routing on the validation text
    model.eval()
    m = (len(ct.va) - 1) // ct.CTX
    x = ct.va[:m * ct.CTX].view(m, ct.CTX)
    chars = [ct.vocab[i] for i in x.reshape(-1).tolist()]
    kinds = ['lowercase', 'uppercase', 'space', 'line break', 'punctuation', 'quotes', 'digit']
    routing = []
    with torch.no_grad():
        choices = [[] for _ in range(LAYERS)]
        for i in range(0, m, 128):
            model(x[i:i + 128])
            for l, b in enumerate(model.blocks):
                choices[l].append(b.moe.last_choice.reshape(-1))
    for l in range(LAYERS):
        ch = torch.cat(choices[l]).tolist()
        table = {k: [0] * E for k in kinds}
        top = [Counter() for _ in range(E)]
        for c, e in zip(chars, ch):
            table[kind(c)][e] += 1
            top[e][c] += 1
        load = Counter(ch)
        routing.append({'layer': l + 1,
                        'by_kind': {k: [v / max(1, sum(row)) for v in row] for k, row in table.items()},
                        'count_by_kind': {k: sum(row) for k, row in table.items()},
                        'load': [load[e] / len(ch) for e in range(E)],
                        'top_chars': [[[c, n / max(1, load[e])] for c, n in top[e].most_common(8)] for e in range(E)]})
        print(f'layer {l + 1}: load', ' '.join(f'{load[e] / len(ch):.2f}' for e in range(E)))
        for e in range(E):
            print(f'  expert {e}: ' + ' '.join(repr(c) for c, _ in top[e].most_common(10)))

    dense = {k: json.loads((DATA / f'scaling/doyle-{k}.json').read_text()) for k in ['0.83M', '4.8M']}
    res = {'experts': E, 'alpha': ALPHA, 'steps': STEPS, 'params_total': total, 'params_active': active,
           'val_bpc': val, 'curve': curve, 'seconds': seconds, 'kinds': kinds, 'routing': routing,
           'dense': {k: {'params': v['params'], 'val_bpc': v['val_bpc'], 'curve': v['curve'], 'seconds': v['seconds']}
                     for k, v in dense.items()},
           'sample': ct.sample(model, 'Holmes', 300, 0.8)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'moe.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
