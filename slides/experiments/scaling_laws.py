"""Scaling laws in miniature: for a fixed compute budget, which model size is best? (lecture 10)

An isoFLOP study (Hoffmann et al. 2022, "Chinchilla", their approach 2) with the character transformer of
experiments/char_transformer.py on the Doyle corpus of experiments/scaling_data.py (7.1M training characters;
validation: the last 10% of The Adventures of Sherlock Holmes, as in lectures 8 and 9).

Compute is counted as C = 6 N D: N = non-embedding parameters (12 L d^2 plus biases and LayerNorms), D = training
characters (one character = one token here). For every budget C and every model size, the number of steps is
D / (64 x 128) and the learning rate follows its own cosine schedule that ends exactly at the budget (a run stopped
early on a longer schedule would be unfairly bad). No dropout. Combinations with fewer than 150 or more than 30,000
steps are skipped (too few steps to train at all / too slow on a CPU).
The smallest models at the largest budget see the corpus several times (noted in the output).

Output: assets/lecture10/data/scaling_laws.json (per-run results cached in experiments/data/scaling_laws/)
Run:    .venv/bin/python experiments/scaling_laws.py [run names...]   (run names like 1e13-147k; with no names: all
        missing runs, then the summary. About 1-2 hours on a laptop CPU; THREADS=8 by default, so two processes
        with different run names can share a 16-core machine.)
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

import char_transformer as ct
import scaling_data as sd
from lecture08_common import ROOT, DATA

OUT = ROOT / 'assets/lecture10/data'
CACHE = DATA / 'scaling_laws'
BATCH, CTX = 64, 128
SIZES = {'25k': (32, 2), '55k': (48, 2), '147k': (64, 3), '332k': (96, 3), '786k': (128, 4), '1.5M': (160, 5), '2.7M': (192, 6)}
BUDGETS = {'3e12': 3e12, '1e13': 1e13, '3e13': 3e13, '1e14': 1e14}
MIN_STEPS, MAX_STEPS = 150, 25000
torch.set_num_threads(int(os.environ.get('THREADS', 4)))


def nonembedding(model):
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('emb.', 'pos.', 'out.')))


def make(size):
    d, layers = SIZES[size]
    torch.manual_seed(ct.SEED)
    return ct.TransformerLM(d=d, layers=layers, heads=max(2, d // 32), drop=0.0)


def steps_for(budget, size):
    n = nonembedding(make(size))
    return n, round(BUDGETS[budget] / (6 * n * BATCH * CTX))


def plan():
    out = []
    for b in BUDGETS:
        for s in SIZES:
            n, steps = steps_for(b, s)
            if MIN_STEPS <= steps <= MAX_STEPS:
                out.append(f'{b}-{s}')
    return out


_data = None


def data():
    global _data
    if _data is None:
        _data = sd.corpus('doyle')
    return _data


def run(name):
    path = CACHE / f'{name}.json'
    if path.exists():
        return json.loads(path.read_text())
    budget, size = name.split('-')
    model = make(size)
    n = nonembedding(model)
    steps = round(BUDGETS[budget] / (6 * n * BATCH * CTX))
    lr = 3e-3 if SIZES[size][0] <= 128 else 1.5e-3
    tr = data()
    print(f'{name}: {n} non-embedding parameters, {steps} steps, {steps * BATCH * CTX / len(tr):.2f} epochs', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05, anneal_strategy='cos')
    t0 = time.time()
    for step in range(steps):
        xb = ct.batch(tr, BATCH, CTX)
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, ct.V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f'{name} step {step}/{steps}: loss {loss.item() / math.log(2):.3f} ({time.time() - t0:.0f}s)', flush=True)
    val, _ = ct.val_eval(model)
    res = {'name': name, 'budget': BUDGETS[budget], 'size': size, 'd': SIZES[size][0], 'layers': SIZES[size][1],
           'nonembedding': n, 'params': sum(p.numel() for p in model.parameters()), 'steps': steps,
           'chars': steps * BATCH * CTX, 'epochs': steps * BATCH * CTX / len(tr), 'lr': lr, 'val_bpc': val,
           'seconds': time.time() - t0}
    print(f'{name}: val {val:.3f} bits/char ({res["seconds"]:.0f}s)', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def summary(results):
    """Per budget: a parabola in log N through the losses, its minimum = the compute-optimal size."""
    import numpy as np
    out = {}
    for b, c in BUDGETS.items():
        rs = sorted([r for r in results if r['budget'] == c], key=lambda r: r['nonembedding'])
        x = np.log10([r['nonembedding'] for r in rs])
        y = np.array([r['val_bpc'] for r in rs])
        a2, a1, a0 = np.polyfit(x, y, 2)
        xopt = -a1 / (2 * a2)
        xs = np.linspace(x.min(), x.max(), 40)
        out[b] = {'compute': c, 'n': [r['nonembedding'] for r in rs], 'val_bpc': y.tolist(),
                  'fit_n': (10 ** xs).tolist(), 'fit_bpc': np.polyval([a2, a1, a0], xs).tolist(),
                  'opt_n': 10 ** xopt, 'opt_bpc': float(np.polyval([a2, a1, a0], xopt)), 'opt_chars': c / (6 * 10 ** xopt)}
    cs = np.log10([v['compute'] for v in out.values()])
    ns = np.log10([v['opt_n'] for v in out.values()])
    slope = float(np.polyfit(cs, ns, 1)[0])
    return {'budgets': out, 'opt_slope': slope}


if __name__ == '__main__':
    names = sys.argv[1:] or plan()
    if sys.argv[1:2] == ['plan']:
        for b in BUDGETS:
            for s in SIZES:
                n, steps = steps_for(b, s)
                print(b, s, n, steps, 'run' if MIN_STEPS <= steps <= MAX_STEPS else 'skip')
        sys.exit()
    results = [run(n) for n in names]
    if not sys.argv[1:]:
        OUT.mkdir(parents=True, exist_ok=True)
        s = summary(results)
        (OUT / 'scaling_laws.json').write_text(json.dumps({**s, 'runs': results}, indent=1))
        for b, v in s['budgets'].items():
            print(f"C = {b}: optimal N ≈ {v['opt_n'] / 1e3:.0f}k, {v['opt_chars'] / v['opt_n']:.0f} chars per parameter, {v['opt_bpc']:.3f} bits/char")
        print('N_opt ∝ C^%.2f' % s['opt_slope'])
