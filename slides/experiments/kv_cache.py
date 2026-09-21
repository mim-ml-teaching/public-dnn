"""The KV cache: generate without recomputing the past (lecture 10).

1. Correctness, on our trained lecture 9 model (experiments/data/char_transformer.pt): generate 120 characters from
   "Holmes" greedily, once by re-running the whole prefix every step (as in lecture 9) and once with a cache of the
   keys and values of earlier positions; report the largest difference between the logits and whether the texts match.
2. Speed: time per new token at each position, with and without the cache, on an untrained model of the same design
   with a longer context (d = 256, 6 layers, 8 heads, context 1024; timing does not depend on the weights).
   Each method generates 1024 tokens; the time of each step is recorded (median of 3 runs).
3. Memory of the cache: 2 (K and V) x layers x d numbers per token.

Output: assets/lecture10/data/kv_cache.json
Run:    .venv/bin/python experiments/kv_cache.py    (a few minutes on a laptop CPU)
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import char_transformer as ct
from lecture08_common import ROOT, DATA

OUT = ROOT / 'assets/lecture10/data'
torch.set_num_threads(int(os.environ.get('THREADS', 4)))


def attn_cached(block, x, cache):
    """x: 1 x t x d (the new positions); cache: dict with 'k', 'v' (1 x heads x past x dh) or empty."""
    B, T, d = x.shape
    h = block.heads
    q, k, v = block.qkv(x).split(d, dim=2)
    sh = lambda t: t.view(B, T, h, d // h).transpose(1, 2)
    q, k, v = sh(q), sh(k), sh(v)
    if cache:
        k = torch.cat([cache['k'], k], 2)
        v = torch.cat([cache['v'], v], 2)
    cache['k'], cache['v'] = k, v
    past = k.shape[2] - T
    s = q @ k.transpose(-1, -2) / math.sqrt(d // h)
    mask = torch.ones(T, past + T, dtype=torch.bool).triu(past + 1)   # new position i sees past + i
    s = s.masked_fill(mask, float('-inf'))
    y = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
    return block.proj(y)


def forward_cached(model, x, caches, start):
    """Run only the new positions x (1 x t), at absolute positions start..start+t-1, using and extending the caches."""
    hdn = model.emb(x) + model.pos(torch.arange(start, start + x.shape[1]))
    for b, c in zip(model.blocks, caches):
        hdn = hdn + attn_cached(b, b.ln1(hdn), c)
        hdn = hdn + b.fc2(F.gelu(b.fc1(b.ln2(hdn)), approximate='tanh'))
    return model.out(model.ln(hdn))


@torch.no_grad()
def generate_full(model, ids, n, times=None):
    ids = list(ids)
    logits_all = []
    for _ in range(n):
        t0 = time.perf_counter()
        logits = model(torch.tensor([ids]))[0, -1]
        nxt = int(logits.argmax())
        if times is not None:
            times.append(time.perf_counter() - t0)
        logits_all.append(logits)
        ids.append(nxt)
    return ids, logits_all


@torch.no_grad()
def generate_cached(model, ids, n, times=None):
    ids = list(ids)
    caches = [{} for _ in model.blocks]
    logits = forward_cached(model, torch.tensor([ids]), caches, 0)[0, -1]   # prefill: the prompt in one pass
    logits_all = []
    for _ in range(n):
        t0 = time.perf_counter()
        if logits_all:
            logits = forward_cached(model, torch.tensor([[ids[-1]]]), caches, len(ids) - 1)[0, -1]
        nxt = int(logits.argmax())
        if times is not None:
            times.append(time.perf_counter() - t0)
        logits_all.append(logits)
        ids.append(nxt)
    return ids, logits_all


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. correctness on the trained model
    model = ct.TransformerLM(drop=0.0)
    model.load_state_dict(torch.load(DATA / 'char_transformer.pt'))
    model.eval()
    prompt = [ct.stoi[c] for c in 'Holmes']
    n = 120
    a, la = generate_full(model, prompt, n)
    b, lb = generate_cached(model, prompt, n)
    maxdiff = max(float((x - y).abs().max()) for x, y in zip(la, lb))
    text_a = ''.join(ct.vocab[i] for i in a)
    text_b = ''.join(ct.vocab[i] for i in b)
    print('identical text:', text_a == text_b, ' max |logit difference|:', maxdiff)
    print(text_a)

    # 2. speed on a bigger untrained model with a long context
    torch.manual_seed(0)
    big = ct.TransformerLM(d=256, layers=6, heads=8, ctx=1024, drop=0.0).eval()
    params = sum(p.numel() for p in big.parameters())
    N = 1024
    runs = {'full': [], 'cached': []}
    for rep in range(3):
        for name, fn in [('full', generate_full), ('cached', generate_cached)]:
            t = []
            t0 = time.perf_counter()
            fn(big, [0], N - 1, t)
            runs[name].append(t)
            print(f'{name} run {rep}: {time.perf_counter() - t0:.1f}s total', flush=True)
    med = {k: np.median(np.array(v), 0) for k, v in runs.items()}
    pos = list(range(1, N))
    every = 8
    speed = {'position': pos[::every], 'full_ms': (med['full'][::every] * 1e3).tolist(),
             'cached_ms': (med['cached'][::every] * 1e3).tolist(),
             'total_full_s': float(med['full'].sum()), 'total_cached_s': float(med['cached'].sum()),
             'model': {'d': 256, 'layers': 6, 'heads': 8, 'ctx': 1024, 'params': params}}
    print(f"1023 tokens: full {speed['total_full_s']:.1f}s, cached {speed['total_cached_s']:.1f}s")

    res = {'correctness': {'prompt': 'Holmes', 'n': n, 'identical': text_a == text_b, 'max_logit_diff': maxdiff,
                           'text': text_a},
           'speed': speed,
           'cache_numbers_per_token': {'ours': 2 * 3 * 96, 'big': 2 * 6 * 256}}
    (OUT / 'kv_cache.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
