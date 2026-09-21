"""How much compute does a transformer need per token? (lecture 10)

1. Parameters of our lecture 9 model, split into embeddings and the blocks (12 d^2 per block, plus biases and norms).
2. FLOPs of one forward pass, counted by torch.utils.flop_counter (it counts 2 FLOPs per multiply-add in matrix
   products), per token, at several context lengths n, split into the weight matrices (2 FLOPs per weight: 2N, with N
   the non-embedding weights plus the unembedding) and attention (Q K^T and A V: 4 L n d per token as computed, on the
   full n x n matrix; a kernel that skips the masked half needs about 2 L n d).
3. Forward + backward: measured FLOPs of a training step / forward FLOPs (≈ 3, hence 6N per token for training).
4. This laptop's measured speed for float32 matrix products (GFLOP/s), for the question
   "how long would GPT-3's training compute take here?".

Output: assets/lecture10/data/compute.json
Run:    .venv/bin/python experiments/compute.py   (under a minute)
"""
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

import char_transformer as ct
from lecture08_common import ROOT

OUT = ROOT / 'assets/lecture10/data'
torch.set_num_threads(int(os.environ.get('THREADS', 4)))


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    total = fc.get_total_flops()
    by_op = {str(k): v for k, v in fc.get_flop_counts()['Global'].items()}
    return total, by_op


def main():
    model = ct.TransformerLM(drop=0.0)
    named = dict(model.named_parameters())
    emb = sum(p.numel() for n, p in named.items() if n.startswith(('emb.', 'pos.')))
    unemb = sum(p.numel() for n, p in named.items() if n.startswith('out.'))
    total = sum(p.numel() for p in named.values())
    nonemb = total - emb - unemb
    d, L = ct.D, ct.LAYERS
    print(f'total {total}, embeddings {emb}, unembedding {unemb}, blocks+final norm {nonemb}, 12 L d^2 = {12 * L * d * d}')

    rows = []
    for n in [16, 32, 64, 128]:
        x = torch.randint(0, ct.V, (1, n))
        f, ops = flops(lambda: model(x))
        mm = sum(v for k, v in ops.items() if 'mm' in k or 'addmm' in k)        # weight matrices (linear layers)
        att = sum(v for k, v in ops.items() if 'bmm' in k)                     # Q K^T and A V
        lin = f - att
        rows.append({'n': n, 'forward_per_token': f / n, 'linear_per_token': lin / n, 'attention_per_token': att / n,
                     'ops': ops})
        print(f'n={n}: forward {f / n:,.0f} FLOPs/token (linear {lin / n:,.0f}, attention {att / n:,.0f}); '
              f'2N_linear = {2 * (nonemb + unemb):,}, 4*L*n*d = {4 * L * n * d:,}')

    n = 128
    x = torch.randint(0, ct.V, (64, n + 1))
    def step():
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, ct.V), x[:, 1:].reshape(-1))
        loss.backward()
    ftrain, _ = flops(step)
    ffwd, _ = flops(lambda: model(x[:, :-1]))
    print(f'training step / forward = {ftrain / ffwd:.2f}')

    # matmul speed of this machine
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    a @ b
    t0 = time.perf_counter()
    reps = 20
    for _ in range(reps):
        a @ b
    dt = time.perf_counter() - t0
    gflops = 2 * 2048 ** 3 * reps / dt / 1e9
    print(f'{torch.get_num_threads()} threads: {gflops:.0f} GFLOP/s (float32 matmul 2048x2048)')

    gpt3 = 6 * 175e9 * 300e9
    res = {'model': {'d': d, 'layers': L, 'heads': ct.HEADS, 'vocab': ct.V, 'ctx': ct.CTX},
           'params': {'total': total, 'embeddings': emb, 'unembedding': unemb, 'blocks': nonemb, '12Ld2': 12 * L * d * d},
           'forward': rows, 'train_over_forward': ftrain / ffwd,
           'laptop_gflops': gflops, 'threads': torch.get_num_threads(),
           'gpt3_flops': gpt3, 'gpt3_on_laptop_years': gpt3 / (gflops * 1e9) / (3600 * 24 * 365.25)}
    print(f"GPT-3 (6 x 175e9 x 300e9 = {gpt3:.2e} FLOPs) on this laptop: {res['gpt3_on_laptop_years']:,.0f} years")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'compute.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
