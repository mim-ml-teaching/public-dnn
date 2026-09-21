"""Collects the lecture 9 chart data into assets/lecture09/data/charts.json (run after the other lecture 9 experiments).

Also the cosine similarity of the learned position embeddings of our transformer, and the √d scaling example: queries and keys with independent N(0, 1) entries, 16 keys; the score q·k has
standard deviation √d, so without the division the softmax puts almost all weight on one key when d is large.

Run: .venv/bin/python experiments/lecture09_charts.py      (seconds)
"""
import json

import numpy as np

from lecture08_common import ROOT

D9 = ROOT / 'assets/lecture09/data'
D8 = ROOT / 'assets/lecture08/data'
out = {}

# ---- √d scaling
rng = np.random.default_rng(0)
dims, n, trials = [2, 8, 32, 128, 512, 2048], 16, 2000
scale = {'d': dims, 'raw_max': [], 'scaled_max': [], 'raw_std': []}
for d in dims:
    q = rng.standard_normal((trials, 1, d))
    k = rng.standard_normal((trials, n, d))
    e = (q * k).sum(-1)
    for key, s in [('raw_max', e), ('scaled_max', e / np.sqrt(d))]:
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        scale[key].append(float(a.max(1).mean()))
    scale['raw_std'].append(float(e.std()))
scale['uniform'] = [1 / n] * len(dims)
out['scale'] = scale
print('√d:', {k: [round(v, 3) for v in vals] for k, vals in scale.items()})

# ---- seq2seq reversal: accuracy vs length
s2s = json.loads((D9 / 'seq2seq_reverse.json').read_text())
out['reverse'] = {'length': s2s['lengths'], 'plain': s2s['plain']['exact'], 'attention': s2s['attention']['exact'],
                  'plain_sym': s2s['plain']['per_symbol'], 'attention_sym': s2s['attention']['per_symbol']}

# ---- transformer vs lecture 8 models
ct = json.loads((D9 / 'char_transformer.json').read_text())
c8 = json.loads((D8 / 'char_lm.json').read_text())
neural = {m['kind']: m for m in c8['neural']}
best_ngram = min(c8['ngram'], key=lambda g: g['val_bpc'])
lstm_curve = {p['step']: p['val_bpc'] for p in neural['lstm']['curve']}
steps = [p['step'] for p in ct['curve'] if p['step'] in lstm_curve]
out['curves'] = {'step': steps, 'lstm': [lstm_curve[s] for s in steps],
                 'transformer': [p['val_bpc'] for p in ct['curve'] if p['step'] in lstm_curve]}
out['models'] = {'ngram': best_ngram['val_bpc'], 'ngram_n': best_ngram['n'], 'mlp': neural['mlp']['val_bpc'],
                 'rnn': neural['rnn']['val_bpc'], 'lstm': neural['lstm']['val_bpc'], 'transformer': ct['val_bpc'],
                 'params': {k: neural[k]['params'] for k in neural} | {'transformer': ct['params']}}
pos = ct['bpc_by_position']
out['position'] = {'pos': list(range(1, len(pos) + 1)), 'bpc': pos}

# ---- induction toy (experiments/induction_heads.py): loss per position, positions 2…60 (two copies of 30 symbols; random noise follows)
ind = json.loads((D9 / 'induction.json').read_text())
L, n = ind['L'], 2 * ind['L']
out['repeat'] = {'pos': list(range(2, n + 1)), 'one': ind['one']['repeat'][:n - 1], 'two': ind['two']['repeat'][:n - 1],
                 'uniform': [ind['uniform']] * (n - 1), 'L': L}
out['phase'] = {'step': [p['step'] for p in ind['two']['curve']],
                'two_second': [p['second'] for p in ind['two']['curve']], 'two_first': [p['first'] for p in ind['two']['curve']],
                'one_second': [p['second'] for p in ind['one']['curve']]}
out['book_repeat'] = {'first': float(np.mean(ct['repeat'][5:49])), 'second': float(np.mean(ct['repeat'][50:]))}

# ---- learned position embeddings of our transformer: cosine similarity of P[t] and P[s]
import torch
sd = torch.load(ROOT / 'experiments/data/char_transformer.pt')
P = sd['pos.weight']
P = P / P.norm(dim=1, keepdim=True)
out['possim'] = [[round(v, 3) for v in row] for row in (P @ P.T).tolist()]
out['possim_labels'] = ' ' * P.shape[0]

(D9 / 'charts.json').write_text(json.dumps(out, indent=1))
print('wrote', D9 / 'charts.json')
