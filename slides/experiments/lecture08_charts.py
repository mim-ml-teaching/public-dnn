"""Reshape the lecture 8 results for the chart widgets (linechart wants one array per series).

Input:  assets/lecture08/data/char_lm.json, long_memory.json
Output: assets/lecture08/data/charts.json
Run:    .venv/bin/python experiments/lecture08_charts.py   (after char_lm.py and long_memory.py)
"""
import json

from lecture08_common import ROOT

D = ROOT / 'assets/lecture08/data'
lm = json.loads((D / 'char_lm.json').read_text())
mem = json.loads((D / 'long_memory.json').read_text())

out = {}
ng = lm['ngram']
out['ngram'] = {'n': [g['n'] for g in ng], 'train': [g['train_bpc'] for g in ng], 'val': [g['val_bpc'] for g in ng],
                'unseen': [g['unseen_ctx'] for g in ng]}
best_ngram = min(g['val_bpc'] for g in ng)
neural = {m['kind']: m for m in lm['neural']}
steps = [c['step'] for c in neural['lstm']['curve']]
out['curves'] = {'step': steps, **{k: [c['val_bpc'] for c in m['curve']] for k, m in neural.items()},
                 'ngram': [best_ngram] * len(steps)}
out['final'] = {'ngram': best_ngram, **{k: m['val_bpc'] for k, m in neural.items()},
                'params': {k: m['params'] for k, m in neural.items()}}
out['memory'] = {'delay': mem['delays'], **{k: [a['mean'] for a in v] for k, v in mem['acc'].items()},
                 'chance': [1 / 8] * len(mem['delays'])}
(D / 'charts.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out['final'], indent=1))
