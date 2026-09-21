"""The causal mask is necessary: the same character transformer trained without it (lecture 9).

Model, data and training as experiments/char_transformer.py, but attention is not masked, so position t can see the
character it has to predict (the input at t + 1). Expected: a trivial solution, copy the next character; the loss
drops towards 0 bits/char, but only where the next character is in the input. At the last position of the window
(nothing to copy) and in generation (the next character does not exist yet) the model has learned almost nothing.

Records: validation curve (also cheating: the inputs contain the answers), next to the masked model's curve from
char_transformer.json; bpc at each position of the window (the last one is honest); samples; the attention weights
of the head that looks most at the next position, on a short text.

Output: assets/lecture09/data/no_mask.json
Run:    .venv/bin/python experiments/no_mask.py      (about 3 minutes on a laptop CPU)
"""
import json

import torch

import char_transformer as ct

STEPS = 1000
TEXT = 'Holmes saw Watson'

if __name__ == '__main__':
    ct.Block.causal = False
    model = ct.TransformerLM()
    curve, samples, _ = ct.train(model, steps=STEPS)
    bpc, by_pos = ct.val_eval(model)

    # the head that puts the most weight on the next position (t + 1)
    model.eval()
    weights = []
    with torch.no_grad():
        model(ct.enc(TEXT).unsqueeze(0), weights)
    best = None
    for l, a in enumerate(weights):
        for hd in range(a.shape[1]):
            w = a[0, hd]
            nxt = w.diagonal(1).mean().item()
            if best is None or nxt > best[0]:
                best = (nxt, l, hd, w)
    nxt, layer, head, w = best

    masked = json.loads((ct.OUT / 'char_transformer.json').read_text())
    mcurve = {e['step']: e['val_bpc'] for e in masked['curve']}
    steps = [e['step'] for e in curve]
    res = {
        'steps': STEPS,
        'curve': {'step': steps, 'no_mask': [e['val_bpc'] for e in curve], 'mask': [mcurve.get(s) for s in steps]},
        'val_bpc': bpc, 'last_position_bpc': by_pos[-1], 'other_positions_bpc': sum(by_pos[:-1]) / (len(by_pos) - 1),
        'masked_val_bpc': masked['val_bpc'],
        'samples': samples,
        'example': {'text': TEXT, 'layer': layer, 'head': head, 'next_weight': nxt, 'weights': w.tolist()},
    }
    (ct.OUT / 'no_mask.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f'val {bpc:.3f} bpc (cheating); last position {by_pos[-1]:.3f}; head L{layer + 1}H{head + 1} next-position weight {nxt:.2f}')
    print(samples[-1]['text'])
