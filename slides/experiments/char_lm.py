"""Character-level language models on The Adventures of Sherlock Holmes, from counting to an LSTM.

Models (all predict the next character; validation = last 10% of the book):
  * n-gram counts, n = 1..7, add-k smoothing (k chosen on validation): train and validation bits per character,
    and the share of validation contexts that never occur in the training text (sparsity);
  * MLP with a fixed window of 8 characters (embeddings → hidden layer → softmax; Bengio et al. 2003 style);
  * vanilla (Elman) RNN and LSTM, hidden size 256, trained with teacher forcing and truncated BPTT.
Also records: samples during training, gradient norms ||∂h_T/∂h_{T-k}|| of the trained RNN and LSTM,
the LSTM unit most correlated with "inside a quotation", and the trained RNN's and LSTM's weights (float16) so
that the browser can run them (sampling widgets in lecture 8).

Output: assets/lecture08/data/char_lm.json, {lstm,rnn}.bin (float16 weights) + {lstm,rnn}.json (shapes, vocabulary)
Run:    .venv/bin/python experiments/char_lm.py            (about 15 minutes on a laptop CPU)
        .venv/bin/python experiments/char_lm.py --ngram-only   (only the n-gram part, a minute)
"""
import collections
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from lecture08_common import ROOT, load_text, split

OUT = ROOT / 'assets/lecture08/data'
OUT.mkdir(parents=True, exist_ok=True)
SEED, H, SEQ, BATCH = 0, 256, 128, 64
STEPS = {'mlp': 3000, 'rnn': 4000, 'lstm': 4000}
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(12)

text = load_text()
train_text, val_text = split(text)
vocab = sorted(set(text))
V = len(vocab)
stoi = {c: i for i, c in enumerate(vocab)}
enc = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
tr, va = enc(train_text), enc(val_text)
LN2 = math.log(2)
result = {'corpus': {'title': 'The Adventures of Sherlock Holmes', 'chars': len(text), 'train': len(train_text),
                     'val': len(val_text), 'vocab': V}}


# ---------------------------------------------------------------- n-grams
def ngram_eval(n, k, counts, ctx_counts, s):
    bits, unseen = 0.0, 0
    for i in range(n - 1, len(s)):
        ctx = s[i - n + 1:i]
        c = ctx_counts.get(ctx, 0)
        unseen += c == 0
        bits -= math.log2((counts.get(ctx + s[i], 0) + k) / (c + k * V))
    m = len(s) - n + 1
    return bits / m, unseen / m


ngrams, all_counts = [], {}
for n in range(1, 8):
    counts = collections.Counter(train_text[i:i + n] for i in range(len(train_text) - n + 1))
    ctx_counts = collections.Counter(train_text[i:i + n - 1] for i in range(len(train_text) - n + 2)) if n > 1 else {'': len(train_text)}
    all_counts[n] = (counts, ctx_counts)
    best = min(((ngram_eval(n, k, counts, ctx_counts, val_text[:20000])[0], k) for k in [1, 0.3, 0.1, 0.03, 0.01, 0.003]))
    k = best[1]
    vbpc, unseen = ngram_eval(n, k, counts, ctx_counts, val_text)
    tbpc, _ = ngram_eval(n, k, counts, ctx_counts, train_text[:56000])
    # a sample: draw each next character from the raw counts of the last n−1 characters; if that context never
    # occurred in the training text, back off to a shorter one (with smoothing, an unseen context gives uniform noise)
    rng = np.random.default_rng(SEED)
    out = 'Holmes'
    while len(out) < 300 + 6:
        for m in range(n, 0, -1):
            ctx = out[len(out) - m + 1:] if m > 1 else ''
            cnt, cc = all_counts[m]
            if m == 1 or cc.get(ctx, 0) > 0:
                break
        p = np.array([cnt.get(ctx + ch, 0) for ch in vocab], dtype=float)
        out += vocab[rng.choice(V, p=p / p.sum())]
    ngrams.append({'n': n, 'k': k, 'train_bpc': tbpc, 'val_bpc': vbpc, 'unseen_ctx': unseen,
                   'distinct': len(counts), 'sample': out})
    print(f'{n}-gram k={k}: train {tbpc:.3f} val {vbpc:.3f} bpc, unseen contexts {unseen:.1%}')
result['ngram'] = ngrams
if '--ngram-only' in sys.argv:   # update only the n-gram part of an existing result file
    old = json.loads((OUT / 'char_lm.json').read_text())
    old['ngram'] = ngrams
    (OUT / 'char_lm.json').write_text(json.dumps(old, ensure_ascii=False, indent=1))
    sys.exit()


# ---------------------------------------------------------------- neural models
class MLP(nn.Module):
    W = 8

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, 24)
        self.net = nn.Sequential(nn.Linear(self.W * 24, 512), nn.Tanh(), nn.Linear(512, V))

    def forward(self, x):                       # x: B × T, predicts x[:, W:] from the W previous characters
        win = x.unfold(1, self.W, 1)[:, :-1]    # B × (T−W) × W
        return self.net(self.emb(win).flatten(2))


class RecurrentLM(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(V, 64)
        self.rnn = (nn.LSTM if kind == 'lstm' else nn.RNN)(64, H, batch_first=True)
        self.out = nn.Linear(H, V)

    def forward(self, x, state=None):
        h, state = self.rnn(self.emb(x), state)
        return self.out(h), state


def batch(data, bs=BATCH, T=SEQ):
    ix = torch.randint(0, len(data) - T - 1, (bs,))
    return torch.stack([data[i:i + T + 1] for i in ix])


@torch.no_grad()
def val_bpc(model, n=None):
    model.eval()
    va_ = va if n is None else va[:n]
    if isinstance(model, MLP):
        W = MLP.W
        logits = torch.cat([model(va_[i:i + 4096 + W].unsqueeze(0))[0] for i in range(0, len(va_) - W - 1, 4096)])
        tgt = torch.cat([va_[i + W:i + 4096 + W] for i in range(0, len(va_) - W - 1, 4096)])
        logits = logits[:len(tgt)]
    else:  # one long pass over the whole validation text, carrying the state
        logits, _ = model(va_[:-1].unsqueeze(0))
        logits, tgt = logits[0], va_[1:]
    model.train()
    return nn.functional.cross_entropy(logits, tgt).item() / LN2


@torch.no_grad()
def sample(model, prefix, n=300, temp=1.0, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    x = enc(prefix).unsqueeze(0)
    out = prefix
    if isinstance(model, MLP):
        for _ in range(n):
            ctx = enc((' ' * MLP.W + out)[-MLP.W:]).unsqueeze(0)
            logits = model.net(model.emb(ctx).flatten(1))[0]
            out += vocab[torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=g).item()]
    else:
        logits, state = model(x)
        logits = logits[0, -1]
        for _ in range(n):
            i = torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=g).item()
            out += vocab[i]
            logits, state = model(torch.tensor([[i]]), state)
            logits = logits[0, -1]
    model.train()
    return out


def train(kind):
    torch.manual_seed(SEED)
    model = MLP() if kind == 'mlp' else RecurrentLM(kind)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3 if kind != 'rnn' else 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS[kind])
    curve, samples, t0 = [], [], time.time()
    sample_at = {0, 100, 300, 1000, STEPS[kind]}
    nparams = sum(p.numel() for p in model.parameters())
    for step in range(STEPS[kind] + 1):
        if step in sample_at:
            samples.append({'step': step, 'text': sample(model, 'Holmes', 240, 0.8)})
        if step % 100 == 0:
            v = val_bpc(model, 12000)   # first 12k validation characters during training; full text at the end
            curve.append({'step': step, 'val_bpc': v})
            print(f'{kind} step {step}: val {v:.3f} bpc ({time.time() - t0:.0f}s)', flush=True)
        if step == STEPS[kind]:
            break
        xb = batch(tr)
        if kind == 'mlp':
            logits, tgt = model(xb), xb[:, MLP.W:]
        else:
            logits, _ = model(xb[:, :-1])   # teacher forcing: the input is always the true previous character
            tgt = xb[:, 1:]
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model, {'kind': kind, 'params': nparams, 'curve': curve, 'samples': samples,
                   'val_bpc': val_bpc(model), 'seconds': time.time() - t0}


models = {}
result['neural'] = []
for kind in ['mlp', 'rnn', 'lstm']:
    m, info = train(kind)
    models[kind] = m
    result['neural'].append(info)
    for T in [0.5, 1.0]:
        info.setdefault('final_samples', {})[str(T)] = sample(m, '“', 400, T, seed=1)


# ---------------------------------------------------------------- gradient norms through time
def grad_norms(model, K=100, nseq=32):
    """||∂h_T/∂h_{T−k}||_F for k = 0..K, averaged over validation windows (cells with the trained weights)."""
    lstm = model.kind == 'lstm'
    cell = (nn.LSTMCell if lstm else nn.RNNCell)(64, H)
    cell.weight_ih.data, cell.weight_hh.data = model.rnn.weight_ih_l0.data, model.rnn.weight_hh_l0.data
    cell.bias_ih.data, cell.bias_hh.data = model.rnn.bias_ih_l0.data, model.rnn.bias_hh_l0.data
    g = torch.Generator().manual_seed(SEED)
    norms = torch.zeros(K + 1)
    for j in range(nseq):
        i0 = torch.randint(200, len(va) - K - 2, (1,), generator=g).item()
        with torch.no_grad():     # warm up the state on the 200 preceding characters
            _, state = model.rnn(model.emb(va[i0 - 200:i0]).unsqueeze(0))
            state = (state[0][0], state[1][0]) if lstm else state[0]
        hs, s = [], state
        xs = model.emb(va[i0:i0 + K + 1]).detach()
        for t in range(K + 1):
            if lstm:
                h, c = s
                h = h.detach().requires_grad_(True) if t == 0 else h
                s = (h, c)
            else:
                s = s.detach().requires_grad_(True) if t == 0 else s
            h_t = s[0] if lstm else s
            h_t.retain_grad()
            hs.append(h_t)
            s = cell(xs[t:t + 1], (s[0], s[1]) if lstm else s)
        hT = hs[-1]
        # Frobenius norm of the Jacobian via H random-free unit vectors: sum over output coordinates
        J2 = torch.zeros(K + 1)
        for o in range(0, H, 1):
            grads = torch.autograd.grad(hT[0, o], hs, retain_graph=True, allow_unused=True)
            J2 += torch.tensor([0.0 if gr is None else gr.pow(2).sum().item() for gr in grads])
        norms += J2.sqrt().flip(0)    # index k = steps back from T
    return (norms / nseq).tolist()


result['grad_norms'] = {}
for kind in ['rnn', 'lstm']:
    t0 = time.time()
    result['grad_norms'][kind] = grad_norms(models[kind], K=60, nseq=8)
    print(kind, 'grad norms', [f'{v:.2g}' for v in result['grad_norms'][kind][::10]], f'({time.time() - t0:.0f}s)')


# ---------------------------------------------------------------- what a unit tracks
@torch.no_grad()
def unit_activity(model, s):
    h, (hn, cn) = model.rnn(model.emb(enc(s)).unsqueeze(0))
    return h[0].numpy()


lstm = models['lstm']
acts = unit_activity(lstm, val_text)
inside, depth = np.zeros(len(val_text)), 0
for i, ch in enumerate(val_text):
    if ch == '“':
        depth = 1
    elif ch == '”':
        depth = 0
    inside[i] = depth
col = np.zeros(len(val_text))
for i, ch in enumerate(val_text):
    col[i] = 0 if ch == '\n' else (col[i - 1] + 1 if i else 1)
units = {}
for name, feat in [('quote', inside), ('column', col)]:
    f = (feat - feat.mean()) / feat.std()
    a = (acts - acts.mean(0)) / (acts.std(0) + 1e-8)
    r = (a * f[:, None]).mean(0)
    u = int(np.abs(r).argmax())
    units[name] = {'unit': u, 'corr': float(r[u])}
    print(f'{name} unit {u}: r = {r[u]:.2f}')
# a passage with dialogue for the slide
start = val_text.index('“', 3000)
start = val_text.rindex('\n\n', 0, start) + 2
snippet = val_text[start:start + 700]
sa = unit_activity(lstm, val_text[:start + 700])[start:]
units['snippet'] = {'text': snippet, **{n: [round(float(v), 3) for v in sa[:, units[n]['unit']]] for n in ['quote', 'column']}}
result['units'] = units


# ---------------------------------------------------------------- export the RNN and the LSTM for the browser
def export(model, name):
    r = model.rnn
    tensors = [('emb', model.emb.weight), ('w_ih', r.weight_ih_l0), ('w_hh', r.weight_hh_l0),
               ('b', r.bias_ih_l0 + r.bias_hh_l0), ('w_out', model.out.weight), ('b_out', model.out.bias)]
    meta, offset, blobs = {'vocab': vocab, 'hidden': H, 'cell': model.kind,
                           'gates': 'i,f,g,o (PyTorch order)' if model.kind == 'lstm' else None, 'tensors': {}}, 0, []
    for tname, t in tensors:
        a = t.detach().numpy().astype(np.float16)
        meta['tensors'][tname] = {'shape': list(a.shape), 'offset': offset}
        offset += a.size
        blobs.append(a.ravel())
    np.concatenate(blobs).tofile(OUT / f'{name}.bin')
    (OUT / f'{name}.json').write_text(json.dumps(meta, ensure_ascii=False))
    torch.save(model.state_dict(), ROOT / f'experiments/data/char_{name}.pt')
    print('exported', name, offset * 2 // 1024, 'KiB')


export(lstm, 'lstm')
export(models['rnn'], 'rnn')

(OUT / 'char_lm.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
print('wrote', OUT / 'char_lm.json')
