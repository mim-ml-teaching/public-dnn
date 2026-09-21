"""A small character-level transformer (decoder only, GPT style) on The Adventures of Sherlock Holmes (lecture 9).

Same data, split and training budget as the LSTM of lecture 8 (experiments/char_lm.py: 4000 steps, batch 64 × 128
characters, Adam, cosine schedule, gradient clipping), and about the same number of parameters (LSTM: 358k).
Model: token embedding + learned position embedding (context 128), N pre-norm blocks
    x = x + Attn(LN(x)),  x = x + MLP(LN(x))      (causal multi-head self-attention, MLP 4d with GELU)
then LayerNorm and a linear unembedding.

Records:
  * validation bits per character (non-overlapping windows of 128 characters, so every prediction sees on average
    64 characters of context; also the bpc at each position in the window: in-context learning in miniature);
  * training curve, samples during training, wall-clock time per training step vs an LSTM of lecture 8's size;
  * the repeated-random-text test (a random string of letters, then the same string again): loss per position;
  * dropout 0.1 (env DROP): without it the model overfits the small book after about 2,000 steps (validation
    2.035 → 2.1 bits/char and rising; the LSTM did not need it);
  * the weights (float16) so that the browser can run the model and show every head's attention (widget attnlive).

Output: assets/lecture09/data/char_transformer.json, transformer.bin + transformer.json
Run:    .venv/bin/python experiments/char_transformer.py      (about 10 minutes on a laptop CPU)
"""
import json
import os
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lecture08_common import ROOT, load_text, split

OUT = ROOT / 'assets/lecture09/data'
OUT.mkdir(parents=True, exist_ok=True)
SEED, CTX, BATCH, STEPS = 0, 128, 64, 4000
D, LAYERS, HEADS = 96, 3, 4
DROP = float(os.environ.get('DROP', 0.1))   # dropout on the embeddings and on each branch output (0 = none)
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))

text = load_text()
train_text, val_text = split(text)
vocab = sorted(set(text))
V = len(vocab)
stoi = {c: i for i, c in enumerate(vocab)}
enc = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
tr, va = enc(train_text), enc(val_text)
LN2 = math.log(2)


class Block(nn.Module):
    causal = True   # experiments/no_mask.py sets False

    def __init__(self, d, heads, mlp=True, drop=0.0):
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(drop)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = mlp
        if mlp:
            self.ln2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, 4 * d)
            self.fc2 = nn.Linear(4 * d, d)

    def attn(self, x, return_weights=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        sh = lambda t: t.view(B, T, self.heads, d // self.heads).transpose(1, 2)   # B × heads × T × dh
        q, k, v = sh(q), sh(k), sh(v)
        s = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)
        if self.causal:
            s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float('-inf'))   # causal mask
        a = s.softmax(-1)
        y = (a @ v).transpose(1, 2).reshape(B, T, d)
        return (self.proj(y), a) if return_weights else self.proj(y)

    def forward(self, x, weights=None):
        if weights is None:
            x = x + self.drop(self.attn(self.ln1(x)))
        else:
            y, a = self.attn(self.ln1(x), True)
            weights.append(a)
            x = x + self.drop(y)
        if self.mlp:
            x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate='tanh')))
        return x


class TransformerLM(nn.Module):
    def __init__(self, d=D, layers=LAYERS, heads=HEADS, ctx=CTX, mlp=True, drop=DROP):
        super().__init__()
        self.ctx = ctx
        self.drop = nn.Dropout(drop)
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, mlp, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, V)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x, weights=None):
        T = x.shape[1]
        h = self.drop(self.emb(x) + self.pos(torch.arange(T)))
        for b in self.blocks:
            h = b(h, weights)
        return self.out(self.ln(h))


def batch(data, bs=BATCH, T=CTX):
    ix = torch.randint(0, len(data) - T - 1, (bs,))
    return torch.stack([data[i:i + T + 1] for i in ix])


@torch.no_grad()
def val_eval(model, n=None):
    """bpc over non-overlapping windows of CTX characters; also bpc at each position in the window."""
    model.eval()
    d = va if n is None else va[:n]
    m = (len(d) - 1) // CTX
    x = d[:m * CTX].view(m, CTX)
    y = d[1:m * CTX + 1].view(m, CTX)
    losses = torch.cat([F.cross_entropy(model(x[i:i + 256]).transpose(1, 2), y[i:i + 256], reduction='none')
                        for i in range(0, m, 256)])
    model.train()
    return losses.mean().item() / LN2, (losses.mean(0) / LN2).tolist()


@torch.no_grad()
def sample(model, prefix, n=240, temp=0.8, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    out = prefix
    for _ in range(n):
        # no KV cache: every step runs the whole text so far (up to the context) through the model again
        x = enc(out[-model.ctx:]).unsqueeze(0)
        logits = model(x)[0, -1]
        out += vocab[torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=g).item()]
    model.train()
    return out


@torch.no_grad()
def repeat_test(model, L=50, n=200, seed=1):
    """Random strings of L lowercase letters, written twice: loss (bits) at each position, averaged over n strings."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    letters = enc('abcdefghijklmnopqrstuvwxyz')
    s = letters[torch.randint(0, 26, (n, L), generator=g)]
    x = torch.cat([s, s], 1)
    loss = F.cross_entropy(model(x[:, :-1]).transpose(1, 2), x[:, 1:], reduction='none') / LN2
    model.train()
    return loss.mean(0).tolist()


def train(model, steps=STEPS, log_every=100, extra=None):
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05, anneal_strategy='cos')
    curve, samples, t0 = [], [], time.time()
    sample_at = {0, 100, 300, 1000, steps}
    for step in range(steps + 1):
        if step in sample_at:
            samples.append({'step': step, 'text': sample(model, 'Holmes', 240, 0.8)})
        if step % log_every == 0:
            v, _ = val_eval(model, 24000)
            entry = {'step': step, 'val_bpc': v}
            if extra:
                entry.update(extra(model))
            curve.append(entry)
            print(f'step {step}: val {v:.3f} bpc ({time.time() - t0:.0f}s)', flush=True)
        if step == steps:
            break
        xb = batch(tr)
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return curve, samples, time.time() - t0


def time_steps(model, n=30):
    """Seconds per training step (forward + backward + Adam) on one batch of 64 × 128."""
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    xb = batch(tr)
    for i in range(n + 5):
        if i == 5:
            t0 = time.time()
        out = model(xb[:, :-1])
        out = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(out.reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (time.time() - t0) / n


class LSTMLM(nn.Module):   # lecture 8's LSTM (embedding 64, hidden 256), only for the timing comparison
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, 64)
        self.rnn = nn.LSTM(64, 256, batch_first=True)
        self.out = nn.Linear(256, V)

    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0])


if __name__ == '__main__':
    model = TransformerLM()
    nparams = sum(p.numel() for p in model.parameters())
    print('parameters', nparams)
    breakdown = {
        'embedding': model.emb.weight.numel(), 'positions': model.pos.weight.numel(),
        'attention': sum(p.numel() for b in model.blocks for p in [*b.qkv.parameters(), *b.proj.parameters()]),
        'mlp': sum(p.numel() for b in model.blocks for p in [*b.fc1.parameters(), *b.fc2.parameters()]),
        'layernorm': sum(p.numel() for n_, p in model.named_parameters() if 'ln' in n_),
        'unembedding': sum(p.numel() for p in model.out.parameters()),
    }
    timing = {'transformer': time_steps(TransformerLM()), 'lstm': time_steps(LSTMLM()),
              'lstm_params': sum(p.numel() for p in LSTMLM().parameters())}
    print('seconds per step', timing)

    curve, samples, secs = train(model)
    bpc, by_pos = val_eval(model)
    print(f'final val {bpc:.3f} bpc, {secs:.0f}s')
    final_samples = [sample(model, 'Holmes', 300, t, seed=s) for t, s in [(0.5, 1), (0.8, 2), (1.0, 3)]]
    rep = repeat_test(model)
    print('repeat test: first copy %.2f, second copy %.2f bits' % (np.mean(rep[10:49]), np.mean(rep[60:])))

    result = {'config': {'d': D, 'layers': LAYERS, 'heads': HEADS, 'ctx': CTX, 'batch': BATCH, 'steps': STEPS, 'dropout': DROP},
              'params': nparams, 'breakdown': breakdown, 'timing': timing, 'curve': curve, 'samples': samples,
              'final_samples': final_samples, 'val_bpc': bpc, 'bpc_by_position': by_pos, 'seconds': secs,
              'repeat': rep}
    (OUT / 'char_transformer.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    torch.save(model.state_dict(), ROOT / 'experiments/data/char_transformer.pt')

    # export for the browser: float16 weights, one flat buffer
    meta, offset, blobs = {'vocab': vocab, 'd': D, 'layers': LAYERS, 'heads': HEADS, 'ctx': CTX, 'tensors': {}}, 0, []
    for name, t in model.state_dict().items():
        a = t.detach().numpy().astype(np.float16)
        meta['tensors'][name] = {'shape': list(a.shape), 'offset': offset}
        offset += a.size
        blobs.append(a.ravel())
    np.concatenate(blobs).tofile(OUT / 'transformer.bin')
    (OUT / 'transformer.json').write_text(json.dumps(meta, ensure_ascii=False))
    print('exported', offset * 2 // 1024, 'KiB; wrote', OUT / 'char_transformer.json')
