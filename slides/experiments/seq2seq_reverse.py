"""The bottleneck of lecture 8, measured, and attention as the fix (lecture 9).

Task: read a string of random letters (length 1…40) and write it reversed. By default the letters of a string are
all different (alphabet of 48, drawn without repetition): with attention the task is then solved exactly at every
length. REPEATS=1: letters drawn independently from 20, so strings repeat letters; the decoder's lookup (find the
letter just written) becomes ambiguous and attention reaches only 68% at length 40 (seq2seq_reverse_repeats.json).
Two encoder-decoder GRUs of the same size (hidden 128, embeddings 32), trained the same way (teacher forcing):
  * no attention: the decoder gets only the encoder's last state (sequence to sequence, Sutskever et al. 2014);
  * attention: at every step the decoder state is the query against all encoder states (dot-product scores,
    softmax, weighted sum of the encoder states; Bahdanau et al. 2014 introduced it with an MLP score,
    Luong et al. 2015 the dot product). The result is fed into the output layer together with the decoder state.
Records the accuracy (share of strings reversed exactly, greedy decoding) vs length, and the attention weights for
one example (the expected picture: an anti-diagonal).

Output: assets/lecture09/data/seq2seq_reverse.json (REPEATS=1: seq2seq_reverse_repeats.json)
Run:    .venv/bin/python experiments/seq2seq_reverse.py      (about 10 minutes on a laptop CPU)
"""
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from lecture08_common import ROOT

OUT = ROOT / 'assets/lecture09/data'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
REPEATS = os.environ.get('REPEATS') == '1'
A, MAXLEN, H, E, STEPS, BATCH = (20 if REPEATS else 48), 40, 128, 32, 4000, 128
BOS, EOS = A, A + 1     # decoder start symbol and end symbol
LETTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUV'[:A]


def make_batch(n, length=None, g=None):
    lens = torch.full((n,), length) if length else torch.randint(1, MAXLEN + 1, (n,), generator=g)
    T = int(lens.max())
    if REPEATS:
        x = torch.randint(0, A, (n, T), generator=g)
    else:
        x = torch.rand(n, A, generator=g).argsort(1)[:, :T]   # distinct letters: no repeats in a string
    mask = torch.arange(T)[None] < lens[:, None]
    x = torch.where(mask, x, 0)
    y = torch.full((n, T + 1), EOS)
    for i in range(n):
        y[i, :lens[i]] = x[i, :lens[i]].flip(0)
    return x, mask, y


class Seq2Seq(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.src_emb = nn.Embedding(A, E)
        self.tgt_emb = nn.Embedding(A + 2, E)
        self.enc = nn.GRU(E, H, batch_first=True)
        self.dec = nn.GRUCell(E, H)
        self.out = nn.Linear(2 * H if attention else H, A + 2)

    def encode(self, x, mask):
        hs, _ = self.enc(self.src_emb(x))                                        # B × T × H
        last = hs[torch.arange(len(x)), mask.sum(1) - 1]                         # the state after the last real letter
        return hs, last

    def step(self, s, prev, hs, mask):
        s = self.dec(self.tgt_emb(prev), s)
        if not self.attention:
            return s, self.out(s), None
        e = (hs @ s.unsqueeze(2)).squeeze(2) / H ** 0.5                         # scores: query s · key h_i
        a = e.masked_fill(~mask, float('-inf')).softmax(1)                      # weights over the source positions
        ctx = (a.unsqueeze(2) * hs).sum(1)                                      # weighted sum of the encoder states
        return s, self.out(torch.cat([s, ctx], 1)), a

    def forward(self, x, mask, y):                                              # teacher forcing
        hs, s = self.encode(x, mask)
        prev = torch.full((len(x),), BOS)
        logits = []
        for t in range(y.shape[1]):
            s, lo, _ = self.step(s, prev, hs, mask)
            logits.append(lo)
            prev = y[:, t]
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, x, mask, T):
        hs, s = self.encode(x, mask)
        prev = torch.full((len(x),), BOS)
        outs, attn = [], []
        for t in range(T):
            s, lo, a = self.step(s, prev, hs, mask)
            prev = lo.argmax(1)
            outs.append(prev)
            attn.append(a)
        return torch.stack(outs, 1), attn


def train(attention):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = Seq2Seq(attention)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    t0, curve = time.time(), []
    for step in range(STEPS + 1):
        if step % 250 == 0:
            acc = accuracy(model, 20)
            curve.append({'step': step, 'acc20': acc})
            print(f'attention={attention} step {step}: exact at length 20 {acc:.2f} ({time.time() - t0:.0f}s)', flush=True)
        if step == STEPS:
            break
        x, mask, y = make_batch(BATCH, g=g)
        loss = F.cross_entropy(model(x, mask, y).transpose(1, 2), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model, curve, time.time() - t0


def accuracy(model, length, n=500, per_symbol=False):
    g = torch.Generator().manual_seed(1000 + length)
    x, mask, y = make_batch(n, length, g)
    model.eval()
    pred, _ = model.greedy(x, mask, y.shape[1])
    model.train()
    if per_symbol:
        return (pred[:, :length] == y[:, :length]).float().mean().item()
    return (pred == y).all(1).float().mean().item()


if __name__ == '__main__':
    lengths = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40]
    res = {'alphabet': A, 'max_len': MAXLEN, 'hidden': H, 'steps': STEPS, 'lengths': lengths}
    for attention in [False, True]:
        model, curve, secs = train(attention)
        key = 'attention' if attention else 'plain'
        res[key] = {'params': sum(p.numel() for p in model.parameters()), 'seconds': secs, 'curve': curve,
                    'exact': [accuracy(model, L) for L in lengths],
                    'per_symbol': [accuracy(model, L, per_symbol=True) for L in lengths]}
        print(key, [round(v, 2) for v in res[key]['exact']])
        if attention:
            g = torch.Generator().manual_seed(7)
            x, mask, y = make_batch(1, 12, g)
            pred, attn = model.greedy(x, mask, 12)
            res['example'] = {'source': ''.join(LETTERS[i] for i in x[0].tolist()),
                              'output': ''.join(LETTERS[i] if i < A else '·' for i in pred[0].tolist()),
                              'weights': [[round(v, 3) for v in a[0].tolist()] for a in attn]}
    name = 'seq2seq_reverse_repeats.json' if REPEATS else 'seq2seq_reverse.json'
    res['repeats'] = REPEATS
    (OUT / name).write_text(json.dumps(res, indent=1))
    print('wrote', OUT / name)
