"""A small transformer on BPE tokens instead of characters (lecture 9, slide "How a language model sees text").

Tokenizer: our BPE of lecture 8 (experiments/bpe_sherlock.py: GPT-2-style pre-split, merges learned on the training
90% of the book), with 1000 merges: vocabulary 87 + 1000 = 1087, about 2.8 characters per token, and “Holmes”,
“␣said”, “␣doubt” are single tokens.
Model: the same blocks as experiments/char_transformer.py (d 96, 3 layers, 4 heads, dropout), context 64 tokens
(about 180 characters). The book is only about 195k tokens, so the model overfits quickly: we keep the weights with
the best validation loss.
Reports validation loss in bits per token and in bits per character (total bits / number of characters), the latter
comparable with the character models.

Output: assets/lecture09/data/token_transformer.json, tokens.bin + tokens.json (weights for the browser, the vocabulary
and the merges, used by the textpipe widget)
Run:    .venv/bin/python experiments/token_transformer.py      (about 10 minutes on a laptop CPU)
"""
import collections
import copy
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lecture08_common import ROOT, load_text, split
from char_transformer import Block

OUT = ROOT / 'assets/lecture09/data'
SEED, CTX, BATCH, STEPS, MERGES = 0, 64, 64, 3000, 1000
D, LAYERS, HEADS = 96, 3, 4
DROP = float(os.environ.get('DROP', 0.2))
torch.manual_seed(SEED)
torch.set_num_threads(int(os.environ.get('THREADS', 8)))
LN2 = math.log(2)

# ---- BPE (as in bpe_sherlock.py)
text = load_text()
train_text, val_text = split(text)
WORD = re.compile(r' ?[A-Za-z’]+| ?[0-9]+| ?[^\sA-Za-z0-9’]+|\s+')
counts = collections.Counter(WORD.findall(train_text))
corpus = {w: list(w) for w in counts}


def apply(toks, pair):
    a, b = pair
    out, i = [], 0
    while i < len(toks):
        if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


pc = collections.Counter()
for w, toks in corpus.items():
    for p in zip(toks, toks[1:]):
        pc[p] += counts[w]
merges = []
for _ in range(MERGES):
    best = pc.most_common(1)[0][0]
    merges.append(best)
    for w, toks in corpus.items():
        if best[0] in toks:
            new = apply(toks, best)
            if new != toks:
                for p in zip(toks, toks[1:]):
                    pc[p] -= counts[w]
                for p in zip(new, new[1:]):
                    pc[p] += counts[w]
                corpus[w] = new
    pc = +pc
rank = {p: i for i, p in enumerate(merges)}
vocab = sorted(set(text)) + [a + b for a, b in merges]
stoi = {t: i for i, t in enumerate(vocab)}
V = len(vocab)


def tokenize(s):
    out = []
    for w in WORD.findall(s):
        toks = list(w)
        while len(toks) > 1:
            cand = [(rank[p], p) for p in zip(toks, toks[1:]) if p in rank]
            if not cand:
                break
            toks = apply(toks, min(cand)[1])
        out += toks
    return out


tr = torch.tensor([stoi[t] for t in tokenize(train_text)])
va = torch.tensor([stoi[t] for t in tokenize(val_text)])
print(f'vocabulary {V}; train {len(tr)} tokens ({len(train_text) / len(tr):.2f} chars/token), validation {len(va)} tokens')


class TokenLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx = CTX
        self.drop = nn.Dropout(DROP)
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block(D, HEADS, True, DROP) for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(D)
        self.out = nn.Linear(D, V)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.drop(self.emb(x) + self.pos(torch.arange(x.shape[1])))
        for b in self.blocks:
            h = b(h)
        return self.out(self.ln(h))


@torch.no_grad()
def val_loss(model):
    """Bits per token over non-overlapping windows of CTX tokens, and bits per character."""
    model.eval()
    m = (len(va) - 1) // CTX
    x, y = va[:m * CTX].view(m, CTX), va[1:m * CTX + 1].view(m, CTX)
    total = sum(F.cross_entropy(model(x[i:i + 256]).transpose(1, 2), y[i:i + 256], reduction='sum').item()
                for i in range(0, m, 256)) / LN2
    chars = sum(len(vocab[t]) for t in y.flatten().tolist())
    model.train()
    return total / y.numel(), total / chars


@torch.no_grad()
def sample(model, prefix, n=80, temp=0.8, seed=1):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    ids = [stoi[t] for t in tokenize(prefix)]
    for _ in range(n):
        logits = model(torch.tensor([ids[-CTX:]]))[0, -1]
        ids.append(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=g).item())
    model.train()
    return ''.join(vocab[i] for i in ids)


if __name__ == '__main__':
    model = TokenLM()
    nparams = sum(p.numel() for p in model.parameters())
    print('parameters', nparams)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=STEPS, pct_start=0.05, anneal_strategy='cos')
    curve, best, t0 = [], (1e9, None, 0), time.time()
    for step in range(STEPS + 1):
        if step % 100 == 0:
            bpt, bpc = val_loss(model)
            curve.append({'step': step, 'bits_per_token': bpt, 'bpc': bpc})
            if bpt < best[0]:
                best = (bpt, copy.deepcopy(model.state_dict()), step)
            print(f'step {step}: val {bpt:.3f} bits/token = {bpc:.3f} bits/char ({time.time() - t0:.0f}s)', flush=True)
        if step == STEPS:
            break
        ix = torch.randint(0, len(tr) - CTX - 1, (BATCH,))
        xb = torch.stack([tr[i:i + CTX + 1] for i in ix])
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.load_state_dict(best[1])
    bpt, bpc = val_loss(model)
    print(f'best at step {best[2]}: {bpt:.3f} bits/token, {bpc:.3f} bits/char')
    samples = [sample(model, 'Holmes', 80, 0.8, s) for s in (1, 2)]
    print(samples[0])
    result = {'config': {'d': D, 'layers': LAYERS, 'heads': HEADS, 'ctx': CTX, 'batch': BATCH, 'steps': STEPS,
                         'dropout': DROP, 'merges': MERGES}, 'vocab': V, 'params': nparams,
              'chars_per_token': len(train_text) / len(tr), 'curve': curve, 'best_step': best[2],
              'bits_per_token': bpt, 'bpc': bpc, 'samples': samples, 'seconds': time.time() - t0}
    (OUT / 'token_transformer.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    torch.save(model.state_dict(), ROOT / 'experiments/data/token_transformer.pt')

    meta, offset, blobs = {'vocab': vocab, 'merges': [list(p) for p in merges], 'split': WORD.pattern,
                           'd': D, 'layers': LAYERS, 'heads': HEADS, 'ctx': CTX, 'tensors': {}}, 0, []
    for name, t in model.state_dict().items():
        a = t.detach().numpy().astype(np.float16)
        meta['tensors'][name] = {'shape': list(a.shape), 'offset': offset}
        offset += a.size
        blobs.append(a.ravel())
    np.concatenate(blobs).tofile(OUT / 'tokens.bin')
    (OUT / 'tokens.json').write_text(json.dumps(meta, ensure_ascii=False))
    print('exported', offset * 2 // 1024, 'KiB')
