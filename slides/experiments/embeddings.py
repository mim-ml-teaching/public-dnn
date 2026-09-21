"""What do embeddings learn? Nearest neighbours (cosine similarity) of a few symbols, in two embedding tables:
  1. our character LSTM (experiments/char_lm.py, 88 characters x 64 numbers), trained only to predict the next
     character of The Adventures of Sherlock Holmes;
  2. GPT-2 small (2019, 50,257 tokens x 768 numbers), the input embedding matrix `wte`.
Also a 2-D projection (PCA) of the character embeddings for a scatter plot.

Output: assets/lecture08/data/embeddings.json
Run:    .venv/bin/python experiments/embeddings.py   (downloads GPT-2 small, ~550 MB, once)
"""
import json

import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from lecture08_common import ROOT, load_text

OUT = ROOT / 'assets/lecture08/data/embeddings.json'
CHARS = ['a', 'e', 'A', 'T', '1', '.', '?', '“', 'h', 'x']
TOKENS = [' Holmes', ' Monday', ' Warsaw', ' red', ' three', ' dog', ' doctor', ' quickly', ' happy', ' king']
K = 5


def neighbours(E, i, names, k=K, skip=lambda n: False):
    En = torch.nn.functional.normalize(E.float(), dim=1)
    sim = En @ En[i]
    order = sim.argsort(descending=True).tolist()
    out = []
    for j in order:
        if j == i or skip(names[j]):
            continue
        out.append({'name': names[j], 'cos': round(sim[j].item(), 3)})
        if len(out) == k:
            break
    return out


res = {}
# 1. our character model
text = load_text()
vocab = sorted(set(text))
sd = torch.load(ROOT / 'experiments/data/char_lstm.pt', map_location='cpu')
E = sd['emb.weight']
print('character embedding', tuple(E.shape))
freq = {c: text.count(c) for c in vocab}
res['chars'] = {'shape': list(E.shape), 'example': {'char': 'a', 'id': vocab.index('a'),
                'first': [round(v, 2) for v in E[vocab.index('a')][:8].tolist()]},
                'neighbours': {c: neighbours(E, vocab.index(c), vocab) for c in CHARS}}
for c in CHARS:
    print(repr(c), '→', ' '.join(f"{n['name']!r}({n['cos']:.2f})" for n in res['chars']['neighbours'][c]))
X = E.float() - E.float().mean(0)
U, S, Vt = torch.linalg.svd(X, full_matrices=False)
P = X @ Vt[:2].T
keep = [i for i, c in enumerate(vocab) if freq[c] >= 50]
res['chars']['pca'] = [{'char': vocab[i], 'x': round(P[i, 0].item(), 3), 'y': round(P[i, 1].item(), 3),
                        'kind': 'lower vowel' if vocab[i] in 'aeiou' else 'lower' if vocab[i].islower() else
                        'upper' if vocab[i].isupper() else 'digit' if vocab[i].isdigit() else
                        'space' if vocab[i].isspace() else 'punctuation'} for i in keep]

# 2. GPT-2 token embeddings
tok = AutoTokenizer.from_pretrained('openai-community/gpt2')
wte = load_file(hf_hub_download('openai-community/gpt2', 'model.safetensors'))['wte.weight']
print('GPT-2 wte', tuple(wte.shape))
names = [tok.decode([i]) for i in range(wte.shape[0])]
hid = tok.encode(' Holmes')[0]
res['gpt2'] = {'shape': list(wte.shape), 'neighbours': {},
               'example': {'token': ' Holmes', 'id': hid, 'first': [round(v, 3) for v in wte[hid][:6].tolist()]}}
for t in TOKENS:
    ids = tok.encode(t)
    assert len(ids) == 1, (t, ids)
    nb = neighbours(wte, ids[0], names, skip=lambda n, t=t: n.strip().lower() == t.strip().lower())
    res['gpt2']['neighbours'][t] = nb
    print(repr(t), '→', ' '.join(f"{n['name']!r}({n['cos']:.2f})" for n in nb))

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('wrote', OUT)
