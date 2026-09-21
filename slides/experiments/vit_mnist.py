"""A vision transformer vs a convnet on MNIST, by the amount of training data (lecture 10).

ViT (Dosovitskiy et al. 2020) in miniature: the 28 x 28 image is cut into 49 patches of 4 x 4 pixels; each patch is
flattened and mapped linearly to a d = 64 vector (a "token"), a learned position embedding is added, a learned [CLS]
token is prepended, then 6 pre-norm transformer blocks (4 heads, MLP 4d) with no mask, and a linear classifier on the
[CLS] output. About 0.3M parameters. Nothing in it says which patches are neighbours: only the position embeddings,
which start random.
CNN: the convnet of lecture 6 (experiments/shuffled_pixels.py: 4 conv layers, 2 poolings, MLP head).
Both are trained on the first 1,000 / 3,000 / 10,000 / 60,000 training images, for the same number of steps (3000,
batch 128, AdamW, cosine schedule), no augmentation; test accuracy on the 10,000 test images.
Also records the cosine similarity between the ViT's learned position embeddings (60k run): does each patch end up
most similar to its neighbours in the 7 x 7 grid?

Output: assets/lecture10/data/vit_mnist.json
Run:    .venv/bin/python experiments/vit_mnist.py   (about 15-20 minutes on a laptop CPU)
"""
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from lecture08_common import ROOT, DATA

OUT = ROOT / 'assets/lecture10/data'
SIZES = [1000, 3000, 10000, 60000]
STEPS, BATCH, SEED, PATCH = 3000, 128, 0, 4
torch.set_num_threads(int(os.environ.get('THREADS', 4)))

tr, te = datasets.MNIST(DATA, train=True, download=True), datasets.MNIST(DATA, train=False, download=True)
Xtr, ytr = tr.data.float().div(255).unsqueeze(1), tr.targets.clone()
Xte, yte = te.data.float().div(255).unsqueeze(1), te.targets.clone()
mean, std = Xtr.mean(), Xtr.std()
Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std


class ViT(nn.Module):
    def __init__(self, d=64, layers=6, heads=4, patch=PATCH):
        super().__init__()
        self.patch = patch
        n = (28 // patch) ** 2
        self.embed = nn.Linear(patch * patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 10)

    def patches(self, x):                                   # B x 1 x 28 x 28 -> B x 49 x 16, row by row
        p = self.patch
        return x.unfold(2, p, p).unfold(3, p, p).reshape(x.shape[0], -1, p * p)

    def forward(self, x):
        t = self.embed(self.patches(x))
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.head(self.ln(self.blocks(t)[:, 0]))


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Linear(256, 10))


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        acc = sum((model(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item() for i in range(0, len(X), 1000)) / len(X)
    model.train()
    return acc


def train(make, n):
    torch.manual_seed(SEED)
    model = make()
    X, y = Xtr[:n], ytr[:n]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=0.05, anneal_strategy='cos')
    g = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for step in range(STEPS):
        b = torch.randint(0, n, (BATCH,), generator=g)
        loss = F.cross_entropy(model(X[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, accuracy(model, Xte, yte), accuracy(model, X[:5000], y[:5000]), time.time() - t0


def main():
    res = {'sizes': SIZES, 'steps': STEPS, 'vit': [], 'cnn': []}
    vit60 = None
    for name, make in [('vit', ViT), ('cnn', cnn)]:
        res[f'{name}_params'] = sum(p.numel() for p in make().parameters())
        for n in SIZES:
            model, acc, tracc, sec = train(make, n)
            res[name].append({'n': n, 'test_acc': acc, 'train_acc': tracc, 'seconds': sec})
            print(f'{name} n={n}: test {acc:.4f}, train {tracc:.4f} ({sec:.0f}s)', flush=True)
            if name == 'vit' and n == SIZES[-1]:
                vit60 = model
    pos = F.normalize(vit60.pos[0, 1:].detach(), dim=1)
    sim = pos @ pos.T
    res['pos_similarity'] = [[round(v, 3) for v in row] for row in sim.tolist()]
    # how often is the most similar other patch a grid neighbour (8-neighbourhood)?
    g = 28 // PATCH
    s = sim.clone()
    s.fill_diagonal_(-2)
    best = s.argmax(1)
    neigh = sum(max(abs(i // g - j // g), abs(i % g - j % g)) == 1 for i, j in enumerate(best.tolist()))
    res['pos_nearest_is_neighbour'] = neigh / (g * g)
    raw = te.data[:12]                                  # a few test digits (0-255) for the patch diagram
    res['digits'] = {'labels': te.targets[:12].tolist(), 'pixels': [img.flatten().tolist() for img in raw]}
    print(f'most similar position embedding is a grid neighbour for {neigh}/{g * g} patches')
    print('params: vit', res['vit_params'], 'cnn', res['cnn_params'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'vit_mnist.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
