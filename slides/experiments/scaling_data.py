"""Does a bigger character transformer help? Model size × amount of data (lecture 9; a prelude to scaling laws).

Data:
  * "book": the training 90% of The Adventures of Sherlock Holmes (as in lectures 8 and 9), about 0.55M characters;
  * "doyle": the same plus 16 more books by Arthur Conan Doyle from Project Gutenberg (public domain), about 7M
    characters: the rest of the Holmes canon, The Lost World, The Poison Belt, The White Company, Sir Nigel, A Duet,
    and three collections of stories.
Validation: always the last 10% of The Adventures (the same text as in lectures 8 and 9), so every number is
comparable with the earlier models. None of the other books contains it.
The other books are normalized to the characters of our book (88): straight quotes become curly ones (a " at the start
of a word opens, otherwise it closes; ' becomes ’), accents are stripped, and the rare remaining characters dropped.

Models: the transformer of experiments/char_transformer.py at 4 sizes (d, layers, heads): (96, 3, 4) = 365k
parameters, (128, 4, 4) = 0.83M, (192, 4, 4) = 1.84M, (256, 6, 8) = 4.8M. The same training budget for every run
(4000 steps of 64 × 128 characters = 33M characters: 60 passes over the book, 4.5 over all of Doyle). Dropout: on the
book 0.1 / 0.15 / 0.2 / 0.25 (bigger models overfit more; 0 is clearly worse, lecture 9), on Doyle 0.05.
Records per run: validation and training bits per character, the validation curve, a sample.

Output: assets/lecture09/data/scaling.json (per-run results are cached in experiments/data/scaling/, so an interrupted
run resumes)
Run:    .venv/bin/python experiments/scaling_data.py [run names…]     (all runs: several hours on a laptop CPU; run
        names: book-365k, doyle-4.8M, …; with no names it runs the missing ones and writes the summary)
"""
import json
import math
import re
import sys
import time
import unicodedata
import urllib.request

import torch
import torch.nn.functional as F

import char_transformer as ct
from lecture08_common import ROOT, DATA

OUT = ROOT / 'assets/lecture09/data'
CACHE = DATA / 'scaling'
MIRROR = 'https://mirrors.xmission.com/gutenberg'      # gutenberg.org refuses scripted downloads; pglaf is slow
BOOKS = {834: 'The Memoirs of Sherlock Holmes', 108: 'The Return of Sherlock Holmes', 2097: 'The Sign of the Four',
         244: 'A Study in Scarlet', 2852: 'The Hound of the Baskervilles', 3289: 'The Valley of Fear',
         2350: 'His Last Bow', 69700: 'The Case-Book of Sherlock Holmes', 139: 'The Lost World',
         126: 'The Poison Belt', 903: 'The White Company', 2845: 'Sir Nigel', 5260: 'A Duet',
         294: 'The Captain of the Pole-Star and Other Tales', 537: 'Tales of Terror and Mystery', 355: 'The Parasite'}
SIZES = {'365k': (96, 3, 4), '0.83M': (128, 4, 4), '1.84M': (192, 4, 4), '4.8M': (256, 6, 8)}
DROP = {'book': {'365k': 0.1, '0.83M': 0.15, '1.84M': 0.2, '4.8M': 0.25}, 'doyle': dict.fromkeys(SIZES, 0.05)}
LR = {'365k': 3e-3, '0.83M': 3e-3, '1.84M': 3e-3, '4.8M': 1.5e-3}
STEPS = 4000
torch.set_num_threads(int(__import__('os').environ.get('THREADS', 8)))


def download(i):
    path = DATA / 'doyle' / f'{i}.txt'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        p = '/'.join(str(i)[:-1])
        for suffix in ['-0.txt', '.txt', '-8.txt']:
            try:
                raw = urllib.request.urlopen(urllib.request.Request(f'{MIRROR}/{p}/{i}/{i}{suffix}', headers={'User-Agent': 'Mozilla/5.0'}), timeout=120).read()
                break
            except Exception:
                continue
        path.write_bytes(raw)
    return path.read_text(encoding='utf-8-sig', errors='replace').replace('\r\n', '\n')


def normalize(t, chars):
    t = t[re.search(r'\*\*\* ?START OF[^\n]*\n', t).end():re.search(r'End of (the )?Project Gutenberg|\*\*\* ?END OF', t).start()]
    t = t.strip() + '\n'
    t = re.sub(r'"(?=\w)|(?<=[\s(—])"', '“', t).replace('"', '”').replace("'", '’')
    t = ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c))
    return ''.join(c for c in t if c in chars)


def corpus(name):
    if name == 'book':
        return ct.tr
    extra = ''.join(normalize(download(i), ct.stoi) for i in BOOKS)
    return torch.cat([ct.tr, ct.enc(extra)])


def run(name):
    path = CACHE / f'{name}.json'
    if path.exists():
        return json.loads(path.read_text())
    data_name, size = name.split('-')
    d, layers, heads = SIZES[size]
    data = corpus(data_name)
    torch.manual_seed(ct.SEED)
    model = ct.TransformerLM(d=d, layers=layers, heads=heads, drop=DROP[data_name][size])
    params = sum(p.numel() for p in model.parameters())
    print(f'{name}: {params} parameters, {len(data)} training characters', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[size], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR[size], total_steps=STEPS, pct_start=0.05, anneal_strategy='cos')
    curve, t0 = [], time.time()
    for step in range(STEPS + 1):
        if step % 250 == 0:
            v, _ = ct.val_eval(model, 24000)
            curve.append({'step': step, 'val_bpc': v})
            print(f'{name} step {step}: val {v:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if step == STEPS:
            break
        xb = ct.batch(data)
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, ct.V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    val, _ = ct.val_eval(model)
    model.eval()
    with torch.no_grad():                    # training loss on the first 51k characters of the book (in both corpora)
        x = ct.tr[:128 * 400].view(400, 128)
        train = F.cross_entropy(model(x[:, :-1]).transpose(1, 2), x[:, 1:]).item() / math.log(2)
    res = {'name': name, 'data': data_name, 'size': size, 'd': d, 'layers': layers, 'heads': heads, 'params': params,
           'dropout': DROP[data_name][size], 'lr': LR[size], 'train_chars': len(data), 'val_bpc': val, 'train_bpc': train,
           'curve': curve, 'seconds': time.time() - t0, 'sample': ct.sample(model, 'Holmes', 300, 0.8)}
    print(f'{name}: val {val:.3f}, train {train:.3f} bits/char', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or [f'{d}-{s}' for d in ['book', 'doyle'] for s in SIZES]
    results = [run(n) for n in names]
    if not sys.argv[1:]:
        OUT.mkdir(parents=True, exist_ok=True)
        books = {str(i): t for i, t in BOOKS.items()}
        by = {(r['data'], r['size']): r for r in results}
        chart = {'params_m': [round(by['book', k]['params'] / 1e6, 2) for k in SIZES],
                 **{f'{d}_{m}': [by[d, k][f'{m}_bpc'] for k in SIZES] for d in ['book', 'doyle'] for m in ['val', 'train']}}
        (OUT / 'scaling.json').write_text(json.dumps({'books': books, 'steps': STEPS, 'chart': chart, 'runs': results}, ensure_ascii=False, indent=1))
        for r in results:
            print(f"{r['name']:12s} {r['params']:8d} params  val {r['val_bpc']:.3f}  train {r['train_bpc']:.3f}")
