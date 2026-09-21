"""Byte-pair encoding (BPE), trained by us on The Adventures of Sherlock Holmes, to show how a tokenizer is made.

Algorithm (Sennrich et al. 2016; GPT-2 does the same on bytes):
  1. split the training text into words (a word keeps its leading space, as in GPT-2: " Holmes"), count them;
  2. start with every word as a sequence of single characters; the vocabulary = all characters;
  3. repeat: count all adjacent pairs of tokens (weighted by word counts), merge the most frequent pair everywhere
     into one new token, add it to the vocabulary.
Encoding new text: split into words, then apply the learned merges in the order they were learned.

Records: the first merges; for a few vocabulary sizes, the tokens of two example sentences and the average number of
characters per token on the validation text; word counts of a few words for the step-by-step widget.

Output: assets/lecture08/data/bpe.json
Run:    .venv/bin/python experiments/bpe_sherlock.py   (a few minutes)
"""
import collections
import json
import re

from lecture08_common import ROOT, load_text, split

OUT = ROOT / 'assets/lecture08/data/bpe.json'
SIZES = [0, 100, 500, 2000, 8000]          # number of merges
EXAMPLES = {
    'warsaw': 'The University of Warsaw is a public research university in Warsaw, Poland.',
    'holmes': '“I have no doubt,” said Sherlock Holmes, “that the matter is quite simple.”',
}
WIDGET_WORDS = ['the', 'then', 'there', 'these', 'her', 'here', 'where', 'he', 'she']

text = load_text()
train, val = split(text)
WORD = re.compile(r' ?[A-Za-z’]+| ?[0-9]+| ?[^\sA-Za-z0-9’]+|\s+')   # GPT-2-style pre-split, simplified


def words(s):
    return WORD.findall(s)


counts = collections.Counter(words(train))
vocab0 = sorted(set(train) | set(''.join(EXAMPLES.values())))
corpus = {w: list(w) for w in counts}       # word → current tokens


def pair_counts():
    pc = collections.Counter()
    for w, toks in corpus.items():
        c = counts[w]
        for a, b in zip(toks, toks[1:]):
            pc[a, b] += c
    return pc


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


merges = []
pc = pair_counts()
for step in range(max(SIZES)):
    if not pc:
        break
    best, n = pc.most_common(1)[0]
    merges.append({'pair': list(best), 'count': n})
    for w, toks in corpus.items():          # merge, and update the pair counts of the words that changed
        if best[0] in toks:
            new = apply(toks, best)
            if new != toks:
                c = counts[w]
                for p in zip(toks, toks[1:]):
                    pc[p] -= c
                for p in zip(new, new[1:]):
                    pc[p] += c
                corpus[w] = new
    pc = +pc
    if step % 1000 == 999:
        print(step + 1, 'merges', flush=True)


def encode(s, n_merges):
    rank = {tuple(m['pair']): i for i, m in enumerate(merges[:n_merges])}
    out = []
    for w in words(s):
        toks = list(w)
        while len(toks) > 1:                 # always apply the earliest-learned merge available
            cand = [(rank[p], p) for p in zip(toks, toks[1:]) if p in rank]
            if not cand:
                break
            toks = apply(toks, min(cand)[1])
        out += toks
    return out


res = {'vocab_chars': len(vocab0), 'merges': merges[:40], 'sizes': [], 'examples': EXAMPLES,
       'widget': {w: train.lower().count(' ' + w + ' ') for w in WIDGET_WORDS}}
val_sample = val[:20000]
for n in SIZES:
    entry = {'merges': n, 'vocab': len(vocab0) + n, 'chars_per_token': len(val_sample) / len(encode(val_sample, n)),
             'examples': {k: encode(s, n) for k, s in EXAMPLES.items()}}
    res['sizes'].append(entry)
    print(f'{n:5d} merges (vocabulary {len(vocab0) + n}): {entry["chars_per_token"]:.2f} chars/token;',
          ' | '.join(entry['examples']['warsaw']))
# the same in the format of the `tokens` widget (one "tokenizer" per vocabulary size)
res['as_tokens'] = {'examples': EXAMPLES, 'tokenizers': {
    str(e['vocab']): {'examples': {k: {'pieces': p, 'ids': list(range(len(p)))} for k, p in e['examples'].items()}}
    for e in res['sizes']}}
print('first merges:', ', '.join(''.join(m['pair']).replace(' ', '␣') for m in merges[:30]))
print('widget counts:', res['widget'])
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('wrote', OUT)
