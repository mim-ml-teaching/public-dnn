"""How OpenAI's tokenizers changed, 2019-2024, measured on the same inputs (all four are public in `tiktoken`):
  gpt2        GPT-2 (2019; GPT-3 uses the same 50k vocabulary)
  p50k_base   Codex (2021): + tokens for runs of spaces ("approximately 30% fewer tokens" for code, Chen et al. 2021)
  cl100k_base GPT-3.5 / GPT-4 (2023): 100k tokens, numbers in chunks of at most 3 digits
  o200k_base  GPT-4o (2024), also the base of gpt-oss (2025): 200k tokens, more non-English text
Spaces: two short sentences split by the GPT-2 pre-split rule (the regex `enc._pat_str`, applied before BPE; listed
as the pseudo-tokenizer "presplit") and by each encoding.
Inputs: a Python function from our own code (experiments/bpe_sherlock.py), the Polish and English sentences of
tokenize_examples.py, a sum of two numbers, and the validation part of our book (characters per token).

Output: assets/lecture08/data/tokenizer_history.json (counts, and token pieces in the format of the `tokens` widget)
Run:    .venv/bin/python experiments/tokenizer_history.py   (needs `pip install tiktoken`; downloads the vocabularies)
"""
import json

import regex
import tiktoken

from lecture08_common import ROOT, load_text, split

OUT = ROOT / 'assets/lecture08/data/tokenizer_history.json'
ENCODINGS = {'gpt2': 'GPT-2 (2019)', 'p50k_base': 'Codex (2021)', 'cl100k_base': 'GPT-4 (2023)', 'o200k_base': 'GPT-4o (2024)'}
CODE = '''def encode(s, n_merges):
    rank = {tuple(m['pair']): i for i, m in enumerate(merges[:n_merges])}
    out = []
    for w in words(s):
        toks = list(w)
        while len(toks) > 1:
            cand = [(rank[p], p) for p in zip(toks, toks[1:]) if p in rank]
            if not cand:
                break
            toks = apply(toks, min(cand)[1])
        out += toks
    return out
'''
EXAMPLES = {
    'indent': '        while len(toks) > 1:\n            cand = []',
    'numbers': '12345678 + 87654321 = 99999999',
    'pl': 'Dzisiaj jest piękna pogoda, więc idziemy na spacer do parku.',
    'en': 'The weather is beautiful today, so we are going for a walk in the park.',
    'sp_said': 'Holmes said to Holmes.',
    'sp_runs': 'It is   quite simple. ',
}
_, val = split(load_text())

res = {'examples': {k: v.replace('\n', '↵') for k, v in EXAMPLES.items()}, 'names': ENCODINGS, 'code': CODE,
       'tokenizers': {}, 'table': {}}
for name, label in ENCODINGS.items():
    enc = tiktoken.get_encoding(name)
    row = {'vocab': enc.n_vocab, 'code': len(enc.encode(CODE)), 'book_chars_per_token': len(val) / len(enc.encode(val))}
    ex = {}
    for k, s in EXAMPLES.items():
        ids = enc.encode(s)
        ex[k] = {'ids': ids, 'pieces': [enc.decode([i]).replace('\n', '↵') for i in ids]}
        row[k] = len(ids)
    res['tokenizers'][name] = {'examples': ex}
    res['table'][name] = row
    print(f"{label:15s} vocab {enc.n_vocab:7,d}  code {row['code']:4d}  pl {row['pl']:3d}  en {row['en']:3d}  "
          f"book {row['book_chars_per_token']:.2f} chars/token  numbers {ex['numbers']['pieces']}")
# the pre-split of GPT-2 (before any merge): every BPE token lies inside one of these pieces
pat = regex.compile(tiktoken.get_encoding('gpt2')._pat_str)
res['tokenizers']['presplit'] = {'examples': {k: {'ids': [0] * len(pat.findall(v)), 'pieces': [w.replace('\n', '↵') for w in pat.findall(v)]}
                                              for k, v in EXAMPLES.items()}}
for k in ('sp_said', 'sp_runs'):
    print(k, 'presplit', res['tokenizers']['presplit']['examples'][k]['pieces'], ' o200k', res['tokenizers']['o200k_base']['examples'][k]['pieces'])
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('wrote', OUT)
