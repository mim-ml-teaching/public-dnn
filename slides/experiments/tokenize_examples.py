"""What a tokenizer does to text: GPT-2 (2019, 50,257 tokens) vs gpt-oss (2025, o200k_harmony, ~200k tokens).

For each example string: the list of tokens (as text pieces) under both tokenizers; plus characters per token on
the whole Sherlock Holmes corpus. The examples cover: an English vs a Polish sentence with the same meaning
(Polish costs more tokens), a word whose letters are hidden inside one token ("strawberry"), numbers (how digits
are grouped), and the same word with and without a leading space or in capitals.

Output: assets/lecture08/data/tokenize.json
Run:    .venv/bin/python experiments/tokenize_examples.py   (downloads two tokenizer files from Hugging Face)
"""
import json

from transformers import AutoTokenizer

from lecture08_common import ROOT, load_text

OUT = ROOT / 'assets/lecture08/data/tokenize.json'
TOKENIZERS = {'gpt2': 'openai-community/gpt2', 'gpt-oss': 'openai/gpt-oss-20b'}
EXAMPLES = {
    'en': 'The weather is beautiful today, so we are going for a walk in the park.',
    'pl': 'Dzisiaj jest piękna pogoda, więc idziemy na spacer do parku.',
    'strawberry': 'How many times does the letter r occur in strawberry?',
    'numbers': '12345678 + 87654321 = 99999999',
    'year': 'In 1891 Holmes was 37 years old.',
    'case': 'Holmes holmes  Holmes HOLMES',
}


def pieces(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    # decode token by token; a token that is part of a multi-byte character decodes to '�'
    return [tok.decode([i]) for i in ids], ids


text = load_text()
res = {'tokenizers': {}, 'examples': EXAMPLES}
for name, repo in TOKENIZERS.items():
    tok = AutoTokenizer.from_pretrained(repo)
    n_corpus = len(tok.encode(text, add_special_tokens=False))
    entry = {'repo': repo, 'vocab': len(tok), 'corpus_tokens': n_corpus, 'chars_per_token': len(text) / n_corpus,
             'examples': {}}
    for key, s in EXAMPLES.items():
        p, ids = pieces(tok, s)
        entry['examples'][key] = {'pieces': p, 'ids': ids}
        print(f'{name:8s} {key:10s} {len(ids):3d} tokens: {"|".join(p)}')
    print(f'{name}: vocabulary {len(tok)}, corpus {n_corpus} tokens, {len(text) / n_corpus:.2f} characters per token')
    res['tokenizers'][name] = entry

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('wrote', OUT)
