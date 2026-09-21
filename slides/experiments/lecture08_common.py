"""Shared by the lecture 8 experiments: the corpus.

The Adventures of Sherlock Holmes (Arthur Conan Doyle, Project Gutenberg #1661, public domain), downloaded once
to experiments/data/sherlock.txt. The Gutenberg header and licence footer are removed; the text keeps its hard
line breaks (about 70 characters per line) and its curly quotes “ ”, which open and close dialogue.
Split: the first 90% of the characters for training, the last 10% for validation.
"""
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'experiments/data'
URL = 'https://gutenberg.pglaf.org/1/6/6/1661/1661-0.txt'   # www.gutenberg.org refuses scripted downloads (503)


def load_text():
    path = DATA / 'sherlock.txt'
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})).read()
        path.write_bytes(raw)
    text = path.read_text(encoding='utf-8-sig').replace('\r\n', '\n')
    start = text.index('\n', text.index('*** START OF')) + 1
    end = text.index('*** END OF')
    text = text[start:end].strip() + '\n'
    # the book starts with a table of contents; begin at the first story
    first = text.index('I. A SCANDAL IN BOHEMIA')
    return text[first:]


def split(text):
    n = int(0.9 * len(text))
    return text[:n], text[n:]


if __name__ == '__main__':
    t = load_text()
    tr, va = split(t)
    chars = sorted(set(t))
    print(len(t), 'characters,', len(chars), 'distinct;', len(tr), 'train,', len(va), 'validation')
    print(repr(''.join(chars)))
    print(t[:600])
