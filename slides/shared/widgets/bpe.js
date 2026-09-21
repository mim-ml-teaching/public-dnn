// Byte-pair encoding, step by step, on a few words with their counts in our book (experiments/bpe_sherlock.py).
// Left: every word split into its current tokens. Right: the most frequent adjacent pairs (weighted by the word
// counts); the top one is merged into a new token at the next step. Below: the merges learned so far, in order.
// config: { src: "../../assets/lecture08/data/bpe.json", step: 0, width: 1180 }
import { h, C, fmt } from './util.js';

const PALETTE = ['#2a3b55', '#3d2f4f', '#2e4a3a', '#4d3a2a'];

export async function mount(el, cfg) {
  el.classList.add('widget');
  const data = await (await fetch(cfg.src || '../../assets/lecture08/data/bpe.json')).json();
  const counts = data.widget, words = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  let step = cfg.step || 0;

  // replay `step` merges from scratch
  function state(nsteps) {
    let toks = Object.fromEntries(words.map(w => [w, [...w]]));
    const merges = [];
    for (let k = 0; k <= nsteps; k++) {
      const pc = new Map();
      for (const w of words) for (let i = 0; i + 1 < toks[w].length; i++) {
        const key = toks[w][i] + '\u0000' + toks[w][i + 1];
        pc.set(key, (pc.get(key) || 0) + counts[w]);
      }
      const pairs = [...pc.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([k, n]) => ({ a: k.split('\u0000')[0], b: k.split('\u0000')[1], n }));
      if (k === nsteps || !pairs.length) return { toks, pairs, merges };
      const { a, b, n } = pairs[0];
      merges.push({ a, b, n });
      for (const w of words) {
        const t = toks[w], out = [];
        for (let i = 0; i < t.length; i++) {
          if (i + 1 < t.length && t[i] === a && t[i + 1] === b) { out.push(a + b); i++; } else out.push(t[i]);
        }
        toks[w] = out;
      }
    }
  }

  const left = h('div', { style: 'flex:1.1' }), right = h('div', { style: 'flex:0.9' }), bottom = h('div', { style: 'margin-top:0.5em; min-height:2.6em' });
  const chip = (t, i, hl) => h('span', { style: `font-family:var(--mono); background:${hl ? C.accent : PALETTE[i % PALETTE.length]}; color:${hl ? C.bg : C.fg}; border-radius:4px; padding:0.05em 0.35em; margin-right:3px` }, t);

  function draw() {
    const { toks, pairs, merges } = state(step);
    const last = merges[merges.length - 1];
    left.replaceChildren(h('div', { style: `color:${C.dim}; margin-bottom:0.3em` }, 'word · count in the book · current tokens'),
      ...words.map(w => h('div', { style: 'display:flex; align-items:center; height:1.75em' },
        h('span', { style: `width:4.2em; font-family:var(--mono); color:${C.dim}` }, w),
        h('span', { style: `width:4em; text-align:right; margin-right:1em; font-family:var(--mono); color:${C.dim}` }, String(counts[w])),
        ...toks[w].map((t, i) => chip(t, i, last && t === last.a + last.b)))));
    right.replaceChildren(h('div', { style: `color:${C.dim}; margin-bottom:0.3em` }, 'adjacent pairs, counted over all words'),
      ...pairs.slice(0, 7).map((p, i) => h('div', { style: `display:flex; align-items:center; height:1.75em; ${i === 0 ? `color:${C.accent}; font-weight:600` : ''}` },
        h('span', { style: 'width:8em; font-family:var(--mono)' }, `${p.a} + ${p.b}`),
        h('div', { style: `width:${(200 * p.n) / pairs[0].n}px; height:0.8em; background:${i === 0 ? C.accent : C.blue}; border-radius:3px; margin-right:0.5em` }),
        h('span', { style: 'font-family:var(--mono)' }, String(p.n)))),
      pairs.length ? h('div', { style: `color:${C.accent}; margin-top:0.3em` }, `next merge: ${pairs[0].a} + ${pairs[0].b} → ${pairs[0].a + pairs[0].b}`) : h('div', { style: `color:${C.dim}` }, 'every word is one token'));
    bottom.replaceChildren(h('span', { style: `color:${C.dim}; margin-right:0.6em` }, `vocabulary: characters + ${merges.length} merge${merges.length === 1 ? '' : 's'}:`),
      ...merges.map((m, i) => h('span', { style: 'margin-right:0.9em; font-family:var(--mono)' }, h('span', { style: `color:${C.dim}` }, `${i + 1}. `), `${m.a}+${m.b}→`, chip(m.a + m.b, 0, i === merges.length - 1))));
  }

  el.append(h('div', { style: `display:flex; gap:2em; width:${cfg.width || 1180}px` }, left, right), bottom,
    h('div', { class: 'wctl interactive-only' },
      h('button', { onclick: () => { step = 0; draw(); } }, 'reset'),
      h('button', { onclick: () => { step = Math.max(0, step - 1); draw(); } }, '◀ undo'),
      h('button', { onclick: () => { step++; draw(); } }, 'merge ▶')));
  draw();
}
