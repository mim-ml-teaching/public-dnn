// Token chips: the same string split by two tokenizers (data from experiments/tokenize_examples.py).
// config: { src: "../../assets/lecture08/data/tokenize.json", path: (optional sub-object), examples: ["en", "pl"], tokenizers: ["gpt2", "gpt-oss"],
//           names: { "gpt2": "GPT-2 (2019)", "gpt-oss": "gpt-oss (2025)" }, ids: false, width: 1180, size: 1,
//           stack: false (name above the chips instead of beside them), label: true (false: no name, no count),
//           units: { "presplit": "pieces" } (the word after the count with stack; default "tokens") }
// A leading space of a token is drawn as a dim ␣. Pieces that are only part of a multi-byte character (they decode
// to U+FFFD) are drawn as ▯ in red: the tokenizer works on bytes, and "ę" is two bytes in UTF-8.
import { h, C } from './util.js';

const PALETTE = ['#2a3b55', '#3d2f4f', '#2e4a3a', '#4d3a2a'];

export async function mount(el, cfg) {
  el.classList.add('widget');
  const raw = await (await fetch(cfg.src || '../../assets/lecture08/data/tokenize.json')).json();
  const data = cfg.path ? raw[cfg.path] : raw;   // path: a sub-object in the same format (e.g. "as_tokens" in bpe.json)
  const names = cfg.names || { gpt2: 'GPT-2 (2019)', 'gpt-oss': 'gpt-oss (2025)' };
  const wrap = h('div', { style: `width:${cfg.width || 1180}px; font-size:${cfg.size || 1}em` });
  for (const ex of cfg.examples || ['en']) {
    if ((cfg.examples || []).length > 1 || cfg.showText) wrap.append(h('div', { style: `color:${C.dim}; margin:0.5em 0 0.2em; font-family:var(--mono); white-space:pre-wrap` }, data.examples[ex]));
    for (const tk of cfg.tokenizers || ['gpt2', 'gpt-oss']) {
      const e = data.tokenizers[tk].examples[ex];
      const name = h('span', { style: `${cfg.stack ? '' : 'width:11em; '}color:${C.dim}; font-family:var(--sans)` }, `${names[tk] || tk}: `, h('b', {}, String(e.ids.length)), cfg.stack ? ` ${cfg.units?.[tk] || 'tokens'}` : '');
      const row = h('div', { style: 'display:flex; flex-wrap:wrap; gap:3px; align-items:center; margin:0.2em 0' });
      if (cfg.label !== false && !cfg.stack) row.append(name);
      if (cfg.label !== false && cfg.stack) wrap.append(h('div', { style: 'font-size:0.8em; margin-top:0.5em' }, name));
      e.pieces.forEach((p, i) => {
        const bad = p.includes('�');
        const chip = h('span', { title: `token id ${e.ids[i]}`, style: `font-family:var(--mono); background:${PALETTE[i % PALETTE.length]}; border-radius:4px; padding:0.05em 0.3em; white-space:pre; color:${bad ? C.red : C.fg}` });
        if (bad) chip.textContent = '▯';
        else {
          const lead = p.match(/^ +/)?.[0].length || 0;
          if (lead) chip.append(h('span', { style: `color:${C.dim}` }, '␣'.repeat(lead)));
          chip.append(p.slice(lead));
        }
        if (cfg.ids) chip.append(h('sub', { style: `color:${C.dim}; font-size:0.6em; margin-left:0.2em` }, String(e.ids[i])));
        row.append(chip);
      });
      wrap.append(row);
    }
  }
  el.append(wrap);
}
