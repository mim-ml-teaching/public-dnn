// Generating with a transformer, without a cache: our character transformer (lecture 9) really runs on the whole
// text so far at every step. One row per step: the characters fed in (the prompt, then everything generated so far),
// the last one's output gives the next character (accent), which becomes the last input of the next row.
// Cells already processed in an earlier step are dimmed: their keys and values come out exactly the same again
// (the causal mask: an earlier position never sees a later one). Right: the work, step by step and in total.
// With cache: true (lecture 10, the KV cache) the earlier cells are read from the cache (purple: their keys and values
// were stored when they were new) and only the newest position is computed; the first step processes the prompt.
// config: { model: "../../assets/lecture09/data/transformer", prompt: "Holmes", steps: 8, seed: 3, step: (initial; default all),
//           width: 1180, cache: false, next: (the closing sentence without the cache; default: "Next lecture: …") }
import { h, C, isPrint } from './util.js';
import { loadTransformer } from './chartransformer.js';
import { probs, rng, draw, show } from './charlstm.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadTransformer(cfg.model || '../../assets/lecture09/data/transformer');
  const prompt = cfg.prompt || 'Holmes', K = cfg.steps || 8, W = cfg.width || 1180;
  let seed = cfg.seed ?? 3, step = isPrint() ? K : (cfg.step ?? K);   // print: always the full run
  const cache = !!cfg.cache;
  let picks = [];
  function generate() {
    const r = rng(seed);
    let ids = m.encode(prompt);
    picks = [];
    for (let s = 0; s < K; s++) {
      const out = m.run(ids);
      const p = probs(out.logits.at(-1), 0.8);
      const k = draw(p, r);
      picks.push(k);
      ids = [...ids, k];
    }
  }
  const n0 = [...prompt].length, ncol = n0 + K, cw = 34, rh = 38, L = 96, T = 30;
  const gridW = L + ncol * cw + 60, sideX = gridW + 10;
  const svg = S('svg', { width: W, height: T + K * rh + 16, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const cap = h('div', { style: `min-height:2.6em; margin-top:0.2em; color:${C.fg}; line-height:1.4` });

  function render() {
    svg.replaceChildren();
    svg.append(S('text', { x: L, y: 16, fill: C.dim, 'font-size': 14 }, cache ? 'earlier positions: keys and values read from the cache' : 'input of each forward pass (the whole text so far)'));
    svg.append(S('text', { x: sideX, y: 16, fill: C.dim, 'font-size': 14 }, 'positions processed: this step / so far'));
    let total = 0;
    for (let s = 0; s < K; s++) {
      const y = T + s * rh, on = s < step, n = n0 + s;
      svg.append(S('text', { x: L - 12, y: y + 22, fill: on ? C.fg : C.dim, 'font-size': 14, 'text-anchor': 'end', opacity: on ? 1 : 0.4 }, `step ${s + 1}`));
      if (!on) {
        svg.append(S('rect', { x: L, y: y + 4, width: n * cw - 4, height: rh - 10, rx: 5, fill: 'none', stroke: C.line, 'stroke-dasharray': '3 3', opacity: 0.6 }));
        continue;
      }
      const work = cache && s > 0 ? 1 : n;
      total += work;
      for (let t = 0; t < n; t++) {
        const ch = t < n0 ? [...prompt][t] : m.vocab[picks[t - n0]], again = s > 0 && t < n - 1, fresh = !again;
        if (cache && again) {                                   // read from the cache, not computed
          svg.append(S('rect', { x: L + t * cw, y: y + 4, width: cw - 4, height: rh - 10, rx: 5, fill: 'none', stroke: C.purple, 'stroke-dasharray': '4 3', opacity: 0.8 }));
          svg.append(S('text', { x: L + t * cw + (cw - 4) / 2, y: y + 23, fill: C.purple, 'font-size': 12, 'text-anchor': 'middle', opacity: 0.85 }, 'K V'));
          continue;
        }
        svg.append(S('rect', { x: L + t * cw, y: y + 4, width: cw - 4, height: rh - 10, rx: 5,
          fill: fresh ? C.bg3 : C.bg2, stroke: t === n - 1 ? C.blue : C.line, 'stroke-width': t === n - 1 ? 2 : 1, opacity: again ? 0.55 : 1 }));
        svg.append(S('text', { x: L + t * cw + (cw - 4) / 2, y: y + 23, fill: t >= n0 ? C.accent : C.fg, 'font-size': 17, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace', opacity: again ? 0.55 : 1 }, show(ch)));
        if (again) svg.append(S('line', { x1: L + t * cw + 3, y1: y + rh - 9, x2: L + t * cw + cw - 7, y2: y + rh - 9, stroke: C.red, 'stroke-width': 2, opacity: 0.7 }));
      }
      // the output of the last position: the next character
      const xo = L + n * cw;
      svg.append(S('text', { x: xo + 4, y: y + 23, fill: C.dim, 'font-size': 15 }, '→'));
      svg.append(S('rect', { x: xo + 22, y: y + 4, width: cw - 4, height: rh - 10, rx: 5, fill: C.accent }));
      svg.append(S('text', { x: xo + 22 + (cw - 4) / 2, y: y + 23, fill: C.bg, 'font-size': 17, 'font-weight': 700, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, show(m.vocab[picks[s]])));
      svg.append(S('text', { x: sideX, y: y + 22, fill: C.fg, 'font-size': 15, 'font-family': 'var(--mono), monospace' }, `${String(work).padStart(2)} / ${String(total).padStart(3)}`));
      if (cache) svg.append(S('text', { x: sideX + 90, y: y + 22, fill: C.purple, 'font-size': 13, opacity: 0.9 }, s ? `${n - 1} from the cache` : 'the prompt, at once'));
      else svg.append(S('text', { x: sideX + 90, y: y + 22, fill: C.red, 'font-size': 13, opacity: 0.85 }, s ? `${n - 1} recomputed` : ''));
    }
    const gen = picks.slice(0, step).map(k => m.vocab[k]).join('');
    cap.replaceChildren(h('span', {}, `Text: `), h('span', { style: 'font-family:var(--mono)' }, prompt), h('span', { style: `font-family:var(--mono); color:${C.accent}` }, gen.replace(/\n/g, '↵')),
      h('span', { style: `color:${C.dim}` }, !step ? '  Press step ▶.' : cache
        ? `.  ${step} new characters cost ${total} position computations (the prompt once, then one per character); the cache holds the keys and values of ${n0 + step - 1} positions in each layer.`
        : `.  ${step} new characters cost ${total} position computations; each one in red was computed before, with the same result. ${cfg.next ?? 'Next lecture: keep the keys and values (the KV cache).'}`));
  }
  const btn = (label, f) => h('button', { onclick: () => { f(); render(); } }, label);
  el.append(svg, cap, h('div', { class: 'wctl interactive-only' },
    btn('⏮', () => { step = 0; }), btn('◀', () => { step = Math.max(0, step - 1); }), btn('step ▶', () => { step = Math.min(K, step + 1); }),
    btn('new draw', () => { seed = Math.floor(Math.random() * 1e6); generate(); step = 0; })));
  generate();
  render();
}
