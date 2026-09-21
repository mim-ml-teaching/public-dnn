// Beam search on our character LSTM (lecture 8), run live in the browser, drawn as a lattice.
// Column t = the B prefixes kept after t steps (sorted by score, best on top); each cell is the character that the
// prefix ended with, joined by a line to the prefix it extends. Accent: the path of the best current prefix; white:
// paths still alive (an ancestor of a kept prefix); dark: pruned. Right: the kept prefixes with their log-probability.
// config: { model: "../../assets/lecture08/data/lstm", prefix: "“I have no doubt that ", beam: 3, beams: [1,2,3,5,8],
//           length: 20, step: (initial step; default = length), width: 1180, rowH: 30 }
import { h, C, fmt } from './util.js';
import { loadLSTM, show } from './charlstm.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const logSoftmax = l => {
  let mx = -Infinity;
  for (const v of l) mx = Math.max(mx, v);
  let s = 0;
  for (const v of l) s += Math.exp(v - mx);
  const z = mx + Math.log(s);
  return Array.from(l, v => v - z);
};

// cols[t] = [{ ch, lp, parent (index in cols[t-1]), text }], sorted by lp; cols[0] = [the prefix]
function search(m, prefix, B, L) {
  let start = m.init();
  start = m.feed(start, prefix);
  const cols = [[{ ch: '', lp: 0, parent: -1, text: '', s: start }]];
  for (let t = 1; t <= L; t++) {
    const cand = [];
    cols[t - 1].forEach((b, j) => logSoftmax(b.s.logits).forEach((v, i) => cand.push({ j, i, lp: b.lp + v })));
    cand.sort((a, b) => b.lp - a.lp);
    cols.push(cand.slice(0, B).map(c => {
      const par = cols[t - 1][c.j];
      return { ch: m.vocab[c.i], lp: c.lp, parent: c.j, text: par.text + m.vocab[c.i], s: m.step(par.s, c.i) };
    }));
  }
  return cols;
}

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadLSTM(cfg.model || '../../assets/lecture08/data/lstm');
  const prefix = cfg.prefix ?? '“I have no doubt that ', L = cfg.length || 20, W = cfg.width || 1180;
  const widths = cfg.beams || [1, 2, 3, 5, 8], maxB = Math.max(...widths), rowH = cfg.rowH || 27;
  let B = cfg.beam || 3, step = cfg.step ?? L;
  const results = {};
  const get = b => (results[b] ||= search(m, prefix, b, L));
  const greedy = get(1)[L][0];

  const RW = 330, x0 = 40, colW = (W - RW - x0 - 20) / L, H = maxB * rowH + 30;
  const X = t => x0 + (t - 0.5) * colW, Y = r => 26 + r * rowH + rowH / 2;
  const svg = S('svg', { width: W - RW, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const side = h('div', { style: `width:${RW}px; font-size:0.85em` });
  const readout = h('div', { style: `margin-top:0.3em; color:${C.dim}; min-height:2.8em; line-height:1.4` });

  function draw() {
    const cols = get(B);
    svg.replaceChildren();
    // alive: ancestors of the prefixes kept at `step`; best: the path of the top one
    const alive = cols.map(c => new Set()), best = cols.map(() => -1);
    cols[step].forEach((_, r) => { for (let t = step, j = r; t >= 0; j = cols[t][j].parent, t--) alive[t].add(j); });
    for (let t = step, j = 0; t >= 0; j = cols[t][j].parent, t--) best[t] = j;
    svg.append(S('text', { x: x0 - 30, y: Y(0) + 5, fill: C.dim, 'font-size': 14, 'text-anchor': 'middle' }, 'start'));
    svg.append(S('circle', { cx: x0 - 4, cy: Y(0), r: 5, fill: C.fg }));
    for (let t = 1; t <= step; t++) {
      svg.append(S('text', { x: X(t), y: 12, fill: C.dim, 'font-size': 12, 'text-anchor': 'middle' }, String(t)));
      cols[t].forEach((c, r) => {
        const isBest = best[t] === r, on = alive[t].has(r);
        const col = isBest ? C.accent : on ? C.fg : '#4a4f5b';
        const px = t === 1 ? x0 - 4 : X(t - 1) + colW * 0.32, py = Y(c.parent);
        svg.append(S('line', { x1: px, y1: py, x2: X(t) - colW * 0.32, y2: Y(r), stroke: isBest ? C.accent : on ? C.dim : '#3a3f4b', 'stroke-width': isBest ? 2.5 : 1.2 }));
        svg.append(S('rect', { x: X(t) - colW * 0.32, y: Y(r) - rowH * 0.4, width: colW * 0.64, height: rowH * 0.8, rx: 4,
          fill: isBest ? C.bg3 : C.bg2, stroke: isBest ? C.accent : on ? C.line : '#2d313a', 'stroke-width': isBest ? 2 : 1 }));
        svg.append(S('text', { x: X(t), y: Y(r) + 6, fill: col, 'font-size': 17, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace', 'font-weight': isBest ? 700 : 400 }, show(c.ch)));
      });
    }
    // right: the kept prefixes now
    const vis = s => s.replace(/ /g, '␣');
    side.replaceChildren(h('div', { style: `color:${C.dim}; margin-bottom:0.3em; font-family:var(--sans)` }, step ? `kept after ${step} step${step > 1 ? 's' : ''} · log p` : 'start'),
      ...cols[step].map((c, r) => h('div', { style: `display:flex; justify-content:space-between; height:${rowH * 0.85}px; align-items:center; font-family:var(--mono); color:${r === 0 ? C.accent : C.fg}` },
        h('span', { style: 'white-space:pre' }, vis(c.text.slice(-22)) || '·'), h('span', { style: `color:${r === 0 ? C.accent : C.dim}` }, step ? fmt(c.lp, 1) : ''))));
    const top = cols[step][0];
    readout.replaceChildren(
      h('div', {}, h('span', { style: 'font-family:var(--mono)' }, prefix), h('span', { style: `font-family:var(--mono); color:${C.accent}` }, top.text), step ? `  log p = ${fmt(top.lp, 2)}` : ''),
      step === L && B > 1 ? h('div', {}, 'greedy: ', h('span', { style: 'font-family:var(--mono)' }, prefix + greedy.text), `  log p = ${fmt(greedy.lp, 2)}`) : '');
    counter.textContent = `${step} / ${L}`;
    bs.forEach((x, i) => x.classList.toggle('active', widths[i] === B));
  }

  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = 'play'; };
  const counter = h('span', { style: `color:${C.dim}; margin-left:0.6em; font-family:var(--mono)` });
  const playBtn = h('button', { onclick: () => {
    if (timer) return stop();
    if (step === L) step = 0;
    playBtn.textContent = 'pause';
    timer = setInterval(() => { if (step < L) { step++; draw(); } else stop(); }, 350);
  } }, 'play');
  const bs = widths.map(b => h('button', { onclick: () => { B = b; draw(); } }, b === 1 ? 'greedy (B = 1)' : `B = ${b}`));
  const sw = (c, b) => h('span', { style: `display:inline-block; width:0.9em; height:0.9em; background:${C.bg2}; border:2px solid ${c}; border-radius:3px; vertical-align:-0.1em; margin:0 0.3em 0 0.8em${b ? '' : ''}` });
  const legend = h('div', { style: `color:${C.dim}; font-size:0.8em; margin-top:0.2em` },
    'column t: the B prefixes kept after t characters (best on top); a line joins a character to the prefix it extends',
    sw(C.accent), 'best prefix', sw(C.fg), 'still alive', sw('#4a4f5b'), 'pruned');
  el.append(h('div', { style: `display:flex; gap:20px; width:${W}px` }, svg, side), legend, readout,
    h('div', { class: 'wctl interactive-only' }, ...bs,
      h('button', { style: 'margin-left:1em', onclick: () => { stop(); step = 0; draw(); } }, '⏮'),
      h('button', { onclick: () => { stop(); step = Math.max(0, step - 1); draw(); } }, '◀'),
      h('button', { onclick: () => { stop(); step = Math.min(L, step + 1); draw(); } }, 'step ▶'),
      playBtn, counter));
  draw();
}
