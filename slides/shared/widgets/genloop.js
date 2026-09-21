// Text generation as a loop, step by step, with our character LSTM (lecture 8).
// Each column is one step: the input character goes into the LSTM (the state comes from the previous step), the
// LSTM gives probabilities for the next character (top 4 shown), one character is picked (sampled, or the most
// probable one), appended to the text, and fed back in as the input of the next step (the accent arrow).
// config: { model: "../../assets/lecture08/data/lstm", prefix: "Holmes", steps: 9, seed: 5, mode: "sample"|"greedy",
//           step: (initial step; default = steps; print always shows all steps), width: 1180 }
import { h, C, fmt, isPrint } from './util.js';
import { loadLSTM, probs, rng, draw, show } from './charlstm.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadLSTM(cfg.model || '../../assets/lecture08/data/lstm');
  const prefix = cfg.prefix || 'Holmes', K = cfg.steps || 9, W = cfg.width || 1180, H = 330;
  let seed = cfg.seed ?? 5, mode = cfg.mode || 'sample', step = isPrint() ? K : (cfg.step ?? K);
  let cols = [];

  function run() {   // cols[t] = { inp, p, pick }
    const r = rng(seed);
    let s = m.feed(m.init(), prefix.slice(0, -1));
    let inp = m.index[prefix.at(-1)];
    cols = [];
    for (let t = 0; t < K; t++) {
      s = m.step(s, inp);
      const p = probs(s.logits, 1);
      const pick = mode === 'greedy' ? p.indexOf(Math.max(...p)) : draw(p, r);
      cols.push({ inp, p, pick });
      inp = pick;
    }
  }

  const x0 = 150, colW = (W - x0 - 20) / K, X = t => x0 + t * colW + colW / 2;
  const yPick = 34, yBars = 92, rowH = 21, yCell = 236, yIn = 300;
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const defs = S('defs');
  for (const [id, col] of [['a', C.accent], ['p', C.purple], ['d', C.dim]]) {
    const mk = S('marker', { id: `gl-${id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
    mk.append(S('path', { d: 'M0,0 L10,5 L0,10 z', fill: col }));
    defs.append(mk);
  }
  const textLine = h('div', { style: `font-family:var(--mono); font-size:1.15em; margin-bottom:0.3em; white-space:pre` });
  const cap = h('div', { style: `min-height:2.8em; margin-top:0.3em; color:${C.fg}; line-height:1.4` });
  const vis = c => show(c);

  function drawAll() {
    svg.replaceChildren(defs);
    // the prefix read so far
    svg.append(S('rect', { x: 4, y: yCell - 26, width: 112, height: 52, rx: 8, fill: C.bg2, stroke: C.line }));
    svg.append(S('text', { x: 60, y: yCell - 4, fill: C.dim, 'font-size': 14, 'text-anchor': 'middle' }, 'has read'));
    svg.append(S('text', { x: 60, y: yCell + 16, fill: C.fg, 'font-size': 15, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, `“${prefix.slice(0, -1)}”`));
    svg.append(S('line', { x1: 116, y1: yCell, x2: X(0) - 32, y2: yCell, stroke: C.purple, 'stroke-width': 2.5, 'marker-end': 'url(#gl-p)' }));
    svg.append(S('text', { x: (116 + X(0) - 32) / 2, y: yCell - 8, fill: C.purple, 'font-size': 14, 'text-anchor': 'middle', 'font-style': 'italic' }, 'h'));
    // row labels
    for (const [y, t] of [[yPick, 'picked'], [yBars + 1.5 * rowH, 'next char?'], [yIn, 'input']])
      svg.append(S('text', { x: 116, y: y + 5, fill: C.dim, 'font-size': 14, 'text-anchor': 'end' }, t));
    for (let t = 0; t < K; t++) {
      const x = X(t), on = t < step, cur = t === step - 1, c = cols[t];
      if (!on) {   // a step not taken yet: an empty outline, nothing that gives away the next characters
        const g0 = S('g', { opacity: 0.25 });
        svg.append(g0);
        g0.append(S('rect', { x: x - 18, y: yIn - 17, width: 36, height: 34, rx: 6, fill: 'none', stroke: C.dim, 'stroke-dasharray': '3 3' }));
        g0.append(S('rect', { x: x - 32, y: yCell - 18, width: 64, height: 36, rx: 8, fill: 'none', stroke: C.purple }));
        g0.append(S('rect', { x: x - 17, y: yPick - 16, width: 34, height: 32, rx: 6, fill: 'none', stroke: C.dim, 'stroke-dasharray': '3 3' }));
        if (t < K - 1) g0.append(S('line', { x1: x + 32, y1: yCell, x2: X(t + 1) - 34, y2: yCell, stroke: C.purple, 'stroke-width': 1.5 }));
        continue;
      }
      const g = S('g');
      svg.append(g);
      // input box: the last prefix character, or the character picked at the previous step
      const fed = t > 0;
      g.append(S('rect', { x: x - 18, y: yIn - 17, width: 36, height: 34, rx: 6, fill: C.bg2, stroke: fed ? C.accent : C.fg, 'stroke-width': fed ? 2 : 1.2 }));
      g.append(S('text', { x, y: yIn + 7, fill: fed ? C.accent : C.fg, 'font-size': 20, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, vis(m.vocab[c.inp])));
      g.append(S('line', { x1: x, y1: yIn - 17, x2: x, y2: yCell + 20, stroke: C.dim, 'stroke-width': 1.5, 'marker-end': 'url(#gl-d)' }));
      // the cell and the state arrow to the next step
      g.append(S('rect', { x: x - 32, y: yCell - 18, width: 64, height: 36, rx: 8, fill: cur ? C.bg3 : C.bg2, stroke: cur ? C.accent : C.purple, 'stroke-width': cur ? 3 : 1.8 }));
      g.append(S('text', { x, y: yCell + 6, fill: C.purple, 'font-size': 15, 'text-anchor': 'middle' }, 'LSTM'));
      if (t < K - 1) g.append(S('line', { x1: x + 32, y1: yCell, x2: X(t + 1) - 34, y2: yCell, stroke: C.purple, 'stroke-width': 2.5, 'marker-end': 'url(#gl-p)' }));
      g.append(S('line', { x1: x, y1: yCell - 18, x2: x, y2: yBars + 4 * rowH + 2, stroke: C.dim, 'stroke-width': 1.5, 'marker-end': 'url(#gl-d)' }));
      // probabilities: top 4 (the picked one replaces the 4th if it is not among them)
      let top = c.p.map((v, i) => i).sort((a, b) => c.p[b] - c.p[a]).slice(0, 4);
      if (!top.includes(c.pick)) top[3] = c.pick;
      top.forEach((i, r) => {
        const y = yBars + r * rowH, picked = i === c.pick;
        g.append(S('text', { x: x - 40, y: y + 5, fill: picked ? C.accent : C.dim, 'font-size': 14, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace', 'font-weight': picked ? 700 : 400 }, vis(m.vocab[i])));
        g.append(S('rect', { x: x - 30, y: y - 6, width: Math.max(1.5, 42 * c.p[i]), height: 12, rx: 2, fill: picked ? C.accent : C.blue, opacity: picked ? 1 : 0.75 }));
        g.append(S('text', { x: x + 15, y: y + 5, fill: picked ? C.accent : C.dim, 'font-size': 12 }, `${fmt(100 * c.p[i], 0)}%`));
      });
      g.append(S('line', { x1: x, y1: yBars - 12, x2: x, y2: yPick + 19, stroke: C.accent, 'stroke-width': 1.5, 'marker-end': 'url(#gl-a)' }));
      // the picked character, appended and fed back as the next input
      g.append(S('rect', { x: x - 17, y: yPick - 16, width: 34, height: 32, rx: 6, fill: C.accent }));
      g.append(S('text', { x, y: yPick + 7, fill: C.bg, 'font-size': 20, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace', 'font-weight': 700 }, vis(m.vocab[c.pick])));
      if (t < K - 1) {
        const xm = x + colW / 2, xn = X(t + 1) - 19, r = 8;
        g.append(S('path', { d: `M${x + 17},${yPick} H${xm - r} Q${xm},${yPick} ${xm},${yPick + r} V${yIn - r} Q${xm},${yIn} ${xm + r},${yIn} H${xn}`,
          fill: 'none', stroke: C.accent, 'stroke-width': 2, 'stroke-dasharray': '6 4', 'marker-end': 'url(#gl-a)' }));
      }
    }
    // text so far
    const gen = cols.slice(0, step).map(c => m.vocab[c.pick]).join('');
    textLine.replaceChildren(h('span', { style: `color:${C.dim}; font-family:var(--sans); font-size:0.8em; margin-right:0.6em` }, 'text:'),
      h('span', { style: `color:${C.fg}` }, prefix), h('span', { style: `color:${C.accent}` }, gen.replace(/\n/g, '↵')), h('span', { style: `color:${C.accent}` }, '▌'));
    if (step === 0) cap.textContent = `The LSTM has read “${prefix.slice(0, -1)}”; its state h goes into the first step together with the last character “${prefix.at(-1)}”. Press step ▶.`;
    else {
      const c = cols[step - 1], how = mode === 'greedy' ? 'take the most probable' : 'sample';
      cap.textContent = `Step ${step}: input “${vis(m.vocab[c.inp])}” → LSTM → probabilities for the next character → ${how}: “${vis(m.vocab[c.pick])}” (${fmt(100 * c.p[c.pick], 0)}%) → append it to the text and feed it in as the next input.`;
    }
    counter.textContent = `${step} / ${K}`;
    modeBtns.forEach(([b, md]) => b.classList.toggle('active', md === mode));
  }

  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = 'play'; };
  const counter = h('span', { style: `color:${C.dim}; margin-left:0.6em; font-family:var(--mono)` });
  const playBtn = h('button', { onclick: () => {
    if (timer) return stop();
    if (step === K) step = 0;
    playBtn.textContent = 'pause';
    drawAll();
    timer = setInterval(() => { if (step < K) { step++; drawAll(); } else stop(); }, 900);
  } }, 'play');
  const modeBtns = [['sample', 'sample'], ['greedy', 'most probable']].map(([md, label]) =>
    [h('button', { onclick: () => { mode = md; run(); drawAll(); } }, label), md]);
  el.append(textLine, svg, cap, h('div', { class: 'wctl interactive-only' },
    h('button', { onclick: () => { stop(); step = 0; drawAll(); } }, '⏮'),
    h('button', { onclick: () => { stop(); step = Math.max(0, step - 1); drawAll(); } }, '◀'),
    h('button', { onclick: () => { stop(); step = Math.min(K, step + 1); drawAll(); } }, 'step ▶'),
    playBtn, counter,
    h('span', { style: 'margin-left:1.2em' }), ...modeBtns.map(([b]) => b),
    h('button', { onclick: () => { seed = Math.floor(Math.random() * 1e6); mode = 'sample'; run(); step = 0; drawAll(); } }, 'new draw')));
  run();
  drawAll();
}
