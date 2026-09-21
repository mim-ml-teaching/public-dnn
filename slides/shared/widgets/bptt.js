// Backpropagation through time, step by step, on an unrolled RNN reading a short text.
// Forward: the state h_t flows to the right (accent), each step has a loss L_t (predict the next character).
// Backward: the gradient flows to the left (red), from every loss and from the next state; every step adds one term
// to the gradient of the shared weights W (the tiles at the bottom); then W is updated once.
// mode "full": one pass over the whole sequence. mode "truncated": chunks of `chunk` steps; the state is carried
// into the next chunk (forward), but the gradient stops at the chunk boundary (✂, h.detach()); one update per chunk.
// config: { mode: "full" | "truncated", text: "Holmes said.", chunk: 4, frame: (initial frame; a number or "end"),
//           width: 1180, height: 300 }
import { h, C } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const sub = n => String(n).split('').map(d => '₀₁₂₃₄₅₆₇₈₉'[+d]).join('');
const vis = c => (c === ' ' ? '␣' : c);

function makeFrames(text, mode, k) {
  const N = text.length - 1;   // inputs text[0..N-1], targets text[1..N]
  const st = { fwd: Array(N).fill(0), loss: Array(N).fill(0), bwd: Array(N).fill(0), term: Array(N).fill(0),
    cut: Array(N).fill(0), done: Array(N).fill(0), updates: 0, stored: 0 };
  const frames = [];
  const push = cap => frames.push({ ...JSON.parse(JSON.stringify(st)), cap });
  const chunks = mode === 'truncated' ? Array.from({ length: Math.ceil(N / k) }, (_, c) => [c * k, Math.min(N, (c + 1) * k)]) : [[0, N]];
  push(mode === 'truncated'
    ? `${N} characters, cut into chunks of ${k}. Targets: the same text shifted by one.`
    : `A chunk of ${N} characters. Targets: the same text shifted by one.`);
  chunks.forEach(([a, b], c) => {
    if (c > 0) { for (let t = 0; t < a; t++) st.done[t] = 1; st.term.fill(0); st.stored = 0; }
    for (let t = a; t < b; t++) {
      st.fwd[t] = st.loss[t] = 1; st.stored++;
      push(t === a && c > 0
        ? `Forward: the state h${sub(t)} is carried over from the previous chunk, so the model still sees the earlier text.`
        : `Forward, step ${t + 1}: h${sub(t + 1)} = f_W(h${sub(t)}, “${vis(text[t])}”); loss L${sub(t + 1)} for the next character “${vis(text[t + 1])}”.`);
    }
    push(`Loss = L${sub(a + 1)} + … + L${sub(b)}. All ${b - a} states h are kept in memory for the backward pass.`);
    for (let t = b - 1; t >= a; t--) {
      st.bwd[t] = 1; st.term[t] = 1;
      push(t === b - 1
        ? `Backward, step ${t + 1}: the gradient starts at L${sub(t + 1)}. Step ${t + 1} adds its term to ∂L/∂W.`
        : `Backward, step ${t + 1}: the gradient at h${sub(t + 1)} comes from L${sub(t + 1)} and from h${sub(t + 2)}. Step ${t + 1} adds its term to ∂L/∂W.`);
    }
    if (c > 0) { st.cut[a] = 1; push(`Stop at the chunk boundary: no gradient into the previous chunk (h.detach()). L${sub(a + 1)} cannot blame characters before it.`); }
    st.updates++;
    push(mode === 'truncated'
      ? `Update W with the ${b - a} terms of this chunk (update ${st.updates} of ${chunks.length}).`
      : `One update of W with the sum of all ${N} terms: the same W is used at every step.`);
  });
  return { frames, N };
}

export function mount(el, cfg) {
  el.classList.add('widget');
  const text = cfg.text || 'Holmes said.', mode = cfg.mode || 'full', k = cfg.chunk || 4;
  const W = cfg.width || 1180, H = cfg.height || 300;
  const { frames, N } = makeFrames(text, mode, k);
  let f = cfg.frame === 'end' ? frames.length - 1 : Math.min(frames.length - 1, cfg.frame ?? 0);

  const x0 = 70, colW = (W - x0 - 150) / N;
  const X = t => x0 + t * colW + colW / 2;
  const yTg = 10, yL = 62, yC = 150, yIn = 214, yT = 258;
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const cap = h('div', { style: `min-height:2.6em; margin-top:0.2em; font-size:0.95em; color:${C.fg}` });
  const defs = S('defs');
  for (const [id, col] of [['ba', C.accent], ['br', C.red], ['bd', '#3a3f4b'], ['bg', C.green], ['bm', C.dim]]) {
    const m = S('marker', { id: `bptt-${id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
    m.append(S('path', { d: 'M0,0 L10,5 L0,10 z', fill: col }));
    defs.append(m);
  }

  function draw() {
    const s = frames[f];
    svg.replaceChildren(defs);
    const dim = '#3a3f4b', cw = colW * 0.62;
    // chunk separators
    if (mode === 'truncated') for (let a = 0; a < N; a += k) {
      if (a > 0) svg.append(S('line', { x1: x0 + a * colW, x2: x0 + a * colW, y1: 4, y2: yT + 24, stroke: C.dim, 'stroke-dasharray': '4 5', 'stroke-width': 1 }));
      svg.append(S('text', { x: x0 + a * colW + 6, y: yT + 40, fill: C.dim, 'font-size': 14 }, `chunk ${a / k + 1}`));
    }
    // h0
    svg.append(S('text', { x: x0 - 34, y: yC + 6, fill: C.dim, 'font-size': 18, 'text-anchor': 'middle' }, 'h₀=0'));
    for (let t = 0; t < N; t++) {
      const x = X(t), on = s.fwd[t], old = s.done[t];
      const stroke = !on ? dim : old ? C.dim : C.purple;
      // forward arrow into cell t
      const xa = t === 0 ? x0 - 12 : X(t - 1) + cw / 2;
      svg.append(S('line', { x1: xa, x2: x - cw / 2 - 2, y1: yC - 6, y2: yC - 6, stroke: on ? (old ? C.dim : C.accent) : dim, 'stroke-width': on ? 2.5 : 1.5, 'marker-end': `url(#bptt-${on && !old ? 'ba' : 'bd'})` }));
      // input → cell
      svg.append(S('text', { x, y: yIn + 6, fill: on ? C.fg : C.dim, 'font-size': 22, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, vis(text[t])));
      svg.append(S('line', { x1: x, x2: x, y1: yIn - 18, y2: yC + 22, stroke: on ? C.dim : dim, 'stroke-width': 1.5, 'marker-end': `url(#bptt-${on ? 'bm' : 'bd'})` }));
      // cell
      svg.append(S('rect', { x: x - cw / 2, y: yC - 20, width: cw, height: 40, rx: 8, fill: on && !old ? C.bg3 : C.bg2, stroke, 'stroke-width': 2 }));
      svg.append(S('text', { x, y: yC + 6, fill: on ? (old ? C.dim : C.purple) : dim, 'font-size': 16, 'text-anchor': 'middle', 'font-style': 'italic' }, `h${sub(t + 1)}`));
      // cell → loss
      const lm = s.loss[t] ? (old ? 'bm' : 'bg') : 'bd';
      svg.append(S('line', { x1: x - 6, x2: x - 6, y1: yC - 20, y2: yL + 20, stroke: s.loss[t] ? (old ? C.dim : C.green) : dim, 'stroke-width': 1.5, 'marker-end': `url(#bptt-${lm})` }));
      // target → loss
      svg.append(S('line', { x1: x, x2: x, y1: yTg + 12, y2: yL - 16, stroke: s.loss[t] ? (old ? C.dim : C.green) : dim, 'stroke-width': 1.5, 'marker-end': `url(#bptt-${lm})` }));
      svg.append(S('rect', { x: x - 26, y: yL - 14, width: 52, height: 32, rx: 6, fill: C.bg2, stroke: s.loss[t] ? (old ? C.dim : C.green) : dim, 'stroke-width': 1.5 }));
      svg.append(S('text', { x, y: yL + 8, fill: s.loss[t] ? (old ? C.dim : C.green) : dim, 'font-size': 16, 'text-anchor': 'middle' }, `L${sub(t + 1)}`));
      svg.append(S('text', { x, y: yTg + 6, fill: s.loss[t] && !old ? C.green : C.dim, 'font-size': 17, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, vis(text[t + 1])));
      // backward: loss → cell, next cell → this cell
      if (s.bwd[t]) {
        const col = old ? C.dim : C.red;
        svg.append(S('line', { x1: x + 8, x2: x + 8, y1: yL + 20, y2: yC - 22, stroke: col, 'stroke-width': 2.5, 'marker-end': `url(#bptt-${old ? 'bd' : 'br'})` }));
        if (t + 1 < N && s.bwd[t + 1]) {
          const cut = s.cut[t + 1];
          svg.append(S('line', { x1: X(t + 1) - cw / 2, x2: cut ? x + cw / 2 + colW * 0.25 : x + cw / 2 + 2, y1: yC + 10, y2: yC + 10, stroke: col, 'stroke-width': 2.5,
            'stroke-dasharray': cut ? '5 4' : 'none', 'marker-end': cut ? 'none' : `url(#bptt-${old ? 'bd' : 'br'})` }));
        }
      }
      if (s.cut[t]) svg.append(S('text', { x: x - cw / 2 - colW * 0.19, y: yC + 17, fill: C.red, 'font-size': 22, 'text-anchor': 'middle' }, '✂'));
      // the term of ∂L/∂W from this step
      svg.append(S('rect', { x: x - cw / 2, y: yT - 12, width: cw, height: 20, rx: 4, fill: s.term[t] ? C.red : C.bg2, stroke: s.term[t] ? C.red : dim, opacity: s.term[t] ? 0.85 : 1 }));
    }
    svg.append(S('text', { x: x0 - 12, y: yT + 4, fill: C.dim, 'font-size': 14, 'text-anchor': 'end' }, 'terms of ∂L/∂W'));
    svg.append(S('text', { x: x0 - 12, y: yIn + 6, fill: C.dim, 'font-size': 14, 'text-anchor': 'end' }, 'input'));
    svg.append(S('text', { x: x0 - 12, y: yTg + 6, fill: C.dim, 'font-size': 14, 'text-anchor': 'end' }, 'target'));
    // right side: memory and updates
    const xr = X(N - 1) + colW / 2 + 24;
    svg.append(S('text', { x: xr, y: yC - 30, fill: C.dim, 'font-size': 15 }, 'states in memory'));
    svg.append(S('text', { x: xr, y: yC - 6, fill: C.fg, 'font-size': 22, 'font-weight': 600 }, String(s.stored)));
    svg.append(S('text', { x: xr, y: yT - 22, fill: C.dim, 'font-size': 15 }, 'updates of W'));
    svg.append(S('text', { x: xr, y: yT + 4, fill: s.updates ? C.accent : C.fg, 'font-size': 22, 'font-weight': 600 }, String(s.updates)));
    cap.textContent = s.cap;
    counter.textContent = `${f + 1} / ${frames.length}`;
  }

  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = 'play'; };
  const counter = h('span', { style: `color:${C.dim}; margin-left:0.6em; font-family:var(--mono)` });
  const playBtn = h('button', { onclick: () => {
    if (timer) return stop();
    if (f === frames.length - 1) f = 0;
    playBtn.textContent = 'pause';
    timer = setInterval(() => { if (f < frames.length - 1) { f++; draw(); } else stop(); }, 700);
  } }, 'play');
  el.append(svg, cap, h('div', { class: 'wctl interactive-only' },
    h('button', { onclick: () => { stop(); f = 0; draw(); } }, '⏮'),
    h('button', { onclick: () => { stop(); f = Math.max(0, f - 1); draw(); } }, '◀'),
    h('button', { onclick: () => { stop(); f = Math.min(frames.length - 1, f + 1); draw(); } }, 'step ▶'),
    playBtn, counter));
  draw();
}
