// The gambler's problem (Sutton & Barto, example 4.3), solved by dynamic programming.
// Capital s = 1 … 99 dollars; each round the gambler stakes x ∈ {1, …, min(s, 100 − s)}; heads (probability p): + x,
// tails: − x. Reaching 100 wins (value 1), reaching 0 loses (value 0).
// V_k(s) = the probability of reaching 100 within k bets, playing as well as possible:
//   V_0(s) = 0 for s < 100,   V_k(s) = max_x [ p V_{k−1}(s + x) + (1 − p) V_{k−1}(s − x) ]
// Top: V_k(s) (and V_1 … V_{k−1} faded). Bottom: the best stake (ties: the smallest).
// Buttons: k (bets left) and p; "k = ∞" iterates until nothing changes (value iteration converged).
// config: { p: 0.4, k: 3, width: 1100, height: 440 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const N = 100, INF = Infinity;

function solve(p, kmax) {
  // returns [V_0, V_1, …] up to kmax (or until converged when kmax = INF) and the stakes of the last one
  let V = new Float64Array(N + 1); V[N] = 1;
  const Vs = [V];
  for (let k = 1; k <= Math.min(kmax, 20000); k++) {   // p > 0.5 needs a few thousand sweeps to converge
    const W = new Float64Array(N + 1); W[N] = 1;
    for (let s = 1; s < N; s++) {
      let best = 0;
      for (let x = 1; x <= Math.min(s, N - s); x++) best = Math.max(best, p * V[s + x] + (1 - p) * V[s - x]);
      W[s] = best;
    }
    let ch = 0;
    for (let s = 0; s <= N; s++) ch = Math.max(ch, Math.abs(W[s] - V[s]));
    V = W; Vs.push(V);
    if (kmax === INF && ch < 1e-13) break;
  }
  const pol = new Int32Array(N + 1);
  const Vp = Vs.length > 1 ? Vs[Vs.length - 2] : Vs[0];
  for (let s = 1; s < N; s++) {
    let best = -1, bx = 0;
    for (let x = 1; x <= Math.min(s, N - s); x++) {
      const v = p * Vp[s + x] + (1 - p) * Vp[s - x];
      if (v > best + 1e-9) { best = v; bx = x; }
    }
    pol[s] = best > 1e-12 ? bx : 0;
  }
  return { Vs, pol };
}

export function mount(el, cfg) {
  el.classList.add('widget');
  const W = cfg.width || 1100, H = cfg.height || 440;
  const st = { p: cfg.p ?? 0.4, k: cfg.k ?? 3 };
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const readout = h('div', { class: 'readout', style: `min-height:1.4em; width:${W}px` });
  const kb = [1, 2, 3, 5, 10, INF].map(k => h('button', { onclick: () => { st.k = k; draw(); } }, k === INF ? 'k = ∞' : `k = ${k}`));
  const pb = [0.25, 0.4, 0.55].map(p => h('button', { onclick: () => { st.p = p; draw(); } }, `p = ${p}`));
  el.append(svg, readout, h('div', { class: 'wctl interactive-only' }, h('label', {}, 'bets left'), ...kb, h('span', { style: 'width:1.5em' }), h('label', {}, 'heads'), ...pb));

  const px = 70, pw = W - 100;
  const X = s => px + s / N * pw;
  function axes(y0, hgt, ticks, lab) {
    svg.append(S('rect', { x: px, y: y0, width: pw, height: hgt, fill: C.bg2, stroke: C.line, rx: 4 }));
    ticks.forEach(([v, t]) => {
      const y = y0 + hgt - v * hgt;
      svg.append(S('line', { x1: px, x2: px + pw, y1: y, y2: y, stroke: C.line }));
      svg.append(S('text', { x: px - 6, y: y + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, t));
    });
    svg.append(S('text', { x: 16, y: y0 + hgt / 2, fill: C.dim, 'font-size': 13, 'text-anchor': 'middle', transform: `rotate(-90 16 ${y0 + hgt / 2})` }, lab));
  }
  function draw() {
    svg.replaceChildren();
    const { Vs, pol } = solve(st.p, st.k), K = Vs.length - 1, V = Vs[K];
    // values
    const y1 = 30, h1 = 230;
    axes(y1, h1, [[0, '0'], [0.25, '0.25'], [0.5, '0.5'], [0.75, '0.75'], [1, '1']], 'chance to win');
    const Y = v => y1 + h1 - v * h1;
    const shown = st.k === INF ? [1, 2, 3, 5, 10].filter(k => k < K) : Vs.map((_, k) => k).slice(1, K);
    shown.forEach(k => svg.append(S('polyline', { points: Array.from({ length: N + 1 }, (_, s) => `${X(s).toFixed(1)},${Y(Vs[k][s]).toFixed(1)}`).join(' '), fill: 'none', stroke: C.blue, 'stroke-width': 1.2, opacity: 0.35 })));
    svg.append(S('polyline', { points: Array.from({ length: N + 1 }, (_, s) => `${X(s).toFixed(1)},${Y(V[s]).toFixed(1)}`).join(' '), fill: 'none', stroke: C.accent, 'stroke-width': 2.5 }));
    svg.append(S('text', { x: px + 10, y: y1 + 20, fill: C.accent, 'font-size': 15 }, st.k === INF ? `V*(s): converged after ${K} sweeps` : `V${String(K).split('').map(c => '₀₁₂₃₄₅₆₇₈₉'[c]).join('')}(s): at most ${K} bet${K > 1 ? 's' : ''}`));
    if (shown.length) svg.append(S('text', { x: px + 10, y: y1 + 40, fill: C.blue, 'font-size': 13, opacity: 0.8 }, `faded: ${st.k === INF ? 'k = ' + shown.join(', ') : 'fewer bets'}`));
    // policy
    const y2 = y1 + h1 + 40, h2 = H - y2 - 36;
    const smax = 50;
    axes(y2, h2, [[0, '0'], [0.5, '25'], [1, '50']], 'best stake');
    const bw = pw / N;
    for (let s = 1; s < N; s++) if (pol[s]) svg.append(S('rect', { x: X(s) - bw * 0.4, y: y2 + h2 - pol[s] / smax * h2, width: bw * 0.8, height: pol[s] / smax * h2, fill: C.green, opacity: 0.8 }));
    [0, 25, 50, 75, 100].forEach(s => svg.append(S('text', { x: X(s), y: y2 + h2 + 16, fill: C.dim, 'font-size': 12, 'text-anchor': 'middle' }, `$${s}`)));
    svg.append(S('text', { x: px + pw, y: y2 + h2 + 32, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, 'capital s'));
    kb.forEach(b => b.classList.toggle('active', b.textContent === (st.k === INF ? 'k = ∞' : `k = ${st.k}`)));
    pb.forEach(b => b.classList.toggle('active', b.textContent === `p = ${st.p}`));
    readout.textContent = `chance to reach 100 dollars: starting with 25, ${fmt(V[25], 3)}; starting with 50, ${fmt(V[50], 3)}`;
  }
  draw();
}
