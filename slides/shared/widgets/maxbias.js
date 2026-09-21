// Why max over noisy estimates overestimates (the reason for Double DQN).
// n actions, all with the same true value 0; each estimate is true value + noise N(0, σ²), σ = 1.
// Left: one draw of the n estimates, the largest highlighted (resample button).
// Right: over 4000 draws (fixed seed), the distribution of max_a Q̂(a) (red) and of the double estimator
// Q̂_B(argmax_a Q̂_A(a)) with two independent sets of estimates A and B (green), each with its mean.
// The single max has mean ≈ E[max of n standard normals] > 0 (1.54 for n = 10); the double estimator has mean 0.
// config: { n: 10, width: 1100, height: 360 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function gauss(r) { let u = 0, v = 0; while (u === 0) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

export function mount(el, cfg) {
  el.classList.add('widget');
  const W = cfg.width || 1100, H = cfg.height || 360;
  const st = { n: cfg.n ?? 10, draw: 0 };
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const readout = h('div', { class: 'readout', style: `min-height:1.4em; width:${W}px` });
  const nIn = h('input', { type: 'range', min: 1, max: 30, step: 1, value: st.n });
  const nOut = h('span', { style: 'display:inline-block; width:4.5em; font-family:var(--mono)' });
  nIn.addEventListener('input', () => { st.n = +nIn.value; draw(); });
  el.append(svg, readout, h('div', { class: 'wctl interactive-only' }, h('label', {}, 'number of actions'), nIn, nOut,
    h('button', { onclick: () => { st.draw++; draw(); } }, 'resample')));

  function draw() {
    svg.replaceChildren();
    const n = st.n;
    // left: one draw
    const r1 = rng(1000 + st.draw), est = Array.from({ length: n }, () => gauss(r1));
    const lx = 50, lw = 420, top = 30, bot = H - 50, y0 = (top + bot) / 2, sc = (bot - top) / 2 / 3;
    svg.append(S('text', { x: lx, y: 16, fill: C.dim, 'font-size': 14 }, 'one draw: estimates Q̂(s, a), true value 0 for every a'));
    svg.append(S('line', { x1: lx, x2: lx + lw, y1: y0, y2: y0, stroke: C.dim }));
    [-3, -2, -1, 1, 2, 3].forEach(v => svg.append(S('text', { x: lx - 6, y: y0 - v * sc + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, String(v))));
    svg.append(S('text', { x: lx - 6, y: y0 + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, '0'));
    const bw = lw / n, im = est.indexOf(Math.max(...est));
    est.forEach((v, i) => {
      const yv = y0 - Math.max(-3, Math.min(3, v)) * sc;
      svg.append(S('rect', { x: lx + i * bw + bw * 0.15, y: Math.min(y0, yv), width: bw * 0.7, height: Math.abs(yv - y0), fill: i === im ? C.red : C.blue, 'fill-opacity': i === im ? 0.9 : 0.55, rx: 2 }));
    });
    svg.append(S('text', { x: lx + lw, y: top + 4, fill: C.red, 'font-size': 15, 'text-anchor': 'end' }, `max = ${fmt(est[im], 2)}`));
    svg.append(S('text', { x: lx + lw / 2, y: bot + 30, fill: C.dim, 'font-size': 13, 'text-anchor': 'middle' }, `${n} action${n > 1 ? 's' : ''}`));
    // right: distributions over many draws
    const r2 = rng(7), T = 4000, single = [], dbl = [];
    for (let t = 0; t < T; t++) {
      const A = Array.from({ length: n }, () => gauss(r2)), B = Array.from({ length: n }, () => gauss(r2));
      const a = A.indexOf(Math.max(...A));
      single.push(A[a]); dbl.push(B[a]);
    }
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    const ms = mean(single), md = mean(dbl);
    const rx = 560, rw = W - rx - 30, xmin = -3.5, xmax = 4.5, X = v => rx + (v - xmin) / (xmax - xmin) * rw;
    const bins = 40, bwid = (xmax - xmin) / bins;
    const hist = a => { const c = new Array(bins).fill(0); a.forEach(v => { const b = Math.floor((v - xmin) / bwid); if (b >= 0 && b < bins) c[b]++; }); return c; };
    const hs = hist(single), hd = hist(dbl), hmax = Math.max(...hs, ...hd);
    const Yh = c => bot - c / hmax * (bot - top - 70);
    svg.append(S('text', { x: rx, y: 16, fill: C.dim, 'font-size': 14 }, `${T} draws: distribution of the estimate of max_a Q(s, a) (true: 0)`));
    [[hd, C.green], [hs, C.red]].forEach(([hh, col]) => {
      let d = `M${X(xmin)},${bot}`;
      hh.forEach((c, b) => { d += `L${X(xmin + b * bwid)},${Yh(c)}L${X(xmin + (b + 1) * bwid)},${Yh(c)}`; });
      svg.append(S('path', { d: d + `L${X(xmax)},${bot}Z`, fill: col, 'fill-opacity': 0.25, stroke: col, 'stroke-width': 2 }));
    });
    svg.append(S('line', { x1: rx, x2: rx + rw, y1: bot, y2: bot, stroke: C.dim }));
    for (let v = -3; v <= 4; v++) svg.append(S('text', { x: X(v), y: bot + 18, fill: C.dim, 'font-size': 12, 'text-anchor': 'middle' }, String(v)));
    svg.append(S('line', { x1: X(0), x2: X(0), y1: top + 20, y2: bot, stroke: C.fg, 'stroke-dasharray': '5 4' }));
    svg.append(S('text', { x: X(0) + 6, y: bot - 8, fill: C.fg, 'font-size': 13 }, 'true value 0'));
    [[ms, C.red, 'max_a Q̂(a)'], [md, C.green, 'Q̂_B(argmax_a Q̂_A(a))']].forEach(([m, col, lab], i) => {
      svg.append(S('line', { x1: X(m), x2: X(m), y1: top + 20, y2: bot, stroke: col, 'stroke-width': 3 }));
      svg.append(S('text', { x: rx, y: top + 34 + i * 22, fill: col, 'font-size': 15 }, `${lab}: mean ${fmt(m, 2)}`));
    });
    nOut.textContent = `n = ${n}`;
    readout.textContent = `With ${n} equally good action${n > 1 ? 's' : ''} and noise σ = 1, the max is too high by ${fmt(ms, 2)} on average; choosing with one estimate and evaluating with another removes the bias.`;
  }
  draw();
}
