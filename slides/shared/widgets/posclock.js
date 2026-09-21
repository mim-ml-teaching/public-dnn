// Sinusoidal positions as clock hands. One pair of dimensions (sin ωt, cos ωt) is a point on a circle: a hand at
// angle ωt (drawn from 12 o'clock, clockwise, so the hand's x is sin and its y is cos). Pairs turn at different speeds
// ω_i = 1 / N^{2i/d}: fast hands separate neighbouring positions, slow hands separate distant ones.
// A second hand (blue) shows position t + k: the angle between the two is ω_i k for every t, so shifting by k is
// the same rotation wherever you are, and dot products of encodings depend only on the offset.
// config: { N: 100, d: 32 (as the posenc widget), pairs: [0, 4, 8, 12], positions: 96, t: 10, k: 5, width: 1120 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export function mount(el, cfg) {
  el.classList.add('widget');
  const N = cfg.N || 100, d = cfg.d || 32, pairs = cfg.pairs || [0, 4, 8, 12], P = cfg.positions || 96;
  const W = cfg.width || 1120, R = 66, H = 2 * R + 124;
  let t = cfg.t ?? 10, k = cfg.k ?? 5, timer = null;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const colW = W / pairs.length;

  function hand(cx, cy, a, color, width) {
    return S('line', { x1: cx, y1: cy, x2: cx + R * 0.86 * Math.sin(a), y2: cy - R * 0.86 * Math.cos(a), stroke: color, 'stroke-width': width, 'stroke-linecap': 'round' });
  }

  function draw() {
    svg.replaceChildren();
    pairs.forEach((p, i) => {
      const w = 1 / N ** ((2 * p) / d), period = 2 * Math.PI / w;
      const cx = colW * i + colW / 2, cy = 48 + R;
      const lab = S('text', { x: cx, y: 0, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' });
      lab.append(S('tspan', { x: cx, dy: 14 }, `dimensions ${2 * p}, ${2 * p + 1}`),
        S('tspan', { x: cx, dy: 18 }, `one turn per ${fmt(period, period < 10 ? 1 : 0)} positions`));
      svg.append(lab);
      svg.append(S('circle', { cx, cy, r: R, fill: C.bg2, stroke: C.line, 'stroke-width': 2 }));
      for (let q = 0; q < 12; q++) {
        const a = q * Math.PI / 6;
        svg.append(S('line', { x1: cx + R * 0.9 * Math.sin(a), y1: cy - R * 0.9 * Math.cos(a), x2: cx + R * Math.sin(a), y2: cy - R * Math.cos(a), stroke: C.line, 'stroke-width': q % 3 ? 1 : 2 }));
      }
      // the angle swept from t to t + k
      const a0 = w * t, a1 = w * (t + k), sweep = ((a1 - a0) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI), r2 = R * 0.38;
      if (k > 0 && sweep > 0.02) {
        const x0 = cx + r2 * Math.sin(a0), y0 = cy - r2 * Math.cos(a0), x1 = cx + r2 * Math.sin(a0 + sweep), y1 = cy - r2 * Math.cos(a0 + sweep);
        svg.append(S('path', { d: `M${cx},${cy} L${x0},${y0} A${r2},${r2} 0 ${sweep > Math.PI ? 1 : 0} 1 ${x1},${y1} Z`, fill: C.blue, 'fill-opacity': 0.18 }));
      }
      if (k > 0) svg.append(hand(cx, cy, a1, C.blue, 3));
      svg.append(hand(cx, cy, a0, C.accent, 4));
      svg.append(S('circle', { cx, cy, r: 4, fill: C.fg }));
      svg.append(S('text', { x: cx, y: cy + R + 24, fill: C.fg, 'font-size': 15, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' },
        `(sin, cos) = (${fmt(Math.sin(a0), 2)}, ${fmt(Math.cos(a0), 2)})`));
      svg.append(S('text', { x: cx, y: cy + R + 46, fill: C.blue, 'font-size': 15, 'text-anchor': 'middle' },
        k > 0 ? `t → t + ${k}: turn by ${fmt(((w * k * 180 / Math.PI) % 360 + 360) % 360, 0)}°` : ''));
    });
    tOut.textContent = `t = ${t}`;
    kOut.textContent = `k = ${k}`;
  }

  const tOut = h('span', { style: 'display:inline-block; width:4.5em; font-family:var(--mono)' });
  const kOut = h('span', { style: 'display:inline-block; width:4em; font-family:var(--mono)' });
  const tIn = h('input', { type: 'range', min: 0, max: P - 1, step: 1, value: t });
  tIn.addEventListener('input', () => { t = +tIn.value; draw(); });
  const kIn = h('input', { type: 'range', min: 0, max: 20, step: 1, value: k });
  kIn.addEventListener('input', () => { k = +kIn.value; draw(); });
  const stop = () => { clearInterval(timer); timer = null; play.textContent = 'play'; };
  const play = h('button', { onclick: () => {
    if (timer) return stop();
    play.textContent = 'pause';
    timer = setInterval(() => { t = (t + 1) % P; tIn.value = t; draw(); }, 350);
  } }, 'play');
  el.append(svg, h('div', { class: 'wctl interactive-only' },
    h('span', { style: `color:${C.accent}` }, 'position'), tIn, tOut, play,
    h('span', { style: `color:${C.blue}; margin-left:1.2em` }, 'offset'), kIn, kOut));
  draw();
}
