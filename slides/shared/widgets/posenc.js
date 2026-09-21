// Sinusoidal position encoding (Vaswani et al. 2017): PE(t)_{2i} = sin(t / N^{2i/d}), PE(t)_{2i+1} = cos(t / N^{2i/d}).
// Left: the encodings as an image (one row per position t, one column per dimension), fast-changing dimensions on the
// left, slow ones on the right (like the digits of a clock). Right: the dot product PE(t₀)·PE(t) for a chosen t₀:
// the same shape around every t₀, so it depends only on the offset t − t₀. Click a row to choose t₀.
// config: { positions: 96, d: 32, N: 100 (period base; the paper: 10000, for contexts of thousands), t0: 30, width: 1100 }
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
  const P = cfg.positions || 96, d = cfg.d || 32, N = cfg.N || 100;
  let t0 = cfg.t0 ?? 30;
  const pe = Array.from({ length: P }, (_, t) => Array.from({ length: d }, (_, j) => {
    const f = 1 / N ** ((2 * Math.floor(j / 2)) / d);
    return j % 2 ? Math.cos(t * f) : Math.sin(t * f);
  }));
  const cw = 11, ch = 4, L = 44, T = 26, HW = L + d * cw, HH = T + P * ch;
  const heat = S('svg', { width: HW + 10, height: HH + 30, style: 'display:block; cursor:pointer; font-family:Inter, Arial, sans-serif' });
  const PW = (cfg.width || 1100) - HW - 60, PH = HH + 30;
  const plot = S('svg', { width: PW, height: PH, style: 'display:block; font-family:Inter, Arial, sans-serif' });

  heat.append(S('text', { x: L, y: 14, fill: C.dim, 'font-size': 13 }, `dimension (0 … ${d - 1}): fast → slow`));
  heat.append(S('text', { x: 14, y: T + P * ch / 2, fill: C.dim, 'font-size': 13, 'text-anchor': 'middle', transform: `rotate(-90 14 ${T + P * ch / 2})` }, 'position t'));
  for (let t = 0; t < P; t++) for (let j = 0; j < d; j++) {
    const v = pe[t][j];
    heat.append(S('rect', { x: L + j * cw, y: T + t * ch, width: cw, height: ch, fill: v >= 0 ? C.accent : C.blue, 'fill-opacity': Math.abs(v).toFixed(2) }));
  }
  for (const t of [0, 32, 64, P - 1]) heat.append(S('text', { x: L - 5, y: T + t * ch + 5, fill: C.dim, 'font-size': 11, 'text-anchor': 'end' }, t));
  const marker = S('rect', { x: L - 2, width: d * cw + 4, height: ch + 2, fill: 'none', stroke: C.fg, 'stroke-width': 2 });
  heat.append(marker);
  heat.addEventListener('click', ev => {
    const b = heat.getBoundingClientRect(), y = (ev.clientY - b.top) * (HH + 30) / b.height;
    t0 = Math.max(0, Math.min(P - 1, Math.floor((y - T) / ch)));
    draw();
  });

  function draw() {
    marker.setAttribute('y', T + t0 * ch - 1);
    plot.replaceChildren();
    const l = 50, r = PW - 20, top = 30, bot = PH - 50, sx = t => l + (t / (P - 1)) * (r - l), sy = v => bot - ((v + d / 4) / (d + d / 4)) * (bot - top);
    const dots = pe.map(p => p.reduce((s, v, j) => s + v * pe[t0][j], 0));
    plot.append(S('text', { x: l, y: 16, fill: C.dim, 'font-size': 14 }, `PE(${t0}) · PE(t)   (dot product, d = ${d})`));
    for (const v of [0, d / 2, d]) {
      plot.append(S('line', { x1: l, y1: sy(v), x2: r, y2: sy(v), stroke: C.line }));
      plot.append(S('text', { x: l - 6, y: sy(v) + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, fmt(v, 0)));
    }
    plot.append(S('line', { x1: sx(t0), y1: top, x2: sx(t0), y2: bot, stroke: C.dim, 'stroke-dasharray': '4 4' }));
    plot.append(S('path', { d: dots.map((v, t) => `${t ? 'L' : 'M'}${sx(t)},${sy(v)}`).join(''), fill: 'none', stroke: C.accent, 'stroke-width': 2.5 }));
    for (const t of [0, 32, 64, P - 1]) plot.append(S('text', { x: sx(t), y: bot + 18, fill: C.dim, 'font-size': 12, 'text-anchor': 'middle' }, t));
    plot.append(S('text', { x: (l + r) / 2, y: bot + 38, fill: C.dim, 'font-size': 13, 'text-anchor': 'middle' }, 'position t'));
    plot.append(S('text', { x: sx(t0) + 6, y: top + 12, fill: C.fg, 'font-size': 13 }, `t₀ = ${t0}: maximum, then falls with |t − t₀|`));
  }
  el.append(h('div', { style: 'display:flex; gap:40px' }, heat, plot),
    h('div', { class: 'interactive-only', style: `color:${C.dim}; font-size:0.85em` }, 'click a row (a position) on the left: the curve on the right only shifts'));
  draw();
}
