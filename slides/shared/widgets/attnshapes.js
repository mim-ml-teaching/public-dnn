// Self-attention as matrix products, drawn to scale (n tokens, d dimensions): Q K^T (n × n scores) → mask + softmax
// row by row → weights A → A V (n × d). Grid cells show the shapes; the n × n part is what grows with the context.
// config: { n: 6, d: 4, cell: 22, mask: true, width: 1180 }
import { C } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export function mount(el, cfg) {
  el.classList.add('widget');
  const n = cfg.n || 6, d = cfg.d || 4, c = cfg.cell || 22, W = cfg.width || 1180, mask = cfg.mask !== false;
  const H = n * c + 90, y0 = 40;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  let x = 10;
  const mat = (rows, cols, color, label, sub, opts = {}) => {
    const yy = y0 + (n * c - rows * c) / 2;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const masked = opts.mask && j > i;
      const o = opts.weights ? (masked ? 0 : 0.25 + 0.75 * (((i * 7 + j * 3) % 5) / 4) / (i + 1) * 1.5) : 0.55;
      svg.append(S('rect', { x: x + j * c, y: yy + i * c, width: c - 2, height: c - 2, rx: 2, fill: masked ? C.bg2 : color, 'fill-opacity': masked ? 1 : Math.min(1, o).toFixed(2), stroke: masked ? C.line : 'none' }));
    }
    svg.append(S('text', { x: x + cols * c / 2, y: y0 - 14, fill: color === C.dim ? C.fg : color, 'font-size': 18, 'text-anchor': 'middle', 'font-weight': 700 }, label));
    svg.append(S('text', { x: x + cols * c / 2, y: y0 + n * c + 24, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' }, sub));
    x += cols * c + 12;
  };
  const op = (t, w = 34) => { svg.append(S('text', { x: x + w / 2 - 6, y: y0 + n * c / 2 + 7, fill: C.dim, 'font-size': 22, 'text-anchor': 'middle' }, t)); x += w; };
  mat(n, d, C.red, 'Q', `n × d`);
  op('·');
  mat(d, n, C.green, 'Kᵀ', `d × n`);
  op('=');
  mat(n, n, C.dim, 'scores', 'n × n');
  op(mask ? '→ mask, softmax →' : '→ softmax →', mask ? 190 : 130);
  mat(n, n, C.accent, 'A', 'n × n, rows sum to 1', { mask, weights: true });
  op('·');
  mat(n, d, C.blue, 'V', 'n × d');
  op('=');
  mat(n, d, C.purple, 'output', 'n × d');
  svg.setAttribute('width', Math.max(W, x));
  el.append(svg);
}
