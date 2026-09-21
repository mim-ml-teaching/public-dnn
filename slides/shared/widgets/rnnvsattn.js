// How information travels: an RNN passes it along a chain (position 1 reaches position n through n − 1 steps),
// causal self-attention connects every position directly to every earlier one (one step). Hover a position in the
// lower row to see its connections.
// config: { tokens: ["Holmes", "saw", "Watson", "near", "the", "door"], query: 5, width: 1180 }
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
  const tok = cfg.tokens || ['Holmes', 'saw', 'Watson', 'near', 'the', 'door'];
  const n = tok.length, W = cfg.width || 1180, H = 330, L = 200, step = (W - L - 40) / n, X = i => L + step * i + step / 2, b = 40;
  let q = cfg.query ?? n - 1;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const defs = S('defs');
  for (const [id, col] of [['p', C.purple], ['a', C.accent], ['d', C.dim]]) {
    const mk = S('marker', { id: `rva-${id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
    mk.append(S('path', { d: 'M0,0 L10,5 L0,10 z', fill: col }));
    defs.append(mk);
  }
  function draw() {
    svg.replaceChildren(defs);
    const y1 = 70, y2 = 250;
    svg.append(S('text', { x: 10, y: y1 + 6, fill: C.fg, 'font-size': 19 }, 'RNN'));
    svg.append(S('text', { x: 10, y: y1 + 30, fill: C.dim, 'font-size': 15 }, `${n} → 1: ${n - 1} steps`));
    svg.append(S('text', { x: 10, y: y2 + 6, fill: C.fg, 'font-size': 19 }, 'self-attention'));
    svg.append(S('text', { x: 10, y: y2 + 30, fill: C.dim, 'font-size': 15 }, 'any → any earlier: 1 step'));
    for (let i = 0; i < n; i++) {
      const x = X(i);
      svg.append(S('rect', { x: x - b / 2, y: y1 - b / 2, width: b, height: b, rx: 7, fill: C.bg3, stroke: C.purple, 'stroke-width': 2 }));
      if (i < n - 1) svg.append(S('line', { x1: x + b / 2, y1: y1, x2: X(i + 1) - b / 2 - 2, y2: y1, stroke: C.purple, 'stroke-width': 2.5, 'marker-end': 'url(#rva-p)' }));
      svg.append(S('text', { x, y: y1 + b / 2 + 24, fill: C.fg, 'font-size': 17, 'text-anchor': 'middle' }, tok[i]));
    }
    for (let s = 0; s < q; s++) {
      const xs = X(s), xq = X(q), top = y2 - b / 2 - 18 - (xq - xs) * 0.16;
      svg.append(S('path', { d: `M${xs},${y2 - b / 2} Q${(xs + xq) / 2},${top - 30} ${xq - 4},${y2 - b / 2 - 2}`, fill: 'none', stroke: C.accent, 'stroke-width': 2.2, 'marker-end': 'url(#rva-a)' }));
    }
    for (let i = 0; i < n; i++) {
      const x = X(i), r = S('rect', { x: x - b / 2, y: y2 - b / 2, width: b, height: b, rx: 7, fill: C.bg3, stroke: i === q ? C.accent : C.dim, 'stroke-width': i === q ? 3.5 : 1.5, style: 'cursor:pointer' });
      r.addEventListener('mouseenter', () => { q = i; draw(); });
      svg.append(r);
      svg.append(S('text', { x, y: y2 + b / 2 + 24, fill: i > q ? C.dim : C.fg, 'font-size': 17, 'text-anchor': 'middle' }, tok[i]));
    }
  }
  el.append(svg);
  draw();
}
