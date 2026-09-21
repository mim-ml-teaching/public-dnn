// Shapes of sequence problems, drawn as unrolled recurrent networks: inputs x (red, bottom), states h (purple),
// outputs y (green, top); arrows between states = the recurrence.
// config: { shapes: ["one2one", "one2many", "many2one", "seq2seq", "sync"], letters: true (A–E under each, for a
//           quiz), examples: false (an example task under each), width: 1180, height: 300 }
import { C } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

// columns: [hasInput, hasOutput] per time step
const SHAPES = {
  one2one: { name: 'one to one', cols: [[1, 1]], ex: 'image classification (no sequence)' },
  one2many: { name: 'one to many', cols: [[1, 1], [0, 1], [0, 1]], ex: 'image captioning' },
  many2one: { name: 'many to one', cols: [[1, 0], [1, 0], [1, 1]], ex: 'sentiment of a review' },
  seq2seq: { name: 'many to many (delayed)', cols: [[1, 0], [1, 0], [0, 1], [0, 1]], ex: 'translation' },
  sync: { name: 'many to many (in step)', cols: [[1, 1], [1, 1], [1, 1]], ex: 'labelling every video frame' },
};

export function mount(el, cfg) {
  el.classList.add('widget');
  const keys = cfg.shapes || Object.keys(SHAPES), W = cfg.width || 1180, H = cfg.height || 300;
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const slot = W / keys.length, b = 30, gap = 14, rowY = [H - 96, H - 160, H - 224];   // x, h, y rows (top-left y)
  const arrow = (x1, y1, x2, y2) => {
    const g = S('g');
    const a = Math.atan2(y2 - y1, x2 - x1);
    g.append(S('line', { x1, y1, x2: x2 - 7 * Math.cos(a), y2: y2 - 7 * Math.sin(a), stroke: C.dim, 'stroke-width': 2 }));
    g.append(S('path', { d: `M${x2},${y2} l${-9 * Math.cos(a - 0.45)},${-9 * Math.sin(a - 0.45)} l${9 * Math.cos(a - 0.45) - 9 * Math.cos(a + 0.45)},${9 * Math.sin(a - 0.45) - 9 * Math.sin(a + 0.45)} z`, fill: C.dim }));
    return g;
  };
  keys.forEach((k, i) => {
    const sh = SHAPES[k], n = sh.cols.length, wTot = n * b + (n - 1) * gap, x0 = i * slot + (slot - wTot) / 2;
    sh.cols.forEach(([inp, out], t) => {
      const x = x0 + t * (b + gap);
      if (inp) { svg.append(S('rect', { x, y: rowY[0], width: b, height: b, rx: 4, fill: C.red })); svg.append(arrow(x + b / 2, rowY[0], x + b / 2, rowY[1] + b)); }
      svg.append(S('rect', { x, y: rowY[1], width: b, height: b, rx: 4, fill: C.purple }));
      if (out) { svg.append(S('rect', { x, y: rowY[2], width: b, height: b, rx: 4, fill: C.green })); svg.append(arrow(x + b / 2, rowY[1], x + b / 2, rowY[2] + b)); }
      if (t < n - 1) svg.append(arrow(x + b, rowY[1] + b / 2, x + b + gap, rowY[1] + b / 2));
    });
    const cx = i * slot + slot / 2;
    svg.append(S('text', { x: cx, y: H - 40, fill: C.fg, 'font-size': 18, 'text-anchor': 'middle' }, sh.name));
    if (cfg.letters !== false) svg.append(S('text', { x: cx, y: 20, fill: C.accent, 'font-size': 22, 'font-weight': 700, 'text-anchor': 'middle' }, String(i + 1)));
    if (cfg.examples) svg.append(S('text', { x: cx, y: H - 12, fill: C.blue, 'font-size': 16, 'text-anchor': 'middle' }, sh.ex));
  });
  el.append(svg);
}
