// Encoder–decoder RNN for translation. The encoder reads the source sentence; its last state c is the only thing
// the decoder gets (the bottleneck, highlighted). The decoder writes the target one word at a time, each output
// fed back as its next input.
// config: { source: ["Holmes", "is", "never", "wrong", "."], target: ["Holmes", "nigdy", "się", "nie", "myli", "."],
//           bottleneck: true, width: 1180, height: 330,
//           attention: { step: 2, weights: [0.05, 0.1, 0.7, 0.1, 0.05] } (lecture 9: decoder step `step` (0 = the first output)
//             looks at every encoder state; arcs drawn with width ∝ weight; illustrative weights, not measured) }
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
  const src = cfg.source || ['Holmes', 'is', 'never', 'wrong', '.'];
  const tgt = cfg.target || ['Holmes', 'nigdy', 'się', 'nie', 'myli', '.'];
  const W = cfg.width || 1180, H = cfg.height || 330;
  const n = src.length + tgt.length, step = (W - 60) / (n + 0.6), b = 44;
  const yIn = H - 34, yH = H - 140, yOut = 34;
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const line = (x1, y1, x2, y2, color = C.dim, w = 2) => {
    const a = Math.atan2(y2 - y1, x2 - x1), g = S('g');
    g.append(S('line', { x1, y1, x2: x2 - 8 * Math.cos(a), y2: y2 - 8 * Math.sin(a), stroke: color, 'stroke-width': w }));
    g.append(S('path', { d: `M${x2},${y2} l${-10 * Math.cos(a - 0.45)},${-10 * Math.sin(a - 0.45)} l${10 * Math.cos(a - 0.45) - 10 * Math.cos(a + 0.45)},${10 * Math.sin(a - 0.45) - 10 * Math.sin(a + 0.45)} z`, fill: color }));
    return g;
  };
  const X = i => 30 + step * (i + (i >= src.length ? 0.6 : 0)) + step / 2;
  svg.append(S('text', { x: (X(0) + X(src.length - 1)) / 2, y: H - 2, fill: C.dim, 'font-size': 17, 'text-anchor': 'middle' }, 'encoder (reads)'));
  svg.append(S('text', { x: (X(src.length) + X(n - 1)) / 2, y: H - 2, fill: C.dim, 'font-size': 17, 'text-anchor': 'middle' }, 'decoder (writes; each output is the next input)'));
  for (let i = 0; i < n; i++) {
    const enc = i < src.length, x = X(i), last = i === src.length - 1;
    const word = enc ? src[i] : i === src.length ? '<start>' : tgt[i - src.length - 1];
    svg.append(S('text', { x, y: yIn, fill: enc ? C.red : C.dim, 'font-size': 18, 'text-anchor': 'middle' }, word));
    svg.append(line(x, yIn - 22, x, yH + b / 2));
    const bott = cfg.bottleneck !== false && last;
    svg.append(S('rect', { x: x - b / 2, y: yH - b / 2, width: b, height: b, rx: 7, fill: C.bg3, stroke: bott ? C.accent : C.purple, 'stroke-width': bott ? 4 : 2 }));
    if (bott) svg.append(S('text', { x, y: yH + 7, fill: C.accent, 'font-size': 20, 'font-weight': 700, 'text-anchor': 'middle' }, 'c'));
    if (i < n - 1) svg.append(line(x + b / 2, yH, X(i + 1) - b / 2, yH, bott ? C.accent : C.dim, bott ? 3.5 : 2));
    if (!enc) {
      svg.append(line(x, yH - b / 2, x, yOut + 12));
      svg.append(S('text', { x, y: yOut, fill: C.green, 'font-size': 18, 'text-anchor': 'middle' }, tgt[i - src.length]));
    }
  }
  if (cfg.attention) {
    const { step: k, weights } = cfg.attention, xd = X(src.length + k), g = S('g');
    weights.forEach((w, i) => {
      const xs = X(i), xm = (xs + xd) / 2, top = yH - b / 2 - 70 - 40 * (xd - xs) / W;
      g.append(S('path', { d: `M${xs},${yH - b / 2} Q${xm},${top} ${xd - 6},${yH - b / 2 - 2}`, fill: 'none', stroke: C.accent, 'stroke-width': 1 + 9 * w, opacity: 0.25 + 0.75 * w }));
      g.append(S('text', { x: xs, y: yH - b / 2 - 10, fill: C.accent, 'font-size': 15, 'text-anchor': 'middle' }, `${Math.round(100 * w)}%`));
    });
    svg.prepend(g);
    svg.append(S('rect', { x: xd - b / 2, y: yH - b / 2, width: b, height: b, rx: 7, fill: 'none', stroke: C.accent, 'stroke-width': 4 }));
  }
  if (cfg.bottleneck !== false) {
    const x = X(src.length - 1);
    svg.append(S('text', { x, y: yH - b / 2 - 40, fill: C.accent, 'font-size': 17, 'text-anchor': 'middle' }, 'the whole sentence in one vector'));
    svg.append(S('line', { x1: x, y1: yH - b / 2 - 32, x2: x, y2: yH - b / 2 - 6, stroke: C.accent, 'stroke-width': 1.5 }));
  }
  el.append(svg);
}
