// Attention weights as a matrix: one row per query (output position), one column per key (input position),
// cell brightness = weight. Data from a JSON file, or computed live by our transformer on a text.
// config: {
//   src: "../../assets/lecture09/data/x.json", path: "example.weights",  rows: "example.output" | "text", cols: "example.source"
//     (labels: an object path in the JSON, or a literal string with prefix "=", e.g. "=abc"),
//   or live: model: "../../assets/lecture09/data/transformer", text: "…", layer: 0, head: 0 (rows = cols = the text),
//   mask: true (cells above the diagonal drawn as masked, “−∞”), crop: [r0, r1, c0, c1], cell: 24,
//   value: "cos" (the hover readout shows a similarity, not an attention weight),
//   rowTitle, colTitle, gain: 1 (brightness = min(1, gain · weight)), width (max width, cells shrink to fit)
// }
import { h, C, fmt } from './util.js';
import { show } from './charlstm.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const get = (o, path) => path.split('.').reduce((a, k) => a?.[k], o);

export async function mount(el, cfg) {
  el.classList.add('widget');
  let M, rows, cols;
  if (cfg.model) {
    const { loadTransformer } = await import('./chartransformer.js');
    const m = await loadTransformer(cfg.model);
    const r = m.run(cfg.text);
    const n = r.ids.length;
    M = r.attn[cfg.layer || 0][cfg.head || 0].map(w => Array.from({ length: n }, (_, s) => (s < w.length ? w[s] : 0)));
    rows = cols = r.ids.map(i => m.vocab[i]);
  } else {
    const data = await (await fetch(cfg.src)).json();
    const lab = p => (p.startsWith('=') ? [...p.slice(1)] : [...get(data, p)]);
    M = get(data, cfg.path);
    rows = cfg.rows ? lab(cfg.rows) : M.map((_, i) => `${i}`);
    cols = cfg.cols ? lab(cfg.cols) : M[0].map((_, i) => `${i}`);
  }
  const [r0, r1, c0, c1] = cfg.crop || [0, M.length, 0, M[0].length];
  const nr = r1 - r0, nc = c1 - c0, gain = cfg.gain || 1;
  const maxW = cfg.width || 900, cell = Math.min(cfg.cell || 24, Math.floor((maxW - 60) / nc));
  const L = 40, T = 40, W = L + nc * cell + 10, H = T + nr * cell + 30;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const read = h('div', { class: 'interactive-only', style: `min-height:1.4em; color:${C.dim}; font-size:0.85em; margin-top:0.2em` }, 'hover a cell');
  const fs = Math.min(16, cell * 0.72), lbl = cell >= 10;
  if (cfg.colTitle) svg.append(S('text', { x: L + nc * cell / 2, y: 12, fill: C.dim, 'font-size': 14, 'text-anchor': 'middle' }, cfg.colTitle));
  if (cfg.rowTitle) svg.append(S('text', { x: 12, y: T + nr * cell / 2, fill: C.dim, 'font-size': 14, 'text-anchor': 'middle', transform: `rotate(-90 12 ${T + nr * cell / 2})` }, cfg.rowTitle));
  for (let j = 0; j < nc; j++) if (lbl) svg.append(S('text', { x: L + j * cell + cell / 2, y: T - 6, fill: C.fg, 'font-size': fs, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, show(cols[c0 + j])));
  for (let i = 0; i < nr; i++) {
    if (lbl) svg.append(S('text', { x: L - 6, y: T + i * cell + cell / 2 + fs * 0.35, fill: C.fg, 'font-size': fs, 'text-anchor': 'end', 'font-family': 'var(--mono), monospace' }, show(rows[r0 + i])));
    for (let j = 0; j < nc; j++) {
      const ri = r0 + i, cj = c0 + j, masked = cfg.mask && cj > ri, w = M[ri][cj];
      const rect = S('rect', { x: L + j * cell, y: T + i * cell, width: cell - (cell > 6 ? 1 : 0), height: cell - (cell > 6 ? 1 : 0),
        fill: masked ? C.bg2 : C.accent, 'fill-opacity': masked ? 1 : Math.min(1, gain * w).toFixed(3), stroke: masked ? C.line : 'none' });
      rect.addEventListener('mouseenter', () => { read.textContent = masked ? `query “${show(rows[ri])}” (${ri + 1}) cannot see key “${show(cols[cj])}” (${cj + 1}): a later position, score −∞, weight 0` : (cfg.value === 'cos' ? `positions ${ri} and ${cj}: cosine similarity ${fmt(w, 2)}` : `query “${show(rows[ri])}” (${ri + 1}) → key “${show(cols[cj])}” (${cj + 1}): weight ${fmt(100 * w, 1)}%`); });
      svg.append(rect);
      if (masked && cell >= 18 && nr <= 16) svg.append(S('text', { x: L + j * cell + cell / 2, y: T + i * cell + cell / 2 + 4, fill: C.dim, 'font-size': 10, 'text-anchor': 'middle' }, '−∞'));
    }
  }
  svg.append(S('rect', { x: L, y: T, width: nc * cell, height: nr * cell, fill: 'none', stroke: C.line }));
  el.append(svg, read);
}
