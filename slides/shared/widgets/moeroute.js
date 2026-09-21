// Where the router of our mixture-of-experts model sends each kind of character (experiments/moe.py).
// Heatmap: rows = kinds of character, columns = experts; a cell = the fraction of that kind sent to the expert.
// Buttons choose the layer; hovering a column lists the expert's most frequent characters.
// config: { src: "../../assets/lecture10/data/moe.json", layer: 1, width: 760 }
import { C, h } from './util.js';
import { LIGHT } from '../theme.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const show = c => (c === ' ' ? '␣' : c === '\n' ? '↵' : c);

export async function mount(el, cfg) {
  el.classList.add('widget');
  let data;
  try { data = await (await fetch(cfg.src)).json(); } catch { el.append(h('div', { class: 'dim' }, 'data not available yet')); return; }
  const E = data.experts, kinds = data.kinds.filter(k => data.routing[0].count_by_kind[k] > 0);
  const W = cfg.width || 760, L = 130, T = 34, cw = (W - L - 20) / E, rh = 40, H = T + kinds.length * rh + 10;
  let layer = cfg.layer ?? 1;
  const svg = S('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, style: 'font-family: Inter, Arial, sans-serif; display:block' });
  const info = h('div', { style: `min-height:2.8em; color:${C.fg}; font-size:0.85em; line-height:1.4; width:${W}px` });
  const light = LIGHT;
  const cell = v => (light ? `rgba(242,140,20,${0.08 + 0.92 * v})` : `rgba(242,177,52,${0.06 + 0.94 * v})`);

  function render() {
    svg.replaceChildren();
    const r = data.routing[layer - 1];
    for (let e = 0; e < E; e++) {
      const g = S('g', { style: 'cursor:pointer' });
      g.append(S('text', { x: L + e * cw + cw / 2, y: 20, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' }, `expert ${e + 1}`));
      kinds.forEach((k, i) => {
        const v = r.by_kind[k][e];
        g.append(S('rect', { x: L + e * cw + 2, y: T + i * rh + 2, width: cw - 4, height: rh - 4, rx: 4, fill: cell(v) }));
        if (v >= 0.05) g.append(S('text', { x: L + e * cw + cw / 2, y: T + i * rh + rh / 2 + 5, fill: v > 0.5 ? C.bg : C.fg, 'font-size': 14, 'text-anchor': 'middle' }, `${Math.round(v * 100)}%`));
      });
      g.addEventListener('pointerenter', () => {
        info.innerHTML = `Layer ${layer}, expert ${e + 1}: ${Math.round(r.load[e] * 100)}% of all characters. Most frequent: ` +
          r.top_chars[e].map(([c, f]) => `<span style="font-family:var(--mono); color:${C.accent}">${show(c)}</span> ${Math.round(f * 100)}%`).join(', ');
      });
      svg.append(g);
    }
    kinds.forEach((k, i) => svg.append(S('text', { x: L - 10, y: T + i * rh + rh / 2 + 5, fill: C.fg, 'font-size': 15, 'text-anchor': 'end' }, k)));
    info.textContent = `Layer ${layer}. Each row sums to 100%. Hover an expert to see its most frequent characters.`;
    btns.forEach((b, i) => b.classList.toggle('on', i + 1 === layer));
  }
  const btns = data.routing.map((_, i) => h('button', { onclick: () => { layer = i + 1; render(); } }, `layer ${i + 1}`));
  el.append(h('div', { class: 'wctl interactive-only' }, btns), svg, info);
  render();
}
