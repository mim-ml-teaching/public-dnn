// Beam search on a toy three-word tree (made-up probabilities, two continuations shown per word).
// Greedy (beam 1) finds "The man was" (0.06); beam 2 finds "A case of" (0.162); beam 3 finds "My dear Watson" (0.175).
// config: { beam: 2, step: 3, controls: true, width: 1100, height: 470 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

const TREE = [
  ['The', 0.5, [['man', 0.4, [['was', 0.3], ['is', 0.25]]], ['game', 0.35, [['is', 0.8], ['was', 0.15]]]]],
  ['A', 0.3, [['case', 0.6, [['of', 0.9], ['for', 0.05]]], ['man', 0.2, [['was', 0.5], ['is', 0.3]]]]],
  ['My', 0.2, [['dear', 0.92, [['Watson', 0.95], ['fellow', 0.03]]], ['friend', 0.05, [['was', 0.5], ['is', 0.3]]]]],
];

export function mount(el, cfg) {
  el.classList.add('widget');
  const W = cfg.width || 1100, H = cfg.height || 470;
  let B = cfg.beam || 2, step = cfg.step ?? 3;
  // flatten: nodes with depth, parent, cumulative probability, row
  const nodes = [], root = { word: '<start>', p: 1, cum: 1, depth: 0, kids: [] };
  nodes.push(root);
  let row = 0;
  const build = (parent, list) => list.forEach(([w, p, kids]) => {
    const n = { word: w, p, cum: parent.cum * p, depth: parent.depth + 1, parent, kids: [] };
    parent.kids.push(n);
    nodes.push(n);
    if (kids) build(n, kids);
    else n.row = row++;
  });
  build(root, TREE);
  const setRow = n => (n.kids.length ? (n.row = n.kids.map(setRow).reduce((a, b) => a + b) / n.kids.length) : n.row);
  setRow(root);
  const NW = 136, X = d => 75 + d * ((W - 250) / 3), Y = r => 16 + r * ((H - 32) / (row - 1));

  function beams() {   // kept[d] = set of nodes kept at depth d; considered[d]
    const kept = [[root]], considered = [[root]];
    for (let d = 1; d <= 3; d++) {
      const cand = kept[d - 1].flatMap(n => n.kids);
      considered.push(cand);
      kept.push([...cand].sort((a, b) => b.cum - a.cum).slice(0, B));
    }
    return { kept, considered };
  }

  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const readout = h('div', { style: `min-height:2.8em; margin-top:0.2em; color:${C.dim}; line-height:1.4` });

  const pathOf = n => { const w = []; for (; n && n.parent; n = n.parent) w.unshift(n.word); return w.join(' '); };

  function draw() {
    svg.replaceChildren();
    const { kept, considered } = beams();
    const isKept = n => n.depth <= step && kept[n.depth].includes(n);
    const isCons = n => n.depth <= step && considered[n.depth].includes(n);
    // the best prefix now and its ancestors: drawn in the accent colour; the other kept prefixes in white
    const top = step ? [...kept[step]].sort((a, b) => b.cum - a.cum)[0] : root, onBest = new Set();
    for (let n = top; n; n = n.parent) onBest.add(n);
    nodes.forEach(n => n.kids.forEach(k => {
      const on = isCons(k), best = onBest.has(k), keep = isKept(k);
      svg.append(S('line', { x1: X(n.depth) + NW / 2, y1: Y(n.row), x2: X(k.depth) - NW / 2, y2: Y(k.row), stroke: best ? C.accent : keep ? C.fg : on ? C.dim : '#2d313a', 'stroke-width': best ? 3.5 : keep ? 2 : 1.2 }));
    }));
    nodes.forEach(n => {
      const on = isCons(n), keep = isKept(n), best = onBest.has(n), x = X(n.depth), y = Y(n.row), leaf = !n.kids.length;
      const fg = keep ? C.fg : on ? C.dim : '#3a3f4b', acc = best ? C.accent : C.fg;
      const hh = leaf || !n.depth ? 28 : 46;
      svg.append(S('rect', { x: x - NW / 2, y: y - hh / 2, width: NW, height: hh, rx: 7, fill: keep ? C.bg3 : C.bg2, stroke: best ? C.accent : keep ? C.fg : on ? C.line : '#2d313a', 'stroke-width': best ? 3 : keep ? 1.8 : 1 }));
      const deco = on && !keep ? 'line-through' : 'none';
      if (!n.depth) { svg.append(S('text', { x, y: y + 6, fill: C.fg, 'font-size': 17, 'text-anchor': 'middle' }, n.word)); return; }
      const prob = `×${fmt(n.p, 2)}`, tot = fmt(n.cum, 3);
      if (leaf) {
        svg.append(S('text', { x: x - NW / 2 + 10, y: y + 6, fill: fg, 'font-size': 17, 'text-decoration': deco }, n.word));
        svg.append(S('text', { x: x + NW / 2 - 8, y: y + 6, fill: on ? C.dim : '#3a3f4b', 'font-size': 14, 'text-anchor': 'end' }, prob));
        if (on) svg.append(S('text', { x: x + NW / 2 + 10, y: y + 6, fill: keep ? acc : C.dim, 'font-size': 15, 'font-weight': best ? 700 : 400 }, `= ${tot}`));
      } else {
        svg.append(S('text', { x, y: y - 3, fill: fg, 'font-size': 17, 'text-anchor': 'middle', 'text-decoration': deco }, n.word));
        svg.append(S('text', { x, y: y + 16, fill: on ? (keep ? acc : C.dim) : '#3a3f4b', 'font-size': 14, 'text-anchor': 'middle' }, on ? `${prob} = ${tot}` : prob));
      }
    });
    if (step === 0) readout.textContent = `beam ${B}${B === 1 ? ' (greedy)' : ''}: start from <start>; press step ▶`;
    else {
      const list = [...kept[step]].sort((a, b) => b.cum - a.cum).map(n => `“${pathOf(n)}” ${fmt(n.cum, 3)}`).join(', ');
      readout.textContent = step === 3
        ? `beam ${B}${B === 1 ? ' (greedy)' : ''}: best “${pathOf(top)}”, probability ${fmt(top.cum, 3)}` + (B > 1 ? ` (kept: ${list})` : '')
        : `beam ${B}, step ${step}: ${considered[step].length} candidates, keep the ${B} most probable: ${list}`;
    }
    stepBtns.forEach(([b, f]) => { b.disabled = !f(); });
  }
  const stepBtns = [];

  el.append(svg, readout);
  if (cfg.controls !== false) {
    const bs = [1, 2, 3].map(b => h('button', { class: b === B ? 'active' : '', onclick: () => { B = b; bs.forEach((x, i) => x.classList.toggle('active', i + 1 === B)); draw(); } }, b === 1 ? 'greedy (beam 1)' : `beam ${b}`));
    const reset = h('button', { style: 'margin-left:1em', onclick: () => { step = 0; draw(); } }, '⏮');
    const back = h('button', { onclick: () => { step = Math.max(0, step - 1); draw(); } }, '◀ step');
    const fwd = h('button', { onclick: () => { step = Math.min(3, step + 1); draw(); } }, 'step ▶');
    stepBtns.push([reset, () => step > 0], [back, () => step > 0], [fwd, () => step < 3]);
    el.append(h('div', { class: 'wctl interactive-only' }, ...bs, reset, back, fwd));
  }
  draw();
}
