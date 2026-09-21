// Soft attention in 2-D: keys k_i (points), each with a value v_i (here a colour, so that the weighted average is
// visible), and a query q that can be dragged. Right: the scores q·k_i, the weights softmax(scale · scores) and the
// output Σ a_i v_i (the mixed colour). The scale slider sharpens or flattens the softmax (cf. dividing by √d).
// config: { keys: [[x, y], …] (in [−2, 2]²), values: ["#ff6b6b", …], labels: [...], query: [x, y], scale: 1,
//           width: 1100 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
const toHex = a => '#' + a.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');

export function mount(el, cfg) {
  el.classList.add('widget');
  const keys = cfg.keys || [[1.6, 0.4], [0.3, 1.5], [-1.4, 0.6], [-0.5, -1.5], [1.2, -1.2]];
  const values = cfg.values || [C.red, C.green, C.blue, C.purple, C.accent];
  const labels = cfg.labels || keys.map((_, i) => `${i + 1}`);
  let q = cfg.query || [1.2, 0.9], scale = cfg.scale ?? 1;
  const n = keys.length, P = 360, R = 2.2, W = cfg.width || 1100;
  const px = x => P / 2 + (x / R) * (P / 2), py = y => P / 2 - (y / R) * (P / 2);

  const plane = S('svg', { width: P, height: P, style: 'display:block; touch-action:none; cursor:crosshair; font-family:Inter, Arial, sans-serif' });
  const bars = S('svg', { width: W - P - 40, height: P, style: 'display:block; font-family:Inter, Arial, sans-serif' });

  function draw() {
    const e = keys.map(k => k[0] * q[0] + k[1] * q[1]);
    const mx = Math.max(...e.map(v => v * scale)), ex = e.map(v => Math.exp(v * scale - mx)), z = ex.reduce((a, b) => a + b, 0);
    const a = ex.map(v => v / z);
    const mix = toHex([0, 1, 2].map(c => a.reduce((s, w, i) => s + w * hex(values[i])[c], 0)));
    plane.replaceChildren();
    plane.append(S('rect', { x: 0, y: 0, width: P, height: P, rx: 8, fill: C.bg2, stroke: C.line }));
    plane.append(S('line', { x1: px(-R), y1: py(0), x2: px(R), y2: py(0), stroke: C.line }), S('line', { x1: px(0), y1: py(-R), x2: px(0), y2: py(R), stroke: C.line }));
    keys.forEach((k, i) => {
      plane.append(S('line', { x1: px(0), y1: py(0), x2: px(k[0]), y2: py(k[1]), stroke: values[i], 'stroke-width': 1.5, opacity: 0.5 }));
      plane.append(S('circle', { cx: px(k[0]), cy: py(k[1]), r: 7 + 16 * a[i], fill: values[i], opacity: 0.25 + 0.75 * a[i], stroke: values[i] }));
      plane.append(S('text', { x: px(k[0]) + 14, y: py(k[1]) - 10, fill: C.fg, 'font-size': 16 }, `k${labels[i]}`));
    });
    plane.append(S('line', { x1: px(0), y1: py(0), x2: px(q[0]), y2: py(q[1]), stroke: C.fg, 'stroke-width': 2.5 }));
    plane.append(S('circle', { cx: px(q[0]), cy: py(q[1]), r: 9, fill: C.bg, stroke: C.fg, 'stroke-width': 3 }));
    plane.append(S('text', { x: px(q[0]) + 13, y: py(q[1]) + 20, fill: C.fg, 'font-size': 17, 'font-weight': 700 }, 'q'));

    bars.replaceChildren();
    const BW = W - P - 40, rowH = 46, y0 = 46, c1 = 70, c2 = 70 + (BW - 260) / 2 + 20, half = (BW - 260) / 2 - 30, emax = Math.max(4, ...e.map(Math.abs));
    bars.append(S('text', { x: c1, y: 22, fill: C.dim, 'font-size': 15 }, `score  q · kᵢ${scale !== 1 ? `  (× ${fmt(scale, 2)})` : ''}`));
    bars.append(S('text', { x: c2, y: 22, fill: C.dim, 'font-size': 15 }, 'weight aᵢ = softmax'));
    keys.forEach((k, i) => {
      const y = y0 + i * rowH, zx = c1 + half / 2, wlen = (half / 2) * (e[i] / emax);
      bars.append(S('rect', { x: 8, y: y - 15, width: 34, height: 30, rx: 6, fill: values[i] }));
      bars.append(S('text', { x: 25, y: y + 6, fill: C.bg, 'font-size': 15, 'font-weight': 700, 'text-anchor': 'middle' }, `v${labels[i]}`));
      bars.append(S('line', { x1: zx, y1: y - 16, x2: zx, y2: y + 16, stroke: C.line }));
      bars.append(S('rect', { x: Math.min(zx, zx + wlen), y: y - 9, width: Math.abs(wlen), height: 18, fill: C.blue, opacity: 0.8 }));
      bars.append(S('text', { x: zx + (e[i] >= 0 ? -6 : 6), y: y + 5, fill: C.dim, 'font-size': 13, 'text-anchor': e[i] >= 0 ? 'end' : 'start' }, fmt(e[i], 2)));
      bars.append(S('rect', { x: c2, y: y - 9, width: Math.max(1.5, half * a[i]), height: 18, fill: values[i] }));
      bars.append(S('text', { x: c2 + half * a[i] + 8, y: y + 5, fill: C.fg, 'font-size': 14 }, `${fmt(100 * a[i], 0)}%`));
    });
    const yo = y0 + n * rowH + 22;
    bars.append(S('text', { x: 8, y: yo + 4, fill: C.fg, 'font-size': 17 }, 'output  Σ aᵢ vᵢ ='));
    bars.append(S('rect', { x: 160, y: yo - 18, width: 70, height: 34, rx: 6, fill: mix, stroke: C.fg }));
    bars.append(S('text', { x: 246, y: yo + 4, fill: C.dim, 'font-size': 14 }, 'a weighted average of the values'));
  }

  const drag = ev => {
    const b = plane.getBoundingClientRect(), s = P / b.width;
    q = [((ev.clientX - b.left) * s - P / 2) / (P / 2) * R, -((ev.clientY - b.top) * s - P / 2) / (P / 2) * R].map(v => Math.max(-R, Math.min(R, v)));
    draw();
  };
  plane.addEventListener('pointerdown', ev => { plane.setPointerCapture(ev.pointerId); drag(ev); });
  plane.addEventListener('pointermove', ev => { if (ev.buttons) drag(ev); });
  const lab = h('span', { style: `font-family:var(--mono); color:${C.dim}; width:4em; display:inline-block` }, `× ${fmt(scale, 2)}`);
  const slider = h('input', { type: 'range', min: -2, max: 2, step: 0.05, value: Math.log2(scale), style: 'width:220px',
    oninput: e => { scale = 2 ** +e.target.value; lab.textContent = `× ${fmt(scale, 2)}`; draw(); } });
  el.append(h('div', { style: 'display:flex; gap:40px; align-items:flex-start' }, plane, bars),
    h('div', { class: 'wctl interactive-only' }, h('span', { style: `color:${C.dim}` }, 'drag q;  scale the scores:'), slider, lab));
  draw();
}
