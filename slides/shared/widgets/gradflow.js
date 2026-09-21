// How a gradient changes on its way back through time: ‖∂h_T/∂h_{T−k}‖ against k, log scale.
// "factor" curve: ρ^k for a slider ρ (each step multiplies by a Jacobian of size ≈ ρ); measured curves (optional):
// our trained RNN and LSTM (experiments/char_lm.py, normalized so that k = 0 gives 1).
// config: { src: "../../assets/lecture08/data/char_lm.json", measured: true, factor: true, rho: 0.9, K: 60,
//           width: 760, height: 380 }
import { h, C, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const K = cfg.K || 60, W = cfg.width || 760, H = cfg.height || 380, M = { l: 70, r: 120, t: 14, b: 50 };
  let measured = null;
  if (cfg.measured !== false) {
    const d = await (await fetch(cfg.src || '../../assets/lecture08/data/char_lm.json')).json();
    measured = Object.fromEntries(Object.entries(d.grad_norms).map(([k, v]) => [k, v.map(x => x / v[0])]));
  }
  let rho = cfg.rho ?? 0.9;
  const YMIN = 1e-12, YMAX = 1e6;
  const sx = k => M.l + (k / K) * (W - M.l - M.r);
  const sy = v => M.t + (1 - (Math.log10(Math.max(YMIN, Math.min(YMAX, v))) - Math.log10(YMIN)) / (Math.log10(YMAX) - Math.log10(YMIN))) * (H - M.t - M.b);
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const dyn = S('g');
  for (let e = -12; e <= 6; e += 3) {
    svg.append(S('line', { x1: M.l, x2: W - M.r, y1: sy(10 ** e), y2: sy(10 ** e), stroke: e === 0 ? C.line : '#2d313a', 'stroke-width': e === 0 ? 2 : 1 }));
    svg.append(S('text', { x: M.l - 8, y: sy(10 ** e) + 5, fill: C.dim, 'font-size': 16, 'text-anchor': 'end' }, e === 0 ? '1' : `10${sup(e)}`));
  }
  for (let k = 0; k <= K; k += 10) svg.append(S('text', { x: sx(k), y: H - M.b + 22, fill: C.dim, 'font-size': 16, 'text-anchor': 'middle' }, String(k)));
  svg.append(S('text', { x: (M.l + W - M.r) / 2, y: H - 6, fill: C.dim, 'font-size': 16, 'text-anchor': 'middle' }, 'k = steps back in time'));
  svg.append(S('text', { x: 16, y: (M.t + H - M.b) / 2, fill: C.dim, 'font-size': 16, 'text-anchor': 'middle', transform: `rotate(-90 16 ${(M.t + H - M.b) / 2})` }, 'gradient size (relative)'));
  svg.append(dyn);
  const path = (vals, color, dash) => S('path', { d: vals.map((v, k) => `${k ? 'L' : 'M'}${sx(k)},${sy(v)}`).join(''), fill: 'none', stroke: color, 'stroke-width': 3, 'stroke-dasharray': dash ? '7 5' : 'none' });
  const label = (vals, color, text) => S('text', { x: sx(Math.min(K, vals.length - 1)) + 8, y: sy(vals[Math.min(K, vals.length - 1)]) + 5, fill: color, 'font-size': 17, 'font-weight': 600 }, text);
  if (measured) {
    const r = measured.rnn.slice(0, K + 1), l = measured.lstm.slice(0, K + 1);
    svg.append(path(r, C.red), label(r, C.red, 'our RNN'), path(l, C.green), label(l, C.green, 'our LSTM'));
  }
  const readout = h('div', { class: 'readout' });
  function draw() {
    dyn.replaceChildren();
    if (cfg.factor === false) return;
    const vals = Array.from({ length: K + 1 }, (_, k) => rho ** k);
    dyn.append(path(vals, C.accent, true), label(vals, C.accent, `ρ = ${fmt(rho, 2)}`));
    readout.textContent = `ρ^${K} = ${rho ** K < 1e-3 || rho ** K > 1e4 ? (rho ** K).toExponential(1) : fmt(rho ** K, 3)}`;
  }
  el.append(svg);
  if (cfg.factor !== false) {
    const s = h('input', { type: 'range', min: 0.5, max: 1.3, step: 0.01, value: rho, oninput: () => { rho = +s.value; draw(); } });
    el.append(h('div', { class: 'wctl' }, h('span', { class: 'interactive-only' }, h('label', {}, 'factor per step ρ '), s), readout));
  }
  draw();
}

const sup = e => String(e).split('').map(c => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]).join('');
