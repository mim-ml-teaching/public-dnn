// IsoFLOP curves: loss vs model size at a fixed compute budget (log x).
// mode "data" (default): our runs (experiments/scaling_laws.py): points per budget, the fitted parabola in log N,
//   and its minimum (the compute-optimal size), hover for details.
// mode "chinchilla": the law of Hoffmann et al. (2022), L(N, D) = E + A / N^α + B / D^β with D = C / (6N), with the
//   constants refitted to their data by Besiroglu et al. (2024) (the published ones imply ≈ 90 tokens per parameter,
//   inconsistent with the paper's two other methods and with Chinchilla itself);
//   a slider sets the budget C; the curve at that budget, its minimum, and three fixed budgets for reference.
// config: { src, mode: "data" | "chinchilla", width: 760, height: 440, ymin, ymax, logC: 23 (initial, chinchilla) }
import { C, h, fmt } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const COLORS = [C.blue, C.green, C.accent, C.red, C.purple];
const human = n => (n >= 1e12 ? `${+(n / 1e12).toPrecision(2)}T` : n >= 1e9 ? `${+(n / 1e9).toPrecision(2)}B` : n >= 1e6 ? `${+(n / 1e6).toPrecision(2)}M` : n >= 1e3 ? `${+(n / 1e3).toPrecision(2)}k` : `${Math.round(n)}`);
const sup = e => `10${String(e).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'['0123456789'.indexOf(c)] ?? (c === '-' ? '⁻' : c)).join('')}`;
const sci = c => { const e = Math.floor(Math.log10(c) + 1e-9), m = c / 10 ** e; return `${Math.abs(m - 1) < 0.05 ? '' : `${+m.toFixed(1)}·`}${sup(e)}`; };

// Hoffmann et al. 2022, approach 3, refitted by Besiroglu et al. 2024 ("Chinchilla scaling: a replication attempt")
const CH = { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 };
const law = (N, D) => CH.E + CH.A / N ** CH.a + CH.B / D ** CH.b;

export async function mount(el, cfg) {
  el.classList.add('widget');
  const W = cfg.width || 760, H = cfg.height || 440, M = { l: 70, r: 20, t: 16, b: 58 };
  const svg = S('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, style: 'font-family: Inter, Arial, sans-serif; display:block' });
  const info = h('div', { style: `min-height:3.0em; line-height:1.45; color:${C.fg}; font-size:0.9em; width:${W}px` });
  el.append(svg, info);

  let series, lx0, lx1, y0, y1, chin = cfg.mode === 'chinchilla';
  let logC = cfg.logC ?? 23;
  if (!chin) {
    let data;
    try { data = await (await fetch(cfg.src)).json(); } catch { el.append(h('div', { class: 'dim' }, 'data not available yet')); return; }
    series = Object.entries(data.budgets).map(([k, b], i) => ({ label: `C = ${sci(b.compute)} FLOPs`, color: COLORS[i], pts: b.n.map((n, j) => [n, b.val_bpc[j]]),
      fit: b.fit_n.map((n, j) => [n, b.fit_bpc[j]]), opt: [b.opt_n, b.opt_bpc], chars: b.opt_chars, compute: b.compute }));
    const ns = series.flatMap(s => s.pts.map(p => p[0]));
    lx0 = Math.log10(Math.min(...ns)) - 0.1; lx1 = Math.log10(Math.max(...ns)) + 0.1;
    y0 = cfg.ymin ?? 1.5; y1 = cfg.ymax ?? 2.4;
    info.innerHTML = `Each colour: one compute budget, split differently between model size and training text. Hover a point.  Slope of the optimal size vs compute: <b>N<sub>opt</sub> ∝ C<sup>${data.opt_slope.toFixed(2)}</sup></b>.`;
  } else {
    lx0 = 7; lx1 = 13; y0 = cfg.ymin ?? 1.8; y1 = cfg.ymax ?? 3.6;
  }
  const sx = n => M.l + (Math.log10(n) - lx0) / (lx1 - lx0) * (W - M.l - M.r);
  const sy = v => M.t + (1 - (v - y0) / (y1 - y0)) * (H - M.t - M.b);
  const clipId = `isoclip${Math.random().toString(36).slice(2)}`;

  function axes() {
    svg.replaceChildren();
    svg.append(S('defs', {}, (() => { const cp = S('clipPath', { id: clipId }); cp.append(S('rect', { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b })); return cp; })()));
    const step = (y1 - y0) > 1 ? 0.5 : 0.1;
    for (let v = Math.ceil(y0 / step) * step; v <= y1 + 1e-9; v += step) {
      svg.append(S('line', { x1: M.l, x2: W - M.r, y1: sy(v), y2: sy(v), stroke: '#2d313a' }));
      svg.append(S('text', { x: M.l - 8, y: sy(v) + 5, fill: C.dim, 'font-size': 15, 'text-anchor': 'end' }, fmt(v, step < 0.5 ? 1 : 1)));
    }
    for (let e = Math.ceil(lx0); e <= lx1; e++) {
      svg.append(S('line', { x1: sx(10 ** e), x2: sx(10 ** e), y1: M.t, y2: H - M.b, stroke: '#2d313a' }));
      svg.append(S('text', { x: sx(10 ** e), y: H - M.b + 22, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' }, human(10 ** e)));
      if (!chin) [2, 5].forEach(m => { if (Math.log10(m * 10 ** e) < lx1) svg.append(S('text', { x: sx(m * 10 ** e), y: H - M.b + 22, fill: C.dim, 'font-size': 13, 'text-anchor': 'middle', opacity: 0.7 }, human(m * 10 ** e))); });
    }
    svg.append(S('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, stroke: '#5a606c' }));
    svg.append(S('text', { x: (M.l + W - M.r) / 2, y: H - 8, fill: C.dim, 'font-size': 16, 'text-anchor': 'middle' }, chin ? 'parameters N (log scale); training tokens D = C / (6N)' : 'non-embedding parameters N (log scale); training characters D = C / (6N)'));
    svg.append(S('text', { x: 16, y: (M.t + H - M.b) / 2, fill: C.dim, 'font-size': 16, 'text-anchor': 'middle', transform: `rotate(-90 16 ${(M.t + H - M.b) / 2})` }, chin ? 'predicted loss (nats per token)' : 'validation bits per character'));
  }
  const path = (pts, a) => S('path', { d: pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(''), fill: 'none', 'clip-path': `url(#${clipId})`, ...a });

  function drawData() {
    axes();
    series.forEach(s => {
      svg.append(path(s.fit, { stroke: s.color, 'stroke-width': 2, opacity: 0.75 }));
      s.pts.forEach(([n, v]) => {
        const c = S('circle', { cx: sx(n), cy: sy(v), r: 6, fill: s.color, stroke: C.bg, 'stroke-width': 2, style: 'cursor:pointer' });
        c.addEventListener('pointerenter', () => { info.innerHTML = `${s.label}: <b>${human(n)}</b> parameters trained on <b>${human(s.compute / (6 * n))}</b> characters (${fmt(s.compute / (6 * n) / n, 0)} per parameter) → <b>${v.toFixed(3)}</b> bits/char`; });
        svg.append(c);
      });
      const [on, ov] = s.opt;
      svg.append(S('path', { d: `M${sx(on)},${sy(ov) - 11} l4,8 9,1 -7,6 2,9 -8,-5 -8,5 2,-9 -7,-6 9,-1z`, fill: s.color, stroke: C.fg, 'stroke-width': 1 }));
    });
    // legend
    series.forEach((s, i) => {
      svg.append(S('circle', { cx: W - M.r - 250, cy: M.t + 16 + i * 24, r: 6, fill: s.color }));
      svg.append(S('text', { x: W - M.r - 238, y: M.t + 21 + i * 24, fill: C.fg, 'font-size': 15 }, `${s.label}: best ≈ ${human(s.opt[0])}`));
    });
    svg.append(S('text', { x: W - M.r - 250, y: M.t + 21 + series.length * 24, fill: C.dim, 'font-size': 14 }, '★ minimum of the fitted parabola'));
  }

  function curveAt(c) {
    const pts = [];
    for (let l = lx0; l <= lx1 + 1e-9; l += 0.02) { const N = 10 ** l; pts.push([N, law(N, c / (6 * N))]); }
    let best = pts[0];
    for (let l = lx0; l <= lx1; l += 0.002) { const N = 10 ** l, v = law(N, c / (6 * N)); if (v < best[1]) best = [N, v]; }
    return { pts, best };
  }
  function drawChin() {
    axes();
    [21, 23, 25].forEach((e, i) => {
      const { pts, best } = curveAt(10 ** e);
      svg.append(path(pts, { stroke: C.dim, 'stroke-width': 1.5, 'stroke-dasharray': '5 4', opacity: 0.8 }));
      svg.append(S('text', { x: sx(best[0]), y: sy(best[1]) - 10, fill: C.dim, 'font-size': 14, 'text-anchor': 'middle' }, `C = ${sup(e)}`));
    });
    const c = 10 ** logC, { pts, best } = curveAt(c);
    svg.append(path(pts, { stroke: C.accent, 'stroke-width': 3 }));
    svg.append(S('circle', { cx: sx(best[0]), cy: sy(best[1]), r: 7, fill: C.accent, stroke: C.fg, 'stroke-width': 1.5 }));
    const D = c / (6 * best[0]);
    info.innerHTML = `Budget <b>C = ${sci(c)}</b> FLOPs → best: <b>${human(best[0])}</b> parameters on <b>${human(D)}</b> tokens (<b>${fmt(D / best[0], 0)}</b> tokens per parameter), predicted loss ${best[1].toFixed(2)}.`;
  }
  const draw = () => (chin ? drawChin() : drawData());
  if (chin) {
    const slider = h('input', { type: 'range', min: 19, max: 26, step: 0.1, value: logC, style: 'width:360px', oninput: e => { logC = +e.target.value; draw(); } });
    el.append(h('div', { class: 'wctl interactive-only', style: 'display:flex; align-items:center; gap:0.8em' }, h('span', {}, 'compute budget C:'), slider));
  }
  draw();
}
