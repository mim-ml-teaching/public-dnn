// Replays greedy CartPole-v1 episodes of our DQN (experiments/dqn_cartpole.py, seed 0) at several points of training.
// Top: the cart and the pole (the episode ends when |angle| > 12° or |x| > 2.4 m, or after 500 steps).
// Below: Q(s, left) and Q(s, right) along the episode (the action is the larger one), with a marker at the current step.
// The JSON has episodes[step] = { return, traj: [[x, angle, Q_left, Q_right, action], ...] }.
// config: { src, step: "50000", t: 120, width: 1100, height: 430 }
import { h, C, fmt, isPrint } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const data = await (await fetch(cfg.src)).json();
  const eps = data.episodes, keys = Object.keys(eps).sort((a, b) => +a - +b);
  const W = cfg.width || 1100, H = cfg.height || 430;
  const st = { key: cfg.step ?? keys[keys.length - 1], t: cfg.t ?? 0 };
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const readout = h('div', { class: 'readout', style: `min-height:1.4em; width:${W}px` });
  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; play.textContent = '▶ play'; };
  const play = h('button', { onclick: () => {
    if (timer) return stop();
    const n = eps[st.key].traj.length;
    if (st.t >= n - 1) st.t = 0;
    play.textContent = '❚❚ pause';
    timer = setInterval(() => { if (!svg.isConnected) return stop(); st.t++; if (st.t >= n - 1) { st.t = n - 1; stop(); } draw(); }, 20);
  } }, '▶ play');
  const kb = keys.map(k => h('button', { onclick: () => { stop(); st.key = k; st.t = 0; draw(); } }, k === '0' ? 'untrained' : `after ${(+k / 1000)}k steps`));
  el.append(svg, readout, h('div', { class: 'wctl interactive-only' }, play, ...kb));

  const sceneH = 215, cx0 = W / 2, mpp = (W - 80) / 6;   // ±3 m visible
  function draw() {
    svg.replaceChildren();
    const ep = eps[st.key], tr = ep.traj, n = tr.length, t = Math.min(st.t, n - 1);
    const [x, th, ql, qr, a] = tr[t];
    // scene
    const gy = sceneH - 30, X = v => cx0 + v * mpp;
    svg.append(S('line', { x1: X(-3), x2: X(3), y1: gy, y2: gy, stroke: C.dim, 'stroke-width': 2 }));
    [-2.4, 2.4].forEach(v => { svg.append(S('line', { x1: X(v), x2: X(v), y1: gy - 40, y2: gy + 8, stroke: C.red, 'stroke-dasharray': '5 4' })); });
    svg.append(S('text', { x: X(2.4) + 6, y: gy - 30, fill: C.red, 'font-size': 13 }, 'x = ±2.4 m'));
    const cw = 70, ch = 26, cxp = X(x), pl = 105;
    svg.append(S('rect', { x: cxp - cw / 2, y: gy - ch - 6, width: cw, height: ch, rx: 5, fill: C.bg3, stroke: C.accent, 'stroke-width': 2 }));
    const tipx = cxp + pl * Math.sin(th), tipy = gy - ch - 6 - pl * Math.cos(th);
    svg.append(S('line', { x1: cxp, y1: gy - ch - 6, x2: tipx, y2: tipy, stroke: C.accent, 'stroke-width': 7, 'stroke-linecap': 'round' }));
    // push arrow
    const dir = a === 1 ? 1 : -1;
    svg.append(S('line', { x1: cxp + dir * (cw / 2 + 4), y1: gy - 19, x2: cxp + dir * (cw / 2 + 34), y2: gy - 19, stroke: C.blue, 'stroke-width': 4 }));
    svg.append(S('path', { d: `M${cxp + dir * (cw / 2 + 42)},${gy - 19} l${-dir * 12},-7 l0,14 Z`, fill: C.blue }));
    svg.append(S('text', { x: 20, y: 24, fill: C.fg, 'font-size': 16 }, `${st.key === '0' ? 'untrained network' : `after ${+st.key / 1000}k training steps`}: balanced for ${ep.return} steps${ep.return >= 500 ? ' (the maximum)' : ''}`));
    svg.append(S('text', { x: 20, y: 46, fill: C.dim, 'font-size': 14, 'font-family': 'var(--mono), monospace' }, `step ${t}   angle ${fmt(th * 180 / Math.PI, 1)}°   x ${fmt(x, 2)} m`));
    // Q over time
    const px = 70, pw = W - 110, py = sceneH + 20, ph = H - py - 40;
    const qs = tr.flatMap(s => [s[2], s[3]]), qmin = Math.min(0, ...qs), qmax = Math.max(105, ...qs) * 1.05;
    const XT = i => px + i / 499 * pw, YQ = v => py + ph - (v - qmin) / (qmax - qmin) * ph;
    svg.append(S('rect', { x: px, y: py, width: pw, height: ph, fill: C.bg2, stroke: C.line, rx: 4 }));
    const ticks = qmax > 150 ? [0, 50, 100, 150, 200] : [0, 25, 50, 75, 100];
    ticks.filter(v => v <= qmax).forEach(v => { svg.append(S('line', { x1: px, x2: px + pw, y1: YQ(v), y2: YQ(v), stroke: C.line })); svg.append(S('text', { x: px - 6, y: YQ(v) + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, String(v))); });
    [0, 100, 200, 300, 400, 500].forEach(v => svg.append(S('text', { x: XT(Math.min(v, 499)), y: py + ph + 16, fill: C.dim, 'font-size': 12, 'text-anchor': 'middle' }, String(v))));
    svg.append(S('text', { x: px + pw, y: py + ph + 32, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, 'step of the episode'));
    [[2, C.red, 'Q(s, push left)'], [3, C.green, 'Q(s, push right)']].forEach(([k, col, lab], j) => {
      svg.append(S('polyline', { points: tr.map((s, i) => `${XT(i).toFixed(1)},${YQ(s[k]).toFixed(1)}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 1.8, 'stroke-opacity': 0.85 }));
      svg.append(S('text', { x: px + 10 + j * 170, y: py - 6, fill: col, 'font-size': 14 }, lab));
    });
    svg.append(S('line', { x1: px, x2: px + pw, y1: YQ(100), y2: YQ(100), stroke: C.fg, 'stroke-width': 1.5, 'stroke-dasharray': '6 5' }));
    svg.append(S('line', { x1: XT(t), x2: XT(t), y1: py, y2: py + ph, stroke: C.fg, 'stroke-width': 1.5 }));
    svg.append(S('text', { x: px + pw, y: py - 6, fill: C.dim, 'font-size': 13, 'text-anchor': 'end' }, 'dashed: the largest possible true value, 1 + γ + γ² + … = 100'));
    kb.forEach((b, i) => b.classList.toggle('active', keys[i] === st.key));
    readout.textContent = `Q(s, left) = ${fmt(ql, 1)}, Q(s, right) = ${fmt(qr, 1)}: push ${a === 1 ? 'right' : 'left'}`;
  }
  draw();
  if (isPrint()) stop();
}
