// Milk stirred into a cup of coffee, seen from above: the running example of the flow-matching lecture.
// The cup is drawn from above: its wall, a handle, the coffee, a heart of milk poured onto it, and a spoon. The milk is
// a body of many particles, as in particle methods for the simulation of fluids: the material is the sum of its
// particles, and every particle is moved by the same field. Specks of foam cover the whole surface and show that the
// coffee moves too. Everything is moved by one velocity field u_t(x, y) (coffeelib.js): a swirl around the spoon, and
// the spoon travels around the cup, so the field changes with time. The heart is stretched and folded into streaks.
// mode 'stir':   the stirring itself, t from 0 to 1 in a loop.
// mode 'flow':   the stirring as a continuous flow: the flow lines of the field as it is at this moment (closed curves
//                around the spoon, turning with it), coloured by speed and with a brightness that runs along them,
//                and the milk carried along.
// mode 'points': numerical integration of many points at once. All particles take the same time steps; for some of
//                them the step is drawn: the current position, the arrow, the advance by Δt. The first steps are shown
//                stage by stage, then the steps speed up until the cup is stirred. Elements with
//                data-integration-step="0|1|2" on the same slide are highlighted along with the stages. Several such
//                views on one slide can step together (sync). Each divides a four-second stir into n Euler steps.
//                `options` selects n; `exact` overlays a finely integrated reference outline.
// mode 'unstir': the reverse process, from the stirred cup back to the heart, as N residual blocks x ← x + δ·u_k(x).
//                Block k is the exact reverse flow over one slice of time; inside a block every particle moves along a
//                straight segment, and the network lights up block by block. In a second stage (a fragment with
//                data-stage="1" on the slide) the residuals are drawn as arrows; a fragment with data-stage="2" holds
//                the cup back until it is shown (before that the particles are plain points).
// mode 'learn':  the field is known, and a small MLP v_θ(t, x) is trained on it right here, by least squares on random
//                points (t, x). Shown is what a training step does (random moments, each as a picture of the cup at
//                that moment; random points in them; at each the network's output against the true velocity) and, at
//                a few pauses, the stir that the network produces at that moment. The beginning is stepped through
//                with the arrow keys (fragments with data-stage on the slide), the rest runs by itself.
// config: { mode, width, height, A, orbits, rho, s, phase (the field, see coffeelib.js), controls: 'row' | 'overlay'
//           (stir) | false (points: no buttons), t: 0, print_t, loop: true, particles (number of milk particles; by
//           default chosen from the size of the picture), specks, grid (spacing of the points that are followed one by
//           one), n: 24, slow: 3 (points: time steps, and how many of them are shown stage by stage), labels: true
//           (points: false leaves a one-line readout, for a slide that names the stages itself), trails: false (points:
//           keep the steps already taken), sync: false, options (e.g. [4, 8, 16, 32]: the values of n to choose from),
//           exact: false, print_phase: 0.45 (points), blocks: 8, arrows, cup (unstir); for 'learn' see mountLearn }
import { LIGHT } from '../theme.js';
import { C, h, isPrint, loopPlayer, speedColor } from './util.js';
import { rng, makeNet, forward, regressStep } from './flowlib.js';
import { DEFAULTS, AREA, RIM, u, eyeRadius, maxSpeed, paths, along, eulerStep, rk4, rk4Path, heart, gridPoints, particles, specks } from './coffeelib.js';
import { drawChain, chainWidth, layerColor, stateColor, blend, richLine, subscript } from './reschain.js';

const TAU = 2 * Math.PI, WALL = 1.12, HANDLE = 1.5;   // in units of the radius of the surface: the outside of the cup's wall, how far the handle reaches
// rgb(…) values: the light theme leaves these alone (they are not theme colours); the cup looks the same in both themes
const CERAMIC = LIGHT ? 'rgb(253,253,251)' : 'rgb(228,226,221)', EDGE = LIGHT ? 'rgb(160,166,175)' : 'rgb(116,120,128)';
const MILK = '252,245,232', SPECK = 'rgba(216,174,126,0.75)', HALO = 'rgba(34,20,9,0.6)', TICK = 'rgb(246,228,202)';
const STEEL = 'rgb(214,219,228)', STEEL_EDGE = 'rgb(84,90,102)', STEEL_SHADE = 'rgb(168,175,188)';
const KEYS = ['milk', 'specks', 'pts'];
const mapShape = (S, f, keys = KEYS) => Object.fromEntries(keys.map(k => [k, S[k].map(([x, y]) => f(x, y))]));
const mix = (A, B, s) => Object.fromEntries(KEYS.map(k => [k, A[k].map(([x, y], i) => [x + s * (B[k][i][0] - x), y + s * (B[k][i][1] - y)])]));
const ease = s => s * s * (3 - 2 * s);

// one scale for both axes; the cup in the panel [x0, x0 + W] × [top, H]: in the middle, or with its centre at the
// fraction `at` of the width
function makeView(W, H, x0 = 0, top = 0, zoom = 1, at = 0.5) {
  const s = zoom * Math.min((H - top - 30) / (2 * WALL), W / (2 * HANDLE + 0.35)), cx = x0 + W * at, cy = top + (H - top) / 2;
  return { s, x0, W, H, cx, cy, sx: x => cx + x * s, sy: y => cy - y * s };
}
// what is on the surface: the particles of the milk (enough of them to cover the heart at this scale), the specks of
// foam, and a few points that are followed individually; where they are at the start (ref) and, carried by the flow,
// at any time t (at)
function makeBody(v, cfg, P, cover = 1.7, k = 1) {   // k: device pixels per CSS pixel of the canvas
  const pr = Math.max(1.4, Math.min(3, 0.023 * v.s)), n = cfg.particles || Math.max(300, Math.min(2600, Math.round(cover * AREA * v.s * v.s / (Math.PI * pr * pr))));
  const R = Math.ceil(pr * 1.5) + 1, c = document.createElement('canvas'); c.width = c.height = Math.round(2 * R * k);   // a soft disc; drawn many times, the discs add up
  const gs = c.getContext('2d'); gs.scale(k, k);
  const grad = gs.createRadialGradient(R, R, 0, R, R, pr * 1.5);
  grad.addColorStop(0, `rgba(${MILK},0.8)`); grad.addColorStop(0.6, `rgba(${MILK},0.8)`); grad.addColorStop(1, `rgba(${MILK},0)`);
  gs.fillStyle = grad; gs.fillRect(0, 0, 2 * R, 2 * R);
  const ref = { milk: particles(n, rng(cfg.seed_body || 11)), specks: specks(cfg.specks ?? Math.round(Math.PI * v.s * v.s / 240), rng(cfg.seed_specks || 23)), pts: gridPoints(cfg.grid ?? (cfg.mode === 'unstir' ? 0.34 : v.s < 90 ? 0.32 : 0.24)) };   // (few followed points on the un-stirring picture: their arrows are long)
  const flowed = Object.fromEntries(KEYS.map(key => [key, paths(ref[key], P)]));
  return { ref, at: (t, keys = KEYS) => Object.fromEntries(keys.map(key => [key, flowed[key].map(a => along(a, t))])), milk: { c, R }, speckR: Math.max(1, 0.011 * v.s) };
}
// the cup from above: the handle, the wall, the coffee
function drawScene(g, v) {
  const { cx, cy, s } = v;
  g.fillStyle = C.bg2; g.fillRect(v.x0, 0, v.W, v.H);
  g.save();
  g.lineCap = 'round';
  for (const [color, extra] of [[EDGE, 2.4], [CERAMIC, 0]]) { g.strokeStyle = color; g.lineWidth = 0.27 * s + extra; g.beginPath(); g.moveTo(cx + 0.9 * s, cy); g.lineTo(cx + (HANDLE - 0.135) * s, cy); g.stroke(); }
  g.shadowColor = 'rgba(0,0,0,0.4)'; g.shadowBlur = 0.14 * s; g.shadowOffsetY = 0.035 * s;
  g.fillStyle = CERAMIC; g.beginPath(); g.arc(cx, cy, WALL * s, 0, TAU); g.fill();
  g.shadowColor = 'rgba(0,0,0,0)'; g.shadowBlur = 0; g.shadowOffsetY = 0;
  g.strokeStyle = EDGE; g.lineWidth = 1.2; g.stroke();
  const coffee = g.createRadialGradient(cx - 0.28 * s, cy - 0.28 * s, 0.05 * s, cx, cy, s);
  coffee.addColorStop(0, 'rgb(126,86,54)'); coffee.addColorStop(0.65, 'rgb(98,62,37)'); coffee.addColorStop(1, 'rgb(64,39,21)');
  g.fillStyle = coffee; g.beginPath(); g.arc(cx, cy, s, 0, TAU); g.fill();
  g.strokeStyle = 'rgba(196,150,100,0.45)'; g.lineWidth = 0.035 * s; g.beginPath(); g.arc(cx, cy, 0.975 * s, 0, TAU); g.stroke();   // the foam that gathers at the wall
  g.restore();
}
// what floats on the coffee: the specks, then the milk; nothing is drawn outside the cup
function drawMilk(g, v, body, S) {
  const r = body.milk.R;
  g.save(); g.beginPath(); g.arc(v.cx, v.cy, v.s, 0, TAU); g.clip();
  g.fillStyle = SPECK; for (const [x, y] of S.specks || []) { g.beginPath(); g.arc(v.sx(x), v.sy(y), body.speckR, 0, 7); g.fill(); }
  for (const [x, y] of S.milk) g.drawImage(body.milk.c, v.sx(x) - r, v.sy(y) - r, 2 * r, 2 * r);
  g.restore();
}
// The spoon at time t, seen from above: its bowl in the middle of the swirl, its handle leaning out over the wall of
// the cup towards the hand that holds it (above the cup, a little to the right).
function drawSpoon(g, v, t, P) {
  const a = P.phase + TAU * P.orbits * t, bx = P.eye * Math.cos(a), by = P.eye * Math.sin(a);
  let dx = 0.3 - bx, dy = 1.9 - by; const d = Math.hypot(dx, dy); dx /= d; dy /= d;
  const b = bx * dx + by * dy, L = -b + Math.sqrt(b * b - (bx * bx + by * by) + 1.3 * 1.3);   // the handle ends 1.3 radii from the centre of the cup
  const X = v.sx(bx), Y = v.sy(by), ang = Math.atan2(-dy, dx), s = v.s;
  g.save(); g.lineCap = 'round';
  for (const [color, width] of [[STEEL_EDGE, 0.07 * s + 2], [STEEL, 0.07 * s]]) { g.strokeStyle = color; g.lineWidth = Math.max(2, width); g.beginPath(); g.moveTo(v.sx(bx + 0.08 * dx), v.sy(by + 0.08 * dy)); g.lineTo(v.sx(bx + L * dx), v.sy(by + L * dy)); g.stroke(); }
  g.translate(X, Y); g.rotate(ang);
  g.beginPath(); g.ellipse(0, 0, 0.125 * s, 0.085 * s, 0, 0, TAU); g.fillStyle = STEEL; g.fill(); g.strokeStyle = STEEL_EDGE; g.lineWidth = 1.2; g.stroke();
  g.beginPath(); g.ellipse(-0.012 * s, 0.008 * s, 0.085 * s, 0.052 * s, 0, 0, TAU); g.fillStyle = STEEL_SHADE; g.fill();   // the hollow of the bowl
  g.restore();
}
function drawOutline(g, v, pts, color) {   // a closed curve through pts (the heart's outline, carried by the flow), dashed
  g.beginPath(); pts.forEach(([X, Y], i) => (i ? g.lineTo(v.sx(X), v.sy(Y)) : g.moveTo(v.sx(X), v.sy(Y)))); g.closePath();
  g.setLineDash([6, 5]); g.lineJoin = 'round';
  g.strokeStyle = HALO; g.lineWidth = 3.5; g.stroke(); g.strokeStyle = color; g.lineWidth = 1.6; g.stroke(); g.setLineDash([]);
}
// The field as short ticks on a grid over the surface (a dot marks the head), lengths clipped to the grid spacing. A
// dark edge under every tick: they have to show on the coffee and on the milk.
const CELL = 2 / 9;
function drawField(g, v, f, color, vmax) {
  for (const [stroke, width, dot] of [[HALO, 3.2, 2.7], [color, 1.3, 1.8]]) {
    g.strokeStyle = stroke; g.fillStyle = stroke; g.lineWidth = width; g.lineCap = 'round';
    for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) {
      const x = i * CELL, y = j * CELL;
      if (Math.hypot(x, y) > 0.93) continue;
      const [ux, uy] = f(x, y), L = Math.hypot(ux, uy);
      if (!(L > 1e-9)) continue;
      const len = 0.8 * CELL * Math.min(1, L / vmax), x2 = x + ux / L * len, y2 = y + uy / L * len;
      g.beginPath(); g.moveTo(v.sx(x), v.sy(y)); g.lineTo(v.sx(x2), v.sy(y2)); g.stroke();
      g.beginPath(); g.arc(v.sx(x2), v.sy(y2), dot, 0, 7); g.fill();
    }
  }
}
const dotR = v => (v.s < 90 ? 3.2 : 4);
function drawDots(g, v, pts, color) {
  g.fillStyle = color; g.strokeStyle = C.bg; g.lineWidth = 1.5;
  for (const [x, y] of pts) { g.beginPath(); g.arc(v.sx(x), v.sy(y), dotR(v), 0, 7); g.fill(); g.stroke(); }
}
const note = (g, text, x, y, strong = false) => { g.textAlign = 'left'; g.font = `${strong ? 'bold ' : ''}13px Inter, Arial`; g.fillStyle = strong ? C.fg : C.dim; g.fillText(text, x, y); };
const clip = (g, v, fn) => { g.save(); g.beginPath(); g.rect(v.x0, 0, v.W, v.H); g.clip(); fn(); g.restore(); };
// an arrow from p to q (in the units of the cup), with a dark edge (halo: false leaves the edge out, for an arrow that
// is drawn on top of another one and must not hide it)
function arrow(g, v, p, q, color, width = 2, grow = 1, halo = true) {
  const x0 = v.sx(p[0]), y0 = v.sy(p[1]), x1 = x0 + grow * (v.sx(q[0]) - x0), y1 = y0 + grow * (v.sy(q[1]) - y0), L = Math.hypot(x1 - x0, y1 - y0);
  if (L < 1.5) return;
  const a = Math.atan2(y1 - y0, x1 - x0), hd = Math.min(7, 0.5 * L);
  g.lineCap = 'round'; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
  for (const sgn of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(a + sgn * 0.5), y1 - hd * Math.sin(a + sgn * 0.5)); }
  if (halo) { g.strokeStyle = HALO; g.lineWidth = width + 2.5; g.stroke(); }
  g.strokeStyle = color; g.lineWidth = width; g.stroke();
}

// Start when the widget comes into view and stop when it leaves it: when its slide becomes the current one and, for a
// widget inside a fragment, while that fragment is on screen (a fade-out fragment is, until its step is taken; one
// that fades in and then out, only during its own step).
const onSlide = (el, canvas, enter, leave) => {
  const deck = el.closest('.reveal'), sec = el.closest('section'), frag = el.closest('.fragment');
  const shown = () => {
    if (!frag) return true;
    const c = frag.classList;
    return c.contains('fade-out') ? !c.contains('visible') : c.contains('fade-in-then-out') || c.contains('current-visible') ? c.contains('current-fragment') : c.contains('visible');
  };
  let on = false;
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; on = !!ev.currentSlide?.contains(el) && shown(); if (on) enter(); else leave(); });
  if (frag) for (const type of ['fragmentshown', 'fragmenthidden'])   // any step of the slide can change whether this fragment is on screen
    deck?.addEventListener(type, () => { if (!canvas.isConnected) return; const now = !!sec?.classList.contains('present') && shown(); if (now !== on) { on = now; if (on) enter(); else leave(); } });
  if (!isPrint() && sec?.classList.contains('present') && shown()) { on = true; enter(); }   // mounted on the current slide: start now
};

export async function mount(el, cfg) {
  const P = Object.fromEntries(Object.keys(DEFAULTS).map(key => [key, cfg[key] ?? DEFAULTS[key]]));
  P.eye = eyeRadius(P); P.vmax = maxSpeed(P);   // where the middle of the swirl is, and the fastest speed in the cup
  el.classList.add('widget');
  if (cfg.mode === 'flow') return mountFlow(el, cfg, P);
  if (cfg.mode === 'points') return mountPoints(el, cfg, P);
  if (cfg.mode === 'unstir') return mountUnstir(el, cfg, P);
  if (cfg.mode === 'learn') return mountLearn(el, cfg, P);
  return mountStir(el, cfg, P);
}

// ---- the stirring, t ∈ [0, 1] ----
function mountStir(el, cfg, P) {
  const W = cfg.width || 534, H = cfg.height || 190, OVER = cfg.controls === 'overlay';
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const st = { t: cfg.t ?? 0 };
  const draw = () => { drawScene(g, v); drawMilk(g, v, body, body.at(st.t)); drawSpoon(g, v, st.t, P); readout.textContent = `t = ${st.t.toFixed(2)}`; };
  const loop = loopPlayer({ dur: 4500, hold0: 900, alive: () => canvas.isConnected, step: t => { st.t = t; slider.value = t; draw(); } });
  const setBtn = () => { playBtn.textContent = loop.playing ? (OVER ? '⏸' : '⏸ pause') : (OVER ? '▶' : '▶ play'); };
  const playBtn = h('button', { onclick: () => { if (loop.playing) loop.stop(); else loop.start(st.t); setBtn(); }, style: OVER ? 'min-width:2.4em; position:absolute; top:6px; right:6px; opacity:0.85' : 'min-width:6.5em' }, OVER ? '▶' : '▶ play');
  const slider = h('input', { type: 'range', min: 0, max: 1, step: 0.01, value: st.t, style: 'width:14em', oninput: e => { loop.stop(); setBtn(); st.t = +e.target.value; draw(); } });
  const readout = h('span', { class: 'dim', style: 'display:inline-block; width:5em; font-variant-numeric:tabular-nums' });
  if (OVER) { el.style.position = 'relative'; el.append(canvas, h('span', { class: 'interactive-only' }, playBtn)); }
  else el.append(canvas, h('div', { class: 'wctl', style: 'justify-content:center; gap:0.8em; margin-top:0.4em' },
    h('span', { class: 'interactive-only', style: 'display:flex; gap:0.5em; align-items:center' }, h('label', {}, 'time t'), slider, playBtn), readout));
  if (isPrint() && cfg.print_t !== undefined) { st.t = cfg.print_t; slider.value = st.t; }
  draw();
  onSlide(el, canvas,
    () => { loop.stop(); st.t = cfg.t ?? 0; slider.value = st.t; draw(); if (cfg.loop !== false) loop.start(st.t); setBtn(); },
    () => { if (loop.playing) { loop.stop(); setBtn(); } });
}

// ---- the stirring as a continuous flow ----
// The field is drawn as its flow lines, there from the start: the closed curves along which the liquid would move if
// the field stayed as it is at this moment. They surround the spoon and turn with it. Each is coloured by the speed
// (blue: slow, red: fast), has a brightness that runs along it as fast as the liquid moves there, and small
// arrowheads. The lines are traced once, for time 0; at time t the whole pattern is turned by the angle of the spoon.
function flowLines(P, gap) {
  const e = [Math.cos(P.phase), Math.sin(P.phase)], eye = [P.eye * e[0], P.eye * e[1]], f = (t, x, y) => u(x, y, 0, P), lines = [], DS = 0.016;
  for (let d = 0.6 * gap; ; d += gap) {   // one line through every point of a ray from the middle of the swirl towards the wall
    let x = eye[0] + d * e[0], y = eye[1] + d * e[1];
    if (Math.hypot(x, y) > 0.93) break;
    const pts = [], tau = [], spd = [];
    let ang = 0, T = 0, prev = Math.atan2(y - eye[1], x - eye[0]);
    for (let i = 0; i < 4000 && ang < TAU; i++) {   // once around the middle of the swirl, in pieces of length DS
      const sp = Math.hypot(...u(x, y, 0, P));
      if (sp < 1e-3) break;
      pts.push([x, y]); tau.push(T); spd.push(sp);
      [x, y] = rk4(f, x, y, 0, DS / sp); T += DS / sp;
      const now = Math.atan2(y - eye[1], x - eye[0]); let da = now - prev; if (da > Math.PI) da -= TAU; else if (da < -Math.PI) da += TAU;
      ang += da; prev = now;
    }
    if (ang >= TAU) { pts.push(pts[0]); tau.push(T); spd.push(spd[0]); lines.push({ pts, tau, spd, period: T }); }
  }
  return lines;
}
function mountFlow(el, cfg, P) {
  const W = cfg.width || 400, H = cfg.height || 300, SPACE = 70, AH = 6.5, WAVE = 0.16, DUR = cfg.dur ?? 6000, HOLD0 = 1200, HOLD = 1600;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const r = rng(cfg.seed ?? 3), lines = flowLines(P, cfg.gap ?? 0.085);
  for (const L of lines) {
    L.phase = r(); L.waves = Math.max(1, Math.round(L.period / WAVE)); L.col = L.spd.map(sp => speedColor(sp / P.vmax)); L.heads = [];
    for (let i = 1, len = 0, next = (0.2 + 0.8 * r()) * SPACE; i < L.pts.length; i++) {   // an arrowhead every SPACE pixels
      len += Math.hypot(L.pts[i][0] - L.pts[i - 1][0], L.pts[i][1] - L.pts[i - 1][1]) * v.s;
      if (len >= next) { next += SPACE; L.heads.push(i); }
    }
  }
  const st = { clock: 0, ph: 0, playing: false };   // clock: the time of the flow, which never stops (1 = one stir); ph: ms into the cycle wait, stir, wait
  const stirT = () => Math.max(0, Math.min(1, (st.ph - HOLD0) / DUR));
  function drawLines(t) {
    const al = TAU * P.orbits * t, ca = Math.cos(al), sa = Math.sin(al), X = ([x, y]) => v.sx(ca * x - sa * y), Y = ([x, y]) => v.sy(sa * x + ca * y);   // the pattern, turned with the spoon
    g.lineCap = 'butt'; g.lineWidth = 1.7;
    for (const L of lines) {
      for (let i = 1; i < L.pts.length; i++) {
        const w = 0.5 + 0.5 * Math.cos(TAU * (L.waves * (L.tau[i] - st.clock) / L.period + L.phase));   // a wave that travels along the line with the liquid
        g.globalAlpha = 0.3 + 0.7 * w * w; g.strokeStyle = L.col[i];
        g.beginPath(); g.moveTo(X(L.pts[i - 1]), Y(L.pts[i - 1])); g.lineTo(X(L.pts[i]), Y(L.pts[i])); g.stroke();
      }
      g.globalAlpha = 0.95;
      for (const i of L.heads) {   // the field has a direction
        const x = X(L.pts[i]), y = Y(L.pts[i]), a = Math.atan2(y - Y(L.pts[i - 1]), x - X(L.pts[i - 1]));
        g.fillStyle = L.col[i]; g.beginPath(); g.moveTo(x + 0.45 * AH * Math.cos(a), y + 0.45 * AH * Math.sin(a));
        for (const sgn of [-1, 1]) g.lineTo(x - 0.55 * AH * Math.cos(a) + sgn * 0.5 * AH * Math.sin(a), y - 0.55 * AH * Math.sin(a) - sgn * 0.5 * AH * Math.cos(a));
        g.closePath(); g.fill();
      }
    }
    g.globalAlpha = 1;
  }
  function draw() {
    const t = stirT(), S = body.at(t);
    drawScene(g, v); drawMilk(g, v, body, S); drawLines(t); drawSpoon(g, v, t, P); drawDots(g, v, S.pts, C.blue);   // the lines in front of the milk: the whole surface moves
    note(g, `t = ${t.toFixed(2)}`, 12, 21);
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.playing || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(100, now - last); last = now;
    st.clock += dt / DUR; st.ph += dt;
    if (st.ph > HOLD0 + DUR + HOLD) st.ph = cfg.loop === false ? HOLD0 + DUR : 0;
    draw(); raf = requestAnimationFrame(tick);
  }
  const play = () => { st.playing = true; last = null; btn.textContent = '⏸'; if (!raf) raf = requestAnimationFrame(tick); };
  const pause = () => { st.playing = false; btn.textContent = '▶'; };
  const btn = h('button', { style: 'min-width:2.4em; position:absolute; top:6px; right:6px; opacity:0.85', onclick: () => (st.playing ? pause() : play()) }, '▶');
  el.style.position = 'relative'; el.style.width = W + 'px';
  el.append(canvas, h('span', { class: 'interactive-only' }, btn));
  if (isPrint()) st.ph = HOLD0 + (cfg.print_t ?? 0.45) * DUR;
  draw();
  onSlide(el, canvas, () => { st.ph = 0; draw(); play(); }, pause);
}

// ---- many points, the same time steps ----
// The time line of the steps: which step, and how far into it. A step that is slow enough is shown in three stages
// (the current state, the arrows, the advance). Views on the same slide that ask for it (sync: true) share one time
// line, so that they take their steps together, each with its own Δt; a view that has used up its steps waits for
// the others. The time line also highlights the elements of the slide that name the three stages.
const CLOCKS = new WeakMap();   // slide → its shared time line
function stepClock(sec, shared, cfg) {
  if (shared && sec && CLOCKS.has(sec)) return CLOCKS.get(sec);
  const SLOW = cfg.slow ?? 3, cards = [...(sec?.querySelectorAll('[data-integration-step]') || [])], c = { k: 0, phase: 0, playing: false, views: new Set() };
  let raf = 0, last = null, hold = 0;
  // seconds per step: the first SLOW steps slowly, the following ones faster and faster
  c.dur = k => (k < SLOW ? 2.4 : Math.max(0.09, 2.4 * 0.78 ** (k - SLOW + 1)));
  c.staged = k => c.dur(k) > 0.9;
  c.at = N => {   // where a view with N steps is: the step, its stage, and how far the advance has got
    const over = c.k >= N, k = Math.min(c.k, N - 1), sg = c.staged(k) && !over;
    return { over, k, sg, stage: over || !sg ? 2 : c.phase < 0.3 ? 0 : c.phase < 0.6 ? 1 : 2, frac: over ? 1 : sg ? Math.max(0, Math.min(1, (c.phase - 0.6) / 0.3)) : c.phase };
  };
  c.steps = () => { const on = [...c.views].filter(w => w.on); return Math.max(1, ...(on.length ? on : [...c.views]).map(w => w.n())); };   // the run lasts as long as the view with the most steps
  c.draw = () => {
    for (const w of c.views) if (w.canvas.isConnected) w.draw(); else c.views.delete(w);
    const a = c.at(c.steps()); cards.forEach((card, i) => card.classList.toggle('active', !a.over && i === a.stage));
  };
  c.reset = () => { c.k = 0; c.phase = 0; hold = 0; };
  function tick(now) {
    if (!c.playing || !c.views.size) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (c.k >= c.steps()) { hold += dt; if (hold > 2.6) { if (cfg.loop === false) { c.playing = false; c.draw(); raf = 0; return; } c.reset(); } }
    else { c.phase += dt / c.dur(c.k); if (c.phase >= 1) { c.phase = 0; c.k++; hold = 0; } }
    c.draw(); raf = requestAnimationFrame(tick);
  }
  c.play = () => { if (c.k >= c.steps()) c.reset(); c.playing = true; last = null; c.draw(); if (!raf) raf = requestAnimationFrame(tick); };
  c.pause = () => { c.playing = false; c.draw(); };
  c.next = () => {   // by hand: the next stage of a staged step, or the next step
    c.playing = false;
    if (c.k < c.steps()) {
      const nextPhase = c.staged(c.k) && [0.3, 0.6, 0.9].find(phase => phase > c.phase);
      if (nextPhase) c.phase = nextPhase;
      else { c.k++; c.phase = 0; }
    }
    c.draw();
  };
  if (shared && sec) CLOCKS.set(sec, c);
  return c;
}
function mountPoints(el, cfg, P) {
  const W = cfg.width || 1000, H = cfg.height || 430, OPTS = cfg.options;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const clock = stepClock(el.closest('section'), cfg.sync && !isPrint(), cfg), vmax = P.vmax;
  const outline = cfg.exact ? paths(heart(720), P) : null;   // the outline of the heart, carried by the flow
  const STAGES = ['1 · the current position of every particle', '2 · the arrow u at every particle (drawn for a few)', '3 · every particle advances by Δt along its arrow'];
  // The field uses normalised time [0, 1]; one full stir lasts four seconds.
  const duration = 4;
  const dtLabel = n => n % duration === 0 ? `1/${n / duration} s` : `${duration / n} s`;
  let N, conf;   // the number of steps, and the surface after 0, 1, …, N time steps of size 1/N
  function setN(n) {
    N = n; conf = [body.ref];
    for (let k = 0; k < N; k++) conf.push(mapShape(conf[k], (x, y) => eulerStep(x, y, k / N, 1 / N, P)));   // step k starts with the field as it is at time k/N
    btns.forEach((b, i) => b.classList.toggle('active', OPTS[i] === N));
  }
  function draw() {
    const { over, k, sg, stage, frac } = clock.at(N), A = conf[k], B = conf[k + 1], cur = mix(A, B, frac);
    drawScene(g, v);
    drawMilk(g, v, body, cur);
    drawField(g, v, (x, y) => u(x, y, (over ? N : k) / N, P), TICK, vmax);   // the field at the time of this step
    drawSpoon(g, v, over ? 1 : (k + frac) / N, P);
    if (cfg.trails) {   // the steps taken so far
      g.strokeStyle = C.blue; g.lineWidth = 1.3; g.globalAlpha = 0.7;
      A.pts.forEach((_, i) => { g.beginPath(); for (let j = 0; j <= k; j++) { const [x, y] = conf[j].pts[i]; j ? g.lineTo(v.sx(x), v.sy(y)) : g.moveTo(v.sx(x), v.sy(y)); } if (over) g.lineTo(v.sx(B.pts[i][0]), v.sy(B.pts[i][1])); g.stroke(); });
      g.globalAlpha = 1;
    }
    // First show one second of velocity, then shorten it to this Euler displacement.
    const shrink = sg ? ease(Math.max(0, Math.min(1, (clock.phase - 0.4) / 0.2))) : 1;
    const arrowScale = (1 - shrink) * N / duration + shrink;
    A.pts.forEach((p, i) => {   // the particles whose step is drawn
      const q = B.pts[i], c = cur.pts[i];
      if (stage >= 1 && !over) arrow(g, v, p, q, C.blue, 2, arrowScale);
      if (stage === 2 && sg) { g.strokeStyle = C.accent; g.lineWidth = 3; g.beginPath(); g.moveTo(v.sx(p[0]), v.sy(p[1])); g.lineTo(v.sx(c[0]), v.sy(c[1])); g.stroke(); }
      g.fillStyle = stage === 2 && sg ? C.accent : C.blue; g.strokeStyle = C.bg; g.lineWidth = 1.5;
      g.beginPath(); g.arc(v.sx(c[0]), v.sy(c[1]), dotR(v), 0, 7); g.fill(); g.stroke();
    });
    if (outline) { const t = over ? 1 : (k + frac) / N; drawOutline(g, v, outline.map(a => along(a, t)), C.accent); }   // the exact stir at the time this view has reached
    if (cfg.labels === false) {
      note(g, `Δt = ${dtLabel(N)} · ${over ? `${N} steps` : `step ${k + 1} of ${N}`}`, 12, 21, !!OPTS);
      if (cfg.exact) note(g, 'dashed: reference', 12, 38);
    } else {
      g.textAlign = 'left'; g.font = 'bold 16px Inter, Arial'; g.fillStyle = C.fg;
      g.fillText(over ? `${N} time steps` : `time step ${k + 1} of ${N}`, 14, 26);
      g.font = '14px Inter, Arial'; g.fillStyle = C.dim;
      g.fillText(over || !sg ? `Δt = ${dtLabel(N)} · ${body.ref.milk.length} particles, every one takes the same step` : STAGES[stage], 14, 48);
    }
    playBtn.textContent = clock.playing ? '⏸ pause' : '▶ play';
  }
  const view = { canvas, draw, n: () => N, on: false };
  const playBtn = h('button', { style: 'width:5.4em', onclick: () => (clock.playing ? clock.pause() : clock.play()) }, '▶ play');
  // a view with a choice of time steps has that choice as its controls; the others run the time line
  const btns = (OPTS || []).map(n => h('button', { onclick: () => { setN(n); clock.reset(); clock.play(); } }, dtLabel(n)));
  const ctl = OPTS ? [h('label', {}, 'Δt'), ...btns] : [playBtn, h('button', { onclick: clock.next }, 'next stage'), h('button', { onclick: () => { clock.pause(); clock.reset(); clock.draw(); } }, 'reset')];
  el.style.width = W + 'px';
  el.append(canvas); if (cfg.controls !== false) el.append(h('div', { class: 'wctl interactive-only', style: 'justify-content:center' }, ...ctl));
  setN(cfg.n || 24); clock.views.add(view);
  if (isPrint()) { clock.k = Math.min(N - 1, Math.round((cfg.print_t ?? 0.3) * N)); clock.phase = cfg.print_phase ?? 0.45; clock.draw(); return; }
  clock.draw();
  onSlide(el, canvas, () => { view.on = true; clock.reset(); clock.play(); }, () => { view.on = false; if ([...clock.views].some(w => w.on)) clock.draw(); else clock.pause(); });
}

// ---- the reverse process as N residual blocks ----
// Stage 0: the blocks light up one after the other and the stirred cup becomes the heart again. Stage 1 (a fragment
// <span class="fragment" data-stage="1"> on the slide, or arrows: true): the same, with the residuals drawn. Before a
// block moves the particles, its residual δ·u_k(x) is drawn for a few of them as an arrow in the colour of the block,
// from where the particle is to where the block takes it; the particles move along the arrows, and the arrows go.
// A corner of the picture shows one such step enlarged and labelled.
// If the slide also has a fragment with data-stage="2", the cup is held back until that fragment is shown: before it,
// the particles of the milk are drawn as plain points, in the colour of the block that moves them, like the samples
// of any other distribution (resflow.js); with it, the cup of coffee fades in around them (cup: true / false in the
// configuration decides instead of the fragment).
function mountUnstir(el, cfg, P) {
  const W = cfg.width || 1000, H = cfg.height || 520, N = Math.max(2, Math.min(12, cfg.blocks || 8));
  const CW = chainWidth(W), GAP = 14;   // the network on the left, as in resflow.js; next to it the cup, and room on its right for the enlarged step
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W - CW - GAP, H, CW + GAP, 0, 0.8, 0.26), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  // the surface between the blocks: the stirred cup, then one more slice of time undone by each block, back to the heart
  const B = Array.from({ length: N + 1 }, (_, j) => body.at(1 - j / N));
  const T0 = 900, RUN = 900, REST = 250, SHOW = 700;   // ms: the stirred cup, then per block (the arrows,) a run and a short rest
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const held = !!sec?.querySelector('.fragment[data-stage="2"]');   // the slide holds the cup back at first
  const st = { f: cfg.t ?? 0, arrows: false, cup: true, fade: 1 };   // f: fraction of the timeline; fade: how much of the cup is there (0: the points alone)
  const fromDom = () => {   // the stage of the slide: the largest data-stage among the fragments that are shown
    const stage = isPrint() ? 2 : Math.max(0, ...[...(sec?.querySelectorAll('.fragment[data-stage].visible') || [])].map(f => +f.dataset.stage));
    st.arrows = cfg.arrows ?? stage >= 1; st.cup = cfg.cup ?? (!held || stage >= 2);
  };
  fromDom(); st.fade = st.cup ? 1 : 0;
  const PR = Math.max(1.4, 0.015 * v.s);   // the radius of a plain point
  const times = () => { const lead = st.arrows ? SHOW : 0; return { lead, seg: lead + RUN + REST, total: T0 + N * (lead + RUN + REST) }; };
  function draw() {
    const { lead, seg, total } = times(), q = st.f * total - T0;
    let j = 0, s = 0, grow = 0;
    if (q > 0) { j = Math.min(N - 1, Math.floor(q / seg)); const tq = q - j * seg; grow = lead ? Math.min(1, tq / (0.75 * lead)) : 1; s = Math.max(0, Math.min(1, (tq - lead) / RUN)); }
    const active = q > 0 && s < 1 ? j : -1, done = q <= 0 ? 0 : s >= 1 ? j + 1 : j, cur = mix(B[j], B[j + 1], ease(s));
    g.fillStyle = C.bg2; g.fillRect(0, 0, CW, H); g.fillStyle = C.bg3; g.fillRect(CW, 0, GAP, H);
    drawChain(g, 8, 10, CW - 16, H - 20, N, { active, done });
    clip(g, v, () => {
      g.fillStyle = C.bg2; g.fillRect(v.x0, 0, v.W, v.H);
      if (st.fade > 0) { g.globalAlpha = st.fade; drawScene(g, v); drawMilk(g, v, body, cur); drawSpoon(g, v, 1 - (j + ease(s)) / N, P); }
      if (st.fade < 1) {   // the particles as plain points, in the colour of the block that is moving them
        g.globalAlpha = 0.9 * (1 - st.fade); g.fillStyle = q > 0 ? blend(stateColor(j, N), stateColor(j + 1, N), ease(s)) : stateColor(0, N);
        g.beginPath(); for (const [x, y] of cur.milk) { const X = v.sx(x), Y = v.sy(y); g.moveTo(X + PR, Y); g.arc(X, Y, PR, 0, 7); } g.fill();
      }
      g.globalAlpha = 1;
      const col = layerColor(j, N), moving = q > 0 && s < 1;
      if (st.arrows && moving) B[j].pts.forEach((p, n) => arrow(g, v, p, B[j + 1].pts[n], col, 2, grow));   // the residuals of this block, until the particles have followed them
      // a few particles are marked in both stages; they take the colour of the block that moved them last
      const mover = q > 0 ? (s > 0 ? j : j - 1) : -1;
      drawDots(g, v, cur.pts, mover >= 0 ? layerColor(mover, N) : C.dim);
      if (!st.arrows || q <= 0) return;
      // one step, enlarged: x_{k−1}, the arrow δ·u_k(x_{k−1}), x_k
      const k = j + 1, ax = v.x0 + v.W - 266, bx = ax + 190, ay = 74, e = ease(s), fs = 19;
      const tip = ax + (bx - ax) * (moving ? grow : 1);
      g.strokeStyle = col; g.lineWidth = 3; g.lineCap = 'round';
      g.beginPath(); g.moveTo(ax, ay); g.lineTo(tip, ay); if (tip - ax > 14) { g.moveTo(tip, ay); g.lineTo(tip - 11, ay - 6); g.moveTo(tip, ay); g.lineTo(tip - 11, ay + 6); } g.stroke();
      for (const [x, on] of [[ax, true], [bx, s >= 1]]) { g.beginPath(); g.arc(x, ay, 3.5, 0, 7); g.fillStyle = on ? C.dim : C.bg3; g.fill(); }   // where the point was, and where it is going
      g.fillStyle = mover >= 0 ? layerColor(mover, N) : C.dim; g.strokeStyle = C.bg; g.lineWidth = 1.5; g.beginPath(); g.arc(ax + (bx - ax) * e, ay, 6, 0, 7); g.fill(); g.stroke();
      richLine(g, (ax + bx) / 2, ay - 16, fs, [['δ·u'], subscript(k), ['(x'], subscript(k - 1), [')']], { bold: true, color: col });
      richLine(g, ax, ay + 30, fs, [['x'], subscript(k - 1)]); richLine(g, bx, ay + 30, fs, [['x'], subscript(k)]);
    });
  }
  let loop = null;
  const player = () => loopPlayer({ dur: times().total, hold: 2000, hold0: 300, alive: () => canvas.isConnected, step: t => { st.f = t; draw(); } });
  const setBtn = () => { btn.textContent = loop?.playing ? '⏸' : '▶'; };
  const restart = () => { loop?.stop(); st.f = 0; draw(); loop = player(); if (cfg.loop !== false) loop.start(0); setBtn(); };   // the timeline has another length with the arrows: a new player
  const btn = h('button', { style: 'min-width:2.4em; position:absolute; top:8px; right:8px; opacity:0.85', onclick: () => { if (loop?.playing) loop.stop(); else { loop ??= player(); loop.start(st.f >= 1 ? 0 : st.f); } setBtn(); } }, '▶');
  el.style.position = 'relative'; el.style.width = W + 'px';
  el.append(canvas, h('span', { class: 'interactive-only' }, btn));
  if (isPrint()) { st.f = cfg.print_t ?? 0.55; draw(); return; }
  draw();
  let on = false, fading = 0;
  // the cup fades in (or out) over half a second; while the animation is paused the fade redraws the picture itself
  function fade() {
    cancelAnimationFrame(fading);
    let last = null;
    const tick = now => {
      if (!canvas.isConnected) return;
      const to = st.cup ? 1 : 0, dt = last == null ? 0 : Math.min(100, now - last); last = now;
      st.fade = to > st.fade ? Math.min(to, st.fade + dt / 500) : Math.max(to, st.fade - dt / 500);
      if (!loop?.playing) draw();
      if (st.fade !== to) fading = requestAnimationFrame(tick);
    };
    fading = requestAnimationFrame(tick);
  }
  for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys switch the residuals, and the cup, on and off
    deck?.addEventListener(type, ev => { if (!canvas.isConnected || !ev.fragment?.dataset.stage || !sec?.contains(ev.fragment)) return; fromDom(); fade(); if (on) restart(); else draw(); });
  onSlide(el, canvas, () => { on = true; fromDom(); cancelAnimationFrame(fading); st.fade = st.cup ? 1 : 0; restart(); }, () => { on = false; if (loop?.playing) { loop.stop(); setBtn(); } });
}

// ---- the field is known: regress a network on it ----
// Time runs the other way here than in the other modes, the way it runs in a generative model: t = 0 is the stirred
// cup (the state without structure), t = 1 the heart (the data). The field that is learned is the one that un-stirs,
// u_t(x) = −(the stirring field at time 1 − t), and its flow carries the stirred cup back to the heart.
// Two views take turns.
// The training view shows what a training step does. A step draws a batch of points (t, x). Five of its moments t are
// marked on the time axis, and for each the cup is shown as it is at that moment: random moments, random pictures.
// In those cups lie the points x, and at every point the network's output (thin, blue) is drawn on top of the true
// velocity (wide, in the accent colour).
// The outcome view: training stops, and the stirred cup is carried along by the network as it is at that moment (left:
// the true flow, back to the heart; right: the network's).
//
// The beginning is in the hands of the speaker: the slide carries fragments <span class="fragment" data-stage="1">,
// "2", … "M", and the arrow keys that show and hide them go through
//   1 … 4      the first step, stage by stage: the moments (and their cups), the points, the network's outputs, the
//              true velocities; elements of the slide with data-train-step="0|1|2|3" are highlighted along;
//   5 … M − 1  the step is taken and the next batch is shown, all at once;
//   M          the step is taken and the outcome is shown: after M − 4 training steps.
// From there on everything runs by itself: training goes on, faster and faster, the outcome is shown again after the
// numbers of steps in `pauses` and at the end, where it is repeated. (Without fragments on the slide: from the start.)
// With frozen: true the picture is a still: the first training step with everything shown, no controls.
//
// config: sizes (default: 2 + 2·freqs inputs, two hidden layers of 64), freqs: 4 (the time enters the network as
//   sin(kπt), cos(kπt) for k = 1 … freqs), steps: 2500, lr: 5e-3, seed: 5, init: 5 (the output layer starts this much
//   larger than usual: an untrained network then gives arrows that can be seen, pointing anywhere), frames: 5 (cups),
//   per: 8 (points per cup), frozen: false, print_steps: 12 (the step that the printed page shows), and the pace, in
//   seconds:
//   first: 1.2    how long the first step that runs by itself stays on screen
//   ramp: 0.85    every following step stays for this fraction of the time of the one before
//   pauses: [600] after these numbers of steps training stops and the outcome is shown (and always after the last step)
//   rate: 45      the most steps per second before the last of these pauses (after it: as fast as the machine allows)
//   hold: 0.25    while the steps are fast, how long one batch stays on screen
//   outcome: 4    how long the flow in the outcome view takes
async function mountLearn(el, cfg, P) {
  const W = cfg.width || 1200, H = cfg.height || 350, GAP = 16, PW = (W - GAP) / 2, CAP = 48;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), kpx = canvas.width / W;
  const FREQS = cfg.freqs ?? 4, SIZES = cfg.sizes || [2 + 2 * FREQS, 64, 64, 2], STEPS = cfg.steps ?? 2500, LR = cfg.lr ?? 5e-3, INIT = cfg.init ?? 5, BATCH = 128;
  const NC = cfg.frames ?? 5, PER = cfg.per ?? 8, K = 32;   // cups, points per cup; Runge–Kutta steps for the stir of the network
  const PAUSE_AT = cfg.pauses ?? [600], PAUSES = new Set([...PAUSE_AT, STEPS]), LASTP = Math.max(0, ...PAUSE_AT);
  const FIRST = cfg.first ?? 1.2, RAMP = cfg.ramp ?? 0.85, RATE = cfg.rate ?? 45, HOLD = cfg.hold ?? 0.25, OUT0 = 0.9, OUTRUN = cfg.outcome ?? 4, OUT1 = 1.5;
  const sec = el.closest('section'), deck = el.closest('.reveal'), cards = [...(sec?.querySelectorAll('[data-train-step]') || [])];
  const MAN = sec?.querySelectorAll('.fragment[data-stage]').length || 0, N0 = Math.max(0, MAN - 4);   // presses of the arrow key that belong to this picture; training steps taken by hand
  const pps = 0.3 / P.vmax, cap = 0.42;   // the arrows: units of length (cup radii) per unit of speed, and the longest arrow
  const LK = ['milk', 'specks'], clamp = x => Math.max(0, Math.min(1, x));
  // m: how many of the fragments are shown; auto: running by itself; al: how much of the four layers of a batch is
  // there (the moments with their cups, the points, the network's outputs, the true velocities), and where that is going
  const st = { m: 0, auto: MAN === 0, paused: false, step: 0, ema: null, debt: 0, since: 0, view: 'train', mix: 0, et: 0, al: [0, 0, 0, 0], to: [0, 0, 0, 0], on: false };
  let net, opt, r, batch = [], frames = [], learned = null, sim = null;
  const input = (x, y, t) => { const a = [x, y]; for (let k = 1; k <= FREQS; k++) a.push(Math.sin(Math.PI * k * t), Math.cos(Math.PI * k * t)); return a; };
  const vnet = (t, x, y) => { const o = forward(net, input(x, y, t)); return [o[0], o[1]]; };   // copies the two numbers out of the layer's buffer
  const target = (x, y, t) => { const w = u(x, y, 1 - t, P); return [-w[0], -w[1]]; };   // the field that un-stirs, in the time of this picture
  // seconds that step k (counted from 0) is on screen before it is taken, once training runs by itself
  const dur = k => Math.max(FIRST * RAMP ** Math.max(0, k - N0), k < LASTP ? 1 / RATE : 0);

  // ---- the training view ----
  const MX = 16, TOPB = 48, AXY = H - 30, cellW = (W - 2 * MX) / NC;
  const sT = Math.min((AXY - 62 - TOPB) / (2 * WALL), cellW / (WALL + HANDLE + 0.12));
  const cups = Array.from({ length: NC }, (_, i) => { const cx = MX + i * cellW + cellW / 2 - (HANDLE - WALL) * sT / 2, cy = TOPB + WALL * sT + 4; return { s: sT, x0: MX + i * cellW, W: cellW, H, cx, cy, sx: x => cx + x * sT, sy: y => cy - y * sT }; });
  const X = t => MX + 6 + t * (W - 2 * MX - 12);   // where the time t is on the axis
  const bodyT = makeBody(cups[0], cfg, P, 1.0, kpx);
  const strip = h('canvas', { width: canvas.width, height: canvas.height }), gs = strip.getContext('2d'); gs.scale(kpx, kpx);   // the cups of the batch on screen

  // The batch of the next step: random points of the surface at random moments, with the known velocity at that moment
  // as the target. Its first NC·PER samples share NC moments, PER points each: those are the ones that are drawn.
  const point = t => { const rad = 0.98 * Math.sqrt(r()), th = TAU * r(), x = rad * Math.cos(th), y = rad * Math.sin(th); return [x, y, t]; };
  function newBatch() {
    const ts = Array.from({ length: NC }, () => r()).sort((a, b) => a - b), pts = [];
    for (const t of ts) for (let i = 0; i < PER; i++) pts.push(point(t));
    while (pts.length < BATCH) pts.push(point(r()));
    batch = pts.map(([x, y, t]) => ({ x, y, t, inp: input(x, y, t), tgt: target(x, y, t) }));
    batch.ts = ts;
  }
  // puts it on screen: the cups at its moments, and for the points in them the output of the network as it is now, before
  // the step. (While the steps are fast, not every batch gets there: one stays for HOLD seconds, so that it can be seen.)
  function show() {
    frames = batch.ts.map((t, i) => ({ t, v: cups[i], pts: batch.slice(i * PER, (i + 1) * PER).map(q => ({ ...q, net: vnet(q.t, q.x, q.y) })) }));
    gs.clearRect(0, 0, W, H);
    frames.forEach(({ t, v }) => { drawScene(gs, v); drawMilk(gs, v, bodyT, bodyT.at(1 - t, LK)); drawSpoon(gs, v, 1 - t, P); });   // the cup at the moment t of this picture: the stirring at time 1 − t
    st.since = 0;
  }
  function applyStep() {   // one step of training on the current batch
    if (st.step === Math.round(0.6 * STEPS)) opt.lr = 0.3 * LR; else if (st.step === Math.round(0.87 * STEPS)) opt.lr = 0.1 * LR;
    let i = 0;
    const L = regressStep(net, opt, null, () => { const q = batch[i++]; return [q.inp, q.tgt]; }, BATCH);
    st.ema = st.ema === null ? L : 0.95 * st.ema + 0.05 * L; st.step++;
  }
  function resetNet() {
    net = makeNet(SIZES, rng((cfg.seed ?? 5) * 7 + 1)); const last = net[net.length - 1]; for (let i = 0; i < last.W.length; i++) last.W[i] *= INIT;
    opt = { lr: LR, step: 0 }; r = rng((cfg.seed ?? 5) * 11 + 5); st.step = 0; st.ema = null; st.debt = 0; newBatch();
  }

  function glyph(gc, x, y, color, width) {   // a small arrow for the legend
    gc.strokeStyle = color; gc.lineWidth = width; gc.lineCap = 'round'; gc.beginPath(); gc.moveTo(x, y); gc.lineTo(x + 24, y); gc.moveTo(x + 24, y); gc.lineTo(x + 17, y - 4.5); gc.moveTo(x + 24, y); gc.lineTo(x + 17, y + 4.5); gc.stroke();
  }
  function drawTrain() {
    const a = st.al;
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    if (a[0] > 0) { g.globalAlpha = a[0]; g.drawImage(strip, 0, 0, W, H); g.globalAlpha = 1; }   // the cups at the moments of the batch
    g.strokeStyle = C.dim; g.lineWidth = 1.5; g.lineCap = 'butt'; g.beginPath(); g.moveTo(X(0), AXY); g.lineTo(X(1), AXY);   // the time axis
    for (const t of [0, 1]) { g.moveTo(X(t), AXY - 6); g.lineTo(X(t), AXY + 6); }
    g.stroke();
    g.font = '13px Inter, Arial'; g.fillStyle = C.dim; g.textAlign = 'left'; g.fillText('time t = 0', X(0), AXY + 22); g.textAlign = 'right'; g.fillText('t = 1', X(1), AXY + 22);
    if (a[0] > 0) {   // every moment: a mark on the axis, joined to its cup
      g.globalAlpha = a[0];
      for (const { t, v } of frames) {
        const lx = v.cx, ly = v.cy + WALL * v.s + 17;
        g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(lx, ly + 6); g.lineTo(X(t), AXY - 9); g.stroke();
        g.fillStyle = C.fg; g.fillRect(X(t) - 1.5, AXY - 9, 3, 18);
        g.font = '13px Inter, Arial'; g.textAlign = 'center'; g.fillText(`t = ${t.toFixed(2)}`, lx, ly);
      }
    }
    for (const { v, pts } of frames) for (const q of pts) {
      const vec = (vx, vy, color, width, alpha, halo) => { if (alpha <= 0) return; const L = Math.hypot(vx, vy) * pps, c = L > cap ? cap / L : 1; g.globalAlpha = alpha; arrow(g, v, [q.x, q.y], [q.x + vx * pps * c, q.y + vy * pps * c], color, width, 1, halo); };
      // the true velocity wide, the network's output narrow and on top of it: where the two agree, both can still be seen.
      // The network's arrow has a dark edge only until the true one is there.
      vec(q.tgt[0], q.tgt[1], C.accent, 4.2, a[3], true); vec(q.net[0], q.net[1], C.blue, 1.9, a[2], a[3] < 1);
      if (a[1] > 0) { g.globalAlpha = a[1]; g.fillStyle = C.fg; g.strokeStyle = C.bg; g.lineWidth = 1; g.beginPath(); g.arc(v.sx(q.x), v.sy(q.y), 2.8, 0, 7); g.fill(); g.stroke(); }
    }
    g.globalAlpha = 1;
    // the legend, and where training is
    const ly = 24; let lx = 16;
    g.fillStyle = C.fg; g.strokeStyle = C.bg; g.lineWidth = 1; g.beginPath(); g.arc(lx + 4, ly - 5, 3.2, 0, 7); g.fill(); g.stroke(); lx += 14;
    lx += richLine(g, lx, ly, 14, [['a sampled point (t, x)']], { align: 'left', color: C.dim }) + 26;
    glyph(g, lx, ly - 5, C.blue, 1.9); lx += 32;
    lx += richLine(g, lx, ly, 14, [['network output v'], ['θ', { sub: true }], ['(t, x)']], { align: 'left', color: C.dim }) + 26;
    glyph(g, lx, ly - 5, C.accent, 4.2); lx += 32;
    richLine(g, lx, ly, 14, [['true velocity u'], ['t', { sub: true }], ['(x)']], { align: 'left', color: C.dim });
    if (cfg.frozen) return;
    g.textAlign = 'right'; g.font = '13px Inter, Arial'; g.fillStyle = C.dim;
    g.fillText(`training step ${Math.min(st.step + 1, STEPS)} of ${STEPS}${st.ema === null ? '' : ` · loss ${st.ema < 0.01 ? st.ema.toFixed(4) : st.ema.toFixed(2)}`}`, W - 14, ly);
    g.globalAlpha = 1;
  }

  // ---- the outcome view ----
  const vL = makeView(PW, H, 0, CAP), vR = makeView(PW, H, PW + GAP, CAP), bodyE = makeBody(vL, cfg, P, 1.0, kpx);
  const start = bodyE.at(1, LK);   // where the flow starts: the stirred cup
  const out = h('canvas', { width: canvas.width, height: canvas.height }), go = out.getContext('2d'); go.scale(kpx, kpx);
  // The flow of the network as it is now: every particle followed with Runge–Kutta, a few milliseconds per frame.
  // (A network that has hardly been trained may carry particles out of the cup: they are drawn at its wall.)
  const inCup = ([x, y]) => { const rad = Math.hypot(x, y); return rad > RIM ? [x * RIM / rad, y * RIM / rad] : [x, y]; };
  function simulate(ms) {
    const t0 = performance.now();
    for (; sim.k < LK.length; sim.k++, sim.i = 0) {
      const src = start[LK[sim.k]], dst = learned[LK[sim.k]];
      for (; sim.i < src.length; sim.i++) { if (sim.i % 8 === 0 && performance.now() - t0 > ms) return false; dst[sim.i] = rk4Path(vnet, src[sim.i][0], src[sim.i][1], K).map(inCup); }
    }
    return true;
  }
  const learnedAt = tau => { const f = Math.min(K - 1e-9, tau * K), i = Math.floor(f), s = f - i;
    return Object.fromEntries(LK.map(k => [k, learned[k].map(q => [q[i][0] + s * (q[i + 1][0] - q[i][0]), q[i][1] + s * (q[i + 1][1] - q[i][1])])])); };
  function drawOutcome() {
    const tau = clamp((st.et - OUT0) / OUTRUN);
    go.fillStyle = C.bg2; go.fillRect(0, 0, W, H); go.fillStyle = C.bg3; go.fillRect(PW, 0, GAP, H);
    clip(go, vL, () => { drawScene(go, vL); drawMilk(go, vL, bodyE, bodyE.at(1 - tau, LK)); drawSpoon(go, vL, 1 - tau, P); });
    clip(go, vR, () => { drawScene(go, vR); drawMilk(go, vR, bodyE, sim.done ? learnedAt(tau) : start); });
    go.textAlign = 'left'; go.font = 'bold 15px Inter, Arial'; go.fillStyle = C.fg;
    go.fillText('the true flow', 14, 24); go.fillText(`the flow of the network after ${st.step} training step${st.step === 1 ? '' : 's'}`, PW + GAP + 14, 24);
    go.font = '13px Inter, Arial'; go.fillStyle = C.dim;
    go.fillText(`t = ${tau.toFixed(2)}`, 14, 43);
    go.textAlign = 'right'; go.fillText(st.step >= STEPS ? 'training is finished' : 'training is paused', W - 14, 24);
  }
  function toOutcome() { learned = Object.fromEntries(LK.map(k => [k, []])); sim = { k: 0, i: 0, done: false }; st.view = 'outcome'; st.et = 0; st.debt = 0; }

  // ---- the stages in the hands of the speaker ----
  // puts the picture in the state after m presses, from scratch (the batches are the same every time: the same seed)
  function rebuild(m) {
    resetNet();
    for (let i = 0; i < Math.min(m, MAN) - 4; i++) { applyStep(); if (i < N0 - 1 || m < MAN) newBatch(); }
    show();
  }
  const layers = m => (m <= 0 ? [0, 0, 0, 0] : m >= 4 ? [1, 1, 1, 1] : [1, m >= 2 ? 1 : 0, m >= 3 ? 1 : 0, 0]);
  function setStage(m, animate) {
    const prev = st.m, next = animate && m === prev + 1;
    st.m = m; st.auto = MAN === 0 || m >= MAN; st.paused = false; st.view = 'train'; st.to = layers(m);
    if (next && m <= 4) { /* the same batch, one more layer */ }
    else if (next && m < MAN) { applyStep(); newBatch(); show(); st.al = [0, 0, 0, 0]; }   // the step is taken; the next batch comes in
    else if (next && m === MAN) { applyStep(); }                                           // the last step by hand; the outcome follows
    else { rebuild(m); st.al = [...st.to]; st.mix = 0; }
    if (st.auto) { if (MAN === 0) { st.to = [1, 1, 1, 1]; st.al = [1, 1, 1, 1]; } else toOutcome(); }
    sync();
  }
  const fromDom = () => sec?.querySelectorAll('.fragment[data-stage].visible').length || 0;

  function draw() {
    if (st.mix < 1) drawTrain();
    if (st.mix > 0) { drawOutcome(); g.globalAlpha = st.mix; g.drawImage(out, 0, 0, W, H); g.globalAlpha = 1; }
    // which of the four ingredients the picture is showing: one of them, all of them, or (in the outcome view) none
    const one = !st.auto && st.m >= 1 && st.m <= 4 ? st.m - 1 : -1, all = cfg.frozen || (st.mix <= 0.5 && (st.auto || st.m === 0 || st.m > 4));
    cards.forEach(c => c.classList.toggle('active', all || +c.dataset.trainStep === one));
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    for (let i = 0; i < 4; i++) st.al[i] = st.to[i] > st.al[i] ? Math.min(st.to[i], st.al[i] + dt / 0.35) : Math.max(st.to[i], st.al[i] - dt / 0.2);   // the layers fade in and out
    if (st.auto && !st.paused) {
      if (st.view === 'train') {
        st.debt += dt; st.since += dt;
        const t0 = performance.now();
        while (st.step < STEPS && st.debt >= dur(st.step)) {
          st.debt -= dur(st.step); applyStep();
          if (PAUSES.has(st.step)) { toOutcome(); break; }   // time to look at what has been learned
          newBatch(); if (dur(st.step) >= HOLD || st.since >= HOLD) show();
          if (performance.now() - t0 > 15) { st.debt = Math.min(st.debt, dur(st.step)); break; }   // most of a frame goes to training, not more
        }
      } else if (!sim.done) sim.done = simulate(10);   // the flow starts when the network's has been worked out
      else {
        st.et += dt;
        if (st.et > OUT0 + OUTRUN + OUT1) { if (st.step < STEPS) { st.view = 'train'; newBatch(); show(); st.al = [1, 1, 1, 1]; st.to = [1, 1, 1, 1]; } else st.et = 0; }
      }
    }
    const to = st.view === 'outcome' ? 1 : 0; st.mix = to > st.mix ? Math.min(to, st.mix + dt / 0.35) : Math.max(to, st.mix - dt / 0.35);   // one view fades into the other
    sync(); draw(); raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  // by hand, once the picture runs by itself: stop and go on; look at the outcome right away; start the part that runs by itself again
  const pauseBtn = h('button', { style: 'min-width:6.5em', onclick: () => { st.paused = !st.paused; sync(); } }, '⏸ pause');
  const outBtn = h('button', { onclick: () => { if (st.auto && st.view === 'train') toOutcome(); } }, 'show the outcome now');
  const againBtn = h('button', { onclick: () => { setStage(MAN, false); } }, '↻ train again');
  function sync() { pauseBtn.textContent = st.paused ? '▶ go on' : '⏸ pause'; for (const b of [pauseBtn, againBtn]) b.disabled = !st.auto; outBtn.disabled = !st.auto || st.view !== 'train'; }
  el.style.width = W + 'px';
  if (cfg.frozen) { el.append(canvas); rebuild(4); st.al = [1, 1, 1, 1]; draw(); return; }   // a still: the first training step, with everything shown
  el.append(canvas, h('div', { class: 'wctl interactive-only', style: 'justify-content:center' }, pauseBtn, outBtn, againBtn));
  if (isPrint()) {   // the PDF shows a training step early on, when the network's outputs still differ from the targets
    resetNet(); for (let n = cfg.print_steps ?? 12; n > 0; n--) { applyStep(); newBatch(); }
    show(); st.al = [1, 1, 1, 1]; st.m = 5; drawTrain(); return;
  }
  setStage(fromDom(), false); draw();
  for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys
    deck?.addEventListener(type, ev => { if (canvas.isConnected && ev.fragment?.dataset.stage && sec?.contains(ev.fragment)) setStage(fromDom(), true); });
  onSlide(el, canvas, () => { setStage(fromDom(), false); run(); }, () => { st.on = false; });
}
