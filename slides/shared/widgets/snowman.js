// A melting snowman, moved by one velocity field u_t(x, y) with a closed-form flow (snowlib.js). The snowman is a body
// of many particles, as in particle methods for deformable simulation (the material point method, for example): the
// material is the sum of its particles, and every particle is moved by the same field. The particles are drawn as
// small translucent discs, so where the material is compressed the picture gets denser, and where it is stretched,
// thinner.
// mode 'melt':   the melt itself, t from 0 to 1 in a loop.
// mode 'flow':   the melt as a continuous flow: the flow lines of the field, there from the start, coloured by speed
//                and with a brightness that runs along them, and the snowman carried along by the flow.
// mode 'points': numerical integration of many points at once. All particles take the same explicit Euler steps; for
//                some of them the step is drawn: the current position, the arrow u, the advance by Δt. The first steps
//                are shown stage by stage, then the steps speed up until the snowman has melted. Elements with
//                data-integration-step="0|1|2" on the same slide are highlighted along with the stages. Several such
//                views on one slide can take their steps together (sync), each with its own time step Δt = 1/n; with
//                `options` the time step of a view can be chosen, with `exact` it shows the outline of the exact melt.
// mode 'unmelt': the reverse process as N residual blocks x ← x + δ·u_k(x). Block k is the exact reverse flow over one
//                time slice, so inside a block every particle moves along a straight segment; the network lights up
//                block by block. In a second stage the residuals are drawn as arrows.
// mode 'learn':  the velocity field is known. Left: the target field and its melt. Right: a small MLP v_θ(t, x) trained
//                right here by least squares on random points (t, x): its arrows, and the melt it produces (dashed: the
//                outline of the exact one).
// The field depends on time (downwards first, sideways later) and moves everything, the air too: snowflakes fall
// around the snowman and follow the same field in every mode.
// config: { mode, width, height, a, c, l (the field, see snowlib.js), flakes (how many snowflakes; 0: none), xr (the half-width that the view has to show, in
//           the units of the snowman; 4.4 by default, the reach of the puddle of the default field), controls: 'row' |
//           'overlay' (melt), t: 0, print_t, loop: true, particles (number of particles; by default chosen from the
//           size of the picture), grid (spacing of the points that are followed one by one),
//           n: 24, slow: 3 (points: Euler steps, and how many of them are shown stage by stage), labels: true (points:
//           false leaves a one-line readout, for a slide that names the stages itself), trails: false (points: keep
//           the steps already taken), sync: false, options (e.g. [2, 4, 8, 16]: the values of n to choose from),
//           exact: false, controls: true (false: no buttons), print_phase: 0.45 (points), blocks: 6 (unmelt),
//           sizes: [3, 64, 64, 2], steps: 2500, lr: 5e-3, seed: 5, slow: 30, rate: 6 (the first `slow` training steps at
//           `rate` steps per second), print_steps (learn) }
import { LIGHT } from '../theme.js';
import { C, h, isPrint, loopPlayer, speedColor } from './util.js';
import { rng, makeNet, forward, regressStep } from './flowlib.js';
import { DEFAULTS, TOP, AREA, FACE, u, spread, flow, eulerStep, rk4Path, outline, gridPoints, particles, noseParticles, flakes, slices } from './snowlib.js';
import { drawChain, chainWidth, layerColor, richLine, subscript } from './reschain.js';

const XR = 4.4, HEAD = 0.3;   // half-width of the view (the puddle reaches about 4 on each side), room above the head
// rgb(…) values: the light theme leaves these alone (they are not theme colours), so the tints are chosen here
const SNOW = LIGHT ? '72,118,184' : '240,245,252', CARROT = LIGHT ? '214,96,20' : '255,138,61', COAL = LIGHT ? 'rgb(20,22,28)' : 'rgb(34,37,44)';
const TICK = '#4a505c';
const KEYS = ['body', 'coal', 'nose', 'pts', 'flakes'];
const OUT = outline();
const mapShape = (S, f) => Object.fromEntries(KEYS.map(k => [k, S[k].map(([x, y]) => f(x, y))]));
const mix = (A, B, s) => Object.fromEntries(KEYS.map(k => [k, A[k].map(([x, y], i) => [x + s * (B[k][i][0] - x), y + s * (B[k][i][1] - y)])]));
const ease = s => s * s * (3 - 2 * s);

// one scale for both axes; the table near the bottom of the panel [x0, x0 + W] × [0, H], `top` pixels kept free above.
// xr: the half-width that has to fit; v.xr is the half-width that is shown (more, when the height limits the scale)
function makeView(W, H, x0 = 0, top = 0, xr = XR) {
  const s = Math.min((H - top - 30) / (TOP + HEAD), W / (2 * xr)), yT = H - 16;
  return { s, x0, W, H, yT, xr: W / (2 * s), sx: x => x0 + W / 2 + x * s, sy: y => yT - y * s };
}
// the snowman in its starting position: the particles of the body (enough of them to cover it at this scale), the
// coal (eyes and buttons), the carrot, a few points that are followed individually (mode 'points'), and the
// snowflakes in the air around it (above: also those that are still above the picture and fall into it later)
function makeBody(v, cfg, P, cover = 1.7, k = 1, above = true) {   // k: device pixels per CSS pixel of the canvas
  const pr = Math.max(1.5, Math.min(3.2, 0.03 * v.s)), n = cfg.particles || Math.max(300, Math.min(3200, Math.round(cover * AREA * v.s * v.s / (Math.PI * pr * pr))));
  const dot = (rgb, r, alpha) => {   // a soft disc; drawn many times, the discs add up
    const R = Math.ceil(r * 1.5) + 1, c = document.createElement('canvas'); c.width = c.height = Math.round(2 * R * k);
    const gs = c.getContext('2d'); gs.scale(k, k);
    const grad = gs.createRadialGradient(R, R, 0, R, R, r * 1.5);
    grad.addColorStop(0, `rgba(${rgb},${alpha})`); grad.addColorStop(0.6, `rgba(${rgb},${alpha})`); grad.addColorStop(1, `rgba(${rgb},0)`);
    gs.fillStyle = grad; gs.fillRect(0, 0, 2 * R, 2 * R); return { c, R };
  };
  const nf = cfg.flakes ?? Math.round(v.W * v.H / 850);   // about one flake per 850 px² of the picture
  return { ref: { body: particles(n, rng(cfg.seed_body || 11)), coal: [...FACE.eyes, ...FACE.buttons], nose: noseParticles(), pts: gridPoints(cfg.grid ?? (v.s < 80 ? 0.5 : 0.34)),
      flakes: nf ? flakes(nf, rng(cfg.seed_flakes || 23), v.xr, TOP + HEAD, P, above) : [] },
    snow: dot(SNOW, pr, LIGHT ? 0.62 : 0.7), carrot: dot(CARROT, Math.max(1.5, 0.028 * v.s), 0.95), coalR: Math.max(2, 0.055 * v.s), flake: dot(SNOW, Math.max(1.1, 0.02 * v.s), LIGHT ? 0.75 : 0.85) };
}
function drawScene(g, v) {
  g.fillStyle = C.bg2; g.fillRect(v.x0, 0, v.W, v.H);
  g.strokeStyle = '#5a606c'; g.lineWidth = 2; g.beginPath(); g.moveTo(v.x0, v.yT); g.lineTo(v.x0 + v.W, v.yT); g.stroke();   // the table
}
function drawSnow(g, v, body, S) {
  const sr = body.snow.R, cr = body.carrot.R, fr = body.flake.R;
  for (const [x, y] of S.flakes || []) if (y < TOP + HEAD + 0.4 && Math.abs(x) < v.xr + 0.2) g.drawImage(body.flake.c, v.sx(x) - fr, v.sy(y) - fr, 2 * fr, 2 * fr);   // the snow in the air, behind the snowman
  for (const [x, y] of S.body) g.drawImage(body.snow.c, v.sx(x) - sr, v.sy(y) - sr, 2 * sr, 2 * sr);
  for (const [x, y] of S.nose) g.drawImage(body.carrot.c, v.sx(x) - cr, v.sy(y) - cr, 2 * cr, 2 * cr);
  g.fillStyle = COAL; for (const [x, y] of S.coal) { g.beginPath(); g.arc(v.sx(x), v.sy(y), body.coalR, 0, 7); g.fill(); }
}
function drawOutline(g, v, f, color) {   // the image of the snowman's outline under the map f, dashed
  g.beginPath(); OUT.forEach(([x, y], i) => { const [X, Y] = f(x, y); i ? g.lineTo(v.sx(X), v.sy(Y)) : g.moveTo(v.sx(X), v.sy(Y)); }); g.closePath();
  g.setLineDash([6, 5]); g.strokeStyle = color; g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);
}
// the field as short ticks on a grid (a dot marks the head), lengths clipped to the grid spacing
function drawField(g, v, f, color, vmax) {
  const ny = 6, dy = (TOP + HEAD) / ny, nx = 2 * Math.round(v.xr / dy - 0.5) + 1, dx = 2 * v.xr / nx;   // cells about square; an odd number of columns, so that one is on the axis
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = -v.xr + (i + 0.5) * dx, y = (j + 0.35) * dy, [ux, uy] = f(x, y), L = Math.hypot(ux, uy);
    if (!(L > 1e-9)) continue;
    const len = 0.8 * Math.min(dx, dy) * Math.min(1, L / vmax), x2 = x + ux / L * len, y2 = y + uy / L * len;
    g.strokeStyle = color; g.lineWidth = 1.2; g.beginPath(); g.moveTo(v.sx(x), v.sy(y)); g.lineTo(v.sx(x2), v.sy(y2)); g.stroke();
    g.fillStyle = color; g.beginPath(); g.arc(v.sx(x2), v.sy(y2), 1.8, 0, 7); g.fill();
  }
}
// The speed that gets the longest tick: the sinking speed at the top of the picture, or the sideways speed half way
// out along the table when the spreading is well under way, whichever is larger. The few places that are faster than
// that (the far ends of the table at the very end) get a tick of the same, longest length.
const topSpeed = (v, P) => Math.max(Math.hypot(...u(v.xr / 2, 0, 0.75, P)), Math.hypot(...u(0, TOP + HEAD, 0, P)));
// the points that are followed one by one, and a line of text in the corner of a small picture
const dotR = v => (v.s < 80 ? 3.2 : 4);
function drawDots(g, v, pts, color) {
  g.fillStyle = color; g.strokeStyle = C.bg; g.lineWidth = 1.5;
  for (const [x, y] of pts) { g.beginPath(); g.arc(v.sx(x), v.sy(y), dotR(v), 0, 7); g.fill(); g.stroke(); }
}
const note = (g, text, x, y, strong = false) => { g.textAlign = 'left'; g.font = `${strong ? 'bold ' : ''}13px Inter, Arial`; g.fillStyle = strong ? C.fg : C.dim; g.fillText(text, x, y); };
const clip = (g, v, fn) => { g.save(); g.beginPath(); g.rect(v.x0, 0, v.W, v.H); g.clip(); fn(); g.restore(); };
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
  const P = { a: cfg.a ?? DEFAULTS.a, c: cfg.c ?? DEFAULTS.c, l: cfg.l ?? DEFAULTS.l };
  el.classList.add('widget');
  if (cfg.mode === 'flow') return mountFlow(el, cfg, P);
  if (cfg.mode === 'points') return mountPoints(el, cfg, P);
  if (cfg.mode === 'unmelt') return mountUnmelt(el, cfg, P);
  if (cfg.mode === 'learn') return mountLearn(el, cfg, P);
  return mountMelt(el, cfg, P);
}

// ---- the melt, t ∈ [0, 1] ----
function mountMelt(el, cfg, P) {
  const W = cfg.width || 534, H = cfg.height || 190, OVER = cfg.controls === 'overlay';
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const st = { t: cfg.t ?? 0 };
  const draw = () => { drawScene(g, v); drawSnow(g, v, body, mapShape(body.ref, (x, y) => flow(x, y, st.t, P))); readout.textContent = `t = ${st.t.toFixed(2)}`; };
  const loop = loopPlayer({ dur: 4500, alive: () => canvas.isConnected, step: t => { st.t = t; slider.value = t; draw(); } });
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

// ---- the melt as a continuous flow ----
// The field is drawn as its flow lines, there from the start: whole lines, coloured by the speed (blue: slow, red:
// fast), with a brightness that runs down each line as fast as the material sinks. The field changes with time, and
// the lines shown are those of the field as it is right now: straight down at first, bent sideways near the table
// later. At a fixed time they are the level sets of ψ(x, y) = x·(y / (y + l))^(a(t)/c); one line every `gap` units of ψ.
function mountFlow(el, cfg, P) {
  const W = cfg.width || 400, H = cfg.height || 300, GAP = cfg.gap ?? 0.3, DT = 0.035, WAVE = 0.3, SPACE = 78, AH = 6.5, DUR = cfg.dur ?? 5000, HOLD0 = 1000, HOLD = 1600;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H, 0, 0, cfg.xr), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const r = rng(cfg.seed ?? 3), y0 = TOP + HEAD + 0.4, vmax = topSpeed(v, P), lines = [], ys = [];
  for (let y = y0; y > 0.02; y *= Math.exp(-P.c * DT)) ys.push(y);   // the heights of the points of a line: DT of sinking apart
  for (let psi = 0; psi < v.xr + 0.2; psi += GAP) for (const sgn of psi ? [-1, 1] : [1]) lines.push({ psi: sgn * psi, phase: r() });
  const st = { clock: 0, ph: 0, playing: false };   // clock: the time of the flow, which never stops (1 = one melt); ph: ms into the cycle wait, melt, wait
  const meltT = () => Math.max(0, Math.min(1, (st.ph - HOLD0) / DUR));
  function drawLines(t) {
    const e = spread(t, P) / P.c, heads = [];
    g.lineWidth = 1.6; g.lineCap = 'butt';
    for (const { psi, phase } of lines) {
      let px = 0, py = 0, len = 0, next = (0.25 + 0.75 * phase) * SPACE;
      for (let i = 0; i < ys.length; i++) {
        const y = ys[i], x = psi * Math.pow((y + P.l) / y, e), X = v.sx(x), Y = v.sy(y);
        if (i) {
          const w = 0.5 + 0.5 * Math.cos(2 * Math.PI * ((i * DT - st.clock) / WAVE + phase)), col = speedColor(Math.hypot(...u(x, y, t, P)) / vmax);   // a wave that travels down the line with the flow
          g.globalAlpha = 0.3 + 0.7 * w * w; g.strokeStyle = col;
          g.beginPath(); g.moveTo(px, py); g.lineTo(X, Y); g.stroke();
          len += Math.hypot(X - px, Y - py);
          if (len >= next) { next += SPACE; heads.push([X, Y, Math.atan2(Y - py, X - px), col]); }   // a small arrowhead every SPACE pixels, starting at a different place on every line
        }
        px = X; py = Y;
        if (Math.abs(x) > v.xr + 0.3) break;
      }
    }
    g.globalAlpha = 0.95;
    for (const [x, y, a, c] of heads) {   // the field has a direction
      g.fillStyle = c; g.beginPath(); g.moveTo(x + 0.45 * AH * Math.cos(a), y + 0.45 * AH * Math.sin(a));
      for (const sgn of [-1, 1]) g.lineTo(x - 0.55 * AH * Math.cos(a) + sgn * 0.5 * AH * Math.sin(a), y - 0.55 * AH * Math.sin(a) - sgn * 0.5 * AH * Math.cos(a));
      g.closePath(); g.fill();
    }
    g.globalAlpha = 1;
  }
  function draw() {
    const t = meltT(), S = mapShape(body.ref, (x, y) => flow(x, y, t, P));
    drawScene(g, v); drawLines(t); drawSnow(g, v, body, S); drawDots(g, v, S.pts, C.blue);   // the snowman in front of the lines
    g.fillStyle = C.bg2; g.globalAlpha = 0.88; g.fillRect(6, 8, 62, 19); g.globalAlpha = 1;   // the readout stays legible over the lines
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

// ---- many points, the same Euler steps ----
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
    if (c.k < c.steps()) { if (c.staged(c.k) && c.phase < 0.3) c.phase = 0.3; else if (c.staged(c.k) && c.phase < 0.6) c.phase = 0.9; else { c.k++; c.phase = 0; } }
    c.draw();
  };
  if (shared && sec) CLOCKS.set(sec, c);
  return c;
}
function mountPoints(el, cfg, P) {
  const W = cfg.width || 1000, H = cfg.height || 430, OPTS = cfg.options;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W, H, 0, 0, cfg.xr), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  const clock = stepClock(el.closest('section'), cfg.sync && !isPrint(), cfg), vmax = topSpeed(v, P);
  const STAGES = ['1 · the current position of every particle', '2 · the arrow u at every particle (drawn for a few)', '3 · every particle advances by Δt along its arrow'];
  let N, conf;   // the number of steps, and the snowman after 0, 1, …, N Euler steps of size 1/N
  function setN(n) {
    N = n; conf = [body.ref];
    for (let k = 0; k < N; k++) conf.push(mapShape(conf[k], (x, y) => eulerStep(x, y, k / N, 1 / N, P)));   // step k is taken with the field as it is at time k/N
    btns.forEach((b, i) => b.classList.toggle('active', OPTS[i] === N));
  }
  function draw() {
    const { over, k, sg, stage, frac } = clock.at(N), A = conf[k], B = conf[k + 1], cur = mix(A, B, frac);
    drawScene(g, v);
    drawField(g, v, (x, y) => u(x, y, (over ? N : k) / N, P), TICK, vmax);   // the field at the time of this step
    drawSnow(g, v, body, cur);
    if (cfg.trails) {   // the steps taken so far
      g.strokeStyle = C.blue; g.lineWidth = 1.2; g.globalAlpha = 0.5;
      A.pts.forEach((_, i) => { g.beginPath(); for (let j = 0; j <= k; j++) { const [x, y] = conf[j].pts[i]; j ? g.lineTo(v.sx(x), v.sy(y)) : g.moveTo(v.sx(x), v.sy(y)); } if (over) g.lineTo(v.sx(B.pts[i][0]), v.sy(B.pts[i][1])); g.stroke(); });
      g.globalAlpha = 1;
    }
    A.pts.forEach((p, i) => {   // the particles whose step is drawn
      const q = B.pts[i], c = cur.pts[i], x0 = v.sx(p[0]), y0 = v.sy(p[1]), x1 = v.sx(q[0]), y1 = v.sy(q[1]);
      if (stage >= 1 && !over) {   // the arrow of this step: from the particle to where the step takes it
        const a = Math.atan2(y1 - y0, x1 - x0), L = Math.hypot(x1 - x0, y1 - y0), hd = Math.min(7, 0.5 * L);
        g.strokeStyle = C.blue; g.lineWidth = 2; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
        for (const sgn of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(a + sgn * 0.5), y1 - hd * Math.sin(a + sgn * 0.5)); }
        g.stroke();
      }
      if (stage === 2 && sg) { g.strokeStyle = C.accent; g.lineWidth = 3; g.beginPath(); g.moveTo(x0, y0); g.lineTo(v.sx(c[0]), v.sy(c[1])); g.stroke(); }
      g.fillStyle = stage === 2 && sg ? C.accent : C.blue; g.strokeStyle = C.bg; g.lineWidth = 1.5;
      g.beginPath(); g.arc(v.sx(c[0]), v.sy(c[1]), dotR(v), 0, 7); g.fill(); g.stroke();
    });
    if (cfg.exact) drawOutline(g, v, (x, y) => flow(x, y, over ? 1 : (k + frac) / N, P), C.accent);   // the exact melt at the time this view has reached
    if (cfg.labels === false) {
      note(g, `Δt = 1/${N} · ${over ? `${N} steps` : `step ${k + 1} of ${N}`}`, 12, 21, !!OPTS);
      if (cfg.exact) note(g, 'dashed: the exact melt', 12, 38);
    } else {
      g.textAlign = 'left'; g.font = 'bold 16px Inter, Arial'; g.fillStyle = C.fg;
      g.fillText(over ? `${N} Euler steps: the snowman has melted` : `Euler step ${k + 1} of ${N}`, 14, 26);
      g.font = '14px Inter, Arial'; g.fillStyle = C.dim;
      g.fillText(over || !sg ? `Δt = 1/${N} · ${body.ref.body.length} particles, every one takes the same step` : STAGES[stage], 14, 48);
    }
    playBtn.textContent = clock.playing ? '⏸ pause' : '▶ play';
  }
  const view = { canvas, draw, n: () => N, on: false };
  const playBtn = h('button', { style: 'width:5.4em', onclick: () => (clock.playing ? clock.pause() : clock.play()) }, '▶ play');
  // a view with a choice of time steps has that choice as its controls; the others run the time line
  const btns = (OPTS || []).map(n => h('button', { onclick: () => { setN(n); clock.reset(); clock.play(); } }, `1/${n}`));
  const ctl = OPTS ? [h('label', {}, 'Δt'), ...btns] : [playBtn, h('button', { onclick: clock.next }, 'next stage'), h('button', { onclick: () => { clock.pause(); clock.reset(); clock.draw(); } }, 'reset')];
  el.style.width = W + 'px';
  el.append(canvas); if (cfg.controls !== false) el.append(h('div', { class: 'wctl interactive-only', style: 'justify-content:center' }, ...ctl));
  setN(cfg.n || 24); clock.views.add(view);
  if (isPrint()) { clock.k = Math.min(N - 1, Math.round((cfg.print_t ?? 0.3) * N)); clock.phase = cfg.print_phase ?? 0.45; clock.draw(); return; }
  clock.draw();
  onSlide(el, canvas, () => { view.on = true; clock.reset(); clock.play(); }, () => { view.on = false; if ([...clock.views].some(w => w.on)) clock.draw(); else clock.pause(); });
}

// ---- the reverse process as N residual blocks ----
// Stage 0: the blocks light up one after the other and the puddle becomes the snowman. Stage 1 (a fragment
// <span class="fragment" data-stage="1"> on the slide, or arrows: true): the same, with the residuals drawn. Before a
// block moves the particles, its residual δ·u_k(x) is drawn for a few of them as an arrow in the colour of the block,
// from where the particle is to where the block takes it; the particles move along the arrows, and the arrows go.
// A corner of the picture shows one such step enlarged and labelled: the point x_{k−1}, the arrow δ·u_k(x_{k−1}), and
// the point x_k it leads to, with a dot that moves along the arrow together with the particles.
function mountUnmelt(el, cfg, P) {
  const W = cfg.width || 1000, H = cfg.height || 520, N = Math.max(2, Math.min(12, cfg.blocks || 8));
  const CW = chainWidth(W), GAP = 14;   // the network on the left, as in resflow.js, the snowman on the right
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = makeView(W - CW - GAP, H, CW + GAP, 0), body = makeBody(v, cfg, P, 1.7, canvas.width / W);
  // the shapes between the blocks: the puddle, then one more slice of the reverse flow each time, down to the snowman
  const B = [mapShape(body.ref, (x, y) => flow(x, y, 1, P))];
  let tm = 1;
  for (const d of slices(N, P)) { tm = Math.max(0, tm - d); const T = tm; B.push(mapShape(body.ref, (x, y) => flow(x, y, T, P))); }
  const T0 = 900, RUN = 900, REST = 250, SHOW = 700;   // ms: the puddle, then per block (the arrows,) a run and a short rest
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const fromDom = () => cfg.arrows ?? [...(sec?.querySelectorAll('.fragment[data-stage]') || [])].some(f => isPrint() || f.classList.contains('visible'));
  const st = { f: cfg.t ?? 0, arrows: fromDom() };   // f: fraction of the timeline
  const times = () => { const lead = st.arrows ? SHOW : 0; return { lead, seg: lead + RUN + REST, total: T0 + N * (lead + RUN + REST) }; };
  function arrow(p, q, color, alpha, grow = 1) {
    const x0 = v.sx(p[0]), y0 = v.sy(p[1]), x1 = x0 + grow * (v.sx(q[0]) - x0), y1 = y0 + grow * (v.sy(q[1]) - y0), L = Math.hypot(x1 - x0, y1 - y0);
    if (L < 1.5) return;
    const a = Math.atan2(y1 - y0, x1 - x0), hd = Math.min(7, 0.5 * L);
    g.lineCap = 'round'; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
    for (const sgn of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(a + sgn * 0.5), y1 - hd * Math.sin(a + sgn * 0.5)); }
    g.globalAlpha = 0.55 * alpha; g.strokeStyle = C.bg; g.lineWidth = 4.5; g.stroke();   // a dark edge: the light colours have to show on the snow too
    g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = 2; g.stroke(); g.globalAlpha = 1;
  }
  function draw() {
    const { lead, seg, total } = times(), q = st.f * total - T0;
    let j = 0, s = 0, grow = 0;
    if (q > 0) { j = Math.min(N - 1, Math.floor(q / seg)); const tq = q - j * seg; grow = lead ? Math.min(1, tq / (0.75 * lead)) : 1; s = Math.max(0, Math.min(1, (tq - lead) / RUN)); }
    const active = q > 0 && s < 1 ? j : -1, done = q <= 0 ? 0 : s >= 1 ? j + 1 : j, cur = mix(B[j], B[j + 1], ease(s));
    g.fillStyle = C.bg2; g.fillRect(0, 0, CW, H); g.fillStyle = C.bg3; g.fillRect(CW, 0, GAP, H);
    drawChain(g, 8, 10, CW - 16, H - 20, N, { active, done });
    clip(g, v, () => {
      drawScene(g, v); drawSnow(g, v, body, cur);
      const col = layerColor(j, N), moving = q > 0 && s < 1;
      if (st.arrows && moving) B[j].pts.forEach((p, n) => arrow(p, B[j + 1].pts[n], col, 1, grow));   // the residuals of this block, until the particles have followed them
      // a few particles are marked in both stages; they take the colour of the block that moved them last
      const mover = q > 0 ? (s > 0 ? j : j - 1) : -1;
      drawDots(g, v, cur.pts, mover >= 0 ? layerColor(mover, N) : C.dim);
      if (!st.arrows || q <= 0) return;
      // one step, enlarged: x_{k−1}, the arrow δ·u_k(x_{k−1}), x_k
      const k = j + 1, ax = v.x0 + 50, bx = ax + 190, ay = 74, e = ease(s), fs = 19;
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
  const setBtn = () => { btn.textContent = loop?.playing ? '⏸' : '▶'; };
  const restart = () => {   // the timeline has another length with the arrows: a new player
    loop?.stop(); st.f = 0; draw();
    loop = loopPlayer({ dur: times().total, hold: 2000, hold0: 300, alive: () => canvas.isConnected, step: t => { st.f = t; draw(); } });
    if (cfg.loop !== false) loop.start(0);
    setBtn();
  };
  const btn = h('button', { style: 'min-width:2.4em; position:absolute; top:8px; right:8px; opacity:0.85', onclick: () => { if (loop?.playing) loop.stop(); else { loop ??= loopPlayer({ dur: times().total, hold: 2000, hold0: 300, alive: () => canvas.isConnected, step: t => { st.f = t; draw(); } }); loop.start(st.f >= 1 ? 0 : st.f); } setBtn(); } }, '▶');
  el.style.position = 'relative'; el.style.width = W + 'px';
  el.append(canvas, h('span', { class: 'interactive-only' }, btn));
  if (isPrint()) { st.f = cfg.print_t ?? 0.55; draw(); return; }
  draw();
  let on = false;
  for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys switch the residuals on and off
    deck?.addEventListener(type, ev => { if (!canvas.isConnected || !ev.fragment?.dataset.stage || !sec?.contains(ev.fragment)) return; st.arrows = fromDom(); if (on) restart(); else draw(); });
  onSlide(el, canvas, () => { on = true; st.arrows = fromDom(); restart(); }, () => { on = false; if (loop?.playing) { loop.stop(); setBtn(); } });
}

// ---- the field is known: regress a network on it ----
async function mountLearn(el, cfg, P) {
  const W = cfg.width || 1200, H = cfg.height || 350, GAP = 16, PW = (W - GAP) / 2, CAP = 48;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  const vL = makeView(PW, H, 0, CAP), vR = makeView(PW, H, PW + GAP, CAP), body = makeBody(vL, cfg, P, 1.0, canvas.width / W, false);   // fewer particles: the learned melt is integrated again and again; only the flakes that start inside the picture, where the network is trained
  const SIZES = cfg.sizes || [3, 64, 64, 2], STEPS = cfg.steps ?? 2500, LR = cfg.lr ?? 5e-3, YTOP = TOP + HEAD, K = 8, PERIOD = 4.5;
  const st = { tau: 0, step: 0, ema: null, training: false, seed: cfg.seed ?? 5 };
  const LK = ['body', 'coal', 'nose', 'flakes'], NP = LK.reduce((s, k) => s + body.ref[k].length, 0);
  const vmax = topSpeed(vL, P);
  let net, opt, r, batchPts = [], cursor = 0;
  const SHOWN = 36;   // how many points of a batch are drawn
  const learned = Object.fromEntries(LK.map(k => [k, body.ref[k].map(p => Array.from({ length: K + 1 }, () => p))]));   // per particle: its path under the network, K + 1 points
  // random points in space-time above the table, with the known velocity at that time as the target
  const sample = rr => { const x = (2 * rr() - 1) * XR, y = rr() * YTOP, t = rr(); if (batchPts.length < SHOWN) batchPts.push([x, y, t]); return [[x, y, t], u(x, y, t, P)]; };
  const vnet = (t, x, y) => { const o = forward(net, [x, y, t]); return [o[0], o[1]]; };   // copies the two numbers out of the layer's buffer
  // the melt under the current network: every particle followed with Runge–Kutta. `count` particles per call, in
  // turn, so that the cost is spread over the frames while the network is still changing
  function refresh(count = NP, ms = Infinity) {   // ms: stop early when this much time is used up
    const t0 = performance.now();
    for (let n = 0; n < count && (n % 16 || performance.now() - t0 < ms); n++) {
      let i = cursor++ % NP, k = 0;
      while (i >= body.ref[LK[k]].length) i -= body.ref[LK[k++]].length;
      const [x, y] = body.ref[LK[k]][i]; learned[LK[k]][i] = rk4Path(vnet, x, y, K);
    }
  }
  function resetNet() { debt = 0; net = makeNet(SIZES, rng(st.seed * 7 + 1)); opt = { lr: LR, step: 0 }; r = rng(st.seed * 11 + 5); st.step = 0; st.ema = null; cursor = 0; refresh(); }
  function trainStep() {
    if (st.step === Math.round(0.6 * STEPS)) opt.lr = 0.3 * LR; else if (st.step === Math.round(0.87 * STEPS)) opt.lr = 0.1 * LR;
    batchPts = [];
    const L = regressStep(net, opt, r, sample, 128);
    st.ema = st.ema === null ? L : 0.95 * st.ema + 0.05 * L; st.step++;
  }
  const learnedAt = tau => { const f = Math.min(K - 1e-9, tau * K), i = Math.floor(f), s = f - i;
    return Object.fromEntries(LK.map(k => [k, learned[k].map(p => [p[i][0] + s * (p[i + 1][0] - p[i][0]), p[i][1] + s * (p[i + 1][1] - p[i][1])])])); };

  function draw() {
    const tau = Math.min(1, st.tau), fl = (x, y) => flow(x, y, tau, P);
    g.fillStyle = C.bg3; g.fillRect(PW, 0, GAP, H);
    clip(g, vL, () => { drawScene(g, vL); drawField(g, vL, (x, y) => u(x, y, tau, P), TICK, vmax); drawSnow(g, vL, body, Object.fromEntries(LK.map(k => [k, body.ref[k].map(([x, y]) => fl(x, y))]))); });
    // While the steps are slow enough to be told apart, the picture shows what a step compares: at the points of the
    // current batch, the target velocity (in the accent colour, like the outline of the exact melt) and the network's
    // velocity (blue). Later, and at rest, the two fields on a grid.
    const single = st.training && st.rate <= 40 && batchPts.length > 0;
    clip(g, vR, () => {
      drawScene(g, vR);
      if (!single) { g.globalAlpha = 0.7; drawField(g, vR, (x, y) => u(x, y, tau, P), C.accent, vmax); g.globalAlpha = 1; drawField(g, vR, (x, y) => vnet(tau, x, y), C.blue, vmax); }
      drawSnow(g, vR, body, learnedAt(tau)); drawOutline(g, vR, fl, C.accent);
      if (!single) return;
      const cell = Math.min(2 * vR.xr / 13, (TOP + HEAD) / 6) * vR.s, pps = 0.8 * cell / vmax, cap = 1.6 * cell;   // pixels per unit of speed, as for the grid
      const vec = (x0, y0, vx, vy, color, width) => {
        let dx = vx * pps, dy = -vy * pps; const L = Math.hypot(dx, dy); if (L < 1) return; if (L > cap) { dx *= cap / L; dy *= cap / L; }
        const x1 = x0 + dx, y1 = y0 + dy, a = Math.atan2(dy, dx), hd = Math.min(6, 0.45 * Math.min(L, cap));
        g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); for (const sgn of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(a + sgn * 0.5), y1 - hd * Math.sin(a + sgn * 0.5)); }
        g.lineCap = 'round'; g.globalAlpha = 0.5; g.strokeStyle = C.bg; g.lineWidth = width + 2.5; g.stroke(); g.globalAlpha = 1; g.strokeStyle = color; g.lineWidth = width; g.stroke();
      };
      for (const [x, y, t] of batchPts) {
        const X = vR.sx(x), Y = vR.sy(y), [tx, ty] = u(x, y, t, P), [nx, ny] = vnet(t, x, y);
        vec(X, Y, tx, ty, C.accent, 2.2); vec(X, Y, nx, ny, C.blue, 2);
        g.fillStyle = C.fg; g.strokeStyle = C.bg; g.lineWidth = 1; g.beginPath(); g.arc(X, Y, 2.8, 0, 7); g.fill(); g.stroke();
      }
    });
    g.textAlign = 'left'; g.font = 'bold 15px Inter, Arial'; g.fillStyle = C.fg;
    g.fillText('target velocity field u_t(x)', 12, 22); g.fillText('network v_θ(t, x)', PW + GAP + 12, 22);
    g.font = '13px Inter, Arial'; g.fillStyle = C.dim;
    g.fillText(`t = ${tau.toFixed(2)}`, 12, 41); g.fillText(single ? 'at the points of this batch: orange the target, blue the network' : 'orange: the target · blue: the network · dashed: the exact melt', PW + GAP + 12, 41);
    g.textAlign = 'right';
    g.fillText(`training step ${st.step} of ${STEPS}${st.ema === null ? '' : ` · loss ${st.ema < 0.01 ? st.ema.toFixed(4) : st.ema.toFixed(2)}`}`, W - 12, 22);
  }
  let raf = 0, last = null, running = false, debt = 0;   // debt: training steps that are due
  const SLOW = cfg.slow ?? 30, RATE0 = cfg.rate ?? 6;
  function tick(now) {
    if (!running || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    st.tau = (st.tau + dt / PERIOD) % 1.3;   // the melt loops, with a short hold at the end
    if (st.training) {
      // Slow at first, so that single steps of learning can be watched: SLOW steps at RATE0 steps per second, then
      // faster by a few percent with every step, up to a dozen steps per frame.
      const rate = st.step < SLOW ? RATE0 : Math.min(720, RATE0 * 1.035 ** (st.step - SLOW)), t0 = performance.now();
      st.rate = rate;
      debt += rate * dt;
      for (; debt >= 1 && st.step < STEPS && performance.now() - t0 < (rate > 100 ? 15 : 8); debt--) trainStep();   // once the steps are no longer watched one by one, most of a frame goes to training
      if (debt > 24) debt = 24;
      if (st.step >= STEPS) { st.training = false; refresh(); sync(); } else refresh(Math.ceil(NP / 12), 4);
    }
    draw(); raf = requestAnimationFrame(tick);
  }
  const start = () => { running = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const stop = () => { running = false; };
  const trainBtn = h('button', { style: 'min-width:6em', onclick: () => { if (st.step >= STEPS) { resetNet(); st.training = true; } else st.training = !st.training; sync(); start(); } }, '▶ train');
  const resetBtn = h('button', { onclick: () => { st.seed++; resetNet(); st.training = false; sync(); draw(); } }, '↺ new network');
  function sync() { trainBtn.textContent = st.training ? '⏸ pause' : st.step >= STEPS ? '↻ train again' : '▶ train'; }
  el.style.width = W + 'px';
  el.append(canvas, h('div', { class: 'wctl interactive-only', style: 'justify-content:center' }, trainBtn, resetBtn));
  resetNet();
  if (isPrint()) {   // the PDF shows a trained network: train in short chunks, so that the page stays responsive
    const n = cfg.print_steps ?? STEPS;
    while (st.step < n) { const t0 = performance.now(); while (st.step < n && performance.now() - t0 < 25) trainStep(); await new Promise(res => setTimeout(res, 0)); }
    refresh(); st.tau = cfg.print_t ?? 0.6; draw(); return;
  }
  draw();
  onSlide(el, canvas, () => { resetNet(); st.tau = 0; st.training = true; sync(); start(); }, () => { stop(); st.training = false; sync(); });
}
