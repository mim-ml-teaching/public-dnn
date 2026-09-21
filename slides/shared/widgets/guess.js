// A guessing game with the cars of the hint: why a guess can be scored against single cars instead of against the
// average speed. The network is the guesser: it sees where a car is, not its colour (the data point it came from).
// mode 'road':  the road of the hint at one moment (the time slider moves it), with a place "here" that can be dragged
//               along it (or clicked), and how the cars there split between the two kinds. The share of the yellow ones
//               is rounded to 2 %, so that every number below comes out whole. With table: true, a table of guesses v:
//               the score against the average speed here, (v − v̄)²; the score against a car picked at random here, on
//               average, w·(v − 100)² + (1 − w)·(v − 50)²; and their difference, the same in every row: the spread of the
//               speeds here, w(1 − w)·50², which does not depend on the guess. A few guesses are given, one row takes a
//               guess of one's own.
// mode 'line':  the speeds of the cars here on a line, each kind with its share (a slider), and the average as the
//               balance point. Fragments data-stage "1", "2": 1 the deviations from the average, which cancel; 2 a guess v
//               (dragged along the line) and its two scores as bars: they differ by the spread. With springs: true the
//               guess is pulled by every kind with a spring as strong as its share, and the pulls add up to one spring to
//               the average; fragment "1": the guess trained one random car at a time (solid) and against the average
//               (dashed), its path hanging below the line, step by step.
// mode 'pairs': speed against place, with a prediction (a line over the road). Place by place: stacks of cars at a few places,
//               the average of their errors there. Fragment "1", car by car: cars picked anywhere on the road, each with its own
//               error at its own place; the running average of their errors goes to the score over all the cars.
// mode 'curve': prediction curves for the whole road (sums of bumps), trained on the same cars, one car at a time, in two rows:
//               CFM, each car pulling its curve towards its own speed near its own place (its lane: one data point); EFM, towards
//               the weighted average of both lanes there (both data points: with two lanes, the average speed itself). Both settle
//               on the average speed at every place. Below, where the cars are and how many cars every km of road has received.
// mode 'surface': the same as 'curve' over place and time: a prediction surface v_p(x, t) in 3D, trained one car at a time.
// config: { mode, width, height, T: 0.11 (hours of the run), t0: 0.273 (the moment, a fraction of the run), here: 4.1 (km),
//           table, guesses: [50, 70, 90, 100], guess: 80 (the row of one's own) (road); share: 0.8, v: 70 (the guess),
//           springs, seed (line); n_pre: 3000 (surface: the cars at the moment t0 before it unfolds), bump: 0.7 (km; surface:
//           the start of its slider), bump_t: 0.07 (of the run) }
import { LIGHT } from '../theme.js';
import { C, h, isPrint } from './util.js';
import { richLine } from './reschain.js';
import { KINDS, LEN, dens, PhiInv, where } from './traffic.js';

const COLS = [C.accent, C.blue], V = KINDS.map(k => k.v);   // yellow 100 km/h, blue 50 km/h
// the cars at a place: the share w of the yellow ones rounded to 2 % (n / 50), the average speed and the spread of the speeds
function split(w) {
  const n = Math.max(0, Math.min(50, Math.round(50 * w))), q = n / 50;
  return { n, w: q, mean: Math.round(q * V[0] + (1 - q) * V[1]), spread: Math.round(q * (1 - q) * (V[0] - V[1]) ** 2) };
}
const vsAvg = (v, s) => Math.round((v - s.mean) ** 2);   // the score against the average speed
const vsCar = (v, s) => Math.round(s.w * (v - V[0]) ** 2 + (1 - s.w) * (v - V[1]) ** 2);   // against a random car here, on average
const f2 = q => q.toFixed(2), pc = q => `${Math.round(q * 100)}%`, signed = d => `${d >= 0 ? '+' : '−'}${Math.abs(d)}`;
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }   // (mulberry32)
function carGlyph(g, X, Y, color, L = 12, Wd = 7) {   // a car seen from above, driving to the right
  g.beginPath(); g.roundRect(X - L / 2, Y - Wd / 2, L, Wd, 2.5); g.fillStyle = color; g.fill(); g.strokeStyle = '#15171c'; g.lineWidth = 1; g.stroke();
  g.fillStyle = 'rgba(21,23,28,0.55)'; g.fillRect(X + 1, Y - Wd / 2 + 1.5, 2.6, Wd - 3);
}
function arrowH(g, x0, x1, y, color, width) {   // a horizontal arrow from x0 to x1
  if (Math.abs(x1 - x0) < 3) return;
  const s = Math.sign(x1 - x0), hd = Math.min(9, Math.abs(x1 - x0) * 0.45);
  g.strokeStyle = color; g.lineWidth = width; g.lineCap = 'round'; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.moveTo(x1, y); g.lineTo(x1 - s * hd, y - hd * 0.6); g.moveTo(x1, y); g.lineTo(x1 - s * hd, y + hd * 0.6); g.stroke();
}
const stageOf = sec => Math.max(0, ...[...(sec?.querySelectorAll('.fragment[data-stage].visible') || [])].map(f => +f.dataset.stage));
let styled = false;
function addStyle() {   // the table and the number field, in the colours of the deck
  if (styled) return; styled = true;
  document.head.append(h('style', {}, `
    .reveal table.gtab { border-collapse: collapse; margin: 0.3em auto 0; font-size: 1.05em; }
    .reveal table.gtab th, .reveal table.gtab td { padding: 0.1em 0.9em; border-bottom: 1px solid var(--line); text-align: center; vertical-align: middle; }
    .reveal table.gtab th { font-weight: 600; color: var(--fg-dim); font-size: 0.8em; line-height: 1.35; }
    .reveal table.gtab td.gap { color: var(--accent); font-weight: 700; }
    .gtab input { width: 4em; font: inherit; text-align: center; background: var(--bg-3); color: var(--fg); border: 1px solid var(--line); border-radius: 4px; }
    .ghead { text-align: center; margin-top: 0.4em; font-size: 1.15em; color: var(--fg-dim); }
    .ghead b { color: var(--fg); }
    .gy { color: var(--accent); } .gb { color: var(--blue); }`));
}

export function mount(el, cfg) {
  el.classList.add('widget'); addStyle();
  return cfg.mode === 'line' ? mountLine(el, cfg) : cfg.mode === 'pairs' ? mountPairs(el, cfg) : cfg.mode === 'curve' ? mountCurve(el, cfg) : cfg.mode === 'surface' ? mountSurface(el, cfg) : mountRoad(el, cfg);
}

// ---- the road, with a place that can be moved, and the table of guesses ----
function mountRoad(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 240, T = cfg.T ?? 0.11, X0 = 30, X1 = W - 30;
  const sx = x => X0 + x / LEN * (X1 - X0), xs = X => (X - X0) / (X1 - X0) * LEN;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px; touch-action:none` }), g = canvas.getContext('2d');
  const cars = KINDS.map(k => Array.from({ length: k.n }, (_, j) => k.mu + k.sd * PhiInv((j + 0.5) / k.n)));   // (as in the hint)
  let rhoMax = 0;
  for (let i = 0; i <= 40; i++) for (let x = 0; x <= LEN; x += 0.05) rhoMax = Math.max(rhoMax, dens(KINDS[0], x, i / 40 * T) + dens(KINDS[1], x, i / 40 * T));
  const st = { t: (cfg.t0 ?? 0.273) * T, here: cfg.here ?? 4.1 };
  const base = H - 50, road = [H - 44, H - 6], lanes = [H - 34, H - 16], yOf = rho => base - rho / rhoMax * (base - 62);
  const atHere = () => { const r = KINDS.map(k => dens(k, st.here, st.t)), tot = r[0] + r[1]; return { r, ok: tot > 0.05, ...split(tot > 1e-9 ? r[0] / tot : 0) }; };
  function curve(f, color, width, fill) {
    g.beginPath(); g.moveTo(sx(0), base);
    for (let x = 0; x <= LEN + 1e-9; x += 0.04) g.lineTo(sx(x), yOf(f(x)));
    g.lineTo(sx(LEN), base); if (fill) { g.fillStyle = fill; g.fill(); }
    g.strokeStyle = color; g.lineWidth = width; g.stroke();
  }
  function draw() {
    const t = st.t, s = atHere(), X = sx(st.here);
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    curve(x => dens(KINDS[0], x, t), COLS[0], 1.6, 'rgba(242,177,52,0.12)');
    curve(x => dens(KINDS[1], x, t), COLS[1], 1.6, 'rgba(90,176,255,0.12)');
    curve(x => dens(KINDS[0], x, t) + dens(KINDS[1], x, t), C.fg, 2.2);
    const [a, b] = road;   // the road, two lanes
    g.fillStyle = '#2d313a'; g.fillRect(X0 - 8, a, X1 - X0 + 16, b - a);
    g.strokeStyle = '#5a606c'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X0 - 8, a); g.lineTo(X1 + 8, a); g.moveTo(X0 - 8, b); g.lineTo(X1 + 8, b); g.stroke();
    g.setLineDash([10, 9]); g.strokeStyle = '#9aa1ae'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(X0 - 8, (a + b) / 2); g.lineTo(X1 + 8, (a + b) / 2); g.stroke(); g.setLineDash([]);
    cars.forEach((list, i) => list.forEach(x0 => { const x = x0 + KINDS[i].v * t; if (x > -0.5 && x < LEN + 0.5) carGlyph(g, sx(x), lanes[i], COLS[i]); }));
    // the place "here", which can be dragged
    g.strokeStyle = C.fg; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(X, 58); g.lineTo(X, b + 4); g.stroke(); g.setLineDash([]);
    g.font = '12px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.fg; g.fillText('◂ x ▸', X, 52);
    for (const [rho, col] of [[s.r[0], COLS[0]], [s.r[1], COLS[1]], [s.r[0] + s.r[1], C.fg]]) { g.beginPath(); g.arc(X, yOf(rho), 4, 0, 7); g.fillStyle = col; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke(); }
    richLine(g, 14, 22, 15, [['each car drives at its own speed: '], ['yellow 100 km/h', { color: COLS[0] }], [', '], ['blue 50 km/h', { color: COLS[1] }]], { align: 'left', bold: true });
    richLine(g, 14, 42, 13, [['cars per km: yellow, blue, all', { color: C.dim }], ], { align: 'left' });
    const right = (y, pieces) => { const w = richLine(g, 0, y, 15, pieces, { align: 'left', draw: false }); richLine(g, W - 14 - w, y, 15, pieces, { align: 'left' }); };
    if (!s.ok) right(22, [['at x: no cars at the moment', { color: C.dim }]]);
    else {
      right(22, [['at x: ', { color: C.dim }], [`${s.r[0].toFixed(1)} yellow`, { color: COLS[0] }], [' + ', { color: C.dim }], [`${s.r[1].toFixed(1)} blue`, { color: COLS[1] }], [' cars per km', { color: C.dim }]]);
      right(42, [['a random car at x: ', { color: C.dim }], [`yellow ${pc(s.w)}`, { color: COLS[0] }], [' of the time, ', { color: C.dim }], [`blue ${pc(1 - s.w)}`, { color: COLS[1] }]]);
    }
  }
  // the table of guesses: rows made once (so that the field of one's own guess keeps its focus), numbers filled in
  const guesses = cfg.guesses || [50, 70, 90, 100];
  let mine = cfg.guess ?? 80;
  const head = h('div', { class: 'ghead' }), hrow = h('tr'), tbody = h('tbody');
  const field = h('input', { type: 'number', min: 0, max: 200, step: 1, value: mine, oninput: e => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) { mine = v; fill(); } } });
  const rows = [...guesses.map(v => ({ v: () => v, cells: [h('td', {}, String(v)), h('td'), h('td'), h('td', { class: 'gap' })] })),
    { v: () => mine, cells: [h('td', {}, h('span', { style: 'color:var(--fg-dim); font-size:0.75em; margin-right:0.4em' }, 'yours:'), field), h('td'), h('td'), h('td', { class: 'gap' })] }];
  for (const r of rows) tbody.append(h('tr', {}, ...r.cells));
  function fill() {
    if (!cfg.table) return;
    const s = atHere();
    if (!s.ok) { head.textContent = 'no cars at x: drag x to where the cars are'; for (const r of rows) for (const c of r.cells.slice(1)) c.textContent = '–'; return; }
    head.innerHTML = `average speed at x: ${f2(s.w)} · <span class="gy">100</span> + ${f2(1 - s.w)} · <span class="gb">50</span> = <b>${s.mean} km/h</b>`;
    hrow.innerHTML = `<th>guess v</th><th>against the average speed<br>(v − ${s.mean})²</th><th>against a random car at x, on average<br>${f2(s.w)} · (v − <span class="gy">100</span>)² + ${f2(1 - s.w)} · (v − <span class="gb">50</span>)²</th><th>difference</th>`;
    for (const r of rows) { const v = r.v(), a = vsAvg(v, s), c = vsCar(v, s); r.cells[1].textContent = a; r.cells[2].textContent = c; r.cells[3].textContent = c - a; }
  }
  const tlabel = h('span', { style: 'min-width:5.5em' });
  const update = () => { draw(); fill(); tlabel.textContent = `t = ${(st.t * 60).toFixed(1)} min`; };
  let drag = false;
  const toHere = ev => { const r = canvas.getBoundingClientRect(), X = (ev.clientX - r.left) * W / r.width; st.here = Math.max(0.2, Math.min(LEN - 0.2, xs(X))); update(); };
  canvas.addEventListener('pointerdown', ev => { drag = true; canvas.setPointerCapture(ev.pointerId); toHere(ev); ev.preventDefault(); });
  canvas.addEventListener('pointermove', ev => { if (drag) toHere(ev); else { const r = canvas.getBoundingClientRect(); canvas.style.cursor = Math.abs((ev.clientX - r.left) * W / r.width - sx(st.here)) < 16 ? 'ew-resize' : 'pointer'; } });
  canvas.addEventListener('pointerup', () => { drag = false; });
  const slider = h('input', { type: 'range', min: 0, max: 1, step: 0.002, value: st.t / T, style: 'width:14em', oninput: e => { st.t = +e.target.value * T; update(); } });
  el.style.width = W + 'px';
  el.append(canvas, h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'time'), slider, tlabel, h('span', { style: 'color:var(--fg-dim); margin-left:1em' }, 'drag x along the road')));
  if (cfg.table) el.append(head, h('table', { class: 'gtab' }, h('thead', {}, hrow), tbody));
  update();
}

// ---- the speeds of the cars here on a line: the balance point, the two scores, the springs ----
function mountLine(el, cfg) {
  const SPR = !!cfg.springs, W = cfg.width || 1200, H = cfg.height || (SPR ? 400 : 330);
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px; touch-action:none` }), g = canvas.getContext('2d');
  const VMIN = 30, VMAX = 120, LX0 = 70, LX1 = W - 90, sv = v => LX0 + (v - VMIN) / (VMAX - VMIN) * (LX1 - LX0), vs = X => VMIN + (X - LX0) / (LX1 - LX0) * (VMAX - VMIN);
  const AY = SPR ? 130 : 150, BH = SPR ? 60 : 80, STEPS = 200, ETA = 0.05, RATE = 45;   // the line; the height of a share of 100 %; the training: steps, step size, steps per second
  const st = { s: split(cfg.share ?? 0.8), v: cfg.v ?? 70, stage: 0, path: null, n: 0, on: false };
  const sec = el.closest('section'), deck = el.closest('.reveal');
  function newPath() {   // the guess trained from v: one random car per step (b), and against the average (a)
    const r = rng(cfg.seed ?? 3), a = [st.v], b = [st.v], picks = [];
    for (let i = 0; i < STEPS; i++) { const k = r() < st.s.w ? 0 : 1; picks.push(k); b.push(b[i] + ETA * (V[k] - b[i])); a.push(a[i] + ETA * (st.s.mean - a[i])); }
    st.path = { a, b, picks }; st.n = 0;
  }
  const marker = (X, label) => {
    g.beginPath(); g.moveTo(X, AY - 9); g.lineTo(X + 7, AY); g.lineTo(X, AY + 9); g.lineTo(X - 7, AY); g.closePath(); g.fillStyle = C.fg; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke();
    if (label) { g.font = 'bold 13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.fg; g.fillText(label, X, AY - 16); }
  };
  function spring(x0, x1, y, color, width) {   // a zigzag from x0 to x1
    const n = Math.max(6, Math.round(Math.abs(x1 - x0) / 12)), d = (x1 - x0) / n;
    g.strokeStyle = color; g.lineWidth = width; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x0, y);
    for (let i = 1; i < n; i++) g.lineTo(x0 + i * d, y + (i % 2 ? -5 : 5));
    g.lineTo(x1, y); g.stroke();
  }
  function draw() {
    const s = st.s, stg = st.stage, M = sv(s.mean);
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    richLine(g, 14, 22, 15, [['the cars at x: '], [`yellow ${pc(s.w)}`, { color: COLS[0] }], [', '], [`blue ${pc(1 - s.w)}`, { color: COLS[1] }]], { align: 'left', bold: true });
    for (let i = 0; i < 2; i++) {   // the shares, as bars at the two speeds
      const q = i ? 1 - s.w : s.w, X = sv(V[i]), top = AY - q * BH;
      g.globalAlpha = 0.85; g.fillStyle = COLS[i]; g.fillRect(X - 18, top, 36, AY - top); g.globalAlpha = 1;
      carGlyph(g, X, top - 10, COLS[i], 14, 8); g.font = 'bold 14px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = COLS[i]; g.fillText(pc(q), X, top - 22);
    }
    g.strokeStyle = C.dim; g.lineWidth = 1.5; g.beginPath(); g.moveTo(sv(VMIN), AY); g.lineTo(sv(VMAX), AY); g.stroke();   // the line of speeds
    g.font = '12px Inter, Arial'; g.fillStyle = C.dim; g.textAlign = 'center'; g.lineWidth = 1;
    for (let v = VMIN; v <= VMAX; v += 10) { const X = sv(v); g.beginPath(); g.moveTo(X, AY); g.lineTo(X, AY + 5); g.stroke(); if (v === 50 || v === 100) g.fillText(String(v), X, AY + 18); }
    g.textAlign = 'left'; g.fillText('km/h', sv(VMAX) + 10, AY + 4);
    g.beginPath(); g.moveTo(M, AY + 2); g.lineTo(M - 11, AY + 22); g.lineTo(M + 11, AY + 22); g.closePath(); g.fillStyle = C.fg; g.fill();   // the average: the balance point
    g.font = '13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.fg; g.fillText(`average ${s.mean} km/h${SPR ? '' : ', the balance point'}`, M, AY + 38);
    if (!SPR) {
      if (stg >= 1) {   // the deviations from the average, which cancel
        const y = AY + 66;
        for (let i = 0; i < 2; i++) { const X = sv(V[i]); arrowH(g, M, X, y, COLS[i], 2.6); g.font = 'bold 13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = COLS[i]; g.fillText(signed(V[i] - s.mean), (M + X) / 2, y - 9); }
        richLine(g, W / 2, y + 30, 14, [[`the deviations cancel: ${f2(s.w)} · (`, { color: C.dim }], [signed(V[0] - s.mean), { color: COLS[0] }], [`) + ${f2(1 - s.w)} · (`, { color: C.dim }], [signed(V[1] - s.mean), { color: COLS[1] }], [') = 0', { color: C.dim }]]);
      }
      if (stg >= 2) {   // a guess, and its two scores
        marker(sv(st.v), `guess v = ${st.v}`);
        const a = vsAvg(st.v, s), c = vsCar(st.v, s), LB = 560, K = (W - LB - 40) / 4500, y1 = H - 56, y2 = H - 24;
        richLine(g, 14, y1 + 5, 14, [[`against the average: (v − ${s.mean})² = `, { color: C.dim }], [String(a), { color: C.fg }]], { align: 'left' });
        richLine(g, 14, y2 + 5, 14, [['against a random car at x, on average: ', { color: C.dim }], [String(c), { color: C.fg }], [` = ${a} + ${s.spread}`, { color: C.dim }]], { align: 'left' });
        g.fillStyle = C.fg; g.fillRect(LB, y1 - 7, Math.min(a * K, W - LB - 30), 14); g.fillRect(LB, y2 - 7, Math.min(a * K, W - LB - 30), 14);
        const xs0 = LB + Math.min(a * K, W - LB - 30); g.globalAlpha = 0.75; g.fillStyle = C.accent; g.fillRect(xs0, y2 - 7, Math.max(0, Math.min(s.spread * K, W - 30 - xs0)), 14); g.globalAlpha = 1;
        g.font = '12px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.accent; g.fillText('the spread: the same for every guess', Math.min(xs0 + s.spread * K + 8, W - 210), y2 - 12);
      }
      return;
    }
    // springs: the guess (where training has got to), pulled by each kind as strongly as its share
    const P = st.path, k = Math.min(STEPS, Math.floor(st.n)), v = stg >= 1 && P ? P.b[k] : st.v, X = sv(v);
    g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); for (const x of [X, sv(V[0]), sv(V[1])]) { g.moveTo(x, AY + 8); g.lineTo(x, AY + 72); } g.stroke();   // (the springs hang below the line)
    for (let i = 0; i < 2; i++) spring(X, sv(V[i]), AY + 54 + 16 * i, COLS[i], 1 + 4 * (i ? 1 - s.w : s.w));
    arrowH(g, X, M, AY - 18, C.fg, 3);
    marker(X, '');
    richLine(g, W / 2, AY + 104, 14, [['the pulls: ', { color: C.dim }], [`${f2(s.w)} · (100 − v)`, { color: COLS[0] }], [' + ', { color: C.dim }], [`${f2(1 - s.w)} · (50 − v)`, { color: COLS[1] }], [` = ${s.mean} − v: one spring to the average`, { color: C.dim }]]);
    if (stg >= 1 && P) {   // the training, step by step: the guess's path below the line (one row per step)
      const y0 = AY + 128, y1 = H - 18, yk = i => y0 + i / STEPS * (y1 - y0);
      g.setLineDash([2, 4]); g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); g.moveTo(M, y0 - 6); g.lineTo(M, y1); g.stroke();
      g.setLineDash([6, 5]); g.strokeStyle = C.fg; g.lineWidth = 1.6; g.beginPath(); for (let i = 0; i <= k; i++) (i ? g.lineTo(sv(P.a[i]), yk(i)) : g.moveTo(sv(P.a[i]), yk(i))); g.stroke(); g.setLineDash([]);
      g.strokeStyle = C.fg; g.lineWidth = 1.2; g.beginPath(); for (let i = 0; i <= k; i++) (i ? g.lineTo(sv(P.b[i]), yk(i)) : g.moveTo(sv(P.b[i]), yk(i))); g.stroke();
      for (let i = 0; i < k; i++) { g.beginPath(); g.arc(sv(P.b[i + 1]), yk(i + 1), 2, 0, 7); g.fillStyle = COLS[P.picks[i]]; g.fill(); }
      g.font = '12px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.dim;
      g.fillText('solid: one random car per step (dot: its colour)', 14, y0 + 6); g.fillText('dashed: against the average', 14, y0 + 24); g.fillText(`step ${k} of ${STEPS}`, 14, y1);
    }
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (SPR && st.stage >= 1 && st.path && st.n < STEPS) { st.n = Math.min(STEPS, st.n + RATE * dt); draw(); }
    raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const setStage = s => { const before = st.stage; st.stage = s; if (SPR && s >= 1 && (before < 1 || !st.path)) newPath(); if (SPR && s < 1) st.path = null; draw(); };
  let drag = false;
  const toV = ev => { if (!SPR && st.stage < 2) return; const r = canvas.getBoundingClientRect(); st.v = Math.round(Math.max(VMIN, Math.min(VMAX, vs((ev.clientX - r.left) * W / r.width)))); if (SPR && st.stage >= 1) newPath(); draw(); };
  canvas.addEventListener('pointerdown', ev => { drag = true; canvas.setPointerCapture(ev.pointerId); toV(ev); ev.preventDefault(); });
  canvas.addEventListener('pointermove', ev => { if (drag) toV(ev); else canvas.style.cursor = SPR || st.stage >= 2 ? 'ew-resize' : ''; });
  canvas.addEventListener('pointerup', () => { drag = false; });
  const readout = h('span', { style: 'min-width:3em' }, pc(st.s.w));
  const slider = h('input', { type: 'range', min: 0, max: 100, step: 2, value: Math.round(st.s.w * 100), style: 'width:14em', oninput: e => { st.s = split(+e.target.value / 100); readout.textContent = pc(st.s.w); if (SPR && st.stage >= 1) newPath(); draw(); } });
  el.style.width = W + 'px';
  el.append(canvas, h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'yellow cars at x'), slider, readout, h('span', { style: 'color:var(--fg-dim); margin-left:1em' }, SPR ? 'drag the guess along the line' : '')));
  if (isPrint()) { st.stage = SPR ? 1 : 2; if (SPR) { newPath(); st.n = STEPS; } draw(); return; }
  setStage(stageOf(sec));
  for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys
    deck?.addEventListener(type, ev => { if (canvas.isConnected && sec?.contains(ev.fragment)) { const s = stageOf(sec); if (s !== st.stage) setStage(s); } });
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { setStage(stageOf(sec)); run(); } else st.on = false; });
  if (sec?.classList.contains('present')) run();
}

// ---- cars picked anywhere on the road: one car per place is enough ----
// (the moment is fixed; a car picked at random from the whole road: its place from the total density, its kind by the shares there)
function pickCar(r, t) { const x = where(r() * (KINDS[0].n + KINDS[1].n), t), ry = dens(KINDS[0], x, t), rb = dens(KINDS[1], x, t); return { x, k: r() < ry / (ry + rb) ? 0 : 1 }; }
const vbarAt = (x, t) => { const ry = dens(KINDS[0], x, t), rb = dens(KINDS[1], x, t), tot = ry + rb; return { v: tot > 1e-9 ? (ry * V[0] + rb * V[1]) / tot : NaN, tot, w: tot > 1e-9 ? ry / tot : 0 }; };
// the plot of speed against place, shared by the two pictures: speeds 40 to 110 km/h, and a strip with the densities (where the cars are)
function plotFrame(g, W, X0, X1, PT, PB, sx, ys, t, strip) {
  const ax = X0 - 16; g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(ax, PB); g.lineTo(ax, PT); g.stroke();
  g.font = '12px Inter, Arial'; g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillStyle = C.dim;
  for (const v of [50, 100]) { const y = ys(v); g.beginPath(); g.moveTo(ax - 4, y); g.lineTo(ax, y); g.stroke(); g.fillText(String(v), ax - 7, y); g.setLineDash([3, 5]); g.strokeStyle = C.line; g.beginPath(); g.moveTo(X0 - 8, y); g.lineTo(X1 + 8, y); g.stroke(); g.setLineDash([]); g.strokeStyle = C.dim; }
  g.textBaseline = 'alphabetic'; g.fillText('km/h', ax - 7, PT - 4);
  if (!strip) return;
  const [a, b] = strip, m = Math.max(...Array.from({ length: 141 }, (_, i) => dens(KINDS[0], i / 10, t) + dens(KINDS[1], i / 10, t)));
  for (const [f, col, fill] of [[x => dens(KINDS[0], x, t), COLS[0], 'rgba(242,177,52,0.12)'], [x => dens(KINDS[1], x, t), COLS[1], 'rgba(90,176,255,0.12)'], [x => dens(KINDS[0], x, t) + dens(KINDS[1], x, t), C.fg, null]]) {
    g.beginPath(); g.moveTo(sx(0), b); for (let x = 0; x <= LEN + 1e-9; x += 0.05) g.lineTo(sx(x), b - f(x) / m * (b - a)); g.lineTo(sx(LEN), b);
    if (fill) { g.fillStyle = fill; g.fill(); } g.strokeStyle = col; g.lineWidth = 1.3; g.stroke();
  }
  g.font = '12px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.dim; g.fillText('where the cars are (per km)', X0, a - 4);
}
function mountPairs(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 340, T = cfg.T ?? 0.11, t = (cfg.t0 ?? 0.273) * T, X0 = 74, X1 = W - 30;
  const sx = x => X0 + x / LEN * (X1 - X0), PT = 66, PB = 262, ys = v => PB - (v - 40) / 70 * (PB - PT);
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  const pred = x => 72 + 14 * Math.sin(0.85 * x + 0.4) + 4 * Math.sin(2.1 * x);   // the predicted speed v_p to be scored: one value for every place, going up and down
  const err = (x, k) => (pred(x) - V[k]) ** 2;   // a car's own error: its own speed against the prediction at its own place
  let exact = 0, mass = 0;   // the score over all the cars on the road
  for (let x = 0; x <= LEN; x += 0.005) { const ry = dens(KINDS[0], x, t), rb = dens(KINDS[1], x, t); exact += ry * err(x, 0) + rb * err(x, 1); mass += ry + rb; }
  exact /= mass;
  const PLACES = cfg.places || [3.2, 4.4, 5.6, 6.8], STACK = 10, NMAX = cfg.n ?? 600;
  const r = rng(cfg.seed ?? 11), picked = Array.from({ length: NMAX }, () => pickCar(r, t));
  const DUR = i => Math.max(1 / 60, 0.6 * Math.pow(0.8, i)), START = [0]; for (let i = 0; i < NMAX; i++) START.push(START[i] + DUR(i));   // the first slowly, then faster
  const st = { stage: 0, tau: 0, on: false };
  const shown = () => { let n = 0; while (n < NMAX && START[n + 1] <= st.tau) n++; return n; };
  function draw() {
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    plotFrame(g, W, X0, X1, PT, PB, sx, ys, t, [H - 50, H - 10]);
    g.strokeStyle = C.fg; g.lineWidth = 2.4; g.beginPath(); for (let x = 0; x <= LEN + 1e-9; x += 0.05) (x ? g.lineTo(sx(x), ys(pred(x))) : g.moveTo(sx(x), ys(pred(x)))); g.stroke();   // the prediction
    { const xl = 11.2; richLine(g, sx(xl), ys(pred(xl)) - 12, 15, [['v'], ['p', { sub: true }], ['(place): the predicted speed']], { align: 'left', bold: true }); }
    const right = (y, pieces) => { const w = richLine(g, 0, y, 14, pieces, { align: 'left', draw: false }); richLine(g, W - 14 - w, y, 14, pieces, { align: 'left' }); };
    if (st.stage < 1) {   // place by place: many cars at each place, and the average of their errors there
      for (const x of PLACES) {
        const s = split(vbarAt(x, t).w), ny = Math.round(STACK * s.w), X = sx(x);
        for (let i = 0; i < STACK; i++) { const k = i < ny ? 0 : 1, j = k ? i - ny : i, Xi = X + (j - (k ? STACK - ny : ny) / 2) * 6;
          g.globalAlpha = 0.45; g.strokeStyle = COLS[k]; g.lineWidth = 1; g.beginPath(); g.moveTo(Xi, ys(V[k])); g.lineTo(Xi, ys(pred(x))); g.stroke(); g.globalAlpha = 1;
          g.beginPath(); g.arc(Xi, ys(V[k]), 3.4, 0, 7); g.fillStyle = COLS[k]; g.fill(); }
        g.font = 'bold 13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.fg; g.fillText(String(Math.round(s.w * err(x, 0) + (1 - s.w) * err(x, 1))), X, PB + 16);
      }
      richLine(g, 14, 22, 15, [['place by place: ', { color: C.fg }], ['many cars at the same place, the average of their errors there', { color: C.dim }]], { align: 'left', bold: true });
    } else {   // car by car: cars picked anywhere, each with its own error, and their running average
      const n = shown(); let sum = 0;
      for (let i = 0; i < n; i++) {
        const c = picked[i], X = sx(c.x), recent = n - i <= 6; sum += err(c.x, c.k);
        if (recent) { g.globalAlpha = 0.8; g.strokeStyle = COLS[c.k]; g.lineWidth = 1.6; g.beginPath(); g.moveTo(X, ys(V[c.k])); g.lineTo(X, ys(pred(c.x))); g.stroke(); g.globalAlpha = 1; }
        g.globalAlpha = recent ? 1 : 0.55; g.beginPath(); g.arc(X, ys(V[c.k]), recent ? 4 : 2.4, 0, 7); g.fillStyle = COLS[c.k]; g.fill(); g.globalAlpha = 1;
      }
      richLine(g, 14, 22, 15, [['car by car: ', { color: C.fg }], ['cars picked anywhere on the road, each with its own error at its own place', { color: C.dim }]], { align: 'left', bold: true });
      right(42, [[`cars picked: ${n}    the average of their errors: `, { color: C.dim }], [n ? String(Math.round(sum / n)) : '–', { color: C.fg }], ['    places picked twice: 0', { color: C.dim }]]);
    }
    right(22, [['the score over all the cars on the road: ', { color: C.dim }], [String(Math.round(exact)), { color: C.accent }]]);
    richLine(g, 14, 42, 13, [['a dot: a car, at its place and its own speed; its line: its error, the distance to the predicted speed there', { color: C.dim }]], { align: 'left' });
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (st.stage >= 1 && st.tau < START[NMAX]) { st.tau += dt; draw(); }
    raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const setStage = (s, animate) => { if (s >= 1 && (st.stage < 1 || !animate)) st.tau = animate ? 0 : 1e9; st.stage = s; draw(); };
  el.style.width = W + 'px'; el.append(canvas);
  if (isPrint()) { setStage(1, false); return; }
  setStage(stageOf(sec), false);
  for (const type of ['fragmentshown', 'fragmenthidden'])
    deck?.addEventListener(type, ev => { if (canvas.isConnected && sec?.contains(ev.fragment)) { const s = stageOf(sec); if (s !== st.stage) setStage(s, true); } });
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { setStage(stageOf(sec), false); run(); } else st.on = false; });
  if (sec?.classList.contains('present')) run();
}

// ---- prediction curves for the whole road, trained one car at a time: CFM and EFM on the same cars ----
// A curve is a sum of bumps (every 0.5 km, 0.6 km wide) around 70 km/h; a car pulls it towards its target near its own place (a gradient
// step of (v_p(place) − target)²). Two rows, the same cars and the same steps (so the same work for the network): CFM, the target is the
// car's own speed; EFM, the weighted average of both lanes at its place, which uses both data points (each row counts the lanes it used).
// With smooth: true, a slider for the width of the bumps (too wide: the curve blurs where the average speed changes quickly; too
// narrow: it jitters with single cars).
function mountCurve(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 400, T = cfg.T ?? 0.11, X0 = 74, X1 = W - 30;
  let t = (cfg.t0 ?? 0.273) * T;   // the moment (the slider)
  const sx = x => X0 + x / LEN * (X1 - X0);
  const ROWS = [{ m: 'one', y: 68, name: 'CFM', what: ': score the prediction against the sampled car’s speed', per: 1 }, { m: 'avg', y: 212, name: 'EFM', what: ': score the prediction against the local average speed', per: 2 }];
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  // the bumps: width WID (km), centres every D km; SUM ≈ Σφ² at a place, so that a car moves the curve at its place by the same
  // fraction of its error whatever the width. With smooth (config) the width is a slider.
  const BASE = 70, NMAX = cfg.n ?? 4000, SMOOTH = !!cfg.smooth;
  let WID = 0.6, D = 0.5, CEN = [], SUM = 1;
  const setWidth = w => { WID = w; D = Math.min(0.5, Math.max(0.04, w / 1.2)); CEN = Array.from({ length: Math.round((LEN + 2) / D) + 1 }, (_, j) => -1 + j * D); SUM = Math.sqrt(Math.PI) * WID / D; };
  setWidth(cfg.bump ?? 0.6);
  const near = x => { const j0 = Math.max(0, Math.ceil((x + 1 - 4 * WID) / D)), j1 = Math.min(CEN.length - 1, Math.floor((x + 1 + 4 * WID) / D)); return [j0, j1]; };
  const phi = x => { const f = new Map(), [j0, j1] = near(x); for (let j = j0; j <= j1; j++) f.set(j, Math.exp(-((x - CEN[j]) ** 2) / (2 * WID * WID))); return f; };
  const model = () => ({ a: new Float64Array(CEN.length) }), value = (m, x) => { let s = BASE; for (const [j, f] of phi(x)) s += m.a[j] * f; return s; };
  const st = { n: 0, tau: 0, on: false, playing: true, one: model(), avg: model(), last: [], bins: new Array(Math.ceil(LEN)).fill(0) };
  let r = rng(cfg.seed ?? 5);
  const restart = () => {
    st.n = 0; st.tau = 0; st.one = model(); st.avg = model(); st.last = []; st.bins.fill(0); r = rng(cfg.seed ?? 5);
  };
  function step() {   // one car: a gradient step for each curve, at the car's place
    const c = pickCar(r, t), f = phi(c.x), eta = 0.255 / SUM / (1 + st.n / 500), vb = vbarAt(c.x, t).v;
    for (const [m, target] of [[st.one, V[c.k]], [st.avg, vb]]) { let v = BASE; for (const [j, fj] of f) v += m.a[j] * fj; const e = v - target; for (const [j, fj] of f) m.a[j] -= eta * e * fj; }
    st.last.push(c); if (st.last.length > 40) st.last.shift(); st.bins[Math.min(st.bins.length - 1, Math.floor(c.x))]++; st.n++;
  }
  const rateAt = n => (n < 8 ? 1.6 : Math.min(400, 1.6 * Math.pow(1.12, n - 8)));   // cars per second: the first slowly, then faster
  function draw() {
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    const cur = st.last[st.last.length - 1];
    ROWS.forEach((R, k) => {   // a row: its plot, the average speed (dashed), the targets of the last cars, the pull of the latest, the curve
      const PT = R.y + 14, PB = PT + 104, ys = v => PB - (v - 40) / 70 * (PB - PT), m = st[R.m], cfm = R.m === 'one';
      const target = q => (cfm ? V[q.k] : vbarAt(q.x, t).v), col = q => (cfm ? COLS[q.k] : C.fg);
      plotFrame(g, W, X0, X1, PT, PB, sx, ys, t, k === ROWS.length - 1 ? [H - 96, H - 56] : null);
      const wn = richLine(g, X0, R.y, 14, [[R.name]], { align: 'left', bold: true, color: C.fg }); richLine(g, X0 + wn, R.y, 14, [[R.what]], { align: 'left', color: C.dim });
      const used = [[`lanes used: ${st.n * R.per}`]], wu = richLine(g, 0, R.y, 13, used, { align: 'left', draw: false }); richLine(g, X1 - wu, R.y, 13, used, { align: 'left', color: C.dim });
      g.setLineDash([7, 5]); g.strokeStyle = C.dim; g.lineWidth = 2;   // the average speed at each place, where there are cars
      for (let x = 0; x < LEN; x += 0.05) { const a = vbarAt(x, t), b = vbarAt(x + 0.05, t), al = Math.min(1, Math.min(a.tot, b.tot) / 0.4); if (al < 0.03) continue; g.globalAlpha = al; g.beginPath(); g.moveTo(sx(x), ys(a.v)); g.lineTo(sx(x + 0.05), ys(b.v)); g.stroke(); }
      g.globalAlpha = 1; g.setLineDash([]);
      st.last.forEach((q, i) => { const age = st.last.length - 1 - i; g.globalAlpha = Math.max(0.15, 1 - age / 40); g.beginPath(); g.arc(sx(q.x), ys(target(q)), age ? 2.6 : 4.5, 0, 7); g.fillStyle = col(q); g.fill(); g.globalAlpha = 1; });
      if (cur && st.n < 60) { const X = sx(cur.x), y0 = ys(value(m, cur.x)), y1 = ys(target(cur)); g.strokeStyle = col(cur); g.lineWidth = 2.2; g.beginPath(); g.moveTo(X, y0); g.lineTo(X, y1); g.moveTo(X, y1); g.lineTo(X - 5, y1 + Math.sign(y0 - y1) * 8); g.moveTo(X, y1); g.lineTo(X + 5, y1 + Math.sign(y0 - y1) * 8); g.stroke(); }   // its pull
      g.strokeStyle = C.fg; g.lineWidth = 2.6; g.beginPath(); for (let x = 0; x <= LEN + 1e-9; x += 0.05) (x ? g.lineTo(sx(x), ys(value(m, x))) : g.moveTo(sx(x), ys(value(m, x)))); g.stroke();
      richLine(g, sx(LEN - 0.45), ys(value(m, LEN - 0.45)) - 11, 16, [['v'], ['p', { sub: true }]], { bold: true, color: C.fg });   // (the prediction named on the plot, not by its colour)
    });
    const by = H - 40, bh = 30, bm = Math.max(1, ...st.bins);   // how many cars every km of road has received
    st.bins.forEach((n, i) => { const xa = sx(i) + 2, xb = sx(i + 1) - 2, hh = n / bm * bh; g.fillStyle = C.line; g.fillRect(xa, by + bh - hh, xb - xa, hh); g.font = '11px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.dim; if (n) g.fillText(String(n), (xa + xb) / 2, by + bh - hh - 3); });
    g.font = '12px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.dim; g.fillText('cars received by every km of road', X0, by - 2);
    richLine(g, 14, 22, 15, [['two prediction curves for the whole road, trained on the same cars, one car at a time', { color: C.fg }], [SMOOTH ? `: bumps ${WID.toFixed(2)} km wide` : '', { color: C.accent }]], { align: 'left', bold: true });
    richLine(g, 14, 42, 13, [['v', { color: C.dim }], ['p', { color: C.dim, sub: true }], [': the prediction; dashed: the average speed at each place; dots: the targets of the last cars picked', { color: C.dim }]], { align: 'left' });
    const info = [[`cars: ${st.n}    places picked twice: 0`, { color: C.dim }]];
    const w = richLine(g, 0, 22, 14, info, { align: 'left', draw: false }); richLine(g, W - 14 - w, 22, 14, info, { align: 'left' });
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (st.playing && st.n < NMAX) { st.tau += dt * rateAt(st.n); let k = 0; while (st.tau >= 1 && st.n < NMAX && k++ < 50) { step(); st.tau -= 1; } draw(); }
    raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const btn = h('button', { style: 'min-width:2.4em', onclick: () => { st.playing = !st.playing; btn.textContent = st.playing ? '⏸' : '▶'; } }, '⏸');
  const again = h('button', { onclick: () => { restart(); st.playing = true; btn.textContent = '⏸'; draw(); } }, 'again');
  const tlabel = h('span', { style: 'min-width:5.5em' }, `t = ${(t * 60).toFixed(1)} min`);
  const tslider = h('input', { type: 'range', min: 0, max: 1, step: 0.005, value: t / T, style: 'width:14em', oninput: e => { t = +e.target.value * T; tlabel.textContent = `t = ${(t * 60).toFixed(1)} min`; restart(); st.playing = true; btn.textContent = '⏸'; draw(); } });
  const sec = el.closest('section'), deck = el.closest('.reveal');
  el.style.width = W + 'px'; el.append(canvas, h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'time'), tslider, tlabel, btn, again));
  if (SMOOTH) {   // the width of the bumps
    const wlabel = h('span', { style: 'min-width:4.5em' }, `${WID.toFixed(2)} km`);
    const wslider = h('input', { type: 'range', min: 0.05, max: 3, step: 0.05, value: WID, style: 'width:14em', oninput: e => { setWidth(+e.target.value); wlabel.textContent = `${WID.toFixed(2)} km`; restart(); st.playing = true; btn.textContent = '⏸'; draw(); } });
    el.append(h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'width of the bumps'), wslider, wlabel));
  }
  if (isPrint()) { while (st.n < NMAX) step(); draw(); return; }
  draw();
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { if (st.n >= NMAX) restart(); run(); } else st.on = false; });
  if (sec?.classList.contains('present')) run();
}

// ---- the prediction over place and time: a surface, trained one car at a time ----
// Every car is picked at a random moment of the run and a random place where cars are at that moment; the prediction
// v_p(x, t) is a sum of bumps over place and time around 70 km/h, and each car pulls it towards its own speed near its own
// place and time. In 3D: place and time on the floor, speed up. The colour of the surface is the predicted speed (blue 50,
// yellow 100), fading into the floor where no cars ever come; the net: the average speed v̄(x, t), where there are cars. Drag to turn the view.
// It starts as the picture of 'curve': from the side, the prediction at one moment t0 (trained there with n_pre cars), the average
// speed then (dashed) and the last cars. Fragment "1": the camera turns, the time axis comes in, and the surface unfolds from the
// moment t0 to the whole run; then it is trained one car at a time, at any moment.
function mountSurface(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 460, T = cfg.T ?? 0.11, NMAX = cfg.n ?? 12000, BASE = 70;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  // the model: bumps BX km and BT hours wide, on a grid DX × DT; SUM ≈ Σφ² at a point (keeps the step the same for every width).
  // The slider sets BX; BT follows in proportion (the same smoothness along place and time).
  const BX0 = cfg.bump ?? 0.7, BT0 = (cfg.bump_t ?? 0.07) * T;
  let BX, BT, DX, DT, CX, CT, NX, NT, SUM, a;
  const setWidth = w => {
    BX = w; BT = BT0 * w / BX0; DX = BX / 1.2; DT = BT / 1.2;
    CX = Array.from({ length: Math.round((LEN + 2) / DX) + 1 }, (_, j) => -1 + j * DX); CT = Array.from({ length: Math.round((T + 4 * BT) / DT) + 1 }, (_, j) => -2 * BT + j * DT);
    NX = CX.length; NT = CT.length; SUM = Math.PI * (BX / DX) * (BT / DT); a = new Float64Array(NX * NT);
  };
  setWidth(BX0);
  const win = (x, t) => [Math.max(0, Math.ceil((x - CX[0] - 4 * BX) / DX)), Math.min(NX - 1, Math.floor((x - CX[0] + 4 * BX) / DX)), Math.max(0, Math.ceil((t - CT[0] - 4 * BT) / DT)), Math.min(NT - 1, Math.floor((t - CT[0] + 4 * BT) / DT))];
  const value = (x, t) => { const [i0, i1, j0, j1] = win(x, t); let s = BASE; for (let i = i0; i <= i1; i++) { const ex = (x - CX[i]) ** 2 / (2 * BX * BX); for (let j = j0; j <= j1; j++) s += a[i * NT + j] * Math.exp(-ex - (t - CT[j]) ** 2 / (2 * BT * BT)); } return s; };
  // st.n: all the cars so far; st.k: the ones at any moment (after the PRE at the moment T0); st.stage: the fragment; st.e: how
  // far the picture has unfolded (0: from the side, the moment T0 only; 1: the whole run in 3D)
  const T0 = (cfg.t0 ?? 0.273) * T, PRE = cfg.n_pre ?? 3000, UNF = 2.8;
  const st = { n: 0, k: 0, tau: 0, on: false, playing: true, last: [], stage: 0, e: 0, pre: true };   // pre: it started from the curve at T0
  let r = rng(cfg.seed ?? 9);
  function step(t, eta) {   // one car at the moment t, at a random place where cars are then: a gradient step at its place and time
    const c = pickCar(r, t), [i0, i1, j0, j1] = win(c.x, t), e = value(c.x, t) - V[c.k];
    for (let i = i0; i <= i1; i++) { const ex = (c.x - CX[i]) ** 2 / (2 * BX * BX); for (let j = j0; j <= j1; j++) a[i * NT + j] -= eta * e * Math.exp(-ex - (t - CT[j]) ** 2 / (2 * BT * BT)); }
    st.last.push({ ...c, t }); if (st.last.length > 80) st.last.shift(); st.n++;
  }
  const stepAll = () => { step(r() * T, 0.255 / SUM / (1 + st.k / 3000)); st.k++; };   // a car at a random moment of the run
  const restart = (pre = true) => {   // pre: the prediction at the moment T0, as the curve of the slide before left it; else flat, all from the start
    a = new Float64Array(NX * NT); st.n = 0; st.k = 0; st.tau = 0; st.last = []; r = rng(cfg.seed ?? 9); st.pre = pre;
    if (pre) for (let n = 0; n < PRE; n++) step(T0, 0.255 / SUM / (1 + n / 500));
  };
  restart();
  // the mesh over place × time, what is fixed on it (how many cars there are, the average speed), and the camera
  const MX = 56, MT = 28, xs = i => i / MX * LEN, ts = j => j / MT * T;
  const tot = [], vb = [];
  for (let j = 0; j <= MT; j++) for (let i = 0; i <= MX; i++) { const r0 = dens(KINDS[0], xs(i), ts(j)), r1 = dens(KINDS[1], xs(i), ts(j)); tot.push(r0 + r1); vb.push(r0 + r1 > 1e-9 ? (r0 * V[0] + r1 * V[1]) / (r0 + r1) : NaN); }
  // the camera: turned by az about the vertical, tilted by elv (0: from the side, 90: from straight above); drag to turn it
  const LX = 1.7, LY = 0.62, LZ = 0.36, AZ0 = cfg.azim ?? -10, EL0 = cfg.elev ?? 60;   // (the place axis long, so that the picture uses the width)
  let az = AZ0, elv = EL0, ca, sa, ce, se, SC, OX, OY, scMax = Infinity, order = [], ax = {};
  const world = (x, t, v) => [(x / LEN - 0.5) * LX, (t / T - 0.5) * LY, (v - 40) / 70 * LZ];
  const raw = (x, t, v) => { const [u, w, z] = world(x, t, v); return [u * ca - w * sa, -((u * sa + w * ca) * se + z * ce)]; };
  const P = (x, t, v) => { const [X, Y] = raw(x, t, v); return [OX + X * SC, OY + Y * SC]; };
  const depth = (x, t) => { const [u, w] = world(x, t, 40); return u * sa + w * ca; };   // along the line of sight, on the floor: larger is farther
  function setCam() {
    const r = Math.PI / 180; ca = Math.cos(az * r); sa = Math.sin(az * r); ce = Math.cos(elv * r); se = Math.sin(elv * r);
    const cs = []; for (const x of [0, LEN]) for (const t of [0, T]) for (const v of [40, 112]) cs.push(raw(x, t, v));
    const x0 = Math.min(...cs.map(c => c[0])), x1 = Math.max(...cs.map(c => c[0])), y0 = Math.min(...cs.map(c => c[1])), y1 = Math.max(...cs.map(c => c[1]));
    SC = Math.min(scMax, (W - 160) / (x1 - x0), (H - 110) / (y1 - y0)); OX = W / 2 - (x0 + x1) / 2 * SC; OY = (62 + H - 48) / 2 - (y0 + y1) / 2 * SC;
    order = []; for (let j = 0; j < MT; j++) for (let i = 0; i < MX; i++) order.push([i, j, depth(xs(i + 0.5), ts(j + 0.5))]);
    order.sort((p, q) => q[2] - p[2]);   // the far cells first
    ax.t = depth(LEN / 2, 0) <= depth(LEN / 2, T) ? 0 : T; ax.x = depth(0, T / 2) < depth(LEN, T / 2) - 1e-9 ? 0 : LEN;   // the near edges of the floor (from the side: the speeds on the left)
  }
  const ease = u => u * u * (3 - 2 * u);
  const fitAt = (a1, e1) => { az = a1; elv = e1; scMax = Infinity; setCam(); return SC; }, SC0 = fitAt(AZ0, EL0), SC2 = fitAt(0, 0);
  const camAt = e => { const E = ease(e); az = AZ0 * E; elv = EL0 * E; scMax = SC2 + (SC0 - SC2) * E; setCam(); };   // from the side (the picture of 'curve') to the first 3D view; (turning never enlarges it beyond that view)
  camAt(0);
  const FLOOR = LIGHT ? [226, 229, 234] : [39, 43, 52], CY = [242, 177, 52], CB = [90, 176, 255];
  const mix = (p, q, f) => p.map((c, k) => c + (q[k] - c) * f), rgb = c => `rgb(${c[0] | 0} ${c[1] | 0} ${c[2] | 0})`;
  function draw() {
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    const val = []; for (let j = 0; j <= MT; j++) for (let i = 0; i <= MX; i++) val.push(value(xs(i), ts(j)));
    const at = (i, j) => j * (MX + 1) + i, E = ease(st.e), lo = T0 * (1 - E), hi = T0 + (T - T0) * E;   // the part of the run shown: from T0 out to all of it
    const vAt = (i, tt) => { const f = Math.min(MT - 1e-9, tt / T * MT), j = Math.floor(f), u = f - j; return val[at(i, j)] + u * (val[at(i, j + 1)] - val[at(i, j)]); }, pt = (i, tt) => P(xs(i), tt, vAt(i, tt));
    // the floor, under everything
    const fl = [[0, 0], [LEN, 0], [LEN, T], [0, T]].map(([x, t]) => P(x, t, 40));
    g.beginPath(); fl.forEach(([X, Y], k) => (k ? g.lineTo(X, Y) : g.moveTo(X, Y))); g.closePath(); g.fillStyle = rgb(FLOOR); g.fill();
    for (const [i, j] of order) {   // the surface: coloured by the predicted speed, fading where no cars ever come
      const ta = Math.max(ts(j), lo), tb = Math.min(ts(j + 1), hi); if (tb <= ta) continue;   // (while it unfolds: the part of the cell shown)
      const q = [pt(i, ta), pt(i + 1, ta), pt(i + 1, tb), pt(i, tb)], v = (val[at(i, j)] + val[at(i + 1, j)] + val[at(i + 1, j + 1)] + val[at(i, j + 1)]) / 4;
      const dn = (tot[at(i, j)] + tot[at(i + 1, j)] + tot[at(i + 1, j + 1)] + tot[at(i, j + 1)]) / 4, f = Math.min(1, dn / 0.3);
      const col = mix(FLOOR, mix(CB, CY, Math.max(0, Math.min(1, (v - 50) / 50))), 0.25 + 0.75 * f);
      g.beginPath(); q.forEach(([X, Y], k) => (k ? g.lineTo(X, Y) : g.moveTo(X, Y))); g.closePath(); g.fillStyle = rgb(col); g.fill(); g.strokeStyle = rgb(col); g.lineWidth = 0.8; g.stroke();
      const jl = j % 4 === 0 && ta === ts(j);
      if (i % 4 === 0 || jl) { g.strokeStyle = rgb(mix(col, FLOOR, 0.45)); g.lineWidth = 1; g.beginPath(); if (i % 4 === 0) { g.moveTo(...q[0]); g.lineTo(...q[3]); } if (jl) { g.moveTo(...q[0]); g.lineTo(...q[1]); } g.stroke(); }
    }
    g.strokeStyle = C.fg; g.lineWidth = 1.4; g.globalAlpha = 0.85 * E;   // the average speed, where there are cars (in the part shown)
    for (let j = 0; j <= MT; j += 2) { if (ts(j) < lo - 1e-9 || ts(j) > hi + 1e-9) continue; g.beginPath(); let on = false; for (let i = 0; i <= MX; i++) { if (tot[at(i, j)] < 0.3) { on = false; continue; } const [X, Y] = P(xs(i), ts(j), vb[at(i, j)]); if (on) g.lineTo(X, Y); else g.moveTo(X, Y); on = true; } g.stroke(); }
    for (let i = 0; i <= MX; i += 4) { g.beginPath(); let on = false; for (let j = 0; j <= MT; j++) { if (tot[at(i, j)] < 0.3 || ts(j) < lo - 1e-9 || ts(j) > hi + 1e-9) { on = false; continue; } const [X, Y] = P(xs(i), ts(j), vb[at(i, j)]); if (on) g.lineTo(X, Y); else g.moveTo(X, Y); on = true; } g.stroke(); }
    g.globalAlpha = 1;
    // the moment T0 as the slide before showed it: the prediction (white) and the average speed (dashed), which give way to the
    // surface and the net (the white line goes once the cars at other moments come in)
    const aS = st.pre ? Math.max(0, 1 - st.k / 40) : 0, aD = 1 - E;
    if (aD > 0) { g.setLineDash([7, 5]); g.strokeStyle = C.dim; g.lineWidth = 2; for (let x = 0; x < LEN; x += 0.05) { const p0 = vbarAt(x, T0), p1 = vbarAt(x + 0.05, T0), al = Math.min(1, Math.min(p0.tot, p1.tot) / 0.4); if (al < 0.03) continue; g.globalAlpha = al * aD; g.beginPath(); g.moveTo(...P(x, T0, p0.v)); g.lineTo(...P(x + 0.05, T0, p1.v)); g.stroke(); } g.setLineDash([]); g.globalAlpha = 1; }
    if (aS > 0) { g.globalAlpha = aS; g.strokeStyle = C.fg; g.lineWidth = 2.6; g.beginPath(); for (let x = 0; x <= LEN + 1e-9; x += 0.05) { const [X, Y] = P(x, T0, value(x, T0)); if (x) g.lineTo(X, Y); else g.moveTo(X, Y); } g.stroke();
      const [Xl, Yl] = P(LEN - 0.45, T0, value(LEN - 0.45, T0)); richLine(g, Xl, Yl - 11, 16, [['v'], ['p', { sub: true }]], { bold: true, color: C.fg }); g.globalAlpha = 1; }
    st.last.forEach((c, k) => { const age = st.last.length - 1 - k, [X, Y] = P(c.x, c.t, V[c.k]); g.globalAlpha = Math.max(0.2, 1 - age / 80); g.beginPath(); g.arc(X, Y, age ? 2.4 : 4.5, 0, 7); g.fillStyle = k >= 0 ? (c.k ? C.blue : C.accent) : C.fg; g.fill(); g.globalAlpha = 1; });
    // the axes, outside the near edges of the floor, and the speeds up from the far corner
    g.font = '12px Inter, Arial'; g.fillStyle = C.dim; g.textAlign = 'center'; g.textBaseline = 'middle';
    const out = (s, p, q, k, inner = 0) => {   // the text s next to the edge point p, away from the floor (towards q), k pixels out
      let dx = q[0] - p[0], dy = q[1] - p[1]; const n = Math.hypot(dx, dy); if (n < 1e-6) { dx = 0; dy = 1; } else { dx /= n; dy /= n; }
      const d = k + Math.abs(dx) * (g.measureText(s).width / 2 + inner) + Math.abs(dy) * (inner ? 20 : 6); g.fillText(s, p[0] + dx * d, p[1] + dy * d);
    };
    const tO = ax.t ? 1.2 * T : -0.2 * T, xO = ax.x ? 1.1 * LEN : -0.1 * LEN;
    const room = (p, q, w) => Math.abs(q[0] - p[0]) > w + 8 || Math.abs(q[1] - p[1]) > 18;   // (labels that would overlap are left out)
    if (room(P(0, ax.t, 40), P(2, ax.t, 40), 16)) {
      for (let x = 0; x <= LEN; x += 2) out(String(x), P(x, ax.t, 40), P(x, tO, 40), 8);
      out('place x (km)', P(LEN / 2, ax.t, 40), P(LEN / 2, tO, 40), 8, 16);
    }
    if (room(P(ax.x, 0, 40), P(ax.x, 2 / 60, 40), 40)) {
      for (let m = 0; m <= T * 60 + 1e-9; m += 2) out(`${m} min`, P(ax.x, m / 60, 40), P(xO, m / 60, 40), 8);
      out('time t', P(ax.x, T / 2, 40), P(xO, T / 2, 40), 8, 46);
    }
    g.textBaseline = 'alphabetic';
    if (ce > 0.2) {
      const fx = LEN - ax.x, ft = T - ax.t, [Xa, Ya] = P(fx, ft, 40), [Xb, Yb] = P(fx, ft, 110), lf = Xa < W / 2, sg = lf ? -1 : 1;
      g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(Xa, Ya); g.lineTo(Xb, Yb); g.stroke();
      g.textAlign = lf ? 'right' : 'left'; for (const v of [50, 100]) { const [X, Y] = P(fx, ft, v); g.beginPath(); g.moveTo(X + 4 * sg, Y); g.lineTo(X, Y); g.stroke(); g.fillText(String(v), X + 7 * sg, Y + 4); }
      g.fillText('km/h', Xb + 7 * sg, Yb - 6);
    }
    if (st.e < 0.5) {   // (the words of the slide before, for the picture from the side)
      richLine(g, 14, 22, 15, [[`one prediction curve for the whole road, at t = ${(T0 * 60).toFixed(1)} min`, { color: C.fg }]], { align: 'left', bold: true });
      richLine(g, 14, 42, 13, [['v', { color: C.dim }], ['p', { color: C.dim, sub: true }], [': the prediction; dashed: the average speed at each place; dots: the last cars picked', { color: C.dim }]], { align: 'left' });
    } else {
      richLine(g, 14, 22, 15, [['one prediction over place and time, trained one car at a time', { color: C.fg }]], { align: 'left', bold: true });
      let lx = 14; lx += richLine(g, lx, 42, 13, [['surface: the predicted speed v', { color: C.dim }], ['p', { color: C.dim, sub: true }], ['(x, t):  50 ', { color: C.dim }]], { align: 'left' });
      const gr = g.createLinearGradient(lx, 0, lx + 70, 0); gr.addColorStop(0, rgb(CB)); gr.addColorStop(1, rgb(CY)); g.fillStyle = gr; g.fillRect(lx, 33, 70, 10); lx += 74;   // the colours of the speeds
      richLine(g, lx, 42, 13, [['100 km/h; the net: the average speed; dots: the last cars picked', { color: C.dim }]], { align: 'left' });
    }
    const info = [[`cars: ${st.n}`, { color: C.dim }]], wi = richLine(g, 0, 22, 14, info, { align: 'left', draw: false }); richLine(g, W - 14 - wi, 22, 14, info, { align: 'left' });
  }
  const rateAt = n => (n < 10 ? 2 : Math.min(900, 2 * Math.pow(1.1, n - 10)));   // cars per second: the first slowly, then faster
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (st.stage >= 1 && st.e < 1) { st.e = Math.min(1, st.e + dt / UNF); camAt(st.e); if (st.e >= 1) ctl.style.visibility = ''; draw(); }   // unfolding
    else if (st.stage >= 1 && st.playing && st.k < NMAX) { st.tau += dt * rateAt(st.k); let k = 0; while (st.tau >= 1 && st.k < NMAX && k++ < 60) { stepAll(); st.tau -= 1; } draw(); }
    raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const btn = h('button', { style: 'min-width:2.4em', onclick: () => { st.playing = !st.playing; btn.textContent = st.playing ? '⏸' : '▶'; } }, '⏸');
  const fresh = () => { restart(false); st.playing = true; btn.textContent = '⏸'; draw(); };   // a flat prediction, trained from the start
  const again = h('button', { onclick: fresh }, 'again');
  const wlabel = h('span', { style: 'min-width:4.2em' }, `${BX0.toFixed(2)} km`);
  const wslider = h('input', { type: 'range', min: 0.2, max: 3, step: 0.05, value: BX0, style: 'width:10em', oninput: e => { setWidth(+e.target.value); wlabel.textContent = `${BX.toFixed(2)} km`; fresh(); } });
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const ctl = h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, btn, again, h('label', { style: 'margin-left:1em' }, 'width of the bumps'), wslider, wlabel, h('span', { style: `color:${C.dim}; font-size:13px; margin-left:1em` }, 'drag the picture to turn it, double-click to go back'));
  el.style.width = W + 'px'; el.append(canvas, ctl);
  if (isPrint()) { st.stage = 1; st.e = 1; camAt(1); while (st.k < NMAX) stepAll(); draw(); return; }
  const setStage = (s, animate) => {   // 0: from the side, at T0; 1: unfolded (with the arrow key: unfolding, then training)
    if (s >= 1) { if (!animate || st.stage < 1) { st.e = animate ? 0 : 1; camAt(st.e); } if (st.k >= NMAX) restart(); }
    else { restart(); st.e = 0; camAt(0); }
    st.stage = s; ctl.style.visibility = st.stage >= 1 && st.e >= 1 ? '' : 'hidden'; draw();
  };
  let drag = null;   // drag sideways: about the vertical; up and down: from the side to straight above
  canvas.style.cursor = 'grab'; canvas.style.touchAction = 'none';
  canvas.addEventListener('pointerdown', e => { if (st.stage < 1 || st.e < 1) return; drag = [e.clientX, e.clientY, az, elv]; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing'; e.preventDefault(); });
  canvas.addEventListener('pointermove', e => { if (!drag) return; const k = 0.35 * W / canvas.getBoundingClientRect().width; az = drag[2] + (e.clientX - drag[0]) * k; elv = Math.max(0, Math.min(90, drag[3] + (e.clientY - drag[1]) * k)); setCam(); draw(); });
  const up = () => { drag = null; canvas.style.cursor = 'grab'; };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('dblclick', () => { if (st.e < 1) return; camAt(1); draw(); });
  setStage(stageOf(sec), false);
  for (const type of ['fragmentshown', 'fragmenthidden'])
    deck?.addEventListener(type, ev => { if (canvas.isConnected && sec?.contains(ev.fragment)) { const s = stageOf(sec); if (s !== st.stage) { setStage(s, true); run(); } } });
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { setStage(stageOf(sec), false); run(); } else st.on = false; });
  if (sec?.classList.contains('present')) run();
}
