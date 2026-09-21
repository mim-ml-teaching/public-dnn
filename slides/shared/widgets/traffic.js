// Why the velocity of a mixture is the weighted average of the velocities of its parts: cars on a road.
// Two platoons of cars on a road, each moving at its own speed: yellow fast (100 km/h), blue slow (50 km/h); the
// yellow ones start behind and overtake in their own lane, at the marked place of the road ("here").
// mode 'intro': what the curves over the road are: how many cars of each kind (and all of them) there are per km
//               around each place of the road, at the moment shown. A band marks the km of road around "here", and
//               the cars in it are counted; the heights of the curves there (the dots, read on the axis) are about
//               these counts. (Not the number of cars that pass a place per hour: at the same number per km, a fast
//               car passes a place more often than a slow one.)
// mode 'hint':  top: the cars as they are, the curves, and the numbers of cars per km here. Bottom: the same cars,
//               but we cannot tell their kinds apart: every car moves with one speed at its place, the average of the
//               two speeds weighted by the number of cars of each kind there, v̄(x) = Σ ρ_k(x) v_k / Σ ρ_k(x), worked
//               out for "here". The cars that pass a place per hour (density × speed) add up, ρ v̄ = Σ ρ_k v_k, so the
//               grey crowd has the same density as above at all times, although no grey car overtakes another: the
//               same crowd, other paths. (Each grey car keeps the share of the crowd ahead of it, so its position is
//               computed exactly: x(t) = F_t⁻¹(F_0(x(0))), F_t the cumulative distribution of the total density.)
//               The two pictures are two canvases, with `question` (a text) between them. With a fragment
//               <span class="fragment" data-stage="1"> on the slide, the lower picture comes only with the arrow key.
// mode 'fit':   a photo of the road: every car as a dot at its place and its own speed, and the least-squares fit of one speed per
//               place. At a place the squared errors ρ_yellow (100 − v)² + ρ_blue (50 − v)² are smallest for v the average of the two
//               speeds weighted by the cars per km of each kind there: the speed of the grey cars of the hint, found without counting.
// The numbers are rounded to 0.1 car per km, and the speed is worked out from the numbers as shown.
// config: { mode: 'hint', width: 1200, height: 300 (intro), question (hint), gate: 7.5 (km: the place "here"),
//           T: 0.11 (hours of traffic), dur: 9000 (ms per run), print_t }
import { C, h, isPrint, loopPlayer } from './util.js';
import { richLine } from './reschain.js';

const LEN = 14, KINDS = [   // the road is LEN km long; the two platoons: number of cars, where they start and how spread out (km), speed (km/h)
  { n: 10, mu: 1.5, sd: 0.9, v: 100 },
  { n: 12, mu: 4.5, sd: 1.1, v: 50 },
];
const SQ2PI = Math.sqrt(2 * Math.PI);
// the error function (Abramowitz and Stegun 7.1.26, error below 2·10⁻⁷), the normal cumulative distribution and its inverse
function erf(x) { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); }
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
function PhiInv(p) { let lo = -8, hi = 8; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (Phi(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; }
// densities (cars per km) and the cumulative count of the total, at the time t (hours)
const dens = (k, x, t) => { const z = (x - k.mu - k.v * t) / k.sd; return k.n * Math.exp(-z * z / 2) / (k.sd * SQ2PI); };
const total = (x, t) => KINDS.reduce((a, k) => a + dens(k, x, t), 0);
const cumul = (x, t) => KINDS.reduce((a, k) => a + k.n * Phi((x - k.mu - k.v * t) / k.sd), 0);
function where(count, t) { let lo = -10, hi = LEN + 20; for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (cumul(m, t) < count) lo = m; else hi = m; } return (lo + hi) / 2; }   // the place with `count` cars before it

export function mount(el, cfg) {
  const INTRO = cfg.mode === 'intro', FIT = cfg.mode === 'fit', ONE = INTRO || FIT, W = cfg.width || 1200, HERE = cfg.gate ?? 7.5, T = cfg.T ?? 0.11;
  // the canvases: one for the intro and the fit; for the hint one per picture (the lower one can wait for the arrow key)
  const H = INTRO ? cfg.height || 300 : FIT ? cfg.height || 230 : 196, HB = 178, mk = hh => h('canvas', { width: W, height: hh, style: `width:${W}px; height:${hh}px` });
  const canvas = mk(H), lowerCanvas = ONE ? null : mk(HB), gTop = canvas.getContext('2d'), gLow = lowerCanvas?.getContext('2d');
  let g = gTop;   // the canvas being drawn on
  const X0 = ONE ? 74 : 30, X1 = W - 30, sx = x => X0 + x / LEN * (X1 - X0);   // (in the intro and the fit room on the left for an axis)
  // the cars: on top, each kind at the quantiles of its platoon; below, the same starting places, without a kind
  const cars = KINDS.map((k, i) => Array.from({ length: k.n }, (_, j) => ({ x0: k.mu + k.sd * PhiInv((j + 0.5) / k.n), kind: i })));
  const grey = cars.flat().map(c => ({ count: cumul(c.x0, 0) }));   // what each grey car keeps: how many cars are behind it
  const COLS = [C.accent, C.blue], GREY = '#9aa1ae';
  let rhoMax = 0;   // the scale of the density curves: the largest total over the whole run
  for (let i = 0; i <= 40; i++) for (let x = 0; x <= LEN; x += 0.05) rhoMax = Math.max(rhoMax, total(x, i / 40 * T));
  const st = { t: 0 };
  // the layout: one picture (intro) or two, each on its canvas with a title and a legend, its density curves, and its road
  const P = FIT ? [{ top: 0, base: 0, road: [52, 90], lanes: [62, 80] }] : INTRO ? [{ top: 0, base: 222, road: [228, 270], lanes: [239, 259] }]
    : [{ top: 0, base: 140, road: [146, 188], lanes: [157, 177] }, { top: 0, base: 140, road: [146, 168], lanes: [157] }];
  const yOf = (p, rho) => p.base - rho / rhoMax * (p.base - p.top - 58);

  function curve(p, f, color, width, fill) {
    g.beginPath(); g.moveTo(sx(0), p.base);
    for (let x = 0; x <= LEN + 1e-9; x += 0.04) g.lineTo(sx(x), yOf(p, f(x)));
    g.lineTo(sx(LEN), p.base);
    if (fill) { g.fillStyle = fill; g.fill(); }
    g.strokeStyle = color; g.lineWidth = width; g.stroke();
  }
  function road(p) {
    const [a, b] = p.road;
    g.fillStyle = '#2d313a'; g.fillRect(X0 - 8, a, X1 - X0 + 16, b - a);
    g.strokeStyle = '#5a606c'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X0 - 8, a); g.lineTo(X1 + 8, a); g.moveTo(X0 - 8, b); g.lineTo(X1 + 8, b); g.stroke();
    if (p.lanes.length > 1) { g.setLineDash([10, 9]); g.strokeStyle = '#9aa1ae'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(X0 - 8, (a + b) / 2); g.lineTo(X1 + 8, (a + b) / 2); g.stroke(); g.setLineDash([]); }
  }
  function car(x, y, color) {   // a car seen from above, driving to the right
    const L = 12, Wd = 7, X = sx(x);
    if (X < X0 - 14 || X > X1 + 14) return;
    g.beginPath(); g.roundRect(X - L / 2, y - Wd / 2, L, Wd, 2.5); g.fillStyle = color; g.fill(); g.strokeStyle = '#15171c'; g.lineWidth = 1; g.stroke();
    g.fillStyle = 'rgba(21,23,28,0.55)'; g.fillRect(X + 1, y - Wd / 2 + 1.5, 2.6, Wd - 3);   // the windscreen
  }
  const dot = (p, rho, color) => { g.beginPath(); g.arc(sx(HERE), yOf(p, rho), 4, 0, 7); g.fillStyle = color; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke(); };
  const right = (y, pieces) => { const w = richLine(g, 0, y, 15, pieces, { align: 'left', draw: false }); richLine(g, W - 14 - w, y, 15, pieces, { align: 'left' }); };
  const one = v => (Math.round(v * 10) / 10).toFixed(1);   // a number of cars per km, as shown

  const hereLine = p => {   // the place "here"
    g.strokeStyle = C.fg; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(sx(HERE), p.top + 54); g.lineTo(sx(HERE), p.road[1] + 4); g.stroke(); g.setLineDash([]);
    g.font = '12px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.fg; g.fillText('here', sx(HERE), p.top + 50);
  };
  // the fit: the speeds from 40 to 110 km/h below the road; at a place the fit and how many cars per km there are in all
  const PT = 114, PB = 216, ys = v => PB - (v - 40) / 70 * (PB - PT);
  const fitAt = (x, t) => { const r = KINDS.map(k => dens(k, x, t)), tot = r[0] + r[1]; return { v: tot > 1e-9 ? (r[0] * KINDS[0].v + r[1] * KINDS[1].v) / tot : NaN, tot }; };
  function drawFit() {
    const t = st.t, minutes = t * 60, p = P[0];
    g = gTop; g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    const ax = X0 - 16; g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(ax, PB); g.lineTo(ax, PT); g.stroke();   // the axis of the speeds, a line at each of the two
    g.font = '12px Inter, Arial'; g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillStyle = C.dim;
    for (const v of [50, 100]) { const y = ys(v); g.strokeStyle = C.dim; g.beginPath(); g.moveTo(ax - 4, y); g.lineTo(ax, y); g.stroke(); g.fillText(String(v), ax - 7, y); g.setLineDash([3, 5]); g.strokeStyle = C.line; g.beginPath(); g.moveTo(X0 - 8, y); g.lineTo(X1 + 8, y); g.stroke(); g.setLineDash([]); }
    g.textBaseline = 'alphabetic'; g.textAlign = 'right'; g.fillText('km/h', ax - 7, PT - 2);
    g.strokeStyle = C.fg; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(sx(HERE), p.road[0] - 4); g.lineTo(sx(HERE), PB + 4); g.stroke(); g.setLineDash([]);   // the place "here"
    g.font = '12px Inter, Arial'; g.fillStyle = C.fg; g.fillText('here', sx(HERE), p.road[0] - 8);
    road(p); cars.forEach((list, i) => list.forEach(c => car(c.x0 + KINDS[i].v * t, p.lanes[i], COLS[i])));
    for (let x = 0; x < LEN; x += 0.04) {   // the fit, fading out where there are no cars
      const a = fitAt(x, t), b = fitAt(x + 0.04, t), al = Math.min(1, Math.min(a.tot, b.tot) / 0.4); if (al < 0.02) continue;
      g.globalAlpha = al; g.strokeStyle = C.fg; g.lineWidth = 2.4; g.beginPath(); g.moveTo(sx(x), ys(a.v)); g.lineTo(sx(x + 0.04), ys(b.v)); g.stroke();
    }
    g.globalAlpha = 1;
    cars.forEach((list, i) => list.forEach(c => {   // every car: a dot at its place and its own speed, and its distance to the fit
      const x = c.x0 + KINDS[i].v * t; if (x < 0 || x > LEN) return;
      const X = sx(x), Y = ys(KINDS[i].v), f = fitAt(x, t);
      if (Number.isFinite(f.v)) { g.globalAlpha = 0.5; g.strokeStyle = COLS[i]; g.lineWidth = 1.2; g.beginPath(); g.moveTo(X, Y); g.lineTo(X, ys(f.v)); g.stroke(); g.globalAlpha = 1; }
      g.beginPath(); g.arc(X, Y, 4.2, 0, 7); g.fillStyle = COLS[i]; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.2; g.stroke();
    }));
    const fh = fitAt(HERE, t); if (Number.isFinite(fh.v) && fh.tot > 0.05) { g.beginPath(); g.arc(sx(HERE), ys(fh.v), 4.5, 0, 7); g.fillStyle = C.fg; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke(); }
    richLine(g, 14, 22, 15, [["each car's own speed, against where it is: "], ['yellow 100 km/h', { color: COLS[0] }], [', '], ['blue 50 km/h', { color: COLS[1] }]], { align: 'left', bold: true });
    let lx = 14; g.beginPath(); g.arc(lx + 5, 38, 4.2, 0, 7); g.fillStyle = C.dim; g.fill(); lx += 16;
    lx += richLine(g, lx, 42, 13, [['a car, at its own speed      ', { color: C.dim }]], { align: 'left' });
    g.strokeStyle = C.fg; g.lineWidth = 2.4; g.beginPath(); g.moveTo(lx, 38); g.lineTo(lx + 18, 38); g.stroke(); lx += 24;
    richLine(g, lx, 42, 13, [['the least-squares fit of speed against place: one speed per place', { color: C.dim }]], { align: 'left' });
    const r = KINDS.map(k => Math.round(dens(k, HERE, t) * 10) / 10), sum = Math.round((r[0] + r[1]) * 10) / 10;   // (worked out as on the hint, from the numbers per km rounded to 0.1)
    right(22, sum > 0 ? [['the fit here: ', { color: C.dim }], [`${Math.round((r[0] * KINDS[0].v + r[1] * KINDS[1].v) / sum)} km/h`, { color: C.fg, bold: true }]] : [['here: no cars at the moment', { color: C.dim }]]);
    g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`t = ${minutes.toFixed(1)} min`, W - 14, 42);
  }
  function draw() {
    if (FIT) return drawFit();
    const t = st.t, minutes = t * 60, top = P[0];
    g = gTop; g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    if (INTRO) {   // the km of road around "here", and the axis of the curves
      const xa = sx(HERE - 0.5), xb = sx(HERE + 0.5), ya = yOf(top, rhoMax) - 4, yb = top.road[1] + 6;
      g.fillStyle = 'rgba(231,233,238,0.07)'; g.fillRect(xa, ya, xb - xa, yb - ya);
      g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(xa, ya); g.lineTo(xa, yb + 6); g.moveTo(xb, ya); g.lineTo(xb, yb + 6); g.moveTo(xa, yb + 3); g.lineTo(xb, yb + 3); g.stroke();
      g.font = '13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.dim; g.fillText('1 km', (xa + xb) / 2, yb + 20);
      const ax = X0 - 16; g.strokeStyle = C.dim; g.beginPath(); g.moveTo(ax, top.base); g.lineTo(ax, yOf(top, 8)); g.stroke();
      g.textAlign = 'right'; g.textBaseline = 'middle';
      for (let r = 0; r <= 8; r += 2) { const y = yOf(top, r); g.beginPath(); g.moveTo(ax - 4, y); g.lineTo(ax, y); g.stroke(); g.fillText(String(r), ax - 7, y); }
      g.textBaseline = 'alphabetic';
    }
    hereLine(top);
    // top: the density of each kind and the total, the cars in their lanes, and where the curves are here
    curve(top, x => dens(KINDS[0], x, t), COLS[0], 1.6, 'rgba(242,177,52,0.12)');
    curve(top, x => dens(KINDS[1], x, t), COLS[1], 1.6, 'rgba(90,176,255,0.12)');
    curve(top, x => total(x, t), C.fg, 2.2);
    road(top);
    cars.forEach((list, i) => list.forEach(c => car(c.x0 + KINDS[i].v * t, top.lanes[i], COLS[i])));
    const rho = KINDS.map(k => dens(k, HERE, t));
    dot(top, rho[0], COLS[0]); dot(top, rho[1], COLS[1]); dot(top, rho[0] + rho[1], C.fg);
    // the titles and the legends
    richLine(g, 14, top.top + 22, 15, [['each car drives at its own speed: '], ['yellow 100 km/h', { color: COLS[0] }], [', '], ['blue 50 km/h', { color: COLS[1] }]], { align: 'left', bold: true });
    const swatch = (x, y, color, width) => { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.moveTo(x, y - 4); g.lineTo(x + 18, y - 4); g.stroke(); return x + 24; };
    let lx = 14 + richLine(g, 14, top.top + 42, 13, [['cars per km: ', { color: C.dim }]], { align: 'left' });
    lx = swatch(lx, top.top + 42, COLS[0], 2); lx += richLine(g, lx, top.top + 42, 13, [['yellow   ', { color: C.dim }]], { align: 'left' });
    lx = swatch(lx, top.top + 42, COLS[1], 2); lx += richLine(g, lx, top.top + 42, 13, [['blue   ', { color: C.dim }]], { align: 'left' });
    lx = swatch(lx, top.top + 42, C.fg, 2.6); richLine(g, lx, top.top + 42, 13, [['all', { color: C.dim }]], { align: 'left' });
    if (INTRO) {   // the cars in the km around here
      const n = cars.map((list, i) => list.filter(c => Math.abs(c.x0 + KINDS[i].v * t - HERE) <= 0.5).length);
      right(top.top + 22, [['in this km now: ', { color: C.dim }], [`${n[0]} yellow`, { color: COLS[0] }], [' + ', { color: C.dim }], [`${n[1]} blue`, { color: COLS[1] }], [` = ${n[0] + n[1]} cars`, { color: C.fg }]]);
      g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`t = ${minutes.toFixed(1)} min`, W - 14, H - 12);
    } else {   // the numbers per km here; below, the one speed that all the cars here drive at, worked out from them
      const r = rho.map(v => Math.round(v * 10) / 10), sum = Math.round((r[0] + r[1]) * 10) / 10;
      right(top.top + 22, [['here: ', { color: C.dim }], [one(r[0]), { color: COLS[0] }], [' + ', { color: C.dim }], [one(r[1]), { color: COLS[1] }], [` = ${one(sum)} cars per km`, { color: C.fg }]]);
      g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`t = ${minutes.toFixed(1)} min`, W - 14, top.top + 42);
      // the lower picture: the total density (the same curve), the grey cars, each at the place that keeps the count of the cars behind it
      g = gLow; g.fillStyle = C.bg2; g.fillRect(0, 0, W, HB);
      hereLine(P[1]);
      curve(P[1], x => total(x, t), C.fg, 2.2, 'rgba(231,233,238,0.08)');
      road(P[1]);
      for (const c of grey) car(where(c.count, t), P[1].lanes[0], GREY);
      dot(P[1], rho[0] + rho[1], C.fg);
      richLine(g, 14, P[1].top + 22, 15, [['the same cars, but we cannot tell their kinds apart: at each place, all of them drive at one speed']], { align: 'left', bold: true });
      lx = 14 + richLine(g, 14, P[1].top + 42, 13, [['cars per km: ', { color: C.dim }]], { align: 'left' });
      lx = swatch(lx, P[1].top + 42, C.fg, 2.6); richLine(g, lx, P[1].top + 42, 13, [['all: the same as above, at every moment', { color: C.dim }]], { align: 'left' });
      right(P[1].top + 42, sum > 0 ? [['here, all of them: (', { color: C.dim }], [`${one(r[0])} · ${KINDS[0].v}`, { color: COLS[0] }], [' + ', { color: C.dim }], [`${one(r[1])} · ${KINDS[1].v}`, { color: COLS[1] }], [`) / ${one(sum)} = `, { color: C.dim }], [`${Math.round((r[0] * KINDS[0].v + r[1] * KINDS[1].v) / sum)} km/h`, { color: C.fg, bold: true }]]
        : [['here: no cars at the moment', { color: C.dim }]]);
    }
  }
  const loop = loopPlayer({ dur: cfg.dur ?? 9000, hold: 2200, hold0: 700, alive: () => canvas.isConnected, step: u => { st.t = u * T; slider.value = u; draw(); } });
  const setBtn = () => { btn.textContent = loop.playing ? '⏸' : '▶'; };
  const btn = h('button', { style: 'min-width:2.4em', onclick: () => { if (loop.playing) loop.stop(); else loop.start(st.t / T >= 1 ? 0 : st.t / T); setBtn(); } }, '▶');
  const slider = h('input', { type: 'range', min: 0, max: 1, step: 0.002, value: 0, style: 'width:14em', oninput: e => { loop.stop(); setBtn(); st.t = +e.target.value * T; draw(); } });
  el.classList.add('widget'); el.style.width = W + 'px';
  const sec = el.closest('section'), deck = el.closest('.reveal');
  // the hint: the question between the two pictures, and the lower picture, which with a stage fragment on the slide waits for the arrow key
  const lower = ONE ? null : h('div', { style: `transition:opacity 0.45s; margin-top:${cfg.question ? 0 : 6}px` }, lowerCanvas);
  const staged = !!lower && !isPrint() && !!sec?.querySelector('.fragment[data-stage]');
  const showLower = () => { if (lower) lower.style.opacity = !staged || Math.max(0, ...[...sec.querySelectorAll('.fragment[data-stage].visible')].map(f => +f.dataset.stage)) >= 1 ? 1 : 0; };
  el.append(canvas, ...(ONE ? [] : [...(cfg.question ? [h('div', { class: 'question', style: 'font-size:1.15em; margin:0.45em 0' }, cfg.question)] : []), lower]),
    h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'time'), slider, btn));
  showLower();
  if (isPrint()) { st.t = (cfg.print_t ?? 0.55) * T; draw(); return; }
  draw();
  if (staged) for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys
    deck?.addEventListener(type, ev => { if (canvas.isConnected && ev.fragment?.dataset.stage && sec.contains(ev.fragment)) showLower(); });
  const start = () => { loop.stop(); st.t = 0; slider.value = 0; draw(); loop.start(0); setBtn(); };
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { showLower(); start(); } else { loop.stop(); setBtn(); } });
  if (sec?.classList.contains('present')) start();
}
export { LEN, KINDS, dens, PhiInv, where };   // (the guessing game uses the same road)
