// Flow matching when nobody gives us the velocity field: all we have is noise that we can sample and a data set.
// Pictures in the plane for the slides that follow "If we knew the velocity field".
// Setting: the noise is x0 ~ N(0, I). The simple path to a data point x1 is x_t = σ_t·x0 + t·x1 with
// σ_t = 1 − (1 − σ_min)·t (linear, "optimal transport"): p_t(x | x1) = N(t·x1, σ_t²·I), and its velocity field is
// u_t(x | x1) = (x1 − (1 − σ_min)·x) / σ_t; for a point that started at x0 this is x1 − (1 − σ_min)·x0, the direction
// from where it started to the data point. With a data set, the average of these simple velocities over the data
// points, weighted by how likely each one is given where we are (the posterior p(x1 | x_t = x) ∝ p_t(x | x1)), is the
// velocity field of the mixture of the simple paths. At t = 0 every data point is equally likely: a plain average.
//
// mode 'problem': a still. The time axis with five frames: the noise at t = 0, the data set (two moons) at t = 1 with
//                 a note what it stands for, and question marks in between (a faint one over the data set too: we have
//                 samples of it, not the distribution).
// mode 'single':  the target distribution is one data point. With view: '3d' the density is drawn as a surface over
//                 the plane, seen from the front and above, until the camera comes down to the top view for the
//                 steps of training. With the arrow keys (fragments <span class="fragment" data-stage="1"> … "4"> on
//                 the slide):
//                   0  (before) N(0, I) and the data point;
//                   1  the field one can design: everything moves straight to the data point (the field on a grid,
//                      and the density, or in 2D the cloud of samples, carried along it, in a loop);
//                   2  a point sampled from the Gaussian;
//                   3  its direction to the data point;
//                   4  a network is trained on that, right here: sampled points on their way, the network's output
//                      (thin, blue) on top of the direction (wide, accent colour); then the flow of the network.
// mode 'moons':   the target distribution is a data set, two moons. With the arrow keys:
//                   1  a point sampled from the Gaussian: which way should it go?
//                   2  a few samples of the target distribution, and the simple directions towards them;
//                   3  their average;
//                   4  a network is trained on the average of the simple directions; then the flow of the network.
// mode 'rows':    the data set (two moons), trained with empirical flow matching in two rows: below, the training steps (three
//                 of the sampled moments of a batch, the network against the targets); above, from time to time, the flow
//                 of the network as it is then, in one view (see mountRows).
// mode 'mix3d':   several data points, the mixture of the simple paths as a surface in 3D, in a loop from t = 0 to
//                 t = 1: one Gaussian per data point, each moving straight to its data point (marked with a pin), the
//                 surface their sum. By default the data points are two groups, both east of the start, in a warm and
//                 a cool family of colours: at first the whole mass moves east, then it splits; and the Gaussians end
//                 as separate bumps that still overlap at their feet (σ_min = 0.26): a mixture of Gaussians that can be
//                 told apart. The plane is turned (azimuth) so that the two groups stand apart. Two pictures side by
//                 side, at the same moment (one slider):
//                   'parts'  every Gaussian (its density divided by the number of data points, as in the mixture) in the
//                            colour of its data point, as solid hills: where they overlap, the highest one is seen (in
//                            the colours of all the parts that are about as high there, so at the start, where they are
//                            all the same, a mix of all); over them their sum as a cloak, a faint sheet with a net;
//                   'sum'    the mixture itself, coloured by the colours of the data points in the proportions of
//                            their parts at that place (the posterior p(x1 | x_t = x)).
//                 With velocity: true, steps with the arrow keys (fragments <span class="fragment" data-stage="1"> …
//                 "3"> on the slide), before them the loop as above:
//                   1  the camera comes down to the top view, where every Gaussian is a circle of one standard
//                      deviation, at t = 0; a point x, and the velocity of every Gaussian there, u_t(x | x1), in its
//                      colour (at t = 0 all the Gaussians are the same, so all of them count the same);
//                   2  the time runs to a sampled moment: where the Gaussians are then decides how much of each is at
//                      x, the posterior p(x1 | x_t = x), and so how much its velocity counts: the fainter the arrow,
//                      the less;
//                   3  their weighted average, the velocity of the mixture at x, in both pictures.
//                 After that the slider still moves the time, and the point x can be dragged.
//                 With sampling: true, the top view at the sampled moment, and samples of the mixture drawn the way it is
//                 made (fragments "1" … "4"): 1 a data point at random; 2 a point of its Gaussian (a sample of p_t);
//                 3 the weighted average there (its target); 4 again and again, first slowly, then faster: on the left the
//                 samples in the colour of the data point they came from, on the right with their targets. The parts of the
//                 formula on the slide with the classes hl-data, hl-cond, hl-est light up (class lit) with the steps.
//                 With cfm: true, the same samples (and more), on the left each with the arrow of the data point it came from
//                 (the targets of the conditional loss), on the right with the weighted average (the targets of empirical flow
//                 matching). It starts with a circle around x and a single sample in it: its arrow, the plain average of the arrows
//                 in the circle (thin, so far that one arrow) on the weighted average at x (wide). Fragment "1": more and more
//                 samples, and the average of the arrows near x goes to the weighted average.
// Heights in 3D: at every moment the shape of the density is true, but its peak grows only as (peak)^GAM; the true peak
// would grow from 0.16 to 1/(2π σ_min²).
// config: { mode, width, height, seed: 7, samples: 240 (of the noise), x0 (the point that the steps follow),
//           smin: 0.06 (σ_min), view: '2d' | '3d' (single), x1: [2.8, 1] (single), n: 200 (data points), fan: 10
//           (samples of the target that are drawn) (moons), stage (single, moons: stay in this stage, no arrow keys),
//           m, target_label (moons: the target over a batch of m data points that includes the one the point came from, and its name),
//           steps (of training: 600 | 1500), rate (training steps per
//           second, at most), sizes, freqs: 4, points: [[x, y], …], colors: ['#rrggbb', …], t_end: 1, elev: 32, azim: 28
//           (degrees), zmax: 2.6, panels: ['parts', 'sum'], gap: 16, sharp: 5 (how quickly the colours of the hills
//           separate), velocity, x: [1.3, 0.35], t_sample: 0.6, lam: 0.5 (length of the arrows: lam · σ_t · u, the
//           same at every moment), top_box (the part of the plane in the top view), sampling, n_samples: 70 | 20000 (about 1000 of them in the circle: the plain average ends within 3 % of the weighted one), cfm, n_start: 400, disc: 0.35 (mix3d), print_t,
//           moments: 16, per: 8, init: 5, pauses: [20, 400], first: 1.2, ramp: 0.85, play: 2.4 (rows: the moments of a batch and the
//           points at each; the steps after which the flow is shown; seconds: the first step, the factor per step, the flow from t = 0 to 1) }
import { LIGHT, mapHex } from '../theme.js';
import { C, h, isPrint } from './util.js';
import { rng, gauss, makeNet, forward, regressStep, TARGETS, sample } from './flowlib.js';
import { richLine, subscript } from './reschain.js';

const TICK = '#4a505c', HALO = 'rgba(12,14,18,0.55)', DATA = 'rgba(242,177,52,0.8)';
// the simple paths, for a given σ_min
function simplePaths(smin) {
  const sig = t => 1 - (1 - smin) * t;
  const condU = (t, x, y, d) => { const s = sig(t); return [(d[0] - (1 - smin) * x) / s, (d[1] - (1 - smin) * y) / s]; };
  // the average of the simple velocities at (t, x) for a data set of equally likely points, weighted by the posterior
  function averaged(data) {
    const K = data.length, e = new Float64Array(K);
    return (t, x, y) => {
      const s = sig(t); let mx = -Infinity, tot = 0, mxx = 0, myy = 0;
      for (let i = 0; i < K; i++) { const a = x - t * data[i][0], b = y - t * data[i][1]; e[i] = -(a * a + b * b) / (2 * s * s); if (e[i] > mx) mx = e[i]; }
      for (let i = 0; i < K; i++) { const w = Math.exp(e[i] - mx); tot += w; mxx += w * data[i][0]; myy += w * data[i][1]; }
      return [(mxx / tot - (1 - smin) * x) / s, (myy / tot - (1 - smin) * y) / s];   // the velocity towards the posterior mean of the data
    };
  }
  return { sig, condU, averaged };
}

// One scale for both axes: the plane [−xr, xr] × [−yr, yr] in a box of width W and height H whose left edge is at x0,
// top at y0. The same view can show the plane in 3D (setCam): turned by the azimuth az about the vertical axis (the
// x axis then points to the right and away from the viewer), seen from the front and from above under the elevation
// el (90°: from straight above, which is the 2D picture), heights z drawn upwards (p3), with the scale sc, the plane
// `lift` pixels lower and `shift` pixels to the right, to leave room for the heights. Without an azimuth the x axis
// stays horizontal on the screen, and sx and sy keep placing the points of the plane.
function view(W, H, yr, x0 = 0, y0 = 0) {
  const v = { W, H, x0, y0, yr, s: H / (2 * yr) }, cx = x0 + W / 2;
  v.xr = W / (2 * v.s);
  v.setCam = (el = Math.PI / 2, sc = v.s, lift = 0, az = 0, shift = 0) => { v.sc = sc; v.sinE = Math.sin(el); v.cosE = Math.cos(el); v.cy = y0 + H / 2 + lift; v.cx = cx + shift; v.sinA = Math.sin(az); v.cosA = Math.cos(az); };
  v.sx = x => v.cx + x * v.sc;
  v.sy = y => v.cy - y * v.sc * v.sinE;
  v.depth = (x, y) => x * v.sinA + y * v.cosA;   // how far from the viewer a point of the plane is
  v.p3 = (x, y, z) => [v.cx + (x * v.cosA - y * v.sinA) * v.sc, v.cy - v.sc * (v.depth(x, y) * v.sinE + z * v.cosE)];
  v.setCam();
  return v;
}

// ---- the plane in 3D ----
const EL0 = 30 * Math.PI / 180, GAM = 0.38, ZMAX = 3.1;   // the elevation of the camera; the peak of the surface ∝ (peak of the density)^GAM, the highest ZMAX
// the height of the density p at a moment when its peak is pk; pEnd: the peak at the end, which gets the height ZMAX
const heightOf = (p, pk, pEnd, zmax = ZMAX) => zmax * (p / pk) * Math.pow(pk / pEnd, GAM);
// colours of the surfaces as [r, g, b], chosen here for both themes (the light theme does not touch rgb(…) values)
const rgbOf = hex => { const c = (LIGHT ? mapHex(hex) : hex).slice(1); return [0, 2, 4].map(i => parseInt(c.slice(i, i + 2), 16)); };
const FLOOR = rgbOf('#272b34'), MESH = LIGHT ? 0.8 : 1.45, LDIR = (() => { const l = [-0.38, -0.62, 0.69], n = Math.hypot(...l); return l.map(c => c / n); })();
// a colour on the surface: the floor where the surface is flat, the colour c where it rises
const onFloor = (c, z) => { const f = 1 - Math.exp(-z / 0.09); return [FLOOR[0] + f * (c[0] - FLOOR[0]), FLOOR[1] + f * (c[1] - FLOOR[1]), FLOOR[2] + f * (c[2] - FLOOR[2])]; };
// The scale, the lift and the shift that fit the rectangle dom = [xa, xb] × [ya, yb] of the plane, with heights up to
// zmax at the points `peaks` (and a little above, for the pins), into a box of width W and height H, seen under the
// elevation el and the azimuth az.
function fit3d(W, H, dom, peaks, el = EL0, az = 0, zmax = ZMAX) {
  const sE = Math.sin(el), cE = Math.cos(el), sA = Math.sin(az), cA = Math.cos(az), across = (x, y) => x * cA - y * sA, up = (x, y, z) => (x * sA + y * cA) * sE + z * cE;
  const corners = [[dom.xa, dom.ya], [dom.xb, dom.ya], [dom.xa, dom.yb], [dom.xb, dom.yb]];
  const X = corners.map(([x, y]) => across(x, y)), Y = [...corners.map(([x, y]) => up(x, y, 0)), ...peaks.map(([x, y]) => up(x, y, 1.12 * zmax))];
  const left = Math.min(...X), right = Math.max(...X), bottom = Math.min(...Y), top = Math.max(...Y);
  const sc = Math.min((W - 40) / (right - left), (H - 30) / (top - bottom));
  return { sc, lift: (top + bottom) * sc / 2, shift: -(left + right) * sc / 2, el, az };
}
// A height field over the rectangle [xa, xb] × [ya, yb] of the plane, as a shaded mesh seen through the view v. Painter's
// algorithm: the cells of the mesh from the farthest to the nearest (without an azimuth: row by row, from the back);
// in between the items on the plane ({ x, y, draw }) where they belong, so that the surface in front of an item hides
// it. height(x, y): in units of the plane; color(x, y, z): [r, g, b]; a line of the mesh every `mesh` cells; with
// meshFade (a height) the lines fade out where the surface rises above it; after(i, j): called after the cell (i, j)
// is drawn, for a second surface over the same grid; relief: how much of the shading by the slope to keep (0: none);
// edges: the lines along the border of the rectangle (off where the plane goes on beyond it).
function drawSurface(g, v, { xa, xb, ya, yb, nx, ny, height, color, items = [], mesh = 4, meshFade = 0, after = null, relief = 1, edges = true }) {
  const dx = (xb - xa) / nx, dy = (yb - ya) / ny, N1 = nx + 1, n = N1 * (ny + 1), Z = new Float64Array(n), PX = new Float64Array(n), PY = new Float64Array(n);
  for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) { const k = j * N1 + i, x = xa + i * dx, y = ya + j * dy, z = height(x, y), [X, Y] = v.p3(x, y, z); Z[k] = z; PX[k] = X; PY[k] = Y; }
  const dep = it => v.depth(it.x ?? 0, it.y);
  items = items.slice().sort((a, b) => dep(b) - dep(a));
  let it = 0;
  g.lineJoin = 'round'; g.lineCap = 'butt';
  // (written with spaces: the light theme recolours canvas colours of the form rgb(r,g,b) that match its table, and a shaded
  // colour of the surface could match one by chance; these colours are already chosen for the theme)
  const rgb = (c, f) => `rgb(${Math.min(255, c[0] * f) | 0} ${Math.min(255, c[1] * f) | 0} ${Math.min(255, c[2] * f) | 0})`;
  // the order of the cells: far to near. A line of the mesh between two cells is drawn with the nearer of the two, so
  // that no later cell covers it: across x that is the cell on the left (or, turned the other way, on the right),
  // across y the cell in front.
  const key = [xa, xb, ya, yb, nx, ny, v.sinA, v.cosA].join(), RIGHT = v.sinA > 1e-9;
  if (v._order?.key !== key) {
    const cells = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) cells.push([i, j, v.depth(xa + (i + 0.5) * dx, ya + (j + 0.5) * dy)]);
    cells.sort((a, b) => b[2] - a[2] || b[1] - a[1] || a[0] - b[0]);
    v._order = { key, cells };
  }
  for (const [i, j, dc] of v._order.cells) {
    while (it < items.length && dep(items[it]) > dc) items[it++].draw();   // the items behind this cell
    {
      const k00 = j * N1 + i, k10 = k00 + 1, k01 = k00 + N1, k11 = k01 + 1;
      const zx = (Z[k10] + Z[k11] - Z[k00] - Z[k01]) / (2 * dx), zy = (Z[k01] + Z[k11] - Z[k00] - Z[k10]) / (2 * dy);
      const lit = Math.max(0, (-zx * LDIR[0] - zy * LDIR[1] + LDIR[2]) / Math.hypot(zx, zy, 1)), sh = 1 + relief * (Math.min(1.25, (0.42 + 0.68 * lit) / (0.42 + 0.68 * LDIR[2])) - 1);   // light from the front left, above; a flat cell keeps its colour
      const zc = (Z[k00] + Z[k10] + Z[k01] + Z[k11]) / 4, c = color(xa + (i + 0.5) * dx, ya + (j + 0.5) * dy, zc), fill = rgb(c, sh);
      g.beginPath(); g.moveTo(PX[k00], PY[k00]); g.lineTo(PX[k10], PY[k10]); g.lineTo(PX[k11], PY[k11]); g.lineTo(PX[k01], PY[k01]); g.closePath();
      g.fillStyle = fill; g.fill(); g.strokeStyle = fill; g.lineWidth = 0.9; g.stroke();   // (the stroke closes the seams between the cells)
      // the lines of the mesh: each drawn with the cell nearer to the viewer (bits: 1 left, 2 back, 4 right, 8 front edge)
      const E = edges ? 1 : 0, L = (RIGHT ? (i === 0 && E ? 1 : 0) | ((i + 1) % mesh === 0 || (i === nx - 1 && E) ? 4 : 0) : (i % mesh === 0 ? 1 : 0) | (i === nx - 1 && E ? 4 : 0)) | ((j + 1) % mesh === 0 || (j === ny - 1 && E) ? 2 : 0) | (j === 0 && E ? 8 : 0);
      const mf = meshFade > 0 ? MESH + (1 - MESH) * (1 - Math.exp(-zc / meshFade)) : MESH;
      if (L && Math.abs(mf - 1) > 0.02) {
        g.strokeStyle = rgb(c, sh * mf); g.lineWidth = 1; g.beginPath();
        if (L & 1) { g.moveTo(PX[k00], PY[k00]); g.lineTo(PX[k01], PY[k01]); }
        if (L & 2) { g.moveTo(PX[k01], PY[k01]); g.lineTo(PX[k11], PY[k11]); }
        if (L & 4) { g.moveTo(PX[k10], PY[k10]); g.lineTo(PX[k11], PY[k11]); }
        if (L & 8) { g.moveTo(PX[k00], PY[k00]); g.lineTo(PX[k10], PY[k10]); }
        g.stroke();
      }
    }
    if (after) after(i, j);
  }
  while (it < items.length) items[it++].draw();   // in front of the surface
}
// a pin standing on the plane at p, up to the height zt, as an item of drawSurface; its head is drawn by pinHead
function pinItem(g, v, p, zt, color) {
  return { x: p[0], y: p[1], draw: () => {
    const [X0, Y0] = v.p3(p[0], p[1], 0), [X1, Y1] = v.p3(p[0], p[1], zt);
    g.strokeStyle = color; g.lineWidth = 1.6; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(X0, Y0); g.lineTo(X1, Y1); g.stroke(); g.setLineDash([]);
    g.beginPath(); g.arc(X0, Y0, 3.6, 0, 7); g.fillStyle = color; g.fill();
  } };
}
function pinHead(g, v, p, zt, color, r = 5) { const [X, Y] = v.p3(p[0], p[1], zt); g.beginPath(); g.arc(X, Y, r, 0, 7); g.fillStyle = color; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke(); return [X, Y]; }
const ease = s => s * s * (3 - 2 * s);
function dots(g, v, pts, color, r, alpha = 1) {
  if (alpha <= 0) return;
  g.globalAlpha = alpha; g.fillStyle = color; g.beginPath();
  for (const [x, y] of pts) { const X = v.sx(x), Y = v.sy(y); g.moveTo(X + r, Y); g.arc(X, Y, r, 0, 7); }
  g.fill(); g.globalAlpha = 1;
}
// an arrow from p along the velocity u (lam units of length per unit of speed), at most `cap` long; with a dark edge
function vel(g, v, p, u, color, width, { alpha = 1, lam = 0.3, cap = 1.2, halo = true } = {}) {
  const L = Math.hypot(u[0], u[1]); if (!(L > 1e-9) || alpha <= 0) return;
  const f = Math.min(lam * L, cap) / L, x0 = v.sx(p[0]), y0 = v.sy(p[1]), x1 = v.sx(p[0] + u[0] * f), y1 = v.sy(p[1] + u[1] * f), D = Math.hypot(x1 - x0, y1 - y0);
  if (D < 2) return;
  const a = Math.atan2(y1 - y0, x1 - x0), hd = Math.min(5 + 1.6 * width, 0.5 * D);
  g.lineCap = 'round'; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
  for (const sgn of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(a + sgn * 0.5), y1 - hd * Math.sin(a + sgn * 0.5)); }
  g.globalAlpha = alpha;
  if (halo) { g.strokeStyle = HALO; g.lineWidth = width + 2.5; g.stroke(); }
  g.strokeStyle = color; g.lineWidth = width; g.stroke(); g.globalAlpha = 1;
}
function bigDot(g, v, p, color, r, alpha = 1) { if (alpha <= 0) return; g.globalAlpha = alpha; g.beginPath(); g.arc(v.sx(p[0]), v.sy(p[1]), r, 0, 7); g.fillStyle = color; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.5; g.stroke(); g.globalAlpha = 1; }
const note = (g, text, x, y, strong = false) => { g.textAlign = 'left'; g.font = `${strong ? 'bold 15px' : '13px'} Inter, Arial`; g.fillStyle = strong ? C.fg : C.dim; g.fillText(text, x, y); };
function glyph(g, x, y, color, width) { g.strokeStyle = color; g.lineWidth = width; g.lineCap = 'round'; g.beginPath(); g.moveTo(x, y); g.lineTo(x + 24, y); g.moveTo(x + 24, y); g.lineTo(x + 17, y - 4.5); g.moveTo(x + 24, y); g.lineTo(x + 17, y + 4.5); g.stroke(); }

export async function mount(el, cfg) {
  el.classList.add('widget');
  return cfg.mode === 'problem' ? mountProblem(el, cfg) : cfg.mode === 'mix3d' ? mountMix3d(el, cfg) : cfg.mode === 'rows' ? mountRows(el, cfg) : mountStaged(el, cfg);
}

// ---- what we have, and what we do not: noise at t = 0, data at t = 1, nothing in between ----
function mountProblem(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 320, NC = 5, MX = 16, TOPB = 48, AXY = H - 30, cellW = (W - 2 * MX) / NC, side = Math.min(AXY - 62 - TOPB + 8, cellW - 44);
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  const r = rng(cfg.seed ?? 7), noise = Array.from({ length: 220 }, () => [gauss(r), gauss(r)]), data = sample(TARGETS.moons, cfg.n ?? 220, rng(3));
  const X = t => MX + 6 + t * (W - 2 * MX - 12);   // where the time t is on the axis
  g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
  g.strokeStyle = C.dim; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(0), AXY); g.lineTo(X(1), AXY); for (const t of [0, 1]) { g.moveTo(X(t), AXY - 6); g.lineTo(X(t), AXY + 6); } g.stroke();
  g.font = '13px Inter, Arial'; g.fillStyle = C.dim; g.textAlign = 'left'; g.fillText('time t = 0', X(0), AXY + 22); g.textAlign = 'right'; g.fillText('t = 1', X(1), AXY + 22);
  for (let i = 0; i < NC; i++) {
    const t = i / (NC - 1), cx = MX + (i + 0.5) * cellW, x0 = cx - side / 2, v = view(side, side, 3.4, x0, TOPB), known = i === 0 || i === NC - 1;
    g.beginPath(); g.roundRect(x0, TOPB, side, side, 10); g.fillStyle = C.bg3; g.fill();
    g.setLineDash(known ? [] : [7, 6]); g.strokeStyle = C.line; g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);
    if (i === 0) dots(g, v, noise.filter(p => Math.abs(p[0]) < 3.2 && Math.abs(p[1]) < 3.2), C.blue, 2.2, 0.85);
    else if (i === NC - 1) {   // the data set: we have samples of it, but not the distribution itself
      dots(g, v, data, C.accent, 2.2, 0.9);
      g.globalAlpha = 0.38; g.font = 'bold 64px Inter, Arial'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = C.red; g.fillText('?', cx, TOPB + side / 2 + 4); g.textBaseline = 'alphabetic'; g.globalAlpha = 1;
    } else { g.font = 'bold 64px Inter, Arial'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = C.red; g.fillText('?', cx, TOPB + side / 2 + 4); g.textBaseline = 'alphabetic'; }
    const ly = TOPB + side + 19;   // the moment of the frame, joined to its mark on the axis
    g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(cx, ly + 6); g.lineTo(X(t), AXY - 9); g.stroke();
    g.fillStyle = C.fg; g.fillRect(X(t) - 1.5, AXY - 9, 3, 18);
    g.font = '13px Inter, Arial'; g.textAlign = 'center'; g.fillText(`t = ${t === 0 || t === 1 ? t : t.toFixed(2)}`, cx, ly);
    if (i === NC - 1) { g.font = '15px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.fg; g.fillText(cfg.note || 'dataset distribution, e.g., distribution of images', x0 + side, TOPB - 14); }
  }
  el.style.width = W + 'px'; el.append(canvas);
}

// ---- one data point, or a data set: the steps of training, with the arrow keys ----
function mountStaged(el, cfg) {
  const SINGLE = cfg.mode === 'single', D3 = SINGLE && cfg.view === '3d', W = cfg.width || (SINGLE ? 640 : 760), H = cfg.height || (SINGLE ? 300 : 390);
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d'), v = view(W, H - 16, SINGLE ? 3.2 : 2.7, 0, 8);
  const SMIN = cfg.smin ?? 0.06, { sig, condU, averaged } = simplePaths(SMIN);
  const r = rng(cfg.seed ?? 7), NP = cfg.samples ?? 240, x0s = Array.from({ length: NP }, () => [gauss(r), gauss(r)]);
  const data = SINGLE ? [cfg.x1 || [2.8, 1]] : sample(TARGETS.moons, cfg.n ?? 200, rng(3)), K = data.length, U = averaged(data);
  const p0 = cfg.x0 || (SINGLE ? [-1.25, -0.85] : [-1.55, -1.45]);   // the point "sampled from the Gaussian" that the steps follow
  // The samples of the target distribution that are drawn for it (moons). Of many random handfuls, the one whose mean is
  // closest to the mean of all the data: then the average of the arrows shown is the direction the network is trained on.
  const NF = SINGLE ? 1 : cfg.fan ?? 10, mean = pts => [pts.reduce((a, q) => a + q[0], 0) / pts.length, pts.reduce((a, q) => a + q[1], 0) / pts.length];
  let picks = [0];
  if (!SINGLE) {
    const m = mean(data), rp = rng(11); let best = Infinity;
    for (let trial = 0; trial < 400; trial++) {
      const idx = Array.from({ length: NF }, () => Math.floor(rp() * K)); if (new Set(idx).size < NF) continue;
      const c = mean(idx.map(i => data[i])), d = Math.hypot(c[0] - m[0], c[1] - m[1]); if (d < best) { best = d; picks = idx; }
    }
  }
  const dirs = picks.map(i => condU(0, p0[0], p0[1], data[i])), avgDir = mean(dirs);   // the simple directions from the sampled point, and their average
  const STAGES = SINGLE ? ['design', 'sample', 'direction', 'train'] : ['sample', 'fan', 'average', 'train'], TRAIN = STAGES.indexOf('train') + 1;

  // the network and its training
  const FREQS = cfg.freqs ?? 4, SIZES = cfg.sizes || [2 + 2 * FREQS, 64, 64, ...(SINGLE ? [] : [64]), 2], STEPS = cfg.steps ?? (SINGLE ? 600 : 1500), RATE = cfg.rate ?? (SINGLE ? 130 : 1000);
  const LR = cfg.lr ?? 5e-3, BATCH = 128, PER = 10, HOLD = 0.35, KI = 40;
  const input = (x, y, t) => { const a = [x, y]; for (let k = 1; k <= FREQS; k++) a.push(Math.sin(Math.PI * k * t), Math.cos(Math.PI * k * t)); return a; };
  const vnet = (t, x, y) => { const o = forward(net, input(x, y, t)); return [o[0], o[1]]; };
  let net = null, opt, rt, batch = [], shown = null, learned = null, sim = 0;
  // a training sample: a point of the noise, somewhere on its way (at a random moment) to a random data point (so a sample of p_t); its target is
  // the average of the simple directions there, weighted by the posterior (for one data point: the direction to it); with m, as in "empirical flow
  // matching" (Bertrand et al., 2025), the weighted average over a batch of m data points that always includes the one the point came from
  const MB = cfg.m ?? 0;
  const avgOver = (t, x, y, list) => {
    const s = sig(t); let mx = -Infinity; const e = list.map(d => { const a = x - t * d[0], b = y - t * d[1], v = -(a * a + b * b) / (2 * s * s); if (v > mx) mx = v; return v; });
    let tot = 0, mxx = 0, myy = 0; e.forEach((v, i) => { const w = Math.exp(v - mx); tot += w; mxx += w * list[i][0]; myy += w * list[i][1]; });
    return [(mxx / tot - (1 - SMIN) * x) / s, (myy / tot - (1 - SMIN) * y) / s];
  };
  const draw1 = () => { const t = rt(), d = data[Math.floor(rt() * K)], s = sig(t), x = s * gauss(rt) + t * d[0], y = s * gauss(rt) + t * d[1];
    return { x, y, t, inp: input(x, y, t), tgt: MB > 0 && MB < K ? avgOver(t, x, y, [d, ...Array.from({ length: MB - 1 }, () => data[Math.floor(rt() * K)])]) : U(t, x, y) }; };
  const newBatch = () => { batch = Array.from({ length: BATCH }, draw1); };
  const show = () => { shown = batch.slice(0, PER).map(q => ({ ...q, net: vnet(q.t, q.x, q.y) })); st.since = 0; };   // the first few of the batch are drawn, with the output of the network as it is now
  function resetNet() { net = makeNet(SIZES, rng((cfg.seed ?? 7) * 5 + 1)); opt = { lr: LR, step: 0 }; rt = rng((cfg.seed ?? 7) * 13 + 3); st.step = 0; st.debt = 0; learned = null; sim = 0; newBatch(); show(); }
  function trainStep() {
    if (st.step === Math.round(0.6 * STEPS)) opt.lr = 0.3 * LR; else if (st.step === Math.round(0.87 * STEPS)) opt.lr = 0.1 * LR;
    let i = 0; regressStep(net, opt, null, () => { const q = batch[i++]; return [q.inp, q.tgt]; }, BATCH); st.step++;
  }
  // the flow of the network: every sample of the noise followed with Runge–Kutta, a few milliseconds per frame
  function simulate(ms) {
    const t0 = performance.now(), hh = 1 / KI; learned ??= [];
    for (; sim < NP; sim++) {
      if (sim % 4 === 0 && performance.now() - t0 > ms) return false;
      let [x, y] = x0s[sim]; const path = [[x, y]];
      for (let k = 0; k < KI; k++) { const t = k * hh, k1 = vnet(t, x, y), k2 = vnet(t + hh / 2, x + hh / 2 * k1[0], y + hh / 2 * k1[1]), k3 = vnet(t + hh / 2, x + hh / 2 * k2[0], y + hh / 2 * k2[1]), k4 = vnet(t + hh, x + hh * k3[0], y + hh * k3[1]);
        x += hh / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += hh / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); path.push([x, y]); }
      learned.push(path);
    }
    return true;
  }
  const learnedAt = t => { const f = Math.min(KI - 1e-9, t * KI), i = Math.floor(f), s = f - i; return learned.map(q => [q[i][0] + s * (q[i + 1][0] - q[i][0]), q[i][1] + s * (q[i + 1][1] - q[i][1])]); };

  const sec = el.closest('section'), deck = el.closest('.reveal');
  const fromDom = () => Math.max(0, ...[...(sec?.querySelectorAll('.fragment[data-stage].visible') || [])].map(f => +f.dataset.stage));
  // m: how many stages have been shown; phase: 'steps' (the pictures of the stages), 'train', 'flow'; ph: seconds into the
  // loop wait – run – wait of the moving pictures; al: how much of each layer of the picture is there
  const st = { m: 0, phase: 'steps', ph: 0, step: 0, debt: 0, since: 0, on: false, paused: false, tS: 0, al: { design: 0, point: 0, ask: 0, fan: 0, arrow: 0, top: D3 ? 0 : 1 } };   // tS: the time of the surface (3D); al.top: 0 the camera in front and above, 1 straight above
  const R0 = 0.9, RUN = 5, R1 = 1.6, time = () => Math.max(0, Math.min(1, (st.ph - R0) / RUN));
  const stage = () => (st.m === 0 ? 'setting' : STAGES[Math.min(st.m, STAGES.length) - 1]);
  const wanted = () => { const s = stage(), steps = st.phase === 'steps';
    return { design: steps && s === 'design' ? 1 : 0, point: steps && ['sample', 'direction', 'fan', 'average'].includes(s) ? 1 : 0, ask: steps && !SINGLE && s === 'sample' ? 1 : 0, fan: steps && (s === 'fan' || s === 'average') ? 1 : 0, arrow: steps && (s === 'direction' || s === 'average') ? 1 : 0,
      top: !D3 || !steps || (s !== 'setting' && s !== 'design') ? 1 : 0 }; };
  let formulaU = null;
  function setStage(m, animate) {
    const before = stage(); st.m = m;
    if (m >= TRAIN) { if (st.phase === 'steps') { if (!animate && learned && sim >= NP) st.phase = 'flow'; else { resetNet(); st.phase = 'train'; } st.ph = 0; } }   // (coming back to the slide: the network is still there)
    else { st.phase = 'steps'; if (stage() !== before && stage() === 'design') st.ph = 0; }
    if (!animate) { st.al = wanted(); if (stage() === 'setting') st.tS = 0; }
    if (formulaU) formulaU.style.opacity = m >= 1 ? 1 : 0;
  }

  const CELL = 0.62;
  // ---- 3D: the density of the simple path as a surface over the plane ----
  const DOM = { xa: -3.4, xb: 4.2, ya: -3, yb: 3.2, nx: 76, ny: 62 }, FIT = fit3d(W, H, DOM, [data[0]]), BLUE = rgbOf(C.blue);
  const pEnd = 1 / (2 * Math.PI * SMIN * SMIN), peak = t => 1 / (2 * Math.PI * sig(t) * sig(t));
  const dens = (t, x, y) => { const s = sig(t), a = x - t * data[0][0], b = y - t * data[0][1]; return Math.exp(-(a * a + b * b) / (2 * s * s)) / (2 * Math.PI * s * s); };
  const layer = document.createElement('canvas'), gl = layer.getContext('2d'), kpx = canvas.width / W;   // the 3D picture is drawn here first, then faded into the canvas
  layer.width = canvas.width; layer.height = canvas.height; gl.scale(kpx, kpx);
  function draw3d(alpha) {
    const tS = st.tS, d = data[0], items = [], ZP = 1.12 * ZMAX;
    gl.clearRect(0, 0, W, H);
    if (st.al.design > 0) for (let i = Math.ceil(DOM.xa / CELL); i * CELL <= DOM.xb; i++) for (let j = Math.ceil(DOM.ya / CELL); j * CELL <= DOM.yb; j++) {   // the field that one can design, on the plane
      const x = i * CELL, y = j * CELL, [ux, uy] = condU(tS, x, y, d), L = Math.hypot(ux, uy); if (!(L > 1e-9)) continue;
      const len = 0.8 * CELL * Math.min(1, L / 6), x2 = x + ux / L * len, y2 = y + uy / L * len;
      items.push({ x, y, draw: () => {
        const [Xa, Ya] = v.p3(x, y, 0), [Xb, Yb] = v.p3(x2, y2, 0);
        gl.globalAlpha = st.al.design; gl.strokeStyle = TICK; gl.fillStyle = TICK; gl.lineWidth = 1.3; gl.lineCap = 'round';
        gl.beginPath(); gl.moveTo(Xa, Ya); gl.lineTo(Xb, Yb); gl.stroke(); gl.beginPath(); gl.arc(Xb, Yb, 1.8, 0, 7); gl.fill(); gl.globalAlpha = 1;
      } });
    }
    items.push(pinItem(gl, v, d, ZP, C.accent));
    const pk = peak(tS);
    drawSurface(gl, v, { ...DOM, height: (x, y) => heightOf(dens(tS, x, y), pk, pEnd), color: (x, y, z) => onFloor(BLUE, z), items });
    g.globalAlpha = alpha; g.drawImage(layer, 0, 0, W, H); g.globalAlpha = 1;
    // the head of the pin, with the name of the data point: as the camera comes down it comes down onto the data point
    // itself, where the top view draws the same dot and name
    const [Xh, Yh] = pinHead(g, v, d, ZP, C.accent, 6);
    richLine(g, Xh + 17, Yh - 8, 16, [['x'], subscript(1)], { bold: true, color: C.accent });
    if (stage() === 'design' || stage() === 'setting') { g.globalAlpha = alpha; note(g, `t = ${tS.toFixed(2)}`, 14, 21); g.globalAlpha = 1; }
  }
  function draw() {
    const t = time(), a = st.al, X = 14, T = ease(a.top);   // T: how far the camera has come down to the top view
    if (D3) v.setCam(EL0 + (Math.PI / 2 - EL0) * T, FIT.sc + (v.s - FIT.sc) * T, FIT.lift * (1 - T));
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    if (D3 && T < 1) draw3d(1 - T);
    if (!D3 && a.design > 0) {   // the field that one can design, on a grid: ticks with a dot at the head, lengths clipped to the grid spacing
      g.globalAlpha = a.design; g.strokeStyle = TICK; g.fillStyle = TICK; g.lineWidth = 1.3; g.lineCap = 'round';
      for (let i = -Math.floor(v.xr / CELL); i <= v.xr / CELL; i++) for (let j = -Math.floor(v.yr / CELL); j <= v.yr / CELL; j++) {
        const x = i * CELL, y = j * CELL, [ux, uy] = condU(t, x, y, data[0]), L = Math.hypot(ux, uy); if (!(L > 1e-9)) continue;
        const len = 0.8 * CELL * Math.min(1, L / 6), x2 = x + ux / L * len, y2 = y + uy / L * len;
        g.beginPath(); g.moveTo(v.sx(x), v.sy(y)); g.lineTo(v.sx(x2), v.sy(y2)); g.stroke(); g.beginPath(); g.arc(v.sx(x2), v.sy(y2), 1.8, 0, 7); g.fill();
      }
      g.globalAlpha = 1;
    }
    // the target distribution
    if (SINGLE && (!D3 || T >= 1)) { bigDot(g, v, data[0], C.accent, 6); richLine(g, v.sx(data[0][0]) + 17, v.sy(data[0][1]) - 8, 16, [['x'], subscript(1)], { bold: true, color: C.accent }); }
    else if (!SINGLE) dots(g, v, data, DATA, 2.3);
    if (st.phase === 'flow') {   // the samples of the noise, carried by the network
      dots(g, v, learnedAt(t), C.blue, 2.4, 0.9);
      note(g, `the flow of the network after ${st.step} training steps`, X, 24, true); note(g, `t = ${t.toFixed(2)}`, X, 43);
      return;
    }
    if (st.phase === 'train') {   // sampled points on their way: the network's output on top of the target
      dots(g, v, x0s, C.blue, 2.2, 0.16);
      if (shown) for (const q of shown) { vel(g, v, [q.x, q.y], q.tgt, C.accent, 4.2); vel(g, v, [q.x, q.y], q.net, C.blue, 1.9, { halo: false }); bigDot(g, v, [q.x, q.y], C.fg, 3.2); }
      let lx = X; glyph(g, lx, 19, C.blue, 1.9); lx += 32; lx += richLine(g, lx, 24, 14, [['network v'], ['θ', { sub: true }], ['(t, x)']], { align: 'left', color: C.dim }) + 22;
      glyph(g, lx, 19, C.accent, 4.2); lx += 32; richLine(g, lx, 24, 14, [[cfg.target_label ?? (SINGLE ? 'the direction to the data point' : 'the average of the simple directions')]], { align: 'left', color: C.dim });
      g.textAlign = 'right'; g.font = '13px Inter, Arial'; g.fillStyle = C.dim; g.fillText(st.step < STEPS ? `training step ${st.step + 1} of ${STEPS}` : 'working out the flow of the network', W - 62, 43);
      return;
    }
    // the noise: where it is at the start, or (while the designed field is shown) contracting along that field; in 3D
    // the samples come in with the top view, the surface stands for them before
    const moving = !D3 && a.design > 0.5;
    dots(g, v, moving ? x0s.map(q => [sig(t) * q[0] + t * data[0][0], sig(t) * q[1] + t * data[0][1]]) : x0s, C.blue, 2.4, (0.85 - 0.5 * a.point) * T);
    if (moving) note(g, `t = ${t.toFixed(2)}`, X, 21);
    if (a.fan > 0) {   // samples of the target distribution, and the simple directions towards them
      picks.forEach((i, k) => vel(g, v, p0, dirs[k], C.accent, 1.9, { alpha: a.fan * (1 - 0.4 * a.arrow), lam: 1, cap: Math.hypot(data[i][0] - p0[0], data[i][1] - p0[1]) - 0.1, halo: false }));
      for (const i of picks) bigDot(g, v, data[i], C.accent, 4.6, a.fan);
    }
    if (a.arrow > 0) {   // the direction to the data point, or the average of the simple directions
      const d = SINGLE ? dirs[0] : avgDir;
      vel(g, v, p0, d, C.accent, 4.6, { alpha: a.arrow, lam: 1, cap: SINGLE ? Math.hypot(data[0][0] - p0[0], data[0][1] - p0[1]) - 0.16 : 9 });
    }
    if (a.point > 0) {
      bigDot(g, v, p0, C.fg, 5, a.point);
      if (a.ask > 0) { g.globalAlpha = a.ask; g.font = 'bold 26px Inter, Arial'; g.fillStyle = C.accent; g.textAlign = 'left'; g.fillText('?', v.sx(p0[0]) + 11, v.sy(p0[1]) - 9); g.globalAlpha = 1; }
    }
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (!st.paused) {
      st.ph += dt; if (st.ph > R0 + RUN + R1) st.ph = 0;
      const to = wanted(); for (const k in to) { const up = k === 'top' ? 0.9 : 0.4, down = k === 'top' ? 0.9 : 0.25; st.al[k] = to[k] > st.al[k] ? Math.min(1, st.al[k] + dt / up) : Math.max(0, st.al[k] - dt / down); }
      if (stage() === 'design' && st.phase === 'steps') st.tS = time(); else if (stage() === 'setting') st.tS = 0;   // (in the later stages the surface keeps its time while it fades)
      if (st.phase === 'train') {
        st.since += dt;
        if (st.step < STEPS) {
          st.debt = Math.min(st.debt + RATE * dt, 40);
          const t0 = performance.now(); while (st.debt >= 1 && st.step < STEPS && performance.now() - t0 < 14) { trainStep(); newBatch(); st.debt--; }
          if (st.since >= HOLD || st.step >= STEPS) show();
        } else if (simulate(12)) { st.phase = 'flow'; st.ph = 0; }   // the flow starts from the noise
      }
    }
    draw(); raf = requestAnimationFrame(tick);
  }
  const btn = h('button', { style: 'min-width:2.4em; position:absolute; top:8px; right:8px; opacity:0.85', onclick: () => { st.paused = !st.paused; btn.textContent = st.paused ? '▶' : '⏸'; } }, '⏸');
  const frame = h('div', { style: `position:relative; width:${W}px; flex:none` }, canvas, h('span', { class: 'interactive-only' }, btn));
  if (SINGLE) {   // the formulas of the path, next to the picture
    const sub = t => `<span style="font-size:0.72em; position:relative; top:0.3em">${t}</span>`;   // (the deck's style sheet flattens <sub>)
    const readout = h('div', { style: 'line-height:1.5; padding-top:0.3em' });
    readout.innerHTML = `<div>p${sub('t')}(x | x₁) = N(μ${sub('t')}(x₁), σ${sub('t')}² I)</div><div class="dim">linear (optimal transport) path:<br>μ${sub('t')}(x₁) = t · x₁, &nbsp; σ${sub('t')} = 1 − (1 − σ${sub('min')}) t</div>`;
    formulaU = h('div', { style: `color:${C.accent}; margin-top:0.5em; transition:opacity 0.3s; opacity:0` }); formulaU.innerHTML = `u${sub('t')}(x | x₁) = (x₁ − (1 − σ${sub('min')}) x) / σ${sub('t')}`; readout.append(formulaU);
    el.append(h('div', { style: 'display:flex; gap:1.2em; align-items:flex-start' }, frame, readout));
  } else { el.style.width = W + 'px'; el.append(frame); }
  if (isPrint()) {   // on paper: the picture of the last stage before training (for one data point with the designed field as well); in 3D the surface on its way;
    // with a fixed stage of training, the network trained right here (all its steps) and the end of its flow
    if (cfg.stage >= TRAIN) { st.m = cfg.stage; resetNet(); while (st.step < STEPS) { trainStep(); newBatch(); } simulate(1e9); st.phase = 'flow'; st.ph = R0 + RUN; st.al = wanted(); }
    else if (D3) { st.m = 1; st.al = wanted(); st.tS = cfg.print_t ?? 0.55; }
    else { st.m = TRAIN - 1; st.al = wanted(); if (SINGLE) st.al.design = 0.49; }
    if (formulaU) formulaU.style.opacity = 1; draw(); return;
  }
  // the stage: from the fragments of the slide, or (with `stage` in the configuration) always the same one
  const stageNow = () => cfg.stage ?? fromDom();
  setStage(stageNow(), false); draw();
  if (cfg.stage === undefined) for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys
    deck?.addEventListener(type, ev => { if (canvas.isConnected && ev.fragment?.dataset.stage && sec?.contains(ev.fragment)) setStage(fromDom(), true); });
  const start = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) { st.phase = 'steps'; setStage(stageNow(), false); st.ph = 0; start(); } else st.on = false; });
  if (sec?.classList.contains('present')) start();
}

// ---- empirical flow matching on the moons, in two rows: the training below, the flow of the network above ----
// Below, training step by step. A batch is made of moments t (sorted), each with a few points x ~ p_t; three of the moments
// are drawn (the first two and the last, "…" for the ones in between), each with its points, the network's output (thin,
// blue) and the target (wide): the weighted average over m data points that always include the one the point came from
// (Bertrand et al., 2025). On the time axis a tick for every moment of the batch. The first steps are slow, then faster;
// after the numbers of steps in `pauses` (and at the end) training stops for a moment and the view above shows the flow of
// the network as it is then: the noise carried along by it (Runge–Kutta), played from t = 0 to 1 with the paths it takes; it stays
// at t = 1 while training goes on. At the start: the untrained one.
function mountRows(el, cfg) {
  const W = cfg.width || 1200, H = cfg.height || 530, MX = 30;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  const SMIN = cfg.smin ?? 0.06, { sig } = simplePaths(SMIN);
  const r = rng(cfg.seed ?? 7), NP = cfg.samples ?? 240, x0s = Array.from({ length: NP }, () => [gauss(r), gauss(r)]);
  const data = sample(TARGETS.moons, cfg.n ?? 200, rng(3)), K = data.length, MB = Math.min(cfg.m ?? 32, K);
  const FREQS = cfg.freqs ?? 4, SIZES = cfg.sizes || [2 + 2 * FREQS, 64, 64, 64, 2], STEPS = cfg.steps ?? 1500, LR = cfg.lr ?? 5e-3, KI = 40;
  const NM = cfg.moments ?? 16, PER = cfg.per ?? 8, SHOW = [0, 1, NM - 1];   // a batch: NM moments with PER points each; the moments drawn
  const INIT = cfg.init ?? 5, PAUSES = cfg.pauses ?? [20, 400], FIRST = cfg.first ?? 1.2, RAMP = cfg.ramp ?? 0.85, RATE = cfg.rate ?? 1000, HOLD = 0.25, PLAY = cfg.play ?? 2.4, REST = 0.8;
  const input = (x, y, t) => { const a = [x, y]; for (let k = 1; k <= FREQS; k++) a.push(Math.sin(Math.PI * k * t), Math.cos(Math.PI * k * t)); return a; };
  const vnet = (t, x, y) => { const o = forward(net, input(x, y, t)); return [o[0], o[1]]; };
  const avgOver = (t, x, y, list) => {   // the weighted average of the simple velocities over the data points in list
    const s = sig(t); let mx = -Infinity; const e = list.map(d => { const a = x - t * d[0], b = y - t * d[1], v = -(a * a + b * b) / (2 * s * s); if (v > mx) mx = v; return v; });
    let tot = 0, mxx = 0, myy = 0; e.forEach((v, i) => { const w = Math.exp(v - mx); tot += w; mxx += w * list[i][0]; myy += w * list[i][1]; });
    return [(mxx / tot - (1 - SMIN) * x) / s, (myy / tot - (1 - SMIN) * y) / s];
  };
  let net, opt, rt, batch = [];
  const newBatch = () => { batch = Array.from({ length: NM }, () => rt()).sort((a, b) => a - b).map(t => ({ t, pts: Array.from({ length: PER }, () => {
    const d = data[Math.floor(rt() * K)], s = sig(t), x = s * gauss(rt) + t * d[0], y = s * gauss(rt) + t * d[1];
    return { x, y, inp: input(x, y, t), tgt: avgOver(t, x, y, [d, ...Array.from({ length: MB - 1 }, () => data[Math.floor(rt() * K)])]) };
  }) })); };
  function trainStep() {
    if (st.step === Math.round(0.6 * STEPS)) opt.lr = 0.3 * LR; else if (st.step === Math.round(0.87 * STEPS)) opt.lr = 0.1 * LR;
    const all = batch.flatMap(m => m.pts); let i = 0; regressStep(net, opt, null, () => { const q = all[i++]; return [q.inp, q.tgt]; }, all.length); st.step++;
  }
  // phase: 'flow' (working out the flow of the network), 'hold' (training stopped, the new flow on show), 'train', 'done'
  const st = { step: 0, phase: 'flow', wait: 0, debt: 0, since: 0, hold: 0, shown: null, flow: null, flowStep: 0, next: null, sim: 0, on: false, paused: false };
  const show = () => { st.since = 0; st.shown = { ticks: batch.map(m => m.t), panels: SHOW.map(k => { const m = batch[k]; return { t: m.t, pts: m.pts.map(q => ({ x: q.x, y: q.y, tgt: q.tgt, net: vnet(m.t, q.x, q.y) })) }; }) }; };
  function restart() {   // (the output layer starts INIT times larger than usual: the untrained network's arrows can be seen, as in coffee.js)
    net = makeNet(SIZES, rng((cfg.seed ?? 7) * 5 + 1)); const L = net[net.length - 1]; for (let i = 0; i < L.W.length; i++) L.W[i] *= INIT; opt = { lr: LR, step: 0 }; rt = rng((cfg.seed ?? 7) * 13 + 3); Object.assign(st, { step: 0, phase: 'flow', wait: 0, debt: 0, since: 0, hold: 0, flow: null, flowStep: 0, next: [], sim: 0 }); newBatch(); show(); }
  function simulate(ms) {   // the flow of the network: every sample of the noise followed with Runge–Kutta, a few milliseconds per frame
    const t0 = performance.now(), hh = 1 / KI;
    for (; st.sim < NP; st.sim++) {
      if (st.sim % 4 === 0 && performance.now() - t0 > ms) return false;
      let [x, y] = x0s[st.sim]; const path = [[x, y]];
      for (let k = 0; k < KI; k++) { const t = k * hh, k1 = vnet(t, x, y), k2 = vnet(t + hh / 2, x + hh / 2 * k1[0], y + hh / 2 * k1[1]), k3 = vnet(t + hh / 2, x + hh / 2 * k2[0], y + hh / 2 * k2[1]), k4 = vnet(t + hh, x + hh * k3[0], y + hh * k3[1]);
        x += hh / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += hh / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); path.push([x, y]); }
      st.next.push(path);
    }
    st.flow = st.next; st.flowStep = st.step; return true;
  }
  const stopHere = () => PAUSES.includes(st.step) || st.step >= STEPS;
  const toFlow = () => { st.phase = 'flow'; st.next = []; st.sim = 0; show(); };

  // the layout: the flow in one view above; below, three moments of the batch and "…", joined to their ticks on the time axis
  const FW = 380, FH = 186, TY = 32;
  const SW = (W - 2 * MX) / 4, PW = SW - 20, PH = 190, PY = 266, AXY = H - 30, SLOT = [0, 1, 3];
  const fv = view(FW, FH, 3, (W - FW) / 2, TY), pview = k => view(PW, PH, 2.9, MX + SLOT[k] * SW + 10, PY);
  const AX = t => MX + 6 + t * (W - 2 * MX - 12);
  const box = (x, y, w, hh) => { g.beginPath(); g.roundRect(x, y, w, hh, 10); g.fillStyle = C.bg3; g.fill(); g.strokeStyle = C.line; g.lineWidth = 1.5; g.stroke(); };
  const clip = (v, f) => { g.save(); g.beginPath(); g.roundRect(v.x0, v.y0, v.W, v.H, 10); g.clip(); f(); g.restore(); };
  function draw() {
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    // above: the flow of the network
    const busy = st.phase === 'flow';
    note(g, st.flow ? `the flow of the network after ${st.flowStep} training steps` : 'the flow of the network', 14, 21, true);
    if (busy) note(g, st.flow ? `   (working out the flow after ${st.step} steps …)` : '   (working it out …)', 14 + g.measureText(st.flow ? `the flow of the network after ${st.flowStep} training steps` : 'the flow of the network').width, 21);
    { const v = fv, ft = st.phase === 'hold' ? Math.min(1, st.hold / PLAY) : 1, al = busy ? 0.35 : 1; box(v.x0, v.y0, FW, FH);   // the noise carried along, up to the moment ft, with the paths so far
      clip(v, () => {
        dots(g, v, data, DATA, 1.6, 0.55);
        if (st.flow) {
          const f = Math.min(KI - 1e-9, ft * KI), j = Math.floor(f), s = f - j, at = q => [q[j][0] + s * (q[j + 1][0] - q[j][0]), q[j][1] + s * (q[j + 1][1] - q[j][1])];
          g.globalAlpha = 0.13 * al; g.strokeStyle = C.blue; g.lineWidth = 1; g.beginPath();
          for (const q of st.flow) { g.moveTo(v.sx(q[0][0]), v.sy(q[0][1])); for (let k = 1; k <= j; k++) g.lineTo(v.sx(q[k][0]), v.sy(q[k][1])); const [x, y] = at(q); g.lineTo(v.sx(x), v.sy(y)); }
          g.stroke(); g.globalAlpha = 1;
          dots(g, v, st.flow.map(at), C.blue, 1.9, 0.9 * al);
        }
      });
      note(g, `t = ${ft.toFixed(2)}`, v.x0 + FW + 12, TY + 16); }
    g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); g.moveTo(MX, 233); g.lineTo(W - MX, 233); g.stroke();
    // below: training
    let lx = 14, ly = 256;
    g.beginPath(); g.arc(lx + 4, ly - 5, 3, 0, 7); g.fillStyle = C.fg; g.fill(); lx += 14; lx += richLine(g, lx, ly, 14, [['a point x ~ p'], ['t', { sub: true }], [' at a sampled moment t']], { align: 'left', color: C.dim }) + 22;
    glyph(g, lx, ly - 5, C.blue, 1.8); lx += 32; lx += richLine(g, lx, ly, 14, [['network v'], ['θ', { sub: true }], ['(t, x)']], { align: 'left', color: C.dim }) + 22;
    glyph(g, lx, ly - 5, C.accent, 3.6); lx += 32; richLine(g, lx, ly, 14, [[cfg.target_label ?? `the weighted average over ${MB} data points`]], { align: 'left', color: C.dim });
    g.textAlign = 'right'; g.font = '13px Inter, Arial'; g.fillStyle = C.dim;
    g.fillText(st.phase === 'train' ? `training step ${st.step + 1} of ${STEPS}` : st.step >= STEPS ? `${STEPS} training steps: done` : st.step ? `training stopped after ${st.step} steps: the flow above` : 'before training: the flow above', W - 14, ly);
    const S = st.shown;
    S.panels.forEach((P, k) => {
      const v = pview(k), t = P.t, s = sig(t), cx = v.x0 + PW / 2; box(v.x0, v.y0, PW, PH);
      clip(v, () => {
        dots(g, v, x0s.slice(0, 160).map((q, i) => [s * q[0] + t * data[(i * 7) % K][0], s * q[1] + t * data[(i * 7) % K][1]]), C.fg, 1.3, 0.16);   // p_t, for orientation
        for (const q of P.pts) { vel(g, v, [q.x, q.y], q.tgt, C.accent, 3.6, { lam: 0.5, cap: 1.4 }); vel(g, v, [q.x, q.y], q.net, C.blue, 1.6, { lam: 0.5, cap: 1.4, halo: false }); bigDot(g, v, [q.x, q.y], C.fg, 2.8); }
      });
      const lyb = PY + PH + 17; richLine(g, cx, lyb, 13, [['t'], [String(SHOW[k] + 1), { sub: true }], [` = ${t.toFixed(2)}`]], { align: 'center', color: C.fg });   // (the moments of the batch in order: t₁, t₂, …, t_NM)
      g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(cx, lyb + 6); g.lineTo(AX(t), AXY - 9); g.stroke();
    });
    { const cx = MX + 2.5 * SW, cy = PY + PH / 2; g.fillStyle = C.dim; for (const d of [-14, 0, 14]) { g.beginPath(); g.arc(cx + d, cy, 3.2, 0, 7); g.fill(); } }
    g.strokeStyle = C.dim; g.lineWidth = 1.5; g.beginPath(); g.moveTo(AX(0), AXY); g.lineTo(AX(1), AXY); for (const t of [0, 1]) { g.moveTo(AX(t), AXY - 6); g.lineTo(AX(t), AXY + 6); } g.stroke();
    S.ticks.forEach((t, k) => { if (SHOW.includes(k)) { g.fillStyle = C.fg; g.fillRect(AX(t) - 1.5, AXY - 9, 3, 18); } else { g.fillStyle = C.dim; g.fillRect(AX(t) - 1, AXY - 5, 2, 10); } });
    g.font = '13px Inter, Arial'; g.fillStyle = C.dim; g.textAlign = 'left'; g.fillText('time t = 0', AX(0), AXY + 22); g.textAlign = 'right'; g.fillText('t = 1', AX(1), AXY + 22);
  }
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (!st.paused) {
      if (st.phase === 'flow') { if (simulate(12)) { st.phase = 'hold'; st.hold = 0; } }
      else if (st.phase === 'hold') { st.hold += dt; if (st.hold >= PLAY + REST) st.phase = st.step >= STEPS ? 'done' : 'train'; }
      else if (st.phase === 'train') {
        const slow = FIRST * Math.pow(RAMP, st.step);   // how long this step stays on screen: the first ones long, then shorter
        if (slow > HOLD) { st.wait += dt; if (st.wait >= slow) { st.wait = 0; trainStep(); newBatch(); if (stopHere()) toFlow(); else show(); } }
        else {
          st.debt = Math.min(st.debt + RATE * dt, 40); st.since += dt;
          const t0 = performance.now(); let stop = false;
          while (st.debt >= 1 && performance.now() - t0 < 14) { trainStep(); newBatch(); st.debt--; if (stopHere()) { stop = true; break; } }
          if (stop) toFlow(); else if (st.since >= HOLD) show();
        }
      }
    }
    draw(); raf = requestAnimationFrame(tick);
  }
  const btn = h('button', { style: 'min-width:2.4em', onclick: () => { st.paused = !st.paused; btn.textContent = st.paused ? '▶' : '⏸'; } }, '⏸');
  const again = h('button', { onclick: () => { restart(); st.paused = false; btn.textContent = '⏸'; } }, 'again');
  el.style.width = W + 'px';
  el.append(h('div', { style: `position:relative; width:${W}px` }, canvas, h('span', { class: 'interactive-only', style: 'position:absolute; top:6px; right:8px; display:flex; gap:6px; opacity:0.85; font-size:15px' }, btn, again)));
  restart();
  if (isPrint()) { while (st.step < STEPS) { trainStep(); newBatch(); } show(); simulate(1e9); st.phase = 'done'; draw(); return; }
  draw();
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const start = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  deck?.addEventListener('slidechanged', ev => { if (!canvas.isConnected) return; if (ev.currentSlide?.contains(el)) start(); else st.on = false; });
  if (sec?.classList.contains('present')) start();
}

// ---- several data points: the mixture of the simple paths, in 3D ----
const PAL = ['#f2b134', '#5fd38d', '#ff6b6b', '#b28dff', '#4dd0e1', '#ffd34d', '#ff8a65', '#aed581'];   // one colour per data point (as in path1d.js)
function mountMix3d(el, cfg) {
  const KINDS = cfg.panels || ['parts', 'sum'], GAP = cfg.gap ?? 16, W = cfg.width || 1200, H = cfg.height || 400, VEL = !!cfg.velocity, SAMP = !!cfg.sampling, CFMV = !!cfg.cfm;
  const PW = Math.floor((W - GAP * (KINDS.length - 1)) / KINDS.length), SMIN = cfg.smin ?? 0.26, { sig, condU } = simplePaths(SMIN);
  // the data points: two groups, both east of the start (0, 0), one warm (an arc of four) and one cool (three)
  const pts = cfg.points || [[1.7, 1.3], [2.4, 1.85], [3.15, 1.75], [3.6, 1.1], [2.0, -1.35], [2.75, -1.05], [2.6, -1.85]], K = pts.length;
  const hexes = cfg.colors || (cfg.points ? pts.map((_, i) => PAL[i % PAL.length]) : ['#ffd34d', '#f2b134', '#ff8a65', '#ff6b6b', '#4dd0e1', '#5fd38d', '#b28dff']), cols = hexes.map(rgbOf);
  const DEG = Math.PI / 180, ZM = cfg.zmax ?? 2.6, DOM = { xa: -3.1, xb: 4.8, ya: -3.1, yb: 3.1, nx: 79, ny: 62 }, ZP = 1.12 * ZM;
  const FIT = fit3d(PW, H, DOM, pts, (cfg.elev ?? 32) * DEG, (cfg.azim ?? 28) * DEG, ZM);
  // the top view (velocity): the part of the plane that it shows, below the titles; the camera goes there from the 3D view and back
  const TB = cfg.top_box || { xa: -1.2, xb: 4.2, ya: -2.3, yb: 2.3 }, TSC = Math.min((PW - 40) / (TB.xb - TB.xa), (H - 64) / (TB.yb - TB.ya));
  const TOP = { el: Math.PI / 2, sc: TSC, lift: 22 + (TB.ya + TB.yb) / 2 * TSC, az: 0, shift: -(TB.xa + TB.xb) / 2 * TSC };
  const camAt = (v, T) => { const e = ease(T), m = (a, b) => a + (b - a) * e; v.setCam(m(FIT.el, TOP.el), m(FIT.sc, TOP.sc), m(FIT.lift, TOP.lift), m(FIT.az, TOP.az), m(FIT.shift, TOP.shift)); };
  const panels = KINDS.map(kind => {   // one canvas per picture, all seen by the same camera
    const canvas = h('canvas', { width: PW, height: H, style: `width:${PW}px; height:${H}px` }), v = view(PW, H - 16, 3.2, 0, 8), P = { kind, canvas, g: canvas.getContext('2d'), v };
    v.setCam(FIT.el, FIT.sc, FIT.lift, FIT.az, FIT.shift);
    if (VEL && kind === 'parts') { P.layer = document.createElement('canvas'); P.layer.width = canvas.width; P.layer.height = canvas.height; P.lg = P.layer.getContext('2d'); }   // the hills, drawn aside to be faded out
    return P;
  });
  const st = { t: cfg.t ?? 0, ph: 0, playing: false, on: false, stage: 0, tw: null, tau: 0, sn: 0, sf: 1, smode: 'idle', manual: false, dirty: true, al: { top: 0, x: 0, avg: 0 } };   // tw: the time on its way to a moment; al: how much of each layer of the picture is there
  const parts = (t, x, y) => { const s = sig(t); return pts.map(d => { const a = x - t * d[0], b = y - t * d[1]; return Math.exp(-(a * a + b * b) / (2 * s * s)) / (2 * Math.PI * s * s * K); }); };
  const total = (t, x, y) => parts(t, x, y).reduce((a, b) => a + b, 0);
  // the peak of the mixture at the moment t: the highest of its values on a grid, and near the centres of its parts
  const peakAt = t => { let m = 0; for (let x = DOM.xa; x <= DOM.xb; x += 0.25) for (let y = DOM.ya; y <= DOM.yb; y += 0.25) m = Math.max(m, total(t, x, y)); for (const d of pts) m = Math.max(m, total(t, t * d[0], t * d[1])); return m; };
  const TEND = cfg.t_end ?? 1, pEnd = peakAt(TEND);   // the loop ends at TEND, and the highest point of the mixture then gets the height ZM
  // The colour at a place: the colours of the data points, each weighted by its part there raised to the power beta
  // (1: in the proportions of the parts, the posterior p(x1 | x_t = x); larger: mostly the colour of the highest part).
  const mixColour = (t, x, y, beta) => {
    const s2 = 2 * sig(t) ** 2, e = pts.map(d => -((x - t * d[0]) ** 2 + (y - t * d[1]) ** 2) / s2), m = Math.max(...e), c = [0, 0, 0]; let tot = 0;
    e.forEach((ek, k) => { const w = Math.exp(beta * (ek - m)); tot += w; for (let i = 0; i < 3; i++) c[i] += w * cols[k][i]; });
    return [c[0] / tot, c[1] / tot, c[2] / tot];
  };
  // the cloak over the parts: their sum, on the grid of the plane, floating LIFT over it where there is some (flat below EPS: not drawn); a line of its net every NET cells
  const BETA = cfg.sharp ?? 5, EPS = 0.006 * ZM, LIFT = 0.05 * ZM, NET = 3, CLOAK = rgbOf(C.fg), A_SHEET = LIGHT ? 0.07 : 0.06, A_NET = LIGHT ? 0.5 : 0.55;
  const cN1 = DOM.nx + 1, cdx = (DOM.xb - DOM.xa) / DOM.nx, cdy = (DOM.yb - DOM.ya) / DOM.ny, cZ = new Float64Array(cN1 * (DOM.ny + 1)), cX = new Float64Array(cZ.length), cY = new Float64Array(cZ.length);
  const col = (c, a = 1) => `rgb(${Math.min(255, c[0]) | 0} ${Math.min(255, c[1]) | 0} ${Math.min(255, c[2]) | 0} / ${a})`;   // (written with spaces: the light theme leaves it alone)
  const shade = (zx, zy) => Math.min(1.25, (0.42 + 0.68 * Math.max(0, (-zx * LDIR[0] - zy * LDIR[1] + LDIR[2]) / Math.hypot(zx, zy, 1))) / (0.42 + 0.68 * LDIR[2]));
  const TITLES = { parts: ['one Gaussian per data point', 'the net: their sum'], sum: ['their sum: the mixture'] };
  // the velocity at a point x (velocity): the point, the moment that is "sampled", the length of the arrows (lam · σ_t
  // per unit of speed: all of them in the same proportion, the same size at every moment, although the speeds grow as
  // 1/σ_t); the weights: how much of each Gaussian is at x, the posterior p(x1 | x_t = x)
  const xp = (cfg.x || [1.3, 0.35]).slice(), T_S = cfg.t_sample ?? 0.6, LAM = cfg.lam ?? 0.5;
  // a colour on the surface, fading into the floor where it is low; from above more slowly (k), so that the colour shows how much there is
  const onFloorK = (c, z, k) => { const f = 1 - Math.exp(-z / k); return [FLOOR[0] + f * (c[0] - FLOOR[0]), FLOOR[1] + f * (c[1] - FLOOR[1]), FLOOR[2] + f * (c[2] - FLOOR[2])]; };
  const weightsAt = (t, p) => { const s2 = 2 * sig(t) ** 2, e = pts.map(d => -((p[0] - t * d[0]) ** 2 + (p[1] - t * d[1]) ** 2) / s2), m = Math.max(...e), w = e.map(v => Math.exp(v - m)), sum = w.reduce((a, b) => a + b, 0); return w.map(v => v / sum); };
  const weights = t => weightsAt(t, xp);
  const arrowsAt = (t, p) => { const s = sig(t); return pts.map(d => condU(t, p[0], p[1], d).map(c => c * s)); };   // σ_t · u_t(p | x1) for every data point (see LAM)
  const avgOf = (w, us) => [0, 1].map(i => us.reduce((sum, u, k) => sum + w[k] * u[i], 0));
  // sampling: the samples, drawn in advance (a data point, then a point of its Gaussian at T_S)
  const NS = cfg.n_samples ?? (CFMV ? 20000 : 70), samples = SAMP || CFMV ? (() => { const r = rng(cfg.seed ?? 5), s = sig(T_S); return Array.from({ length: NS }, () => { const k = Math.floor(r() * K), d = pts[k]; return { k, x: [T_S * d[0] + s * gauss(r), T_S * d[1] + s * gauss(r)] }; }); })() : [];
  // step 4 (sampling): sample sn is on its way, sf of it done (0 to 1), the ones before it are done. mode 'step': this one,
  // slowly, then stop; 'all': all the rest, at full speed; 'idle': nothing moves. SLOW and FAST: seconds per sample.
  const SLOW = cfg.slow ?? 1.5, FAST = cfg.fast ?? 0.08;
  function sampState() {   // n: the samples done; cur: the one on its way, and its phase; slow: slow enough to light up the formula
    const s = st.manual ? 4 : st.stage;   // (the buttons work at every step: they switch to the run of step 4)
    if (s <= 0) return { n: 0, cur: -1, phase: null, slow: true };
    if (s < 4) return { n: 0, cur: 0, phase: ['pick', 'draw', 'arrow'][s - 1], slow: true };
    if (st.sn >= NS) return { n: NS, cur: -1, phase: null, slow: false };
    const f = st.sf;
    return { n: st.sn, cur: st.sn, phase: f < 0.3 ? 'pick' : f < 0.6 ? 'draw' : 'arrow', slow: st.smode !== 'all' };
  }
  if (SAMP || CFMV) { st.t = T_S; st.al.top = 1; for (const P of panels) camAt(P.v, 1); }
  const N0 = cfg.n_start ?? 400, GROW = 10, RD = cfg.disc ?? 0.35;   // cfm: the samples on the right, how long the run of fragment "1" takes (seconds), the radius of the circle around x
  // from a single sample, one in the circle (fragment "1"): the samples come in paced by the ones that land in the circle, the
  // first few slowly (so that the plain average can be seen turning), then faster, until all of them are there
  const IN = [];
  if (CFMV) {
    const inC = q => Math.hypot(q.x[0] - xp[0], q.x[1] - xp[1]) < RD, j = samples.findIndex(inC);
    if (j > 0) [samples[0], samples[j]] = [samples[j], samples[0]];
    samples.forEach((q, i) => { if (inC(q)) IN.push(i); });
  }
  const grown = () => {   // how many samples step 3 shows after st.tau seconds
    const M = IN.length, SL = 0.8, NSL = 6, m = st.tau < SL * (NSL - 1) ? 1 + st.tau / SL : NSL * Math.exp(Math.log(M / NSL) / (GROW - SL * (NSL - 1)) * (st.tau - SL * (NSL - 1)));
    if (m >= M) return NS;
    const a = Math.floor(m), f = m - a; return Math.round(IN[a - 1] + 1 + f * (IN[a] - IN[a - 1]));
  };
  function floorPlane(g, v, alpha) {   // the plane, a little beyond the grid of the surfaces (for the top view, which can show more), with a line every 4 cells as they have it
    const E = 16, xa = DOM.xa - E * cdx, xb = DOM.xb + E * cdx, ya = DOM.ya - E * cdy, yb = DOM.yb + E * cdy;
    const c = [[xa, ya], [xb, ya], [xb, yb], [xa, yb]].map(([x, y]) => v.p3(x, y, 0));
    g.globalAlpha = alpha; g.beginPath(); c.forEach(([X, Y], i) => (i ? g.lineTo(X, Y) : g.moveTo(X, Y))); g.closePath(); g.fillStyle = col(FLOOR); g.fill();
    g.strokeStyle = col(FLOOR.map(c => c * MESH)); g.lineWidth = 1; g.beginPath();
    for (let i = -E; i <= DOM.nx + E; i += 4) { const x = DOM.xa + i * cdx, [Xa, Ya] = v.p3(x, ya, 0), [Xb, Yb] = v.p3(x, yb, 0); g.moveTo(Xa, Ya); g.lineTo(Xb, Yb); }
    for (let j = -E; j <= DOM.ny + E; j += 4) { const y = DOM.ya + j * cdy, [Xa, Ya] = v.p3(xa, y, 0), [Xb, Yb] = v.p3(xb, y, 0); g.moveTo(Xa, Ya); g.lineTo(Xb, Yb); }
    g.stroke(); g.globalAlpha = 1;
  }
  function ring(g, v, c, r, color, alpha, width = 1.3) {   // a circle in the plane around c, and its centre
    if (alpha <= 0) return;
    g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = width; g.beginPath();
    for (let i = 0; i <= 64; i++) { const a = i / 64 * 2 * Math.PI, [X, Y] = v.p3(c[0] + r * Math.cos(a), c[1] + r * Math.sin(a), 0); if (i) g.lineTo(X, Y); else g.moveTo(X, Y); }
    g.stroke(); const [X, Y] = v.p3(c[0], c[1], 0); g.beginPath(); g.arc(X, Y, 2.6, 0, 7); g.fillStyle = color; g.fill(); g.globalAlpha = 1;
  }
  function arrowP(g, v, p, u, color, width, alpha, halo, scale = 1) {   // an arrow in the plane from p, scale·LAM·u long
    const L = LAM * scale, [X0, Y0] = v.p3(p[0], p[1], 0), [X1, Y1] = v.p3(p[0] + L * u[0], p[1] + L * u[1], 0), D = Math.hypot(X1 - X0, Y1 - Y0);
    if (D < 2 || alpha <= 0) return;
    const a = Math.atan2(Y1 - Y0, X1 - X0), hd = Math.min(6 + 1.6 * width, 0.45 * D);
    g.lineCap = 'round'; g.lineJoin = 'round'; g.beginPath(); g.moveTo(X0, Y0); g.lineTo(X1, Y1);
    for (const sg of [-1, 1]) { g.moveTo(X1, Y1); g.lineTo(X1 - hd * Math.cos(a + sg * 0.5), Y1 - hd * Math.sin(a + sg * 0.5)); }
    g.globalAlpha = alpha; if (halo) { g.strokeStyle = HALO; g.lineWidth = width + 2.5; g.stroke(); }
    g.strokeStyle = color; g.lineWidth = width; g.stroke(); g.globalAlpha = 1;
  }
  function drawPanel(P, t, pk) {
    const { g, v, kind } = P, T = VEL ? st.al.top : 0, fade = ease(T), hgt = p => heightOf(p, pk, pEnd, ZM);   // T: how far the camera has come down to the top view
    if (VEL) camAt(v, T);
    g.fillStyle = C.bg2; g.fillRect(0, 0, PW, H);
    if (T > 0) floorPlane(g, v, fade);
    if (kind === 'sum') {   // (from above: its colours, without the shading by the slope, and fading out more slowly where there is little)
      const kz = 0.09 + 0.6 * fade;
      drawSurface(g, v, { ...DOM, items: pts.map((p, i) => pinItem(g, v, p, ZP, hexes[i])), relief: 1 - fade, edges: fade < 0.5, height: (x, y) => hgt(total(t, x, y)), color: (x, y, z) => onFloorK(mixColour(t, x, y, 1), z, kz) });
    } else {
      const gg = T > 0 ? P.lg : g;   // with the camera on its way down, the hills are drawn aside and faded out
      if (T > 0) gg.clearRect(0, 0, PW, H);
      if (fade < 1) {
        for (let j = 0; j <= DOM.ny; j++) for (let i = 0; i <= DOM.nx; i++) {
          const q = j * cN1 + i, x = DOM.xa + i * cdx, y = DOM.ya + j * cdy, z = hgt(total(t, x, y)), [X, Y] = v.p3(x, y, z + LIFT * (1 - Math.exp(-z / 0.1)));
          cZ[q] = z; cX[q] = X; cY[q] = Y;
        }
        const RIGHT = v.sinA > 1e-9;
        // the parts, as solid hills: the highest of them at every place (the mesh of the plane fades out on them); each
        // cell of the cloak right after the cell of the hills under it
        drawSurface(gg, v, { ...DOM, items: pts.map((p, i) => pinItem(gg, v, p, ZP, hexes[i])), meshFade: 0.05, height: (x, y) => hgt(Math.max(...parts(t, x, y))), color: (x, y, z) => onFloor(mixColour(t, x, y, BETA), z),
          after: (i, j) => {
            const a = j * cN1 + i, b = a + 1, c = a + cN1 + 1, e = a + cN1;
            if (Math.max(cZ[a], cZ[b], cZ[c], cZ[e]) < EPS) return;
            const zx = (cZ[b] + cZ[c] - cZ[a] - cZ[e]) / (2 * cdx), zy = (cZ[e] + cZ[c] - cZ[a] - cZ[b]) / (2 * cdy);
            gg.beginPath(); gg.moveTo(cX[a], cY[a]); gg.lineTo(cX[b], cY[b]); gg.lineTo(cX[c], cY[c]); gg.lineTo(cX[e], cY[e]); gg.closePath();
            gg.fillStyle = col(CLOAK, A_SHEET * shade(zx, zy)); gg.fill();
            const L = (RIGHT ? (i === 0 ? 1 : 0) | ((i + 1) % NET === 0 || i === DOM.nx - 1 ? 4 : 0) : (i % NET === 0 ? 1 : 0) | (i === DOM.nx - 1 ? 4 : 0)) | ((j + 1) % NET === 0 || j === DOM.ny - 1 ? 2 : 0) | (j === 0 ? 8 : 0);
            if (!L) return;
            gg.strokeStyle = col(CLOAK, A_NET); gg.lineWidth = 1; gg.beginPath();   // its lines of the net, each drawn with the nearer of its two cells
            if (L & 1) { gg.moveTo(cX[a], cY[a]); gg.lineTo(cX[e], cY[e]); }
            if (L & 2) { gg.moveTo(cX[e], cY[e]); gg.lineTo(cX[c], cY[c]); }
            if (L & 4) { gg.moveTo(cX[b], cY[b]); gg.lineTo(cX[c], cY[c]); }
            if (L & 8) { gg.moveTo(cX[a], cY[a]); gg.lineTo(cX[b], cY[b]); }
            gg.stroke();
          } });
        if (T > 0) { g.globalAlpha = 1 - fade; g.drawImage(P.layer, 0, 0, PW, H); g.globalAlpha = 1; }
      }
      if (T > 0) pts.forEach((d, k) => ring(g, v, [t * d[0], t * d[1]], sig(t), hexes[k], 0.6 * fade));   // from above: every Gaussian as a circle of one standard deviation around its centre
    }
    pts.forEach((p, i) => pinHead(g, v, p, ZP, hexes[i], 4.5));
    if (VEL && st.al.x > 0) {   // the point x, the velocity of every Gaussian there (the less of it is at x, the fainter), and their weighted average
      const a = st.al.x * Math.max(0, Math.min(1, (T - 0.5) / 0.5)), w = weights(t), wmax = Math.max(...w), s = sig(t), us = pts.map(d => condU(t, xp[0], xp[1], d).map(c => c * s));   // (σ_t · u: see LAM)
      if (a > 0) {
        if (kind === 'parts') us.forEach((u, k) => arrowP(g, v, xp, u, hexes[k], 3, a * Math.max(0.06, Math.pow(w[k] / wmax, 0.85)), true));
        if (st.al.avg > 0) arrowP(g, v, xp, [0, 1].map(i => us.reduce((sum, u, k) => sum + w[k] * u[i], 0)), C.fg, 4.4, a * st.al.avg, true);
        const [X, Y] = v.p3(xp[0], xp[1], 0);
        g.globalAlpha = a; g.beginPath(); g.arc(X, Y, 5.5, 0, 7); g.fillStyle = C.fg; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.8; g.stroke();
        richLine(g, X - 22, Y - 7, 16, [['x']], { bold: true, color: C.fg, align: 'left' }); g.globalAlpha = 1;
      }
    }
    const top = VEL && T > 0.5, lines = cfg.titles?.[KINDS.indexOf(kind)] ?? (kind === 'parts' ? (top ? ['one Gaussian per data point', 'circles: one standard deviation; arrows: their velocities at x'] : TITLES.parts)
      : VEL && st.al.avg > 0.5 ? ['their sum: the mixture', 'arrow: the velocity of the mixture at x'] : TITLES.sum);
    lines.forEach((line, i) => { g.textAlign = 'left'; g.font = i ? '13px Inter, Arial' : 'bold 14px Inter, Arial'; g.fillStyle = i ? C.dim : C.fg; g.fillText(line, 14, 23 + 18 * i); });
    if (P === panels[0]) { g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`${VEL && st.stage >= 2 && !st.tw && Math.abs(t - T_S) < 1e-3 ? 'sampled: ' : ''}t = ${t.toFixed(2)}`, PW - 14, 23); }
  }
  let lit = null;   // sampling: the part of the formula on the slide that is lit up
  function setLit(sel) { if (sel === lit) return; lit = sel; for (const e of sec?.querySelectorAll('.hl-data, .hl-cond, .hl-est') || []) e.classList.toggle('lit', !!sel && e.matches(sel)); }
  function topBg(P) {   // what does not change in the top view at T_S: the plane and, on the right, the mixture, from above
    if (!P.bg) {
      const t = T_S; P.bg = document.createElement('canvas'); P.bg.width = P.canvas.width; P.bg.height = P.canvas.height;
      const b = P.bg.getContext('2d'); b.fillStyle = C.bg2; b.fillRect(0, 0, PW, H); floorPlane(b, P.v, 1);
      if (P.kind === 'sum') { const pk = peakAt(t); drawSurface(b, P.v, { ...DOM, relief: 0, edges: false, height: (x, y) => heightOf(total(t, x, y), pk, pEnd, ZM), color: (x, y, z) => onFloorK(mixColour(t, x, y, 1), z, 0.69) }); }
    }
    return P.bg;
  }
  const titleLines = (g, lines) => lines.forEach((line, i) => { g.textAlign = 'left'; g.font = i ? '13px Inter, Arial' : 'bold 14px Inter, Arial'; g.fillStyle = i ? C.dim : C.fg; g.fillText(line, 14, 23 + 18 * i); });
  function drawCfm(P) {
    const { g, v, kind } = P, t = T_S, s = sig(t), stg = 3, N = grown();   // (stg: everything of the former steps is shown from the start; N: one sample until fragment "1")
    const own = q => condU(t, q.x[0], q.x[1], pts[q.k]).map(c => c * s);   // (σ_t ·) the arrow of the data point the sample came from
    g.drawImage(topBg(P), 0, 0, PW, H);
    if (kind === 'parts') pts.forEach((d, j) => ring(g, v, [t * d[0], t * d[1]], s, hexes[j], 0.35));
    const n = kind === 'parts' ? N : N0, rad = n > 1200 ? 1.3 : 2.2, near = q => Math.hypot(q.x[0] - xp[0], q.x[1] - xp[1]) < RD;
    const groups = new Map();   // (on the left the dots are many: one path per colour and brightness)
    for (let i = 0; i < n; i++) {   // the samples: on the left in the colour of the data point they came from (with the circle, faint outside it), on the right with their targets (the first ones)
      const q = samples[i], [X, Y] = v.p3(q.x[0], q.x[1], 0), al = (kind === 'parts' ? 0.9 : 0.7) * (stg >= 1 && !near(q) ? (n > 1200 ? 0.3 : 0.45) : 1);
      if (kind === 'sum') {
        if (i < 120) arrowP(g, v, q.x, avgOf(weightsAt(t, q.x), arrowsAt(t, q.x)), C.fg, 1.5, stg >= 1 ? 0.35 : 0.65, false, 0.5);
        g.globalAlpha = al; g.beginPath(); g.arc(X, Y, rad, 0, 7); g.fillStyle = C.fg; g.fill(); g.globalAlpha = 1; continue;
      }
      const key = q.k * 2 + (al < 0.85 ? 0 : 1); let gp = groups.get(key); if (!gp) groups.set(key, gp = { col: hexes[q.k], al, path: new Path2D() });
      gp.path.moveTo(X + rad, Y); gp.path.arc(X, Y, rad, 0, 7);
    }
    for (const gp of groups.values()) { g.globalAlpha = gp.al; g.fillStyle = gp.col; g.fill(gp.path); } g.globalAlpha = 1;
    pts.forEach((p, i) => pinHead(g, v, p, ZP, hexes[i], 4.5));
    const inside = [];
    if (stg >= 1) {   // the circle around x and, on the left, the arrows of the samples in it, each to its own data point
      for (let i = 0; i < N; i++) if (Math.hypot(samples[i].x[0] - xp[0], samples[i].x[1] - xp[1]) < RD) inside.push(i);
      const [X, Y] = v.p3(xp[0], xp[1], 0); g.beginPath(); g.arc(X, Y, RD * v.sc, 0, 7); g.strokeStyle = C.fg; g.lineWidth = 2; g.stroke();
      if (kind === 'parts' && stg >= 3) inside.slice(-8).forEach((i, k, a) => arrowP(g, v, samples[i].x, own(samples[i]), hexes[samples[i].k], 2, 0.95 * Math.pow(0.78, a.length - 1 - k), false));   // (step 3: the latest ones, as long as their average, older ones fainter)
      else if (kind === 'parts') inside.slice(0, 18).forEach(i => arrowP(g, v, samples[i].x, own(samples[i]), hexes[samples[i].k], stg >= 2 ? 1.6 : 2.2, stg >= 2 ? 0.55 : 0.95, false, stg >= 2 ? 0.45 : 0.7));   // (a few of them drawn; smaller once their average is there)
    }
    if (stg >= 2) {   // the weighted average at x (wide, faint) and, on the left, the plain average of the arrows in the circle (thin) on it
      arrowP(g, v, xp, avgOf(weightsAt(t, xp), arrowsAt(t, xp)), C.fg, 11, 0.42, false);
      if (kind === 'parts' && inside.length) arrowP(g, v, xp, [0, 1].map(c => inside.reduce((sum, i) => sum + own(samples[i])[c], 0) / inside.length), C.fg, 3.2, 1, true);
    }
    titleLines(g, cfg.titles?.[KINDS.indexOf(kind)] ?? (kind === 'parts'
      ? ['the targets of the conditional loss', 'each sample with the arrow of the data point it came from', ...(stg >= 2 ? [`${inside.length === 1 ? 'thin: the one arrow in the circle so far' : `thin: the plain average of the ${inside.length} arrows in the circle`}; wide: the weighted average at x`] : [])]
      : ['the targets of empirical flow matching', 'the weighted average at each sample']));
    if (P === panels[0]) { g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`t = ${t.toFixed(2)}`, PW - 14, 23); }
  }
  function drawSampled(P) {
    const { g, v, kind } = P, t = T_S, s = sig(t), S = sampState(), cur = S.cur >= 0 ? samples[S.cur] : null, k = cur ? cur.k : -1;
    g.drawImage(topBg(P), 0, 0, PW, H);
    if (kind === 'parts') pts.forEach((d, j) => ring(g, v, [t * d[0], t * d[1]], s, hexes[j], j === k ? 1 : 0.5, j === k ? 2.6 : 1.3));
    for (let i = 0; i < S.n; i++) {   // the samples so far: on the left in the colour of the data point they came from, on the right with their targets
      const q = samples[i], [X, Y] = v.p3(q.x[0], q.x[1], 0);
      if (kind === 'sum') arrowP(g, v, q.x, avgOf(weightsAt(t, q.x), arrowsAt(t, q.x)), C.fg, 1.6, 0.7, false, 0.5);
      g.beginPath(); g.arc(X, Y, kind === 'parts' ? 2.8 : 2.4, 0, 7); g.fillStyle = kind === 'parts' ? hexes[q.k] : C.fg; g.fill();
    }
    pts.forEach((p, i) => pinHead(g, v, p, ZP, hexes[i], i === k && kind === 'parts' ? 6.5 : 4.5));
    if (cur && kind === 'parts' && S.phase === 'pick') { const [X, Y] = v.p3(pts[k][0], pts[k][1], 0); g.beginPath(); g.arc(X, Y, 11, 0, 7); g.strokeStyle = hexes[k]; g.lineWidth = 2; g.stroke(); }   // the data point picked
    if (cur && S.phase !== 'pick') {   // the point drawn from its Gaussian and, in the third step, the weighted average there
      if (S.phase === 'arrow') {
        const w = weightsAt(t, cur.x), us = arrowsAt(t, cur.x), wmax = Math.max(...w);
        if (kind === 'parts') us.forEach((u, j) => arrowP(g, v, cur.x, u, hexes[j], 3, Math.max(0.06, Math.pow(w[j] / wmax, 0.85)), true));
        arrowP(g, v, cur.x, avgOf(w, us), C.fg, 4.4, 1, true);
      }
      const [X, Y] = v.p3(cur.x[0], cur.x[1], 0); g.beginPath(); g.arc(X, Y, 5.5, 0, 7); g.fillStyle = C.fg; g.fill(); g.strokeStyle = C.bg; g.lineWidth = 1.8; g.stroke();
    }
    const lines = cfg.titles?.[KINDS.indexOf(kind)] ?? (kind === 'parts' ? ['one Gaussian per data point', 'a data point, then a point from its Gaussian'] : ['their sum: the mixture', 'dots: samples of it; arrows: the weighted average at each']);
    lines.forEach((line, i) => { g.textAlign = 'left'; g.font = i ? '13px Inter, Arial' : 'bold 14px Inter, Arial'; g.fillStyle = i ? C.dim : C.fg; g.fillText(line, 14, 23 + 18 * i); });
    if (P === panels[0]) { g.font = '13px Inter, Arial'; g.textAlign = 'right'; g.fillStyle = C.dim; g.fillText(`t = ${t.toFixed(2)}`, PW - 14, 23); }
  }
  function draw() {
    if (CFMV) { for (const P of panels) drawCfm(P); st.dirty = false; return; }
    if (SAMP) { const S = sampState(); setLit(S.slow && S.phase ? { pick: '.hl-data', draw: '.hl-cond', arrow: '.hl-est' }[S.phase] : null); for (const P of panels) drawSampled(P); st.dirty = false; return; }
    const t = st.t, pk = peakAt(t); for (const P of panels) drawPanel(P, t, pk); st.dirty = false;
  }
  const R0 = 0.9, RUN = 6, R1 = 2;   // the loop, in seconds: wait at t = 0, run, wait at t = TEND
  const sec = el.closest('section'), deck = el.closest('.reveal');
  // the stages (velocity), from the fragments of the slide: 0 the loop in 3D; 1 the top view at t = 0, the point x and the velocities
  // there; 2 the sampled moment; 3 the weighted average
  const fromDom = () => Math.max(0, ...[...(sec?.querySelectorAll('.fragment[data-stage].visible') || [])].map(f => +f.dataset.stage));
  const wanted = () => (SAMP || CFMV ? { top: 1, x: 0, avg: 0 } : { top: st.stage >= 1 ? 1 : 0, x: st.stage >= 1 ? 1 : 0, avg: st.stage >= 3 ? 1 : 0 });
  let raf = 0, last = null;
  function tick(now) {
    if (!st.on || !panels[0].canvas.isConnected) { raf = 0; return; }
    const dt = last == null ? 0 : Math.min(0.1, (now - last) / 1000); last = now;
    if (st.playing) { st.ph += dt; if (st.ph > R0 + RUN + R1) st.ph = 0; st.t = TEND * Math.max(0, Math.min(1, (st.ph - R0) / RUN)); slider.value = st.t; st.dirty = true; }
    if (st.tw) { st.tw.u = Math.min(1, st.tw.u + dt / st.tw.dur); st.t = st.tw.from + (st.tw.to - st.tw.from) * ease(st.tw.u); slider.value = st.t; if (st.tw.u >= 1) st.tw = null; st.dirty = true; }
    if (SAMP && (st.stage >= 4 || st.manual) && st.sn < NS && st.smode !== 'idle') {
      if (st.smode === 'step') { st.sf = Math.min(1, st.sf + dt / SLOW); if (st.sf >= 1) { st.smode = 'idle'; setBtns(); } }
      else { st.sf += dt / FAST; while (st.sf >= 1 && st.sn < NS) { st.sn++; st.sf -= 1; } if (st.sn >= NS) { st.sn = NS; st.smode = 'idle'; setBtns(); } }
      st.dirty = true;
    }
    if (CFMV && st.stage >= 1 && st.tau < GROW) { st.tau += dt; st.dirty = true; }
    const to = wanted(); for (const k in to) if (st.al[k] !== to[k]) { const r = k === 'top' ? 1.1 : 0.45; st.al[k] = to[k] > st.al[k] ? Math.min(1, st.al[k] + dt / r) : Math.max(0, st.al[k] - dt / r); st.dirty = true; }
    if (st.dirty) draw();
    raf = requestAnimationFrame(tick);
  }
  const run = () => { st.on = true; last = null; if (!raf) raf = requestAnimationFrame(tick); };
  const play = () => { st.playing = true; btn.textContent = '⏸'; st.dirty = true; run(); };
  const pause = () => { st.playing = false; btn.textContent = '▶'; };
  const btn = h('button', { style: 'min-width:2.4em', onclick: () => (st.playing ? pause() : play()) }, '▶');
  const slider = h('input', { type: 'range', min: 0, max: TEND, step: 0.005, value: st.t, style: 'width:12em', oninput: e => { pause(); st.tw = null; st.t = +e.target.value; st.ph = R0 + st.t / TEND * RUN; draw(); } });
  function setStage(s, animate) {
    if (SAMP) {   // (the arrow key into step 4: one more sample, slowly; coming back to the slide: all of them)
      if (animate) st.manual = false;
      if (s >= 4 && st.stage < 4 && animate) { st.sn = 1; st.sf = 0; st.smode = 'step'; }   // (coming back, the run is as it was left)
      st.stage = s; st.dirty = true; if (typeof setBtns === 'function') setBtns(); return;
    }
    if (CFMV) { if (s < 1) st.tau = 0; else if (st.stage < 1 || !animate) st.tau = animate ? 0 : 1e9; st.stage = s; st.dirty = true; return; }   // (the run starts with the arrow key; coming back, it is done)
    const before = st.stage; st.stage = s;
    if (s >= 1) {   // no loop: the time goes to 0 (stage 1) or to the sampled moment (2, 3)
      pause(); const to = s >= 2 ? T_S : 0, crosses = before === 0 || (before >= 2) !== (s >= 2);
      if (!animate) { st.t = to; st.tw = null; } else if (crosses && Math.abs(st.t - to) > 1e-4) st.tw = { from: st.t, to, u: 0, dur: to > st.t ? 2.4 : 0.8 };
      slider.value = st.t;
    } else if (animate && before >= 1) { st.tw = null; st.t = 0; st.ph = 0; play(); }   // back to the loop
    if (!animate) st.al = wanted();
    btn.style.visibility = s >= 1 ? 'hidden' : '';
    st.dirty = true;
  }
  el.style.width = W + 'px';
  // sampling: pause the run of step 4, or start it again
  // sampling: the next sample (slowly), all the rest (at full speed; again to pause), from the first new sample again
  const goRun = () => { if (st.stage < 4) st.manual = true; st.dirty = true; run(); };
  const sNext = h('button', { onclick: () => { goRun(); if (st.sn >= NS) return; if (st.sf >= 1) { st.sn++; st.sf = 0; } st.smode = st.sn < NS ? 'step' : 'idle'; setBtns(); } }, 'next sample');
  const sAll = h('button', { style: 'min-width:4.5em', onclick: () => { goRun(); if (st.smode === 'all') st.smode = 'idle'; else { if (st.sn >= NS) { st.sn = 1; st.sf = 0; } else if (st.sf >= 1) { st.sn++; st.sf = 0; } st.smode = 'all'; } setBtns(); } }, '▶ all');
  const sAgain = h('button', { onclick: () => { goRun(); st.sn = 1; st.sf = 0; st.smode = 'step'; setBtns(); } }, 'again');
  function setBtns() { sAll.textContent = st.smode === 'all' ? '⏸' : '▶ all'; }
  const sCtl = SAMP ? [h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, sNext, sAll, sAgain)] : [];
  el.append(h('div', { style: `display:flex; gap:${GAP}px` }, ...panels.map(P => P.canvas)), ...sCtl, ...(SAMP || CFMV ? [] : [h('div', { class: 'wctl interactive-only', style: 'justify-content:center; gap:0.5em' }, h('label', {}, 'time t'), slider, btn)]));
  if (isPrint()) { if (VEL) setStage(3, false); else if (SAMP) { st.sn = NS; setStage(4, false); } else if (CFMV) setStage(1, false); else st.t = cfg.print_t ?? 0.45; draw(); return; }
  draw();
  if (VEL || SAMP || CFMV) for (const type of ['fragmentshown', 'fragmenthidden'])   // the arrow keys (a stage fragment may share its step with other fragments)
    deck?.addEventListener(type, ev => { if (!panels[0].canvas.isConnected || !sec?.contains(ev.fragment)) return; const s = fromDom(); if (s !== st.stage) { setStage(s, true); run(); } });
  if (VEL) {
    for (const P of panels) {   // the point x can be dragged, in the top view
      let drag = false;
      const at = ev => { const r = P.canvas.getBoundingClientRect(), X = (ev.clientX - r.left) * PW / r.width, Y = (ev.clientY - r.top) * H / r.height; return [(X - P.v.cx) / P.v.sc, (P.v.cy - Y) / P.v.sc]; };
      const ready = () => st.stage >= 1 && st.al.top >= 1, near = ev => { const [x, y] = at(ev); return Math.hypot(x - xp[0], y - xp[1]) * P.v.sc < 14; };
      P.canvas.addEventListener('pointerdown', ev => { if (ready() && near(ev)) { drag = true; P.canvas.setPointerCapture(ev.pointerId); ev.preventDefault(); } });
      P.canvas.addEventListener('pointermove', ev => {
        if (drag) { const [x, y] = at(ev); xp[0] = Math.max(TB.xa, Math.min(TB.xb, x)); xp[1] = Math.max(TB.ya, Math.min(TB.yb, y)); st.dirty = true; }
        else P.canvas.style.cursor = ready() && near(ev) ? 'grab' : '';
      });
      P.canvas.addEventListener('pointerup', () => { drag = false; });
    }
  }
  const enter = () => { setStage(VEL || SAMP || CFMV ? fromDom() : 0, false); if (st.stage === 0 && !SAMP && !CFMV) { st.ph = 0; st.t = 0; play(); } else run(); };
  deck?.addEventListener('slidechanged', ev => { if (!panels[0].canvas.isConnected) return; if (ev.currentSlide?.contains(el)) enter(); else { pause(); st.on = false; } });
  if (sec?.classList.contains('present')) enter();
}
