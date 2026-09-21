// Stirring milk into coffee, seen from above: geometry, a velocity field, and integrators. No DOM here, so the same
// code can be checked in Node. The surface of the coffee is the unit disc; x points to the right, y up.
//
// The field is a swirl around a spoon, and the spoon travels around the cup:
//   ψ_t(x) = A·(1 − |x|²)²·exp(−|x − c(t)|² / (2s²)),   u_t = (∂ψ/∂y, −∂ψ/∂x),   c(t) on a circle of radius rho.
// So the field changes with time, in direction too: the same pattern, turning with the spoon. Nothing flows through
// the wall (ψ and its gradient vanish there) and areas are preserved (u comes from a stream function): the flow shears
// and folds, it does not compress. Whatever is drawn on the surface is stretched into streaks and folded over.
// There is no formula for where a point ends up: the flow is computed with many small Runge–Kutta steps (`paths`),
// and that is what the pictures call exact.
// Time runs over [0, 1]: t = 0 is the pattern as it was poured, t = 1 the stirred cup.

export const DEFAULTS = { A: 2.4, orbits: 1.5, rho: 0.42, s: 0.36, phase: 0.6 };   // strength; laps of the spoon; its distance from the centre; the size of the swirl; where the spoon starts (radians)
const TAU = 2 * Math.PI;
export const RIM = 0.985;   // how far out a point of the surface can be (the wall of the cup is at 1)

// where the spoon is at time t
export const spoon = (t, p = DEFAULTS) => { const a = p.phase + TAU * p.orbits * t; return [p.rho * Math.cos(a), p.rho * Math.sin(a)]; };
export function u(x, y, t, p = DEFAULTS) {
  const a = p.phase + TAU * p.orbits * t, dx = x - p.rho * Math.cos(a), dy = y - p.rho * Math.sin(a), w = 1 - x * x - y * y;
  if (w <= 0) return [0, 0];
  const g = p.A * Math.exp(-(dx * dx + dy * dy) / (2 * p.s * p.s)) * w, k = w / (p.s * p.s);
  return [g * (-4 * y - k * dy), g * (4 * x + k * dx)];
}
// The middle of the swirl (where ψ is largest) is a little closer to the centre of the cup than the spoon: its
// distance from the centre. And the fastest speed in the cup. The pattern only turns, so neither depends on time.
export function eyeRadius(p = DEFAULTS) {
  let lo = 0, hi = p.rho;   // the derivative of log ψ along the ray through the spoon changes sign in between
  for (let i = 0; i < 40; i++) { const r = (lo + hi) / 2; if (-4 * r / (1 - r * r) - (r - p.rho) / (p.s * p.s) > 0) lo = r; else hi = r; }
  return (lo + hi) / 2;
}
export function maxSpeed(p = DEFAULTS) {
  let m = 0;
  for (let i = -40; i <= 40; i++) for (let j = -40; j <= 40; j++) m = Math.max(m, Math.hypot(...u(i / 40, j / 40, 0, p)));
  return m;
}

// One classical Runge–Kutta step of size h along a field f(t, x, y) → [vx, vy], starting at time t
export function rk4(f, x, y, t, h) {
  const k1 = f(t, x, y), k2 = f(t + h / 2, x + h / 2 * k1[0], y + h / 2 * k1[1]),
    k3 = f(t + h / 2, x + h / 2 * k2[0], y + h / 2 * k2[1]), k4 = f(t + h, x + h * k3[0], y + h * k3[1]);
  return [x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), y + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
}
// n such steps over [0, 1] (used for a learned field); returns the n + 1 points of the path
export function rk4Path(f, x, y, n) {
  const path = [[x, y]];
  for (let k = 0; k < n; k++) { [x, y] = rk4(f, x, y, k / n, 1 / n); path.push([x, y]); }
  return path;
}

// The flow: where the points `pts` are at the times 0, 1/n, …, 1. One Float32Array per point, x and y alternating.
export const NT = 160;
export function paths(pts, p = DEFAULTS, n = NT) {
  const f = (t, x, y) => u(x, y, t, p);
  return pts.map(([x, y]) => { const a = new Float32Array(2 * (n + 1)); a[0] = x; a[1] = y; for (let k = 0; k < n; k++) { [x, y] = rk4(f, x, y, k / n, 1 / n); a[2 * k + 2] = x; a[2 * k + 3] = y; } return a; });
}
// the point of such a path at time t (between two stored times: on the straight piece that joins them)
export function along(path, t) {
  const n = path.length / 2 - 1, f = Math.max(0, Math.min(n - 1e-9, t * n)), i = Math.floor(f), s = f - i;
  return [path[2 * i] + s * (path[2 * i + 2] - path[2 * i]), path[2 * i + 1] + s * (path[2 * i + 3] - path[2 * i + 1])];
}

// Explicit Euler uses the velocity at the start of the step.
export function eulerStep(x, y, t, h, p = DEFAULTS) {
  const [vx, vy] = u(x, y, t, p);
  return [x + h * vx, y + h * vy];
}

// ---- the pattern poured into the cup: a heart of milk, its tip towards the viewer ----
const SIZE = 0.74;   // how far from the centre of the cup the heart reaches
// the outline as a closed polygon with n vertices, centred on its centre of mass
export function heart(n = 360) {
  const raw = Array.from({ length: n }, (_, i) => { const t = TAU * i / n, s = Math.sin(t);
    return [16 * s * s * s, 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)]; });
  let A = 0, cx = 0, cy = 0;
  raw.forEach(([x0, y0], i) => { const [x1, y1] = raw[(i + 1) % n], c = x0 * y1 - x1 * y0; A += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c; });
  cx /= 3 * A; cy /= 3 * A;
  const k = SIZE / Math.max(...raw.map(([x, y]) => Math.hypot(x - cx, y - cy)));
  return raw.map(([x, y]) => [(x - cx) * k, (y - cy) * k]);
}
const OUT = heart(240);
export const AREA = Math.abs(OUT.reduce((s, [x0, y0], i) => { const [x1, y1] = OUT[(i + 1) % OUT.length]; return s + x0 * y1 - x1 * y0; }, 0)) / 2;
// is (x, y) inside the heart, at least `margin` away from its outline?
export function inside(x, y, margin = 0) {
  let inn = false;
  for (let i = 0, j = OUT.length - 1; i < OUT.length; j = i++) {
    const [xi, yi] = OUT[i], [xj, yj] = OUT[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inn = !inn;
  }
  return inn && (!margin || OUT.every(([px, py]) => Math.hypot(x - px, y - py) > margin));
}

// The milk as about n particles: a jittered hexagonal grid inside the heart, so that the particles are spread evenly
// without looking regular. r: a random number generator returning numbers in [0, 1).
export function particles(n, r) {
  const s = Math.sqrt(AREA / (n * Math.sqrt(3) / 2)), dy = s * Math.sqrt(3) / 2, pts = [];
  for (let j = 0, y0 = -1 + dy / 2; y0 < 1; j++, y0 += dy)
    for (let x0 = (j % 2 ? s / 2 : 0) - Math.ceil(1 / s) * s; x0 < 1; x0 += s) {
      const x = x0 + (r() - 0.5) * 0.7 * s, y = y0 + (r() - 0.5) * 0.7 * dy;
      if (inside(x, y)) pts.push([x, y]);
    }
  return pts;
}

// Points spread evenly inside the heart (a hexagonal grid, kept a little away from the outline)
export function gridPoints(spacing = 0.24, margin = 0.07) {
  const pts = [], dy = spacing * Math.sqrt(3) / 2;
  for (let j = -8; j <= 8; j++) for (let i = -8; i <= 8; i++) {
    const x = (i + (j % 2 ? 0.5 : 0)) * spacing, y = (j + 0.2) * dy;
    if (inside(x, y, margin)) pts.push([x, y]);
  }
  return pts;
}

// Specks of foam spread evenly over the whole surface: they show that the coffee moves too, not only the milk
export function specks(n, r) {
  return Array.from({ length: n }, () => { const rad = 0.96 * Math.sqrt(r()), th = TAU * r(); return [rad * Math.cos(th), rad * Math.sin(th)]; });
}
