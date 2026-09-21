// The melting snowman: geometry, a velocity field with a closed-form flow, and integrators. No DOM here, so the same
// code can be checked in Node. The snowman stands on a table at y = 0; x is the horizontal axis.
//
// The field changes with time: u_t(x, y) = (a(t)·x / (1 + max(y, 0)/l), −c·y). At first there is only the pull
// downwards: every point sinks towards the table at a rate proportional to its height. The sideways part grows in
// later, a(t) = A·(e^{ct} − 1), and it is strongest near the table: the base spreads into a puddle while the top
// mostly sinks. The flow is still in closed form. With w = e^{ct} and k = max(y0, 0)/l,
//   y(t) = y0·e^{−ct},   x(t) = x0·exp( (A/c)·[ (w − 1) − (1 + k)·ln((w + k)/(1 + k)) ] ).
// Time runs over [0, 1]: t = 0 is the snowman, t = 1 the puddle. A is set from the parameter a, so that the puddle is
// about as wide as the one of a field with the constant rate a(t) = a.

export const DEFAULTS = { a: 2, c: 1.6, l: 0.4 };
export const DISCS = [[0.85, 1.0], [2.25, 0.72], [3.25, 0.5]];   // (height of the centre, radius), bottom to top; the bottom disc is cut by the table
export const TOP = DISCS[2][0] + DISCS[2][1];

const ramp = p => 0.95 * p.a * p.c / (Math.exp(p.c) - 1 - p.c);   // A; the factor 0.95 matches the width of the puddle to the constant-rate field
// the sideways rate at time t
export const spread = (t, p = DEFAULTS) => ramp(p) * (Math.exp(p.c * t) - 1);
export const u = (x, y, t, p = DEFAULTS) => [spread(t, p) * x / (1 + Math.max(y, 0) / p.l), -p.c * y];

// where the point that is at (x, y) at time 0 is at time t
export function flow(x, y, t, p = DEFAULTS) {
  const k = Math.max(y, 0) / p.l, w = Math.exp(p.c * t);
  return [x * Math.exp(ramp(p) / p.c * ((w - 1) - (1 + k) * Math.log((w + k) / (1 + k)))), y * Math.exp(-p.c * t)];
}

// one explicit Euler step of size h along u, taken at time t
export function eulerStep(x, y, t, h, p = DEFAULTS) { const [ux, uy] = u(x, y, t, p); return [x + h * ux, y + h * uy]; }

// n Euler steps over the time interval [0, 1]; returns the n + 1 points of the path
export function eulerPath(x, y, n, p = DEFAULTS) {
  const path = [[x, y]];
  for (let k = 0; k < n; k++) { [x, y] = eulerStep(x, y, k / n, 1 / n, p); path.push([x, y]); }
  return path;
}

// n classical Runge–Kutta steps over [0, 1] along any field f(t, x, y) → [vx, vy] (used for a learned field);
// returns the n + 1 points of the path
export function rk4Path(f, x, y, n) {
  const path = [[x, y]], h = 1 / n;
  for (let k = 0; k < n; k++) {
    const t = k * h, k1 = f(t, x, y), k2 = f(t + h / 2, x + h / 2 * k1[0], y + h / 2 * k1[1]),
      k3 = f(t + h / 2, x + h / 2 * k2[0], y + h / 2 * k2[1]), k4 = f(t + h, x + h * k3[0], y + h * k3[1]);
    x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    path.push([x, y]);
  }
  return path;
}

// Snowflakes in the air around the snowman, at time 0: about n of them inside [−xr, xr] × [ymin, ytop] and, with
// above: true, more above that, as many as come down into it by time 1 (the field moves everything, the air included).
// They are spread evenly in x and evenly in log y: the field shrinks every height by the same factor, so the spread
// of the heights looks the same at all times.
export function flakes(n, r, xr, ytop, p = DEFAULTS, above = true, ymin = 0.12) {
  const yhi = above ? ytop * Math.exp(p.c) : ytop, m = Math.round(n * Math.log(yhi / ymin) / Math.log(ytop / ymin)), pts = [];
  for (let i = 0; i < m; i++) pts.push([(2 * r() - 1) * xr, ymin * Math.pow(yhi / ymin, r())]);
  return pts;
}

export const inside = (x, y, shrink = 0) => y >= shrink && DISCS.some(([hc, r]) => x * x + (y - hc) ** 2 <= (r - shrink) ** 2);

// The outline of the snowman (the union of the three discs above the table) as a closed polygon, counter-clockwise
// from the right end of the base. density: vertices per unit of arc length.
export function outline(density = 28) {
  const cuts = [0];   // the heights where the outline passes from one disc to the next
  for (let i = 0; i + 1 < DISCS.length; i++) { const [h1, r1] = DISCS[i], [h2, r2] = DISCS[i + 1]; cuts.push((h1 + h2) / 2 + (r1 * r1 - r2 * r2) / (2 * (h2 - h1))); }
  cuts.push(TOP);
  const right = [], ang = v => Math.acos(Math.max(-1, Math.min(1, v)));
  DISCS.forEach(([hc, r], i) => {
    const f0 = ang((hc - cuts[i]) / r), f1 = ang((hc - cuts[i + 1]) / r), n = Math.max(3, Math.ceil(density * r * (f1 - f0)));
    for (let j = 0; j < n; j++) { const f = f0 + (f1 - f0) * j / n; right.push([r * Math.sin(f), hc - r * Math.cos(f)]); }
  });
  const left = right.slice().reverse().map(([x, y]) => [-x, y]);   // ends at the left end of the base; the base closes the polygon
  return [...right, [0, TOP], ...left];
}

// The face and the buttons, as points that move with the snow
export const FACE = {
  eyes: [[-0.17, 3.4], [0.17, 3.4]],
  nose: [[0.02, 3.27], [0.44, 3.19], [0.02, 3.13]],
  buttons: [[0, 2.62], [0, 2.3], [0, 1.98]],
};

export const AREA = (() => {   // area of the snowman, by counting cells of a fine grid (used to choose a particle count)
  let n = 0; const d = 0.01;
  for (let y = d / 2; y < TOP; y += d) for (let x = -1 + d / 2; x < 1; x += d) if (inside(x, y)) n++;
  return n * d * d;
})();

// The snowman as a body of about n particles, as in particle methods for deformable simulation (the material point
// method, for example): the material is the sum of its particles. A jittered hexagonal grid, so that the particles
// are spread evenly without looking regular. r: a random number generator returning numbers in [0, 1).
export function particles(n, r) {
  const s = Math.sqrt(AREA / (n * Math.sqrt(3) / 2)), dy = s * Math.sqrt(3) / 2, pts = [];
  for (let j = 0, y0 = dy / 2; y0 < TOP + dy; j++, y0 += dy)
    for (let x0 = (j % 2 ? s / 2 : 0) - Math.ceil(1.2 / s) * s; x0 < 1.2; x0 += s) {
      const x = x0 + (r() - 0.5) * 0.7 * s, y = y0 + (r() - 0.5) * 0.7 * dy;
      if (inside(x, y)) pts.push([x, y]);
    }
  return pts;
}

// The carrot as particles too (a small lattice inside the triangle FACE.nose)
export function noseParticles(spacing = 0.055) {
  const [a, b, c] = FACE.nose, pts = [];
  const side = (p, q, x, y) => (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
  for (let y = 3.12; y <= 3.28; y += spacing * 0.8) for (let x = 0.02; x <= 0.45; x += spacing) {
    const s1 = side(a, b, x, y), s2 = side(b, c, x, y), s3 = side(c, a, x, y);
    if ((s1 <= 0 && s2 <= 0 && s3 <= 0) || (s1 >= 0 && s2 >= 0 && s3 >= 0)) pts.push([x, y]);
  }
  return pts;
}

// Points spread evenly inside the snowman (a hexagonal grid, kept a little away from the outline and from the face)
export function gridPoints(spacing = 0.34, margin = 0.13) {
  const pts = [], dy = spacing * Math.sqrt(3) / 2, marks = [...FACE.eyes, ...FACE.nose, ...FACE.buttons];
  for (let j = 0, y = margin + 0.02; y < TOP; j++, y += dy)
    for (let x = (j % 2 ? spacing / 2 : 0) - 6 * spacing; x < 1.2; x += spacing)
      if (inside(x, y, margin) && marks.every(([mx, my]) => Math.hypot(x - mx, y - my) > 0.15)) pts.push([x, y]);
  return pts;
}

// Durations of the N slices of the reverse (un-melting) process, in the order they are run. They are chosen so that
// the top of the snowman rises by the same amount in every slice: equal time slices would hardly move at first and
// jump at the end. The durations add up to 1.
export function slices(N, p = DEFAULTS) {
  const lo = Math.exp(-p.c), at = j => -Math.log(lo + j * (1 - lo) / N) / p.c;   // melt time at which the top is at the fraction lo + j·(1 − lo)/N of its height
  return Array.from({ length: N }, (_, j) => at(j) - at(j + 1));
}
