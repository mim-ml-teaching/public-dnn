// A small gridworld MDP, the running example of lecture 11.
// 5 x 7 cells; start S bottom-left; terminal cells: a coin (+2) two steps above the start, the goal (+10) in the
// top-right corner, a row of pits (−10) along the bottom; four walls. Reward only when entering a terminal cell,
// 0 for every other step; the discount γ makes far rewards worth less. Moves: up, right, down, left; with
// probability "slip" the move goes to one of the two perpendicular directions instead (half each); into a wall or
// the border: stay.
// mode "world":  the map only; options: true adds three candidate routes A (coin), B (along the pits), C (around);
//                options: ["A", "B"] only those.
// mode "values": value iteration V_{k+1}(s) = max_a Σ_s' P(s'|s,a) (R(s') + γ V_k(s')), from V_0 = 0; slider k,
//                buttons for γ and slip; arrows = greedy action; the greedy path from the start.
// mode "qlearn": tabular Q-learning from sampled transitions (the model is unknown to the agent):
//                Q(s,a) ← Q(s,a) + α (r + γ max_a' Q(s',a') − Q(s,a)), ε-greedy behaviour, α = 0.5, Q_0 = 0;
//                each cell shows its four Q(s,a) as triangles; ε fixed per slide (cfg.eps); "play" runs cfg.episodes
//                episodes (fixed seed), "+1 episode" one; opens at episode 0 on screen, the end state in print.
// config: { mode: "values", k: 30, gamma: 0.9, slip: 0, episodes: 0, eps: 0.2, width: 1100, height: 470 }
import { h, C, fmt, isPrint } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

const ROWS = 5, COLS = 7;
const MAP = [
  '......G',
  '.##.#..',
  'C...#..',
  '.......',
  'S.XXXX.',
];
const REWARD = { G: 10, C: 2, X: -10 };
const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];          // up, right, down, left
const NAMES = ['up', 'right', 'down', 'left'];
const cell = (r, c) => MAP[r][c];
const isTerm = (r, c) => 'GCX'.includes(cell(r, c));
const START = [4, 0];

function move(r, c, d) {
  const nr = r + DIRS[d][0], nc = c + DIRS[d][1];
  if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || cell(nr, nc) === '#') return [r, c];
  return [nr, nc];
}
// outcomes of action a: [[prob, r', c'], ...]
function outcomes(r, c, a, slip) {
  const o = [[1 - slip, ...move(r, c, a)]];
  if (slip > 0) o.push([slip / 2, ...move(r, c, (a + 1) % 4)], [slip / 2, ...move(r, c, (a + 3) % 4)]);
  return o;
}
const rew = (r, c) => REWARD[cell(r, c)] ?? 0;
// greedy action; ties (common without slip) go to right, then up, down, left
const argmax = q => [1, 0, 2, 3].reduce((b, a) => (q[a] > q[b] + 1e-9 ? a : b), 1);

function valueIteration(gamma, slip, K) {
  let V = Array.from({ length: ROWS }, () => new Array(COLS).fill(0));
  const hist = [V];
  for (let k = 0; k < K; k++) {
    const N = V.map(row => row.slice());
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      if (cell(r, c) === '#' || isTerm(r, c)) continue;
      N[r][c] = Math.max(...[0, 1, 2, 3].map(a => qOf(V, r, c, a, gamma, slip)));
    }
    V = N; hist.push(V);
  }
  return hist;
}
function qOf(V, r, c, a, gamma, slip) {
  return outcomes(r, c, a, slip).reduce((s, [p, nr, nc]) => s + p * (rew(nr, nc) + (isTerm(nr, nc) ? 0 : gamma * V[nr][nc])), 0);
}

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export function mount(el, cfg) {
  el.classList.add('widget');
  const mode = cfg.mode || 'values';
  const W = cfg.width || 1100, H = cfg.height || 470;
  const st = { k: cfg.k ?? 30, gamma: cfg.gamma ?? 0.9, slip: cfg.slip ?? 0, eps: cfg.eps ?? 0.2 };
  const side = mode === 'world' ? 0 : 330;
  const cs = Math.min((W - side - 20) / COLS, (H - 20) / ROWS), gx = 10, gy = (H - cs * ROWS) / 2;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const readout = h('div', { class: 'readout', style: `min-height:1.4em; width:${W}px` });
  el.append(svg, readout);
  const X = c => gx + c * cs, Y = r => gy + r * cs, PX = gx + COLS * cs + 36, PW = Math.min(side - 30, W - PX - 20);

  const heat = (v, vmax) => {
    if (Math.abs(v) < 1e-9) return C.bg2;
    const t = Math.min(1, Math.abs(v) / vmax) ** 0.7;
    return v > 0 ? `rgba(95,211,141,${0.12 + 0.6 * t})` : `rgba(255,107,107,${0.12 + 0.6 * t})`;
  };
  function board(fill) {
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const t = cell(r, c);
      const col = t === '#' ? C.line : t === 'G' ? 'rgba(95,211,141,0.85)' : t === 'C' ? 'rgba(242,177,52,0.85)' : t === 'X' ? 'rgba(255,107,107,0.75)' : fill ? fill(r, c) : C.bg2;
      svg.append(S('rect', { x: X(c) + 1, y: Y(r) + 1, width: cs - 2, height: cs - 2, rx: 6, fill: col, stroke: C.line }));
      if ('GCX'.includes(t)) svg.append(S('text', { x: X(c) + cs / 2, y: Y(r) + cs / 2 + Math.min(20, cs * 0.3) * 0.35, fill: '#15171c', 'font-size': Math.min(20, cs * 0.3), 'font-weight': 700, 'text-anchor': 'middle' },
        t === 'G' ? '+10' : t === 'C' ? '+2' : '−10'));
    }
    svg.append(S('text', { x: X(0) + 8, y: Y(4) + 20, fill: C.blue, 'font-size': Math.min(15, cs * 0.22), 'font-weight': 700 }, 'start'));
  }
  function arrow(r, c, a, color, len = 0.3) {
    const cx = X(c) + cs / 2, cy = Y(r) + cs / 2, dx = DIRS[a][1], dy = DIRS[a][0];
    const x1 = cx + dx * cs * len, y1 = cy + dy * cs * len, x0 = cx - dx * cs * len * 0.6, y0 = cy - dy * cs * len * 0.6;
    svg.append(S('line', { x1: x0, y1: y0, x2: x1, y2: y1, stroke: color, 'stroke-width': 3, 'stroke-linecap': 'round' }));
    const ang = Math.atan2(dy, dx);
    svg.append(S('path', { d: `M${x1},${y1} l${-9 * Math.cos(ang - 0.5)},${-9 * Math.sin(ang - 0.5)} M${x1},${y1} l${-9 * Math.cos(ang + 0.5)},${-9 * Math.sin(ang + 0.5)}`, stroke: color, 'stroke-width': 3, 'stroke-linecap': 'round', fill: 'none' }));
  }
  function greedyPath(qf) {
    let [r, c] = START; const pts = [[r, c]]; const seen = new Set();
    for (let i = 0; i < 40 && !isTerm(r, c); i++) {
      const key = r * COLS + c; if (seen.has(key)) return { pts, end: 'loop' }; seen.add(key);
      const a = argmax([0, 1, 2, 3].map(a => qf(r, c, a)));
      [r, c] = move(r, c, a); pts.push([r, c]);
    }
    return { pts, end: isTerm(r, c) ? cell(r, c) : 'loop' };
  }
  function drawPath(pts, color) {
    if (pts.length > 1) {   // stop at the edge of the last (terminal) cell, its label stays readable
      const [a, b] = [pts[pts.length - 2], pts[pts.length - 1]];
      pts = pts.slice(0, -1).concat([[a[0] + (b[0] - a[0]) * 0.55, a[1] + (b[1] - a[1]) * 0.55]]);
    }
    svg.append(S('polyline', { points: pts.map(([r, c]) => `${X(c) + cs / 2},${Y(r) + cs / 2}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 5, 'stroke-opacity': 0.55, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
  }
  // world mode, options: true: three candidate routes from the start, unranked (the question of the slide)
  const OPTIONS = [
    { name: 'A', color: C.accent, dx: -14, dy: 0, pts: [[4, 0], [3, 0], [2, 0]], at: [3, 0], lx: 32, ly: -24 },
    { name: 'B', color: C.purple, dx: 12, dy: 12, pts: [[4, 0], [4, 1], [3, 1], [3, 2], [3, 3], [3, 4], [3, 5], [3, 6], [2, 6], [1, 6], [0, 6]], at: [3, 4], lx: 0, ly: -26 },
    { name: 'C', color: C.blue, dx: 0, dy: -12, pts: [[4, 0], [3, 0], [3, 1], [2, 1], [2, 2], [2, 3], [1, 3], [0, 3], [0, 4], [0, 5], [0, 6]], at: [0, 4], lx: 0, ly: 30 },
  ];
  function drawOptions() {
    const f = cs / 82, show = Array.isArray(cfg.options) ? cfg.options : ['A', 'B', 'C'];
    OPTIONS.filter(o => show.includes(o.name)).map(o => ({ ...o, dx: o.dx * f, dy: o.dy * f, lx: o.lx * f, ly: o.ly * f })).forEach(o => {
      let pts = o.pts; const [a, b] = [pts[pts.length - 2], pts[pts.length - 1]];
      pts = pts.slice(0, -1).concat([[a[0] + (b[0] - a[0]) * 0.55, a[1] + (b[1] - a[1]) * 0.55]]);
      const P = ([r, c]) => [X(c) + cs / 2 + o.dx, Y(r) + cs / 2 + o.dy];
      svg.append(S('polyline', { points: pts.map(q => P(q).join(',')).join(' '), fill: 'none', stroke: o.color, 'stroke-width': Math.max(3, 4 * f), 'stroke-opacity': 0.9, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      const [ex, ey] = P(pts[pts.length - 1]), [px, py] = P(pts[pts.length - 2]), ang = Math.atan2(ey - py, ex - px);
      svg.append(S('path', { d: `M${ex},${ey} l${-12 * Math.cos(ang - 0.5)},${-12 * Math.sin(ang - 0.5)} M${ex},${ey} l${-12 * Math.cos(ang + 0.5)},${-12 * Math.sin(ang + 0.5)}`, stroke: o.color, 'stroke-width': 4, 'stroke-linecap': 'round', fill: 'none' }));
      const [lx, ly] = P(o.at);
      svg.append(S('circle', { cx: lx + o.lx, cy: ly + o.ly, r: Math.max(10, 14 * f), fill: o.color }));
      svg.append(S('text', { x: lx + o.lx, y: ly + o.ly + 6, fill: '#15171c', 'font-size': 17, 'font-weight': 700, 'text-anchor': 'middle' }, o.name));
    });
  }
  const endText = e => (e === 'G' ? 'the goal (+10)' : e === 'C' ? 'the coin (+2)' : e === 'X' ? 'a pit' : 'nowhere (it loops)');

  // ---------------- value iteration ----------------
  let hist = null;
  const kIn = h('input', { type: 'range', min: 0, max: 40, step: 1, value: st.k });
  const kOut = h('span', { style: 'display:inline-block; width:5em; font-family:var(--mono)' });
  const gb = [0.5, 0.7, 0.9, 0.99].map(g => h('button', { onclick: () => { st.gamma = g; hist = null; draw(); } }, `γ = ${g}`));
  const sb = [0, 0.2].map(s => h('button', { onclick: () => { st.slip = s; hist = null; draw(); } }, s ? `slip ${s}` : 'no slip'));
  kIn.addEventListener('input', () => { st.k = +kIn.value; draw(); });

  function drawValues() {
    hist = hist || valueIteration(st.gamma, st.slip, 40);
    const V = hist[st.k];
    const vmax = 10;
    board((r, c) => heat(V[r][c], vmax));
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      if (cell(r, c) === '#' || isTerm(r, c)) continue;
      svg.append(S('text', { x: X(c) + cs - 6, y: Y(r) + cs - 7, fill: C.fg, 'font-size': 14, 'text-anchor': 'end', 'font-family': 'var(--mono), monospace' }, fmt(V[r][c], 2)));
      if (st.k > 0 && V[r][c] !== 0) {
        arrow(r, c, argmax([0, 1, 2, 3].map(a => qOf(hist[st.k - 1], r, c, a, st.gamma, st.slip))), C.fg);
      }
    }
    const prev = st.k > 0 ? hist[st.k - 1] : hist[0];
    const gp = greedyPath((r, c, a) => qOf(prev, r, c, a, st.gamma, st.slip));
    if (st.k > 0 && V[START[0]][START[1]] !== 0) drawPath(gp.pts, C.blue);
    // side panel
    const px = PX;
    const lines = [
      ['iteration k', String(st.k)],
      ['discount γ', String(st.gamma)],
      ['slip', st.slip ? `${st.slip} (sideways)` : 'none'],
      ['V(start)', fmt(V[START[0]][START[1]], 3)],
      ['goal from the cell above start: 10 · γ⁸', fmt(10 * st.gamma ** 8, 2)],
      ['coin from the same cell', '2'],
    ];
    lines.forEach(([a, b], i) => {
      svg.append(S('text', { x: px, y: gy + 24 + i * 56, fill: C.dim, 'font-size': 17 }, a));
      svg.append(S('text', { x: px, y: gy + 48 + i * 56, fill: C.fg, 'font-size': 21, 'font-family': 'var(--mono), monospace' }, b));
    });
    kOut.textContent = `k = ${st.k}`;
    gb.forEach((b, i) => b.classList.toggle('active', [0.5, 0.7, 0.9, 0.99][i] === st.gamma));
    sb.forEach((b, i) => b.classList.toggle('active', [0, 0.2][i] === st.slip));
    readout.textContent = st.k === 0 ? 'V_0 = 0 everywhere: nothing is known yet.'
      : `after ${st.k} iteration${st.k > 1 ? 's' : ''}, the values reach ${st.k} step${st.k > 1 ? 's' : ''} back from the rewards; greedy path from the start leads to ${endText(gp.end)}`;
  }

  // ---------------- Q-learning ----------------
  const ALPHA = 0.5, MAXSTEPS = 100;
  let Q, rand, episodes, totalSteps, lastPath, returns;
  function resetQ() {
    Q = Array.from({ length: ROWS * COLS }, () => [0, 0, 0, 0]);
    rand = rng(cfg.seed ?? 11); episodes = 0; totalSteps = 0; lastPath = null; returns = [];
  }
  function episode() {
    let [r, c] = START; const path = [[r, c]]; let G = 0;
    for (let t = 0; t < MAXSTEPS; t++) {
      const q = Q[r * COLS + c];
      let a;
      if (rand() < st.eps) a = Math.floor(rand() * 4);
      else { const m = Math.max(...q); const best = [0, 1, 2, 3].filter(i => q[i] === m); a = best[Math.floor(rand() * best.length)]; }
      let d = a; const u = rand();
      if (u < st.slip / 2) d = (a + 1) % 4; else if (u < st.slip) d = (a + 3) % 4;
      const [nr, nc] = move(r, c, d);
      const rw = rew(nr, nc), term = isTerm(nr, nc);
      const y = rw + (term ? 0 : st.gamma * Math.max(...Q[nr * COLS + nc]));
      q[a] += ALPHA * (y - q[a]);
      G += rw * st.gamma ** t; totalSteps++;
      r = nr; c = nc; path.push([r, c]);
      if (term) break;
    }
    episodes++; lastPath = path; returns.push(G);
  }
  const run = n => { for (let i = 0; i < n; i++) episode(); draw(); };

  const neverSeen = () => { let k = 0; for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) if (cell(r, c) !== '#' && !isTerm(r, c) && Q[r * COLS + c].every(v => v === 0)) k++; return k; };
  // centres of the cells, the last segment stopping at the edge of the terminal cell (its label stays readable)
  const poly = pts => {
    const [a, b] = [pts[pts.length - 2], pts[pts.length - 1]];
    const q = pts.slice(0, -1).concat([[a[0] + (b[0] - a[0]) * 0.55, a[1] + (b[1] - a[1]) * 0.55]]);
    return q.map(([r, c]) => `${X(c) + cs / 2},${Y(r) + cs / 2}`).join(' ');
  };
  function drawQ() {
    const vmax = 10;
    board(() => C.bg2);
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      if (cell(r, c) === '#' || isTerm(r, c)) continue;
      const q = Q[r * COLS + c], x = X(c) + 1, y = Y(r) + 1, s = cs - 2, mx = x + s / 2, my = y + s / 2;
      const tri = [[x, y, x + s, y], [x + s, y, x + s, y + s], [x + s, y + s, x, y + s], [x, y + s, x, y]];
      tri.forEach(([ax, ay, bx, by], a) => svg.append(S('path', { d: `M${ax},${ay} L${bx},${by} L${mx},${my} Z`, fill: heat(q[a], vmax), stroke: C.bg, 'stroke-width': 1 })));
      if (q.some(v => v !== 0)) arrow(r, c, argmax(q), C.fg, 0.22);
    }
    // the learned greedy path (solid blue) and, when it is worse, an optimal one from value iteration (dashed green)
    const VI = valueIteration(st.gamma, st.slip, 60).at(-1), vstar = VI[START[0]][START[1]];
    const learned = greedyPath((r, c, a) => Q[r * COLS + c][a]);
    const ret = p => (p.end === 'loop' ? -Infinity : st.gamma ** (p.pts.length - 2) * REWARD[p.end]);
    const optimal = episodes > 0 && learned.end !== 'loop' && Math.abs(ret(learned) - vstar) < 1e-6;
    if (episodes > 0 && !optimal) {
      const best = greedyPath((r, c, a) => qOf(VI, r, c, a, st.gamma, st.slip));
      const pl = poly(best.pts); svg.append(S('polyline', { points: pl, fill: 'none', stroke: C.green, 'stroke-width': 4, 'stroke-dasharray': '8 6', 'stroke-linejoin': 'round' }));
    }
    if (episodes > 0 && learned.end !== 'loop') svg.append(S('polyline', { points: poly(learned.pts), fill: 'none', stroke: C.blue, 'stroke-width': 4, 'stroke-opacity': 0.9, 'stroke-linejoin': 'round' }));
    // side panel: returns per episode
    const px = PX + 24, pw = PW - 24, py = gy + 30, ph = 170;
    svg.append(S('text', { x: px, y: py - 14, fill: C.dim, 'font-size': 16 }, 'discounted return of each episode'));
    svg.append(S('rect', { x: px, y: py, width: pw, height: ph, fill: C.bg2, stroke: C.line, rx: 4 }));
    const yv = v => py + ph - (v + 10) / 20 * ph;
    [-10, 0, 10].forEach(v => { svg.append(S('line', { x1: px, x2: px + pw, y1: yv(v), y2: yv(v), stroke: C.line })); svg.append(S('text', { x: px - 4, y: yv(v) + 4, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, String(v))); });
    // reference: the best possible discounted return from the start (value iteration, same γ and slip)
    svg.append(S('line', { x1: px, x2: px + pw, y1: yv(vstar), y2: yv(vstar), stroke: C.green, 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.append(S('text', { x: px + pw - 4, y: yv(vstar) - 6, fill: C.green, 'font-size': 13, 'text-anchor': 'end' }, `best possible ${fmt(vstar, 3)} (the goal)`));
    const n = returns.length;
    if (n) {
      const xv = i => px + (n === 1 ? pw / 2 : i / (n - 1) * pw);
      returns.forEach((g, i) => svg.append(S('circle', { cx: xv(i), cy: yv(g), r: n > 150 ? 1.5 : 2.5, fill: C.accent, 'fill-opacity': 0.6 })));
    }
    svg.append(S('text', { x: px + pw, y: py + ph + 18, fill: C.dim, 'font-size': 12, 'text-anchor': 'end' }, `episode ${n}`));
    const gp = greedyPath((r, c, a) => Q[r * COLS + c][a]);
    const lines = [['episodes, steps', `${episodes}, ${totalSteps}`], ['ε (random action)', String(st.eps)], ['greedy path from start', episodes === 0 ? 'not learned yet' : gp.end === 'loop' ? 'not yet' : endText(gp.end) + (optimal ? ', optimal' : '')], ['cells still at Q = 0', String(neverSeen())]];
    lines.forEach(([a, b], i) => {
      svg.append(S('text', { x: px, y: py + ph + 44 + i * 42, fill: C.dim, 'font-size': 16 }, a));
      svg.append(S('text', { x: px, y: py + ph + 64 + i * 42, fill: C.fg, 'font-size': 19, 'font-family': 'var(--mono), monospace' }, b));
    });
    readout.textContent = episodes === 0 ? 'Q = 0 everywhere; the agent has not moved yet.'
      : `each triangle is Q(s, a) for one direction (green > 0, red < 0); blue: the greedy path learned so far` + (optimal || learned.end === 'loop' ? '' : '; dashed green: an optimal path (value iteration)');
  }

  function draw() {
    svg.replaceChildren();
    if (mode === 'world') { board(); if (cfg.options) drawOptions(); readout.textContent = ''; return; }
    if (mode === 'values') drawValues(); else drawQ();
  }
  if (mode === 'values') el.append(h('div', { class: 'wctl interactive-only' }, h('label', {}, 'iteration'), kIn, kOut, ...gb, ...sb));
  if (mode === 'qlearn') {
    // On screen: opens at episode 0; "play" runs the episodes up to cfg.episodes, slowly at first (one per tick, so
    // the first wandering episodes can be followed), then in batches (about 8 s in all). Print: the end state.
    const N = cfg.episodes ?? 300;
    let timer = null;
    const pb = h('button', { onclick: () => (timer ? stop() : play()) }, `▶ play ${N} episodes`);
    const stop = () => { clearTimeout(timer); timer = null; pb.textContent = episodes >= N ? `▶ ${N} more` : `▶ play ${N} episodes`; };
    const target = { n: N };
    function play() {
      if (episodes >= target.n) target.n = episodes + N;
      pb.textContent = '❚❚ pause';
      const tick = () => {
        const k = episodes < 10 ? 1 : Math.max(1, Math.ceil(N / 70));
        for (let i = 0; i < k && episodes < target.n; i++) episode();
        draw();
        if (episodes < target.n) timer = setTimeout(tick, episodes < 10 ? 350 : 100); else stop();
      };
      tick();
    }
    const reset = () => { stop(); target.n = N; resetQ(); draw(); pb.textContent = `▶ play ${N} episodes`; };
    resetQ();
    if (isPrint()) for (let i = 0; i < N; i++) episode();
    el.append(h('div', { class: 'wctl interactive-only' }, pb,
      h('button', { onclick: () => { stop(); run(1); } }, '+1 episode'), h('button', { onclick: reset }, 'reset')));
    // back to episode 0 whenever the slide is shown again
    const sec = el.closest('section');
    let was = sec?.classList.contains('present');
    if (sec && !isPrint()) new MutationObserver(() => { const now = sec.classList.contains('present'); if (!now) stop(); else if (!was && episodes) reset(); was = now; })
      .observe(sec, { attributes: true, attributeFilter: ['class'] });
  }
  draw();
}
