// A residual network drawn as a neural network, top to bottom. The state x is a row of neurons; it appears N + 1
// times, from the input at the top to the output at the bottom. Between two rows sits one block: x goes straight
// down (the skip connections) and, at the same time, through the block's own small layer of neurons, whose output
// δ·u_k(x) is added to it. One block can be highlighted, each in its own colour; the blocks before it are shown as
// done, and the rows of x that have been computed take the colour of the block that produced them.
// The drawing carries the notation of the slides, with the rows as random variables (upper case): the input
// X₀ = X ~ p₀ above the first row, X_k = φ_k(X_{k−1}) next to the row that block k produces (not next to the block's
// inner layer, which has another dimension), and the output X_N = Φ_θ(X) ~ p_θ below the last row. With
// residual: true the rows are written out as residual blocks, X_k = φ_k(X_{k−1}) = X_{k−1} + δ·u_k(X_{k−1}).
// Shared by the widgets that step through the layers of such a network (resflow.js, snowman.js). Canvas 2D only.
import { C } from './util.js';

const PALETTE = ['#5ab0ff', '#62d9ea', '#5fd38d', '#aed581', '#ffd34d', '#f2b134', '#ff8a65', '#ff6b6b', '#f48fb1', '#b28dff'];
const NOISE = '#9aa1ae';   // x₀, before any block

// the colour of block k (0-based) of N: spread over the palette, so that neighbouring blocks differ clearly
export const layerColor = (k, N) => PALETTE[Math.min(PALETTE.length - 1, Math.round(k * (PALETTE.length - 3) / Math.max(1, N - 1)))];
// the colour of x after k blocks
export const stateColor = (k, N) => (k === 0 ? NOISE : layerColor(k - 1, N));

// colour in between two hex colours (for points that change colour while a block moves them)
export function blend(a, b, s) {
  const p = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)), A = p(a), B = p(b);
  return '#' + A.map((v, i) => Math.round(v + (B[i] - v) * s).toString(16).padStart(2, '0')).join('');
}

// the width of the panel that holds the network, in a figure of width W
export const chainWidth = W => Math.min(400, Math.round(W * 0.365));

// A line of text made of pieces [text, { sub: true (a subscript), color }]. align 'center': centred at x; 'left':
// starting at x. Returns its width; with draw: false it is only measured.
function line(g, x, y, size, pieces, { align = 'center', bold = false, color = C.fg, draw = true } = {}) {
  const font = o => `${bold ? 'bold ' : ''}${o?.sub ? Math.round(size * 0.74) : size}px Inter, Arial`;
  let w = 0; for (const [t, o] of pieces) { g.font = font(o); w += g.measureText(t).width; }
  if (!draw) return w;
  let at = align === 'center' ? x - w / 2 : x; g.textAlign = 'left'; g.textBaseline = 'alphabetic';
  for (const [t, o] of pieces) { g.font = font(o); g.fillStyle = o?.color || color; g.fillText(t, at, y + (o?.sub ? size * 0.3 : 0)); at += g.measureText(t).width; }
  return w;
}
const S = n => [String(n), { sub: true }];   // a subscript
export { line as richLine, S as subscript };

// draws the network into the box [x, x + w] × [y, y + h]; active: the block being applied (−1: none), done: how many
// blocks have been applied; residual: the rows written out as residual blocks; reserve: keep room for that longer
// form also when the short one is shown, so that the network does not move when the form changes
export function drawChain(g, x, y, w, h, N, { active = -1, done = 0, residual = true, reserve = false } = {}) {
  // Every layer is centred on one vertical axis, as in the usual picture of a network: 3 neurons for x, the wider
  // layer of a block below it, 3 neurons again, … The block's layer has an even number of neurons, placed half a
  // spacing off the neurons of x, so that the skip connections run straight down between them.
  const D = 3, HN = 6;   // neurons drawn for x, and in the layer of a block
  const CAP = 38, rowH = (h - 2 * CAP) / N, font = rowH < 46 ? 13 : 16;   // CAP: room for the input above the first row and for the output below the last
  // the row that block k + 1 produces; a random variable, hence upper case
  const name = (k, long = residual) => [['X'], S(k + 1), [' = φ'], S(k + 1), ['(X'], S(k), [')'], ...(long ? [[' = X'], S(k), [' + δ·u'], S(k + 1), ['(X'], S(k), [')']] : [])];
  g.save();
  const LABEL = Math.ceil(line(g, 0, 0, font, name(N - 1, residual || reserve), { bold: true, draw: false })) + 2, dx = Math.max(12, Math.min(24, (w - LABEL - 14) / (HN - 1)));   // the blocks are written out on the right
  const span = (HN - 1) * dx, off = Math.max(0, (w - (span + 14 + LABEL)) / 2);   // the drawing as a whole is centred in its box
  const cx = x + off + span / 2, lx = cx + span / 2 + 14;
  const sX = i => cx + (i - (D - 1) / 2) * dx, hX = j => cx + (j - (HN - 1) / 2) * dx, sY = k => y + CAP + k * rowH, hY = k => y + CAP + (k + 0.5) * rowH;
  const seg = (xa, ya, xb, yb) => { g.beginPath(); g.moveTo(xa, ya); g.lineTo(xb, yb); g.stroke(); };
  g.lineJoin = 'round'; g.lineCap = 'round'; g.textBaseline = 'middle';
  for (let k = 0; k < N; k++) {
    const on = k === active, was = k < done, col = layerColor(k, N), ink = on || was ? col : C.line;
    // the skip connections: x passes straight down
    g.strokeStyle = C.dim; g.lineWidth = 1.5; g.globalAlpha = 0.8;
    for (let i = 0; i < D; i++) seg(sX(i), sY(k), sX(i), sY(k + 1));
    // the block: from x into its layer of neurons, and from there back to x
    g.strokeStyle = ink; g.lineWidth = on ? 1.5 : 0.9; g.globalAlpha = on ? 0.95 : was ? 0.5 : 0.7;
    for (let i = 0; i < D; i++) for (let j = 0; j < HN; j++) { seg(sX(i), sY(k), hX(j), hY(k)); seg(hX(j), hY(k), sX(i), sY(k + 1)); }
    g.globalAlpha = 1;
    for (let j = 0; j < HN; j++) { g.beginPath(); g.arc(hX(j), hY(k), on ? 5 : 4.2, 0, 7); g.fillStyle = on ? col : C.bg3; g.fill(); g.strokeStyle = ink; g.lineWidth = 1.5; g.stroke(); }
    line(g, lx, sY(k + 1) + font * 0.34, font, name(k), { align: 'left', bold: on, color: on || was ? col : C.dim });   // next to the row of x that the block produces: it has the dimension of x
  }
  // the rows of x, on top of the connections
  for (let k = 0; k <= N; k++) for (let i = 0; i < D; i++) {
    const known = k <= done;
    g.beginPath(); g.arc(sX(i), sY(k), 5.5, 0, 7); g.fillStyle = known ? stateColor(k, N) : C.bg3; g.fill(); g.strokeStyle = known ? C.fg : C.dim; g.lineWidth = 1.2; g.stroke();
  }
  // what goes in, and what comes out
  line(g, cx, sY(0) - 17, font + 2, [['X'], S(0), [' = X ~ p'], S(0)]);
  line(g, cx, sY(N) + 15 + (font + 2) * 0.72, font + 2, [['X'], S(N), [' = Φ'], ['θ', { sub: true }], ['(X) ~ '], ['p', { color: C.accent }], ['θ', { sub: true, color: C.accent }]]);
  g.restore();
}
