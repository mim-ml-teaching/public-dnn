// The character-level LSTM (and vanilla RNN) of lecture 8 (experiments/char_lm.py), run in the browser.
// Weights: assets/lecture08/data/{lstm,rnn}.bin (float16) + .json (vocabulary, cell type, shapes, offsets).
//   const m = await loadLSTM('../../assets/lecture08/data/lstm');
//   let s = m.init(); s = m.feed(s, 'Holmes');  → s.logits (Float32Array, one per vocabulary character), s.h, s.c
//   const p = probs(s.logits, temperature)
// PyTorch gate order: input i, forget f, cell g, output o (rows of w_ih / w_hh in blocks of `hidden`).

const cache = {};

function f16(u) {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const x = u[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

export function loadLSTM(base) {
  if (!cache[base]) cache[base] = (async () => {
    const [meta, buf] = await Promise.all([fetch(base + '.json').then(r => r.json()), fetch(base + '.bin').then(r => r.arrayBuffer())]);
    const all = f16(new Uint16Array(buf));
    const T = {};
    for (const [name, { shape, offset }] of Object.entries(meta.tensors)) T[name] = all.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
    return new LSTM(meta, T);
  })();
  return cache[base];
}

const sig = x => 1 / (1 + Math.exp(-x));

class LSTM {
  constructor(meta, T) {
    this.vocab = meta.vocab;
    this.cell = meta.cell || 'lstm';
    this.H = meta.hidden;
    this.E = meta.tensors.emb.shape[1];
    this.V = this.vocab.length;
    this.T = T;
    this.index = Object.fromEntries(this.vocab.map((c, i) => [c, i]));
  }

  init() {
    return { h: new Float32Array(this.H), c: new Float32Array(this.H), logits: null };
  }

  // one step: returns a new state (h, c, logits for the next character)
  step(s, ci) {
    const { H, E, V, T } = this, G = (this.cell === 'lstm' ? 4 : 1) * H;
    const x = T.emb.subarray(ci * E, (ci + 1) * E);
    const z = new Float32Array(G);
    for (let r = 0; r < G; r++) {
      let a = T.b[r];
      const wi = r * E, wh = r * H;
      for (let k = 0; k < E; k++) a += T.w_ih[wi + k] * x[k];
      for (let k = 0; k < H; k++) a += T.w_hh[wh + k] * s.h[k];
      z[r] = a;
    }
    const h = new Float32Array(H), c = new Float32Array(H);
    if (this.cell === 'rnn') for (let k = 0; k < H; k++) h[k] = Math.tanh(z[k]);   // h_t = tanh(W_hh h_{t−1} + W_xh x_t + b)
    else for (let k = 0; k < H; k++) {
      const i = sig(z[k]), f = sig(z[H + k]), g = Math.tanh(z[2 * H + k]), o = sig(z[3 * H + k]);
      c[k] = f * s.c[k] + i * g;
      h[k] = o * Math.tanh(c[k]);
    }
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      let a = T.b_out[v];
      const w = v * H;
      for (let k = 0; k < H; k++) a += T.w_out[w + k] * h[k];
      logits[v] = a;
    }
    return { h, c, logits };
  }

  feed(s, text) {
    for (const ch of text) {
      const i = this.index[ch];
      if (i !== undefined) s = this.step(s, i);
    }
    return s;
  }
}

export function probs(logits, temp = 1) {
  const t = Math.max(temp, 1e-3);
  let mx = -Infinity;
  for (const v of logits) mx = Math.max(mx, v / t);
  const p = Array.from(logits, v => Math.exp(v / t - mx));
  const z = p.reduce((a, b) => a + b, 0);
  return p.map(v => v / z);
}

// Keep the k most probable characters / the smallest set with total probability ≥ topP; renormalize.
export function truncate(p, { topk = 0, topp = 1 } = {}) {
  const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
  const keep = new Set();
  let acc = 0;
  for (const i of order) {
    if (topk && keep.size >= topk) break;
    if (topp < 1 && acc >= topp) break;
    keep.add(i);
    acc += p[i];
  }
  const z = [...keep].reduce((a, i) => a + p[i], 0);
  return { q: p.map((v, i) => (keep.has(i) ? v / z : 0)), keep };
}

// small seeded generator (mulberry32), so that print and first view show the same samples
export function rng(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function draw(q, r) {
  let u = r(), acc = 0;
  for (let i = 0; i < q.length; i++) { acc += q[i]; if (u < acc) return i; }
  return q.findLastIndex(v => v > 0);
}

export const show = ch => (ch === ' ' ? '␣' : ch === '\n' ? '↵' : ch);
