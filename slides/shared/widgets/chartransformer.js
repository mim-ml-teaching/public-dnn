// The character-level transformer of lecture 9 (experiments/char_transformer.py, induction_heads.py), run in the browser.
// Weights: assets/lecture09/data/{transformer,induction2}.bin (float16) + .json (vocabulary, sizes, tensor offsets;
// names as in the PyTorch state_dict).
//   const m = await loadTransformer('../../assets/lecture09/data/transformer');
//   const r = m.run('Holmes said');  → r.logits[t] (Float32Array, next-character scores after position t),
//                                     r.attn[layer][head][t] (Float32Array of length t+1: weights on positions 0…t)
//                                     r.qkv[layer][t] (Float32Array of length 3d: query, key, value of position t, all heads)
// Pre-norm blocks: x += proj(attn(LN1(x))); x += fc2(GELU(fc1(LN2(x)))) (no MLP when meta.mlp === false).

const cache = {};

function f16(u) {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const x = u[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

export function loadTransformer(base) {
  if (!cache[base]) cache[base] = (async () => {
    const [meta, buf] = await Promise.all([fetch(base + '.json').then(r => r.json()), fetch(base + '.bin').then(r => r.arrayBuffer())]);
    const all = f16(new Uint16Array(buf));
    const T = {};
    for (const [name, { shape, offset }] of Object.entries(meta.tensors)) T[name] = all.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
    return new Transformer(meta, T);
  })();
  return cache[base];
}

// y = W x + b, W: out × in (row-major, PyTorch Linear)
function linear(W, b, x, nout) {
  const nin = x.length, y = new Float32Array(nout);
  for (let o = 0; o < nout; o++) {
    let a = b ? b[o] : 0;
    const r = o * nin;
    for (let k = 0; k < nin; k++) a += W[r + k] * x[k];
    y[o] = a;
  }
  return y;
}

function layernorm(x, g, b) {
  const n = x.length;
  let mu = 0;
  for (const v of x) mu += v;
  mu /= n;
  let va = 0;
  for (const v of x) va += (v - mu) ** 2;
  const inv = 1 / Math.sqrt(va / n + 1e-5), y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mu) * inv * g[i] + b[i];
  return y;
}

const gelu = x => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));

class Transformer {
  constructor(meta, T) {
    Object.assign(this, { vocab: meta.vocab, d: meta.d, layers: meta.layers, heads: meta.heads, ctx: meta.ctx, mlp: meta.mlp !== false, T });
    this.V = this.vocab.length;
    this.index = Object.fromEntries(this.vocab.map((c, i) => [c, i]));
  }

  encode(text) { return [...text].map(c => this.index[c]).filter(i => i !== undefined); }

  // Full forward pass over the ids (at most ctx of them). Returns logits per position and attention per layer/head.
  run(input) {
    const ids = (typeof input === 'string' ? this.encode(input) : input).slice(-this.ctx);
    const { d, heads, T } = this, n = ids.length, dh = d / heads, sc = 1 / Math.sqrt(dh);
    let xs = ids.map((id, t) => {
      const x = new Float32Array(d);
      for (let k = 0; k < d; k++) x[k] = T['emb.weight'][id * d + k] + T['pos.weight'][t * d + k];
      return x;
    });
    const attn = [], qkvAll = [];
    for (let l = 0; l < this.layers; l++) {
      const p = `blocks.${l}.`;
      const qkv = xs.map(x => linear(T[p + 'qkv.weight'], T[p + 'qkv.bias'], layernorm(x, T[p + 'ln1.weight'], T[p + 'ln1.bias']), 3 * d));
      const A = [], ys = xs.map(() => new Float32Array(d));
      for (let hd = 0; hd < heads; hd++) {
        const rows = [], o = hd * dh;
        for (let t = 0; t < n; t++) {
          const w = new Float32Array(t + 1);
          let mx = -Infinity;
          for (let s = 0; s <= t; s++) {              // causal: only positions s ≤ t
            let a = 0;
            for (let k = 0; k < dh; k++) a += qkv[t][o + k] * qkv[s][d + o + k];
            w[s] = a * sc;
            mx = Math.max(mx, w[s]);
          }
          let z = 0;
          for (let s = 0; s <= t; s++) { w[s] = Math.exp(w[s] - mx); z += w[s]; }
          for (let s = 0; s <= t; s++) {
            w[s] /= z;
            for (let k = 0; k < dh; k++) ys[t][o + k] += w[s] * qkv[s][2 * d + o + k];
          }
          rows.push(w);
        }
        A.push(rows);
      }
      attn.push(A);
      qkvAll.push(qkv);
      xs = xs.map((x, t) => {
        const y = linear(T[p + 'proj.weight'], T[p + 'proj.bias'], ys[t], d);
        const r = x.map((v, k) => v + y[k]);
        if (!this.mlp) return r;
        const hdn = linear(T[p + 'fc1.weight'], T[p + 'fc1.bias'], layernorm(r, T[p + 'ln2.weight'], T[p + 'ln2.bias']), 4 * d).map(gelu);
        const m = linear(T[p + 'fc2.weight'], T[p + 'fc2.bias'], hdn, d);
        return r.map((v, k) => v + m[k]);
      });
    }
    const logits = xs.map(x => linear(T['out.weight'], T['out.bias'], layernorm(x, T['ln.weight'], T['ln.bias']), this.V));
    return { ids, logits, attn, qkv: qkvAll };
  }
}
