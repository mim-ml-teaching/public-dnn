// What exactly the KV cache holds, in our character transformer of lecture 9 (3 layers, 4 heads of size 24, d = 96).
// The text: the prompt, then characters generated as in gengrow (temperature 0.8, same seed, so the same text).
// Left, for one layer and one head, at the step that processes position t:
//   the keys k_0 … k_t and values v_0 … v_t (one row per position, 24 numbers each, as colors); rows 0 … t−1 come
//   from the cache, row t is computed now and appended; the query q_t of the new position (used once, never stored);
//   the attention weights softmax(q_t · k_s / √24); the output Σ_s w_s v_s (passed on, not stored).
// Right: the whole cache, every layer, K and V of all 4 heads side by side (96 numbers per row); click to pick a head.
// The numbers are real: one forward pass over the whole text gives the same keys and values as step-by-step generation
// (the causal mask), so rows never change once written.
// config: { model, prompt: "Holmes", steps: 8, seed: 3, t: (position shown; default last), layer: 0, head: 0, width: 1180 }
import { h, C, fmt } from './util.js';
import { loadTransformer } from './chartransformer.js';
import { probs, rng, draw, show } from './charlstm.js';
import { LIGHT } from '../theme.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
const POS = hex(LIGHT ? '#e8740c' : '#ff9f43'), NEG = hex(LIGHT ? '#1f7fd1' : '#3fa7f5'), BG = hex(LIGHT ? '#f4f5f7' : '#1e2128');
function heat(v, m) {
  const u = Math.min(1, Math.abs(v) / m) ** 0.8, c = v >= 0 ? POS : NEG;
  return `rgb(${BG.map((b, i) => Math.round(b + (c[i] - b) * u)).join(',')})`;
}

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadTransformer(cfg.model || '../../assets/lecture09/data/transformer');
  const prompt = cfg.prompt || 'Holmes', K = cfg.steps || 8, W = cfg.width || 1180;
  const { d, heads, layers } = m, dh = d / heads;
  // generate exactly as gengrow does, then one pass over the whole text
  const r = rng(cfg.seed ?? 3);
  let ids = m.encode(prompt);
  for (let s = 0; s < K; s++) ids = [...ids, draw(probs(m.run(ids).logits.at(-1), 0.8), r)];
  const n0 = m.encode(prompt).length, N = ids.length;   // the last character is generated but not yet processed
  const out = m.run(ids.slice(0, N - 1)), P = N - 1;    // positions 0 … P−1 get processed
  const chars = ids.map(i => m.vocab[i]);
  // per layer and head: the largest |number| in K and in V (stable colors across steps)
  const scale = (l, hd, part) => {
    let mx = 1e-6;
    for (let t = 0; t < P; t++) for (let k = 0; k < dh; k++) mx = Math.max(mx, Math.abs(out.qkv[l][t][part * d + hd * dh + k]));
    return mx;
  };
  const st = { t: cfg.t ?? P - 1, l: cfg.layer ?? 0, hd: cfg.head ?? 0 };

  const rh = 23, gy = 64, cs = 9, mw = dh * cs;
  const xLab = 20, xK = 92, xW = xK + mw + 26, wW = 120, xV = xW + wW + 30, xR = xV + mw + 46;
  const H = gy + P * rh + 92;
  const svg = S('svg', { width: W, height: H, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const cap = h('div', { style: `min-height:2.6em; margin-top:0.1em; color:${C.fg}; line-height:1.4; width:${W}px` });

  function matrix(x, y, vec, off, mx, opts = {}) {
    for (let k = 0; k < dh; k++) svg.append(S('rect', { x: x + k * cs, y, width: cs - 1, height: rh - 4, fill: heat(vec[off + k], mx), opacity: opts.op ?? 1 }));
    if (opts.stroke) svg.append(S('rect', { x: x - 2, y: y - 2, width: mw + 3, height: rh, fill: 'none', stroke: opts.stroke, 'stroke-width': 2, rx: 3 }));
  }

  function render() {
    svg.replaceChildren();
    const { t, l, hd } = st, qkv = out.qkv[l], o = hd * dh;
    const mK = scale(l, hd, 1), mV = scale(l, hd, 2), w = out.attn[l][hd][t];
    const prefill = t === n0 - 1;
    svg.append(S('text', { x: xLab, y: 18, fill: C.fg, 'font-size': 16 },
      `layer ${l + 1}, head ${hd + 1}: processing position ${t} (“${show(chars[t])}”)${prefill ? ', the end of the prompt (prefill)' : ''}`));
    svg.append(S('text', { x: xK, y: gy - 12, fill: C.purple, 'font-size': 14 }, 'keys kₛ (24 numbers each)'));
    svg.append(S('text', { x: xW, y: gy - 12, fill: C.dim, 'font-size': 14 }, 'weights wₛ'));
    svg.append(S('text', { x: xV, y: gy - 12, fill: C.purple, 'font-size': 14 }, 'values vₛ'));
    for (let s = 0; s <= t; s++) {
      const y = gy + s * rh, isNew = s === t;
      svg.append(S('text', { x: xLab, y: y + 15, fill: C.dim, 'font-size': 12, 'font-family': 'var(--mono), monospace' }, String(s).padStart(2)));
      svg.append(S('text', { x: xLab + 30, y: y + 15, fill: s >= n0 ? C.accent : C.fg, 'font-size': 15, 'font-family': 'var(--mono), monospace' }, show(chars[s])));
      const stroke = isNew ? C.fg : null;
      matrix(xK, y, qkv[s], d + o, mK, { stroke });
      matrix(xV, y, qkv[s], 2 * d + o, mV, { stroke });
      svg.append(S('rect', { x: xW, y: y + 2, width: Math.max(1, w[s] * wW), height: rh - 8, fill: C.green, opacity: 0.75, rx: 2 }));
      svg.append(S('text', { x: xW + Math.max(1, w[s] * wW) + 4, y: y + 14, fill: C.dim, 'font-size': 11 }, fmt(w[s], 2)));
    }
    // the cached rows, bracketed
    if (t > 0) {
      const y0 = gy - 1, y1 = gy + t * rh - 3, xb = xV + mw + 8;
      svg.append(S('path', { d: `M${xb},${y0} h6 V${y1} h-6`, fill: 'none', stroke: C.purple, 'stroke-width': 2 }));
      svg.append(S('text', { x: xb + 10, y: (y0 + y1) / 2 + 4, fill: C.purple, 'font-size': 12, transform: `rotate(90 ${xb + 10} ${(y0 + y1) / 2})`, 'text-anchor': 'middle' }, t > 2 ? 'from the cache' : 'cache'));
    }
    const yn = gy + t * rh;
    svg.append(S('text', { x: xV + mw + 14, y: yn + 15, fill: C.fg, 'font-size': 12 }, t ? '← new' : ''));
    // the query and the output, below
    const yq = gy + (t + 1) * rh + 18;
    svg.append(S('text', { x: xK, y: yq - 4, fill: C.blue, 'font-size': 13 }, 'query qₜ: used once, not stored'));
    matrix(xK, yq + 2, qkv[t], o, Math.max(1e-6, ...Array.from({ length: dh }, (_, k) => Math.abs(qkv[t][o + k]))), { stroke: C.blue });
    const ys = new Float32Array(dh);
    for (let s = 0; s <= t; s++) for (let k = 0; k < dh; k++) ys[k] += w[s] * qkv[s][2 * d + o + k];
    svg.append(S('text', { x: xV, y: yq - 4, fill: C.green, 'font-size': 13 }, 'output Σ wₛ vₛ: passed on, not stored'));
    matrix(xV, yq + 2, ys, 0, mV, { stroke: C.green });
    svg.append(S('text', { x: xW, y: yq + 15, fill: C.dim, 'font-size': 12 }, 'qₜ · kₛ / √24 → softmax'));

    // right: the whole cache
    svg.append(S('text', { x: xR, y: 18, fill: C.fg, 'font-size': 15 }, 'the whole cache (click a head)'));
    const pc = 2, bw = d * pc, lh = 22 + P * 5 + 14;
    for (let L = 0; L < layers; L++) {
      const y0 = gy - 26 + L * lh;
      svg.append(S('text', { x: xR, y: y0 + 12, fill: C.dim, 'font-size': 13 }, `layer ${L + 1}`));
      [['K', 1, xR + 54], ['V', 2, xR + 54 + bw + 22]].forEach(([nm, part, x0]) => {
        if (L === 0) svg.append(S('text', { x: x0 + bw / 2, y: y0 - 2, fill: C.purple, 'font-size': 12, 'text-anchor': 'middle' }, nm === 'K' ? 'keys, 4 heads' : 'values, 4 heads'));
        for (let H2 = 0; H2 < heads; H2++) {
          const mx = scale(L, H2, part);
          for (let s = 0; s <= t; s++) for (let k = 0; k < dh; k++) {
            svg.append(S('rect', { x: x0 + (H2 * dh + k) * pc, y: y0 + 4 + s * 5, width: pc, height: 5, fill: heat(out.qkv[L][s][part * d + H2 * dh + k], mx) }));
          }
          const sel = L === l && H2 === hd;
          const box = S('rect', { x: x0 + H2 * dh * pc, y: y0 + 3, width: dh * pc, height: (t + 1) * 5 + 2, fill: 'transparent', stroke: sel ? C.fg : C.line, 'stroke-width': sel ? 2 : 1, style: 'cursor:pointer' });
          box.addEventListener('click', () => { st.l = L; st.hd = H2; render(); });
          svg.append(box);
        }
        svg.append(S('line', { x1: x0, x2: x0 + bw, y1: y0 + 4 + t * 5 + 2.5, y2: y0 + 4 + t * 5 + 2.5, stroke: C.fg, 'stroke-width': 0.6, opacity: 0.5 }));
      });
    }
    const nums = layers * 2 * (t + 1) * d;
    const yb = gy - 26 + layers * lh + 8;
    [`${layers} layers × (K, V) × ${t + 1} positions × ${d} numbers`, `= ${nums.toLocaleString('en-US')} numbers, ${fmt(nums * 4 / 1024, 1)} kB in 32-bit floats`,
      `one more token: + ${layers * 2 * d} numbers (${fmt(layers * 2 * d * 4 / 1024, 2)} kB)`].forEach((s, i) =>
      svg.append(S('text', { x: xR, y: yb + i * 19, fill: i === 2 ? C.dim : C.fg, 'font-size': 13 }, s)));

    const nxt = chars[t + 1];
    cap.replaceChildren(h('span', {}, prefill
      ? `Prefill: the ${n0} positions of the prompt are computed in one pass, and their keys and values written to the cache. `
      : `Step: only position ${t} is computed; its key and value rows are appended, rows 0 … ${t - 1} are read. `),
      h('span', { style: `color:${C.dim}` }, `The output goes through the rest of the layer to the next one; at the top it predicts the next character, here “${show(nxt)}”.`));
    lb.forEach((b, i) => b.classList.toggle('active', i === st.l));
    hb.forEach((b, i) => b.classList.toggle('active', i === st.hd));
  }
  const btn = (label, f) => h('button', { onclick: () => { f(); render(); } }, label);
  const lb = Array.from({ length: layers }, (_, i) => btn(`layer ${i + 1}`, () => { st.l = i; }));
  const hb = Array.from({ length: heads }, (_, i) => btn(`head ${i + 1}`, () => { st.hd = i; }));
  el.append(svg, cap, h('div', { class: 'wctl interactive-only' },
    btn('⏮', () => { st.t = n0 - 1; }), btn('◀', () => { st.t = Math.max(n0 - 1, st.t - 1); }), btn('step ▶', () => { st.t = Math.min(P - 1, st.t + 1); }),
    h('span', { style: 'width:1.5em' }), ...lb, h('span', { style: 'width:1em' }), ...hb));
  render();
}
