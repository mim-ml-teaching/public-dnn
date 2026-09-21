// How a language model sees text (recap of lecture 8), left to right: text → tokens → ids → embedding vectors
// (rows of E) → the model → scores (logits, one per vocabulary entry) → softmax → P(next token).
// Two modes: characters (our character LSTM of lecture 8) or BPE tokens (config `tokens`: our BPE of lecture 8 with
// 1000 merges and a small transformer trained on those tokens, experiments/token_transformer.py; the text is split
// into tokens in the browser with the learned merges, applied in the order they were learned).
// config: { model: "../../assets/lecture08/data/lstm", tokens: "../../assets/lecture09/data/tokens" (BPE mode),
//           text: "Holmes sa", dims: 16 (embedding dimensions drawn), top: 5, width: 1180 }
import { h, C, fmt } from './util.js';
import { loadLSTM, probs } from './charlstm.js';
import { loadTransformer } from './chartransformer.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const show = t => t.replace(/ /g, '␣').replace(/\n/g, '↵');

function applyMerge(toks, a, b) {
  const out = [];
  for (let i = 0; i < toks.length; i++) {
    if (i + 1 < toks.length && toks[i] === a && toks[i + 1] === b) { out.push(a + b); i++; } else out.push(toks[i]);
  }
  return out;
}

// A uniform interface over the two models: vocab, V, E (embedding size), emb(id) → row, encode(text) → ids,
// next(ids) → probabilities of the next token.
async function character(base) {
  const m = await loadLSTM(base);
  return { vocab: m.vocab, V: m.V, E: m.E, emb: id => m.T.emb.subarray(id * m.E, (id + 1) * m.E),
    encode: text => [...text].map(c => m.index[c]).filter(i => i !== undefined),
    next: ids => probs(m.feed(m.init(), ids.map(i => m.vocab[i]).join('')).logits, 1) };
}

async function bpe(base) {
  const m = await loadTransformer(base);
  const meta = await (await fetch(base + '.json')).json();
  const rank = new Map(meta.merges.map(([a, b], i) => [a + '\u0000' + b, i])), split = new RegExp(meta.split, 'gu');
  const E = m.d, W = m.T['emb.weight'];
  return { vocab: m.vocab, V: m.V, E, emb: id => W.subarray(id * E, (id + 1) * E),
    encode: text => (text.match(split) || []).flatMap(w => {
      let toks = [...w];
      for (;;) {
        let best = Infinity, pair = null;
        for (let i = 0; i + 1 < toks.length; i++) {
          const r = rank.get(toks[i] + '\u0000' + toks[i + 1]);
          if (r !== undefined && r < best) { best = r; pair = [toks[i], toks[i + 1]]; }
        }
        if (!pair) return toks;
        toks = applyMerge(toks, ...pair);
      }
    }).map(t => m.index[t]).filter(i => i !== undefined),
    next: ids => {
      const lg = m.run(ids).logits.at(-1), mx = Math.max(...lg), ex = Array.from(lg, v => Math.exp(v - mx)), z = ex.reduce((a, b) => a + b, 0);
      return ex.map(v => v / z);
    } };
}

export async function mount(el, cfg) {
  el.classList.add('widget');
  const tokenMode = !!cfg.tokens;
  const m = tokenMode ? await bpe(cfg.tokens) : await character(cfg.model || '../../assets/lecture08/data/lstm');
  let text = cfg.text || 'Holmes sa';
  const D = cfg.dims || 16, TOP = cfg.top || 5, W = cfg.width || 1180, E = m.E;
  // All columns (token, id, embedding) have one width, set by the longest token; the token font shrinks before
  // tokens are dropped from the left.
  const LW = tokenMode ? 88 : 28, BW = tokenMode ? 120 : 200;   // output: label and bar widths
  const x0 = 150, GAP = 6, MW = 130, MG = 20, maxTokW = W - x0 - (MG + MW + MG) - (LW + 8 + BW + 54);
  const colW = (ids, font) => Math.max(48, Math.ceil(0.6 * font * Math.max(...ids.map(id => [...show(m.vocab[id])].length))) + 14);
  const need = (ids, font) => ids.length * colW(ids, font) + (ids.length - 1) * GAP;
  const svg = S('svg', { width: W, height: 380, style: 'display:block; font-family:Inter, Arial, sans-serif' });
  const input = h('input', { type: 'text', value: text, maxlength: tokenMode ? 40 : 12, style: `font-family:var(--mono); font-size:0.9em; width:${tokenMode ? 20 : 12}em; background:${C.bg2}; color:${C.fg}; border:1px solid ${C.line}; border-radius:6px; padding:0.15em 0.4em`,
    oninput: e => { text = e.target.value; draw(); } });

  function draw() {
    let ids = m.encode(text);
    let font = 22;
    while (ids.length && font > 15 && need(ids, font) > maxTokW) font--;
    while (ids.length > 1 && need(ids, font) > maxTokW) ids = ids.slice(1);   // keep what fits
    const n = ids.length, cw = n ? colW(ids, font) : 48;
    const colX = t => x0 + t * (cw + GAP), endX = n ? colX(n - 1) + cw : x0;
    svg.replaceChildren();
    const rowY = { tok: 44, id: 100, emb: 140 }, embH = D * 11;
    for (const [k, label] of [['tok', 'tokens'], ['id', 'ids'], ['emb', `embeddings`]])
      svg.append(S('text', { x: x0 - 16, y: rowY[k] + (k === 'emb' ? embH / 2 : 6), fill: C.dim, 'font-size': 17, 'text-anchor': 'end' }, label));
    svg.append(S('text', { x: x0 - 16, y: rowY.emb + embH / 2 + 18, fill: C.dim, 'font-size': 14, 'text-anchor': 'end' }, `rows of E (${D} of ${E})`));
    let mxE = 0;
    for (const id of ids) for (let k = 0; k < D; k++) mxE = Math.max(mxE, Math.abs(m.emb(id)[k]));
    ids.forEach((id, t) => {
      const x = colX(t), cx = x + cw / 2;
      // one card per column: token, its id and its embedding belong together
      svg.append(S('rect', { x, y: rowY.tok - 24, width: cw, height: rowY.emb + embH + 8 - (rowY.tok - 24), rx: 8, fill: C.bg2, stroke: C.line }));
      svg.append(S('rect', { x: x + 5, y: rowY.tok - 16, width: cw - 10, height: 30, rx: 5, fill: C.bg3, stroke: C.line }));
      svg.append(S('text', { x: cx, y: rowY.tok + 6, fill: C.fg, 'font-size': font, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, show(m.vocab[id])));
      svg.append(S('text', { x: cx, y: rowY.id + 6, fill: C.blue, 'font-size': 18, 'text-anchor': 'middle', 'font-family': 'var(--mono), monospace' }, id));
      for (let k = 0; k < D; k++) {
        const v = m.emb(id)[k] / mxE;
        svg.append(S('rect', { x: x + 8, y: rowY.emb + k * 11, width: cw - 16, height: 10, fill: v >= 0 ? C.accent : C.blue, 'fill-opacity': Math.abs(v).toFixed(2) }));
      }
    });
    // the model
    const mx = endX + MG, mw = MW, my = rowY.emb, mh = embH;
    svg.append(S('line', { x1: endX - 2, y1: my + mh / 2, x2: mx - 4, y2: my + mh / 2, stroke: C.dim, 'stroke-width': 2 }));
    svg.append(S('rect', { x: mx, y: my, width: mw, height: mh, rx: 10, fill: C.bg2, stroke: C.purple, 'stroke-width': 2 }));
    svg.append(S('text', { x: mx + mw / 2, y: my + mh / 2 - 6, fill: C.purple, 'font-size': 20, 'text-anchor': 'middle' }, 'the model'));
    svg.append(S('text', { x: mx + mw / 2, y: my + mh / 2 + 16, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' }, tokenMode ? 'here: a small' : 'lecture 8: an LSTM'));
    svg.append(S('text', { x: mx + mw / 2, y: my + mh / 2 + 34, fill: C.dim, 'font-size': 15, 'text-anchor': 'middle' }, tokenMode ? 'transformer' : 'today: a transformer'));
    // output: one vector → unembedding → logits → softmax
    const ox = mx + mw + MG;
    svg.append(S('line', { x1: mx + mw, y1: my + mh / 2, x2: ox - 4, y2: my + mh / 2, stroke: C.dim, 'stroke-width': 2 }));
    svg.append(S('text', { x: ox, y: rowY.tok - 4, fill: C.dim, 'font-size': 17 }, `→ unembedding → softmax`));
    svg.append(S('text', { x: ox, y: rowY.tok + 16, fill: C.dim, 'font-size': 17 }, `P(next token), top ${TOP} of ${m.V}:`));
    if (n) {
      const p = m.next(ids), top = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, TOP);
      top.forEach((i, r) => {
        const y = rowY.id - 6 + r * 38;
        const lw = LW, bw = BW;
        svg.append(S('text', { x: ox + lw, y: y + 18, fill: C.fg, 'font-size': 22, 'text-anchor': 'end', 'font-family': 'var(--mono), monospace' }, show(m.vocab[i])));
        svg.append(S('rect', { x: ox + lw + 8, y: y + 4, width: Math.max(2, bw * p[i]), height: 18, rx: 3, fill: r ? C.blue : C.accent }));
        svg.append(S('text', { x: ox + lw + 16 + bw * p[i], y: y + 18, fill: C.dim, 'font-size': 17 }, `${fmt(100 * p[i], 1)}%`));
      });
    }
    svg.append(S('text', { x: x0, y: rowY.emb + embH + 34, fill: C.dim, 'font-size': 16 },
      'id i → row i of the embedding matrix E (vocabulary × d), i.e. one-hot(i) · E'));
  }
  el.append(svg, h('div', { class: 'wctl interactive-only' }, h('span', { style: `color:${C.dim}` }, 'text:'), input));
  draw();
}
