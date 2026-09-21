// The recurrence, unrolled: our character RNN reads a text one character at a time. Every column is the same
// cell (the same weights W); the state h_t (first `units` of 256 numbers, blue < 0 < orange, explained in a legend below) is passed to the
// right; above each column, the three most probable next characters.
// config: { model: "../../assets/lecture08/data/rnn", text: "Holmes said", step: (characters read; default all),
//           units: 12, width: 1180, height: 400, label: "f_W" }
import { h, C, fmt } from './util.js';
import { loadLSTM, probs, show } from './charlstm.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadLSTM(cfg.model || '../../assets/lecture08/data/rnn');
  const text = cfg.text || 'Holmes said', U = cfg.units || 12, W = cfg.width || 1180, H = cfg.height || 400;
  const states = [];
  let s = m.init();
  for (const ch of text) { s = m.step(s, m.index[ch]); states.push(s); }
  let step = cfg.step ?? text.length;
  const n = text.length, colW = (W - 40) / n;
  const svg = S('svg', { width: W, height: H, style: 'font-family: Inter, Arial, sans-serif; display:block; overflow:visible' });
  const yIn = H - 22, yCell = H - 92, cellH = U * 14, yH = yCell - 30 - cellH, yOut = 26;

  function draw() {
    svg.replaceChildren();
    for (let t = 0; t < n; t++) {
      const x = 20 + t * colW + colW / 2, on = t < step, cur = t === step - 1;
      const dimc = '#2d313a';
      // input character
      svg.append(S('text', { x, y: yIn, fill: on ? C.fg : C.dim, 'font-size': 24, 'font-family': 'var(--mono), monospace', 'text-anchor': 'middle' }, show(text[t])));
      svg.append(S('line', { x1: x, x2: x, y1: yIn - 24, y2: yCell + 22, stroke: on ? C.dim : dimc, 'stroke-width': 1.5 }));
      // the cell
      svg.append(S('rect', { x: x - colW * 0.34, y: yCell - 20, width: colW * 0.68, height: 40, rx: 8, fill: on ? C.bg3 : C.bg2, stroke: cur ? C.accent : on ? C.purple : dimc, 'stroke-width': cur ? 3 : 1.5 }));
      svg.append(S('text', { x, y: yCell + 7, fill: on ? C.purple : C.dim, 'font-size': 18, 'text-anchor': 'middle', 'font-style': 'italic' }, cfg.label || 'f_W'));
      // recurrence arrow to the next column
      if (t < n - 1) {
        const x1 = x + colW * 0.34, x2 = x + colW - colW * 0.34;
        svg.append(S('line', { x1, x2: x2 - 6, y1: yCell, y2: yCell, stroke: t < step - 1 ? C.accent : dimc, 'stroke-width': 2.5 }));
        svg.append(S('path', { d: `M${x2},${yCell} l-9,-5 v10 z`, fill: t < step - 1 ? C.accent : dimc }));
      }
      // state h_t
      svg.append(S('line', { x1: x, x2: x, y1: yCell - 20, y2: yH + cellH, stroke: on ? C.dim : dimc, 'stroke-width': 1.5 }));
      for (let k = 0; k < U; k++) {
        const v = on ? states[t].h[k] : 0, a = Math.min(1, Math.abs(v));
        const col = !on ? C.bg2 : v > 0 ? `rgba(242,177,52,${(0.15 + 0.85 * a).toFixed(3)})` : `rgba(90,176,255,${(0.15 + 0.85 * a).toFixed(3)})`;
        svg.append(S('rect', { x: x - 11, y: yH + k * 14, width: 22, height: 13, fill: col, stroke: on ? 'none' : dimc }));
      }
      // top-3 next characters
      if (on) {
        const p = probs(states[t].logits), top = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 3);
        top.forEach((i, r) => {
          const correct = text[t + 1] === m.vocab[i];
          svg.append(S('text', { x, y: yOut + r * 22, fill: correct ? C.green : r ? C.dim : C.fg, 'font-size': 16, 'font-family': 'var(--mono), monospace', 'text-anchor': 'middle', 'font-weight': correct ? 700 : 400 },
            `${show(m.vocab[i])} ${fmt(100 * p[i], 0)}%`));
        });
      }
    }
    svg.append(S('text', { x: 4, y: yH + cellH / 2, fill: C.dim, 'font-size': 18, 'text-anchor': 'end', 'font-style': 'italic' }, 'hₜ'),
      S('text', { x: 4, y: yIn, fill: C.dim, 'font-size': 18, 'text-anchor': 'end', 'font-style': 'italic' }, 'xₜ'));
  }
  el.append(svg);
  if (cfg.controls !== false) {
    el.append(h('div', { class: 'wctl interactive-only' },
      h('button', { onclick: () => { step = 0; draw(); } }, '⏮'),
      h('button', { onclick: () => { step = Math.max(0, step - 1); draw(); } }, '◀ step'),
      h('button', { onclick: () => { step = Math.min(n, step + 1); draw(); } }, 'step ▶')));
  }
  const sw = c => h('span', { style: `display:inline-block; width:0.8em; height:0.8em; background:${c}; vertical-align:-0.05em; margin:0 0.2em` });
  el.append(h('div', { style: `margin-top:0.5em; color:${C.dim}; font-size:0.95em; line-height:1.4` },
    h('div', {}, 'Squares: the state ', h('i', { style: `color:${C.fg}` }, 'hₜ'), ` is a vector of ${m.H} numbers; we draw only the first ${U} of them (`,
      sw(C.accent), 'positive, ', sw(C.blue), 'negative, faint = close to 0).'),
    h('div', {}, 'Top: the three most probable next characters; ', h('b', { style: `color:${C.green}` }, 'green'), ' = the character that actually comes next.')));
  draw();
}
