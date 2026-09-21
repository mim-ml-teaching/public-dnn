// Where does each attention head look? Our character transformer (lecture 9) runs on a text in the browser;
// pick a layer and a head, then hover (or click) a character: the characters it attends to are tinted by the
// attention weight. The side panel lists the strongest weights and the model's next-character guess there.
// config: { model: "../../assets/lecture09/data/transformer", text, layer: 0, head: 0, pos: (index of the query
//           character; default: the last one), width: 1180, panel: 300, editable: true }
import { h, C, fmt } from './util.js';
import { loadTransformer } from './chartransformer.js';
import { show } from './charlstm.js';

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadTransformer(cfg.model || '../../assets/lecture09/data/transformer');
  let text = cfg.text || '“Holmes,” said Watson, “Holmes is late.”', layer = cfg.layer ?? 0, head = cfg.head ?? 0;
  let r = m.run(text), pos = cfg.pos ?? r.ids.length - 1, pinned = cfg.pos !== undefined;
  const W = cfg.width || 1180, PW = cfg.panel || 300;

  const textBox = h('div', { style: `width:${W - PW - 30}px; font-family:var(--mono); font-size:1.15em; line-height:1.9; display:flex; flex-wrap:wrap; align-content:flex-start` });
  const panel = h('div', { style: `width:${PW}px; flex:none; font-size:0.85em; line-height:1.45; color:${C.fg}` });
  const sel = h('div', { class: 'interactive-only', style: 'margin-bottom:0.5em' });
  const input = h('textarea', { rows: 2, style: `resize:none; width:${W - PW - 60}px; font-family:var(--mono); font-size:0.9em; background:${C.bg2}; color:${C.fg}; border:1px solid ${C.line}; border-radius:6px; padding:0.2em 0.4em`,
    oninput: e => { text = e.target.value; r = m.run(text || ' '); pos = Math.min(pos, r.ids.length - 1); if (!pinned) pos = r.ids.length - 1; draw(); } });
  input.value = text;

  function draw() {
    const w = r.attn[layer][head][pos] || [];
    const chars = r.ids.map(i => m.vocab[i]);
    textBox.replaceChildren(...chars.map((ch, t) => {
      const a = t <= pos ? w[t] : 0, q = t === pos;
      return h('span', {
        style: `display:inline-block; min-width:0.75em; text-align:center; padding:0 0.08em; margin:0 1px; border-radius:4px; cursor:pointer;
                background:${q ? 'transparent' : `rgba(242,177,52,${Math.min(1, a * 1.6).toFixed(3)})`}; color:${t > pos ? C.dim : C.fg};
                outline:${q ? `2px solid ${C.blue}` : 'none'}; opacity:${t > pos ? 0.45 : 1}`,
        onmouseenter: () => { if (!pinned) { pos = t; draw(); } },
        onclick: () => { pinned = !(pinned && pos === t); pos = t; draw(); },
      }, ch === ' ' ? ' ' : ch === '\n' ? '↵' : ch);
    }));
    const top = [...w.keys()].sort((a, b) => w[b] - w[a]).slice(0, 5);
    const lg = r.logits[pos], mx = Math.max(...lg), ex = Array.from(lg, v => Math.exp(v - mx)), z = ex.reduce((a, b) => a + b, 0);
    const best = ex.map((v, i) => i).sort((a, b) => ex[b] - ex[a]).slice(0, 3);
    panel.replaceChildren(
      h('div', { style: `color:${C.dim}` }, `layer ${layer + 1}, head ${head + 1}; query: `,
        h('span', { style: `color:${C.blue}; font-family:var(--mono)` }, `“${show(chars[pos])}”`), ` (position ${pos + 1})`),
      h('div', { style: `color:${C.dim}; margin-top:0.4em` }, 'strongest weights:'),
      ...top.map(t => h('div', { style: 'display:flex; align-items:center; gap:0.5em; font-family:var(--mono)' },
        h('span', { style: 'width:5.2em' }, `“${show(chars[t])}” ${t === pos ? 'self' : `−${pos - t}`}`),
        h('span', { style: `display:inline-block; height:0.8em; width:${Math.round(150 * w[t])}px; background:${C.accent}; border-radius:2px` }),
        h('span', { style: `color:${C.dim}` }, `${fmt(100 * w[t], 0)}%`))),
      h('div', { style: `color:${C.dim}; margin-top:0.5em` }, 'model’s next character here:'),
      h('div', { style: 'font-family:var(--mono)' }, best.map(i => `“${show(m.vocab[i])}” ${fmt(100 * ex[i] / z, 0)}%`).join('   ')));
    sel.replaceChildren(
      h('span', { style: `color:${C.dim}; margin-right:0.4em` }, 'layer'),
      ...Array.from({ length: m.layers }, (_, l) => h('button', { class: l === layer ? 'active' : '', onclick: () => { layer = l; draw(); } }, `${l + 1}`)),
      h('span', { style: `color:${C.dim}; margin:0 0.4em 0 1em` }, 'head'),
      ...Array.from({ length: m.heads }, (_, k) => h('button', { class: k === head ? 'active' : '', onclick: () => { head = k; draw(); } }, `${k + 1}`)),
      h('span', { style: `color:${C.dim}; margin-left:1em; font-size:0.85em` }, pinned ? 'pinned: click the character again to unpin' : 'hover a character; click to pin'));
  }
  el.append(sel, h('div', { style: 'display:flex; gap:30px' }, h('div', {}, textBox, cfg.editable === false ? '' : h('div', { class: 'interactive-only', style: 'margin-top:0.6em' }, input)), panel));
  draw();
}
