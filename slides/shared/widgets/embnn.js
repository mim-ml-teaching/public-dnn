// Nearest neighbours in an embedding table (cosine similarity), from experiments/embeddings.py.
// Click a token; its 5 closest tokens are shown with bars. A leading space is drawn as a dim ␣.
// config: { src: "../../assets/lecture08/data/embeddings.json", table: "gpt2", token: " Monday", width: 1180 }
import { h, C } from './util.js';

const chip = (t, hl) => {
  const lead = t.match(/^ +/)?.[0].length || 0;
  return h('span', { style: `font-family:var(--mono); white-space:pre; background:${hl ? C.accent : C.bg3}; color:${hl ? C.bg : C.fg}; border-radius:4px; padding:0.05em 0.35em` },
    lead ? h('span', { style: `color:${hl ? C.bg : C.dim}` }, '␣'.repeat(lead)) : '', t.slice(lead));
};

export async function mount(el, cfg) {
  el.classList.add('widget');
  const data = (await (await fetch(cfg.src || '../../assets/lecture08/data/embeddings.json')).json())[cfg.table || 'gpt2'];
  const tokens = Object.keys(data.neighbours);
  let cur = cfg.token && tokens.includes(cfg.token) ? cfg.token : tokens[0];
  const picker = h('div', { style: 'display:flex; flex-wrap:wrap; gap:0.4em; width:430px; align-content:flex-start' });
  const bars = h('div', { style: 'width:560px' });

  function draw() {
    picker.replaceChildren(...tokens.map(t => {
      const b = h('button', { onclick: () => { cur = t; draw(); }, style: 'padding:0.15em 0.3em' }, chip(t, t === cur));
      return b;
    }));
    bars.replaceChildren(h('div', { style: `color:${C.dim}; margin-bottom:0.4em` }, 'closest tokens (cosine similarity)'),
      ...data.neighbours[cur].map(n => h('div', { style: 'display:flex; align-items:center; height:1.9em' },
        h('span', { style: 'width:9em' }, chip(n.name)),
        h('div', { style: `width:${Math.round(300 * n.cos)}px; height:0.8em; background:${C.blue}; border-radius:3px; margin-right:0.6em` }),
        h('span', { style: 'font-family:var(--mono)' }, n.cos.toFixed(2)))));
  }
  el.append(h('div', { style: `display:flex; gap:3em; width:${cfg.width || 1180}px` },
    h('div', {}, h('div', { style: `color:${C.dim}; margin-bottom:0.4em` }, 'pick a token'), picker), bars));
  draw();
}
