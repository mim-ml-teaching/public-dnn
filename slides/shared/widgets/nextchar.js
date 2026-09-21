// Next-character distribution of our LSTM (lecture 8), live: the text so far, the model's probabilities for the
// next character (top N bars), and sampling one character at a time or many.
// config: {
//   model: "../../assets/lecture08/data/lstm", prefix: "Holmes", bars: 10,
//   controls: ["temperature", "topk", "topp", "greedy"] (subset; [] = only the buttons),
//   temperature: 1, topk: 0, topp: 1, mode: "sample" | "greedy",
//   generate: 120 (characters per "generate" click), pregen: 0 (characters generated at mount, also in print),
//   seed: 1, width: 1180, textWidth: 640 (0 = no text box: bars and controls only), textHeight: 300, editable: true,
//   bars: 0 = text only, buttons: false = no buttons
// }
import { h, C, fmt } from './util.js';
import { loadLSTM, probs, truncate, rng, draw, show } from './charlstm.js';

export async function mount(el, cfg) {
  el.classList.add('widget');
  const m = await loadLSTM(cfg.model || '../../assets/lecture08/data/lstm');
  const N = cfg.bars ?? 10, W = cfg.width || 1180, TW = cfg.textWidth ?? 640, BW = cfg.textWidth === 0 ? W : W - TW - 30;
  const controls = cfg.controls || [];
  let temp = cfg.temperature ?? 1, topk = cfg.topk || 0, topp = cfg.topp ?? 1, greedy = cfg.mode === 'greedy';
  let r = rng(cfg.seed || 1);
  let prefix = cfg.prefix ?? 'Holmes', gen = [];   // gen: [{ch, p}] characters the model wrote, with their probability
  let state;

  const textBox = h('div', { style: `width:${TW}px; height:${cfg.textHeight || 300}px; box-sizing:border-box; overflow:auto; background:${C.bg2}; border:1px solid ${C.line}; border-radius:8px; padding:0.5em 0.7em; font-family:var(--mono); font-size:0.95em; line-height:1.45; white-space:pre-wrap; word-break:break-word` });
  const barsBox = h('div', { style: `width:${BW}px; font-family:var(--mono)` });
  const readout = h('div', { class: 'readout', style: 'margin-top:0.3em; min-height:1.3em' });

  function recompute() {
    state = m.feed(m.init(), prefix + gen.map(g => g.ch).join(''));
  }

  function dist() {
    const p = probs(state.logits, temp);
    if (greedy) {
      const best = p.indexOf(Math.max(...p));
      return { p, q: p.map((_, i) => (i === best ? 1 : 0)), keep: new Set([best]) };
    }
    return { p, ...truncate(p, { topk, topp }) };
  }

  function render() {
    textBox.replaceChildren(
      h('span', { style: `color:${C.fg}` }, prefix),
      ...gen.map(g => h('span', { title: `p = ${fmt(g.p, 3)}`, style: `color:${g.p < 0.05 ? C.red : C.blue}` }, g.ch)),
      h('span', { style: `color:${C.accent}` }, '▌'),
    );
    textBox.scrollTop = textBox.scrollHeight;
    const { p, q, keep } = dist();
    const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, N);
    const top = Math.max(p[order[0]], ...order.map(i => q[i]));
    barsBox.replaceChildren(
      h('div', { style: `color:${C.dim}; font-family:var(--sans); margin-bottom:0.3em` }, controls.includes('temperature') ? 'next character: probability at this T' : 'next character: probability'),
      ...order.map(i => {
        const kept = keep.has(i), v = p[i];
        return h('div', { style: 'display:flex; align-items:center; gap:0.5em; height:1.5em' },
          h('span', { style: `width:1.6em; text-align:center; color:${kept ? C.fg : C.dim}` }, show(m.vocab[i])),
          h('div', { style: `flex:none; width:${BW - 150}px; height:1.05em; background:${C.bg3}; border-radius:3px; position:relative` },
            h('div', { style: `position:absolute; left:0; top:0; bottom:0; width:${(100 * v) / top}%; background:${kept ? C.blue : C.line}; border-radius:3px` }),
            (q[i] > 0 && Math.abs(q[i] - v) > 1e-3) ? h('div', { style: `position:absolute; left:0; top:35%; bottom:35%; width:${Math.min(100, (100 * q[i]) / top)}%; background:${C.accent}` }) : ''),
          h('span', { style: `width:4.2em; text-align:right; color:${kept ? C.fg : C.dim}` }, fmt(v * 100, 1) + '%'));
      }),
    );
    const parts = [];
    if (controls.includes('temperature')) parts.push(`T = ${fmt(temp, 2)}`);
    if (topk) parts.push(`top-k = ${topk}`);
    if (topp < 1) parts.push(`top-p = ${fmt(topp, 2)}`);
    if (greedy) parts.push('greedy: always the most probable');
    readout.textContent = parts.join(' · ') + (keep.size < p.length && !greedy ? ` · ${keep.size} candidates kept` : '');
  }

  function sampleOne() {
    const { p, q } = dist();
    const i = draw(q, r);
    gen.push({ ch: m.vocab[i], p: p[i] });
    state = m.step(state, i);
  }

  function generate(n) {
    for (let k = 0; k < n; k++) sampleOne();
    render();
  }

  const ctl = [];
  if (controls.includes('temperature')) {
    const s = h('input', { type: 'range', min: 0.05, max: 2, step: 0.05, value: temp, oninput: () => { temp = +s.value; render(); } });
    ctl.push(h('label', {}, 'temperature '), s);
  }
  if (controls.includes('topk')) {
    const s = h('input', { type: 'range', min: 0, max: 20, step: 1, value: topk, oninput: () => { topk = +s.value; render(); } });
    ctl.push(h('label', {}, 'top-k (0 = off) '), s);
  }
  if (controls.includes('topp')) {
    const s = h('input', { type: 'range', min: 0.05, max: 1, step: 0.05, value: topp, oninput: () => { topp = +s.value; render(); } });
    ctl.push(h('label', {}, 'top-p '), s);
  }
  if (controls.includes('greedy')) {
    const b = h('button', { class: greedy ? 'active' : '', onclick: () => { greedy = !greedy; b.classList.toggle('active', greedy); render(); } }, 'greedy');
    ctl.push(b);
  }
  const buttons = h('div', { class: 'wctl interactive-only' },
    h('button', { onclick: () => generate(1) }, 'next character'),
    h('button', { onclick: () => generate(cfg.generate || 120) }, `generate ${cfg.generate || 120}`),
    h('button', { onclick: () => { gen = []; r = rng((cfg.seed || 1) + Math.floor(Math.random() * 1e6)); recompute(); render(); } }, 'reset'));
  if (cfg.editable !== false) {
    const inp = h('input', { type: 'text', value: prefix, style: `font:inherit; font-family:var(--mono); width:14em; color:${C.fg}; background:${C.bg}; border:1px solid ${C.line}; border-radius:4px; padding:0.1em 0.3em`,
      onchange: () => { prefix = inp.value; gen = []; recompute(); render(); } });
    buttons.append(h('label', { style: 'margin-left:0.6em' }, 'start with '), inp);
  }

  const showText = cfg.textWidth !== 0, showBars = cfg.bars !== 0;
  if (cfg.buttons === false) buttons.replaceChildren();
  // legend for the bars, when top-k / top-p cut the distribution we sample from
  function legend() {
    const cut = controls.includes('topk') || controls.includes('topp');
    if (cfg.legend === false || !(cut || cfg.legend)) return '';
    const sw = (c, hgt) => h('span', { style: `display:inline-block; width:1.4em; height:${hgt}; background:${c}; border-radius:2px; vertical-align:middle; margin-right:0.4em` });
    return h('div', { style: `margin-top:0.4em; font-family:var(--sans); font-size:0.8em; color:${C.dim}; line-height:1.45` },
      h('div', {}, sw(C.blue, '0.9em'), 'model’s probability (the %)'),
      h('div', {}, sw(C.accent, '0.3em'), 'sampled from: cut, renormalized'),
      h('div', {}, sw(C.line, '0.9em'), 'cut off: never sampled'));
  }

  if (!showText) {   // bars only: the start text as an input above the bars
    textBox.style.display = 'none';
    buttons.replaceChildren(...[...buttons.children].filter(c => c.tagName === 'INPUT' || c.tagName === 'LABEL'));
    buttons.style.marginBottom = '0.5em';
    el.append(buttons, barsBox, readout);
  } else {
    el.append(h('div', { style: 'display:flex; gap:30px; align-items:flex-start' },
      h('div', {}, textBox, buttons),
      showBars ? h('div', {}, barsBox, readout, ctl.length ? h('div', { class: 'wctl interactive-only', style: 'flex-direction:column; align-items:flex-start' }, ...chunk(ctl)) : '', legend()) : ''));
  }
  recompute();
  if (cfg.pregen) generate(cfg.pregen);
  else render();
}

// label + slider pairs on one line each
function chunk(items) {
  const out = [];
  for (let i = 0; i < items.length; i++) {
    if (items[i].tagName === 'LABEL') { out.push(h('div', {}, items[i], items[i + 1])); i++; }
    else out.push(items[i]);
  }
  return out;
}
