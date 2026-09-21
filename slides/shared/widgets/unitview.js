// One hidden unit of our LSTM, read along a passage: every character's background shows the unit's value
// after reading that character (h ∈ (−1, 1); blue = negative, orange = positive). Data: experiments/char_lm.py.
// config: { src: "../../assets/lecture08/data/char_lm.json", unit: "quote" | "column", chars: 520, width: 1180, size: 0.8 }
import { h, C, fmt } from './util.js';

export async function mount(el, cfg) {
  el.classList.add('widget');
  const d = await (await fetch(cfg.src || '../../assets/lecture08/data/char_lm.json')).json();
  const u = d.units, key = cfg.unit || 'quote';
  const text = u.snippet.text.slice(0, cfg.chars || 520), act = u.snippet[key];
  const sign = Math.sign(u[key].corr) || 1;   // orient so that "inside a quotation" / "far into the line" is orange
  const box = h('div', { style: `width:${cfg.width || 1180}px; box-sizing:border-box; background:${C.bg2}; border:1px solid ${C.line}; border-radius:8px; padding:0.5em 0.7em; font-family:var(--mono); font-size:${cfg.size || 0.8}em; line-height:1.55; white-space:pre-wrap` });
  [...text].forEach((ch, i) => {
    const a = Math.max(-1, Math.min(1, sign * act[i] / (cfg.scale || 1)));
    const col = a > 0 ? `rgba(242,177,52,${(0.85 * a).toFixed(3)})` : `rgba(90,176,255,${(-0.85 * a).toFixed(3)})`;
    box.append(h('span', { style: `background:${col}`, title: `h = ${fmt(sign * act[i], 2)}` }, ch === '\n' ? '↵\n' : ch));
  });
  el.append(box, h('div', { class: 'readout', style: 'margin-top:0.3em' },
    `unit ${u[key].unit} of 256 · correlation with ${key === 'quote' ? '“inside a quotation”' : '“position in the line”'}: ${fmt(Math.abs(u[key].corr), 2)}`));
}
