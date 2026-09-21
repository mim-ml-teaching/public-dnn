// Vision transformer on MNIST (experiments/vit_mnist.py).
// mode "patches": a test digit cut into 7 x 7 patches of 4 x 4 pixels; the patches, read row by row, become a
//   sequence of 49 tokens after a [CLS] token. Hover a patch to highlight it in the sequence; buttons change the digit.
// mode "possim": the cosine similarity of the learned position embeddings: one small 7 x 7 map per patch position,
//   placed at that position; bright = similar. Hover a map to enlarge it.
// config: { src: "../../assets/lecture10/data/vit_mnist.json", mode: "patches" | "possim", digit: 0, width: 1100 }
import { C, h } from './util.js';
import { LIGHT } from '../theme.js';

const NS = 'http://www.w3.org/2000/svg';
const S = (tag, a = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const G = 7, P = 4;

function pixelCanvas(px, w, hgt, scale, color) {
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = hgt;
  cv.style.width = `${w * scale}px`; cv.style.height = `${hgt * scale}px`; cv.style.imageRendering = 'pixelated'; cv.style.display = 'block';
  const g = cv.getContext('2d'), im = g.createImageData(w, hgt);
  for (let i = 0; i < w * hgt; i++) {
    const [r, gg, b] = color(px[i]);
    im.data.set([r, gg, b, 255], 4 * i);
  }
  g.putImageData(im, 0, 0);
  return cv;
}
const gray = v => (LIGHT ? [255 - v, 255 - v, 255 - v] : [v * 0.9 + 21, v * 0.9 + 23, v * 0.9 + 28]);

export async function mount(el, cfg) {
  el.classList.add('widget');
  let data;
  try { data = await (await fetch(cfg.src)).json(); } catch { el.append(h('div', { class: 'dim' }, 'data not available yet')); return; }
  (cfg.mode === 'possim' ? possim : patches)(el, cfg, data);
}

function patches(el, cfg, data) {
  let k = cfg.digit ?? 0;
  const sc = 11, img = h('div', { style: 'position:relative' }), seq = h('div', { style: 'display:flex; flex-wrap:wrap; gap:4px; align-content:flex-start; width:560px' });
  const cap = h('div', { style: `color:${C.dim}; font-size:0.8em; margin-top:0.4em; min-height:1.4em` });
  function render() {
    const px = data.digits.pixels[k];
    img.replaceChildren(pixelCanvas(px, 28, 28, sc, gray));
    const ov = S('svg', { width: 28 * sc, height: 28 * sc, style: 'position:absolute; left:0; top:0' });
    const boxes = [];
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const r = S('rect', { x: j * P * sc, y: i * P * sc, width: P * sc, height: P * sc, fill: 'transparent', stroke: C.blue, 'stroke-width': 1, opacity: 0.6 });
      boxes.push(r); ov.append(r);
    }
    img.append(ov);
    seq.replaceChildren(h('div', { style: `width:44px; height:44px; border:2px solid ${C.accent}; border-radius:4px; color:${C.accent}; font-size:12px; display:flex; align-items:center; justify-content:center` }, 'CLS'));
    const tiles = [];
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const p = [];
      for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) p.push(px[(i * P + a) * 28 + j * P + b]);
      const t = h('div', { style: `border:2px solid ${C.line}; border-radius:3px; position:relative` }, pixelCanvas(p, P, P, 10, gray));
      t.append(h('span', { style: `position:absolute; right:1px; bottom:-1px; font-size:9px; color:${C.blue}` }, `${i * G + j + 1}`));
      tiles.push(t); seq.append(t);
    }
    const hi = (idx, on) => {
      boxes[idx].setAttribute('stroke', on ? C.accent : C.blue); boxes[idx].setAttribute('stroke-width', on ? 3 : 1); boxes[idx].setAttribute('opacity', on ? 1 : 0.6);
      tiles[idx].style.borderColor = on ? C.accent : C.line;
      cap.textContent = on ? `patch ${idx + 1}: row ${Math.floor(idx / G) + 1}, column ${idx % G + 1} → token ${idx + 1} of 49 (16 pixel values → a vector of 64 numbers, plus its position embedding)` : '';
    };
    boxes.forEach((b, i) => { b.addEventListener('pointerenter', () => hi(i, true)); b.addEventListener('pointerleave', () => hi(i, false)); });
    tiles.forEach((t, i) => { t.addEventListener('pointerenter', () => hi(i, true)); t.addEventListener('pointerleave', () => hi(i, false)); });
  }
  const arrow = h('div', { style: `font-size:2em; color:${C.dim}; align-self:center` }, '→');
  el.append(h('div', { style: 'display:flex; gap:1.2em; align-items:flex-start' }, img, arrow, seq), cap,
    h('div', { class: 'wctl interactive-only' }, h('button', { onclick: () => { k = (k + 1) % data.digits.pixels.length; render(); } }, 'another digit')));
  render();
}

function possim(el, cfg, data) {
  const sim = data.pos_similarity, cell = 9, gap = 6, mapW = G * cell;
  const W = G * (mapW + gap);
  const svg = S('svg', { width: W, height: W, viewBox: `0 0 ${W} ${W}`, style: 'display:block' });
  const big = S('svg', { width: 7 * 34, height: 7 * 34, viewBox: `0 0 ${7 * 34} ${7 * 34}`, style: 'display:block' });
  const cap = h('div', { style: `color:${C.dim}; font-size:0.78em; width:${7 * 34}px; line-height:1.35` });
  const col = v => {
    const t = Math.max(0, Math.min(1, (v + 0.2) / 1.2));
    return LIGHT ? `rgb(${255 - 60 * t},${255 - 140 * t},${255 - 240 * t})` : `rgb(${21 + 221 * t},${23 + 154 * t},${28 + 24 * t})`;
  };
  const drawMap = (g, q, x0, y0, c) => {
    for (let i = 0; i < G * G; i++) g.append(S('rect', { x: x0 + (i % G) * c, y: y0 + Math.floor(i / G) * c, width: c - (c > 12 ? 2 : 0.5), height: c - (c > 12 ? 2 : 0.5), fill: i === q ? C.blue : col(sim[q][i]) }));
  };
  const showBig = q => {
    big.replaceChildren();
    drawMap(big, q, 0, 0, 34);
    cap.textContent = `Patch ${q + 1} (row ${Math.floor(q / G) + 1}, column ${q % G + 1}, blue): similarity of its position embedding to every other patch's. Bright = similar.`;
  };
  for (let q = 0; q < G * G; q++) {
    const g = S('g', { style: 'cursor:pointer' });
    drawMap(g, q, (q % G) * (mapW + gap), Math.floor(q / G) * (mapW + gap), cell);
    g.addEventListener('pointerenter', () => showBig(q));
    svg.append(g);
  }
  showBig(cfg.patch ?? 17);
  el.append(h('div', { style: 'display:flex; gap:1.5em; align-items:flex-start' }, svg, h('div', {}, big, cap)));
}
