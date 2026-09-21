// A residual flow, layer by layer. Left: the network as a chain of blocks φ_k(x) = x + δ·u_k(x) (reschain.js), the blocks
// highlighted one after the other, each in its own colour. Right: samples of a simple distribution, moved by the
// block that is highlighted; they take its colour while it moves them, so the picture shows which layer does what.
// After the last block the samples lie on the data distribution (shown faintly).
// The blocks are N Euler steps of the pretrained velocity field that ships with the deck (flowlib.js), which is
// exactly a residual network with δ = 1/N and u_k(x) = v_θ(k/N, x): an illustration of how such a chain could work.
// config: { source: 'gauss8', target: 'moons', n: 8, width: 1000, height: 520, loop: true, t: 0, print_t,
//           panel: 'net' (only the network, at rest, every block in its colour: for a slide that comes back to it),
//           residual: true (false: the rows are labelled X_k = φ_k(X_{k−1}) only, without the residual form) }
import { C, h, isPrint, loopPlayer } from './util.js';
import { rng, SOURCES, TARGETS, sample, euler, importNet } from './flowlib.js';
import { drawChain, chainWidth, layerColor, blend } from './reschain.js';

const R = 3.2, NOISE = '#9aa1ae';

export async function mount(el, cfg) {
  const W = cfg.width || 1000, H = cfg.height || 520, N = Math.max(2, Math.min(12, cfg.n || 8)), source = cfg.source || 'gauss8', target = cfg.target || 'moons';
  if (cfg.panel === 'net') {   // the network alone
    const w = cfg.width || chainWidth(1100), c = h('canvas', { width: w, height: H, style: `width:${w}px; height:${H}px` }), gc = c.getContext('2d');
    gc.fillStyle = C.bg2; gc.fillRect(0, 0, w, H); drawChain(gc, 8, 10, w - 16, H - 20, N, { done: N, residual: cfg.residual !== false });
    el.classList.add('widget'); el.style.width = w + 'px'; el.append(c); return;
  }
  const CW = chainWidth(W), GAP = 14, PW = W - CW - GAP, S = Math.min(PW, H);   // the chain, a gap, the square picture
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  const px = CW + GAP + (PW - S) / 2, sx = x => px + (x + R) / (2 * R) * S, sy = y => (H - S) / 2 + S - (y + R) / (2 * R) * S;
  const net = importNet(await (await fetch(`../../assets/lecture05/data/flow_${source}_${target}.json`)).json());
  const r = rng(3), data = sample(TARGETS[target], 600, r), src = sample(SOURCES[source], 400, r);
  const paths = src.map(p => euler(net, p, N));   // N + 1 positions of every sample: before the network and after each block
  const T0 = 1000, RUN = 950, REST = 300, TOTAL = T0 + N * (RUN + REST);   // ms: the samples at rest, then per block a run and a short rest
  const st = { f: cfg.t ?? 0 };   // fraction of the timeline
  const col = k => (k === 0 ? NOISE : layerColor(k - 1, N));   // the colour of the samples after k blocks

  function draw() {
    const q = st.f * TOTAL - T0;
    let j = 0, s = 0;
    if (q > 0) { j = Math.min(N - 1, Math.floor(q / (RUN + REST))); s = Math.min(1, (q - j * (RUN + REST)) / RUN); }
    const active = q > 0 && s < 1 ? j : -1, done = q <= 0 ? 0 : s >= 1 ? j + 1 : j, e = s * s * (3 - 2 * s);
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    g.fillStyle = C.bg3; g.fillRect(CW, 0, GAP, H);
    drawChain(g, 8, 10, CW - 16, H - 20, N, { active, done, residual: cfg.residual !== false });
    g.save(); g.beginPath(); g.rect(CW + GAP, 0, PW, H); g.clip();
    g.fillStyle = 'rgba(154,161,174,0.28)'; for (const [x, y] of data) { g.beginPath(); g.arc(sx(x), sy(y), 2, 0, 7); g.fill(); }   // the data, faintly
    g.fillStyle = blend(col(j), col(j + 1), e);
    for (const p of paths) { const a = p[j], b = p[j + 1]; g.beginPath(); g.arc(sx(a[0] + e * (b[0] - a[0])), sy(a[1] + e * (b[1] - a[1])), 3.2, 0, 7); g.fill(); }
    g.restore();
  }
  const loop = loopPlayer({ dur: TOTAL, hold: 2200, hold0: 300, alive: () => canvas.isConnected, step: t => { st.f = t; draw(); } });
  const setBtn = () => { btn.textContent = loop.playing ? '⏸' : '▶'; };
  const btn = h('button', { style: 'min-width:2.4em; position:absolute; top:8px; right:8px; opacity:0.85', onclick: () => { if (loop.playing) loop.stop(); else loop.start(st.f >= 1 ? 0 : st.f); setBtn(); } }, '▶');
  // by hand: on to the end of the next block
  const stepBtn = h('button', { style: 'position:absolute; top:8px; right:3.6em; opacity:0.85', onclick: () => {
    loop.stop(); setBtn();
    const q = st.f * TOTAL - T0, applied = q <= 0 ? 0 : Math.min(N, Math.floor((q + REST + 1e-6) / (RUN + REST)));   // blocks already applied
    st.f = applied >= N ? 0 : (T0 + applied * (RUN + REST) + RUN) / TOTAL; draw();   // after the last block: back to the start
  } }, 'next block');
  el.classList.add('widget'); el.style.position = 'relative'; el.style.width = W + 'px';
  el.append(canvas, h('span', { class: 'interactive-only' }, stepBtn, btn));
  if (isPrint()) { st.f = cfg.print_t ?? 0.62; draw(); return; }
  draw();
  el.closest('.reveal')?.addEventListener('slidechanged', ev => {
    if (!canvas.isConnected) return;
    if (ev.currentSlide?.contains(el)) { loop.stop(); st.f = 0; draw(); if (cfg.loop !== false) loop.start(0); setBtn(); } else if (loop.playing) { loop.stop(); setBtn(); }
  });
  if (el.closest('section')?.classList.contains('present')) { if (cfg.loop !== false) loop.start(0); setBtn(); }
}
