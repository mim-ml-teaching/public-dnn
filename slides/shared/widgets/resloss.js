// Derivations for the slides on networks of invertible layers, stepped through with the arrow keys. Left: the network
// (reschain.js). Right: one formula that is rewritten in place.
//
// formula: 'loss' (the default), with N = 8 layers:
//   0   the cross-entropy, −E[log p_θ(x)]
//   1   a brace over p_θ(x), and above it what it is equal to: p_7(φ_8⁻¹(x)) · |det Dφ_8⁻¹| (the formula for one layer)
//   2   that expression has taken the place of p_θ(x)
//   3   a brace over p_7(…): = p_6(φ_7⁻¹∘φ_8⁻¹(x)) · |det Dφ_7⁻¹|
//   4   substituted
//   5   the same step for the remaining layers, played by itself: p_5, p_4, …, p_0, while the determinants collect
//       into a product and the inverses into a composition
//   6   a brace over the composition φ_1⁻¹∘⋯∘φ_8⁻¹: = Φ_θ⁻¹ (the composition of the inverses is the inverse of the
//       whole network)
//   7   substituted
//   8   the logarithm of the product as a sum of logarithms
//   9   a brace under the determinant, with a remark below it
//   10  the formula, with brace and remark, moves to the top of its column: room for what a following slide puts below
//
// formula: 'jacobian', the Jacobian of one residual block φ_k(x) = x + δ·u_k(x):
//   0   Dφ_k(x)
//   1   = D(x + δ·u_k(x))
//   2   = D of the column of the components x_i + δ·u_{k,i}(x)
//   3   a brace over u_{k,1}(x) in the first row: = u_{k,1}(x_1), the choice that makes the block easy to invert
//   4   every component with that choice: u_{k,i}(x_1, …, x_i)
//   5   below it, after another equals sign: the triangular matrix
//
// The stages are the fragments of the slide: it has to contain <span class="fragment" data-stage="1">, "2", … and
// the arrow keys that show and hide them move the formula forwards and backwards. With `stage` in the configuration
// the widget stays in that stage and ignores the fragments (a following slide that starts where this one ended).
// The formula is cut into named parts. From one state to the next a part that stays moves to its new place, a part
// that goes fades out, a new part fades in; what stands above a brace drops into the formula. In the loss, the layer
// that a step undoes is highlighted in the network, and its symbols in the formula have its colour.
// In print: the derivation as aligned lines (with `stage`: that stage).
// config: { formula: 'loss', n: 8, width: 1240, height: 540, net: 400 (width of the network panel), font: 27 (at most),
//           top: 8 (where the formula goes in stage 10), remark, residual: false (true: the rows of the network written
//           out as residual blocks), stage }
import { C, h, isPrint } from './util.js';
import { drawChain, layerColor } from './reschain.js';

const CSS = `
.rl { display:flex; align-items:center; gap:42px; position:relative; }
.rl-right { flex:none; display:flex; flex-direction:column; justify-content:center; position:relative; }
.rl-stage { position:relative; }
.rl-layer { position:absolute; left:0; top:0; white-space:nowrap; visibility:hidden; }
.rl-layer [data-part] { display:inline-block; }
.rl-label { position:absolute; white-space:nowrap; }
.rl-label.rl-remark { font-size:0.74em; color:var(--fg); }
.rl-brace { position:absolute; }
.rl-brace path { fill:none; stroke:var(--accent); stroke-width:1.8; stroke-linecap:round; }
.rl-print { color:var(--fg); }
`;

const part = ([id, tex]) => `\\htmlData{part=${id}}{${tex}}`;
const tex2html = (tex, display = false) => window.katex.renderToString(display ? tex : '\\displaystyle ' + tex,
  { displayMode: display, output: 'html', throwOnError: false, trust: true, strict: 'ignore' });

// The states of the formula, each a list of [part, TeX], some with a brace: { id, over: the parts it spans, label: the
// parts written above it, or below: true and text: a remark written below it }. active: the layer of the network that
// the state is about (0-based, −1: none). at: 'top': the state sits at the top of the column.
// Returns the states, for every stage of the slide the state it rests in, and the states that stage 5 plays through.
function build(N, remark) {
  const inv = k => `\\htmlStyle{color:${layerColor(k - 1, N)}}{\\varphi_{${k}}^{-1}}`;   // the inverse of layer k, in the colour of that layer
  const q = '\\htmlClass{cq}{q}', pth = '\\htmlClass{cp}{p_\\theta}';
  // every state starts with the same strut, as tall as a sum sign with its limits, so that all states share a baseline
  const pre = ['pre', `\\vphantom{\\sum_{k=1}^{${N}}}\\mathcal L(\\theta) = -\\,\\mathbb E_{x\\sim ${q}}\\Big[`], close = ['close', '\\Big]'];
  const log = ['log', '\\log'], lpar = ['lpar', '\\Big('], rpar = ['rpar', '\\Big)'], lp = ['lp', '\\big('], rp = ['rp', '\\big)'], argx = ['argx', '(x)'];
  const det = k => ['det' + k, `\\big|\\det D${inv(k)}\\big|`], dot = k => ['dot' + k, '\\cdot'];
  const detk = ['detk', '\\big|\\det D\\varphi_k^{-1}\\big|'], dotP = ['dotP', '\\cdot'], prod0 = ['prod0', `\\prod_{k=1}^{${N}}`];
  const pA = ['p' + (N - 1), `p_{${N - 1}}\\big(${inv(N)}(x)\\big)`], pB = ['p' + (N - 2), `p_{${N - 2}}\\big(${inv(N - 1)}\\circ${inv(N)}(x)\\big)`];
  // after N − j layers have been undone: p_j of a composition of inverses, times a product of determinants
  const pj = j => ['pj' + j, `p_{${j}}`], fj = j => ['fj' + j, inv(j + 1)], mid = ['mid', `\\circ\\dots\\circ${inv(N)}`];
  const G = j => [pre, log, lpar, pj(j), lp, fj(j), mid, argx, rp, dotP, ['prod' + j, `\\prod_{k=${j + 1}}^{${N}}`], detk, rpar, close];
  const whole = ['whole', '\\Phi_\\theta^{-1}'];
  const S = [];
  S.push({ parts: [pre, log, ['ptheta', `${pth}(x)`], close], active: -1 });
  S.push({ parts: S[0].parts, active: N - 1, brace: { id: 'braceA', over: ['ptheta'], label: [['eqA', '='], pA, dot(N), det(N)] } });
  S.push({ parts: [pre, log, lpar, pA, dot(N), det(N), rpar, close], active: N - 1 });
  S.push({ parts: S[2].parts, active: N - 2, brace: { id: 'braceB', over: [pA[0]], label: [['eqB', '='], pB, dot(N - 1), det(N - 1)] } });
  S.push({ parts: [pre, log, lpar, pB, dot(N - 1), det(N - 1), dot(N), det(N), rpar, close], active: N - 2 });
  const run = [];
  for (let j = N - 3; j >= 0; j--) { run.push(S.length); S.push({ parts: G(j), active: j }); }
  const g0 = S.length - 1;
  S.push({ parts: S[g0].parts, active: -1, brace: { id: 'braceC', over: [fj(0)[0], mid[0]], label: [['eqC', '='], whole] } });
  S.push({ parts: [pre, log, lpar, pj(0), lp, whole, argx, rp, dotP, prod0, detk, rpar, close], active: -1 });
  const last = [pre, log, pj(0), lp, whole, argx, rp, ['plus', '+'], ['sum', `\\sum_{k=1}^{${N}}`], ['log2', '\\log'], detk, close];
  const under = { id: 'braceU', over: [detk[0]], below: true, text: remark };
  S.push({ parts: last, active: -1 }, { parts: last, active: -1, brace: under }, { parts: last, active: -1, brace: under, at: 'top' });
  // tex: the state with its parts marked; key: equal for states that show the same formula; rhs: its line in print
  const strip = t => t.replace(/\\vphantom\{\\sum_\{k=1\}\^\{\d+\}\}/, '');
  for (const s of S) { s.tex = s.parts.map(part).join(' '); s.key = s.parts; s.rhs = strip(s.parts[0][1]).split('=').slice(1).join('=') + ' ' + s.parts.slice(1).map(p => p[1]).join(' '); }
  return { S, rest: [0, 1, 2, 3, 4, g0, g0 + 1, g0 + 2, g0 + 3, g0 + 4, g0 + 5], run, runStage: 5, lhs: '\\mathcal L(\\theta)' };
}

// The Jacobian of one residual block, from Dφ_k(x) to the triangular matrix. Every state starts with a strut as tall
// as a matrix of four rows, so that the left-hand side stays on its line.
function buildJacobian() {
  const P = (id, tex) => part([id, tex]);
  const lhs = P('lhs', '\\vphantom{\\begin{pmatrix}1\\\\1\\\\1\\\\1\\end{pmatrix}}D\\varphi_k(x)'), eq = P('eq0', '='), D = P('D', 'D');
  const matrix = rows => `\\begin{pmatrix} ${rows.join(' \\\\ ')} \\end{pmatrix}`;
  const row = (i, arg, id) => P(`r${i}x`, `x_{${i}} + \\delta\\,`) + ' ' + P(id, `u_{k,${i}}(${arg})`);   // the component i of the block
  const colA = matrix([row(1, 'x', 'r1u'), row(2, 'x', 'r2u'), P('vd', '\\vdots'), row('d', 'x', 'rdu')]);
  const colB = matrix([row(1, 'x_1', 'r1c'), row(2, 'x_1, x_2', 'r2c'), P('vd', '\\vdots'), row('d', 'x_1, \\dots, x_d', 'rdc')]);
  const diag = i => `1 + \\delta\\,\\partial_{${i}} u_{k,${i}}`;
  const tri = matrix([
    [P('m11', diag(1)), P('m12', '0'), P('m13', '\\cdots'), P('m14', '0')].join(' & '),
    [P('m21', '*'), P('m22', diag(2)), '', P('m24', '\\vdots')].join(' & '),
    [P('m31', '\\vdots'), '', P('m33', '\\ddots'), P('m34', '0')].join(' & '),
    [P('m41', '*'), P('m42', '\\cdots'), P('m43', '*'), P('m44', diag('d'))].join(' & ')]);
  const S = [
    { tex: lhs, key: 0 },
    { tex: [lhs, eq, D, P('lpB', '\\big('), P('xplus', 'x + \\delta\\,'), P('uk', 'u_k(x)'), P('rpB', '\\big)')].join(' '), key: 1 },
    { tex: [lhs, eq, D, colA].join(' '), key: 2 },
    { tex: [lhs, eq, D, colA].join(' '), key: 2, brace: { id: 'braceJ', over: ['r1u'], label: [['eqJ', '='], ['r1c', 'u_{k,1}(x_1)']] } },
    { tex: [lhs, eq, D, colB].join(' '), key: 4 },
    // the last step stays on screen, and the matrix is written below it, after another equals sign
    // (the gap after a row of an array only counts beyond the row's own depth; a matrix of four rows is about 2.4em deep)
    { tex: `\\begin{aligned} ${lhs} &${eq} ${D} ${colB} \\\\[2.9em] &${P('eq1', '=')} ${tri} \\end{aligned}`, key: 5 },
  ];
  // in print two lines are enough: the block written out with the choice made, and the matrix
  return { S, rest: [0, 1, 2, 3, 4, 5], run: [], runStage: -1, print: [`D\\varphi_k(x) &= D\\big(x + \\delta\\,u_k(x)\\big) = D${colB}`, `&= ${tri}`] };
}

export async function mount(el, cfg) {
  const W = cfg.width || 1240, H = cfg.height || 540, N = Math.max(4, Math.min(9, cfg.n || 8)), CW = cfg.net || 400, GAP = 42, RW = W - CW - GAP;
  const { S, rest, run, runStage, lhs, print } = cfg.formula === 'jacobian' ? buildJacobian() : build(N, cfg.remark || 'we have to make sure this inverse exists'), fixed = cfg.stage !== undefined;
  if (!document.getElementById('rl-style')) document.head.append(h('style', { id: 'rl-style' }, CSS));
  const canvas = h('canvas', { width: CW, height: H, style: `width:${CW}px; height:${H}px; flex:none` }), g = canvas.getContext('2d');
  let shownActive = null;
  // the room for the long, residual form of the labels is always kept: the network stands in the same place with either form
  const drawNet = (active = -1) => { if (active === shownActive) return; shownActive = active; g.fillStyle = C.bg2; g.fillRect(0, 0, CW, H); drawChain(g, 8, 10, CW - 16, H - 20, N, { active, done: N, residual: !!cfg.residual, reserve: true }); };
  drawNet();
  el.classList.add('widget', 'rl'); el.style.width = W + 'px';

  if (isPrint() && !fixed) {   // the derivation, one line per state without a brace (of the automatic run, only its end)
    const lines = S.filter((s, i) => s.rhs && !s.brace && (!run.includes(i) || i === run.at(-1)));
    const rows = print || lines.map((s, i) => (i ? '' : lhs + ' ') + '&= ' + s.rhs);
    const box = h('div', { class: 'rl-right rl-print', style: `width:${RW}px; font-size:${cfg.print_font || 20}px` });
    box.innerHTML = tex2html(`\\begin{aligned} ${rows.join(' \\\\[0.5em] ')} \\end{aligned}`, true);
    el.append(canvas, box); return;
  }

  const stage = h('div', { class: 'rl-stage', style: `font-size:${cfg.font || 27}px` });
  const layers = S.map(s => { const d = h('div', { class: 'rl-layer' }); d.innerHTML = tex2html(s.tex); return d; });
  // the parentheses of a matrix cannot be named in TeX: name them here, so that they move like the other parts (not those of the strut)
  for (const l of layers) { let n = 0; for (const m of l.querySelectorAll('.minner')) { if (m.closest('.rlap') || !m.querySelector(':scope > .mopen')) continue; const k = n++ ? n : ''; m.querySelector(':scope > .mopen')?.setAttribute('data-part', 'mL' + k); m.querySelector(':scope > .mclose')?.setAttribute('data-part', 'mR' + k); } }   // a second matrix in the same state: mL2, mR2
  stage.append(...layers);
  el.append(canvas, h('div', { class: 'rl-right', style: `width:${RW}px; height:${H}px` }, stage));

  // sizes need the maths fonts: the widest state has to fit, all states start at the same x, the box is as tall as the tallest
  await Promise.race([document.fonts.ready, new Promise(res => setTimeout(res, 1500))]);
  let fs = cfg.font || 27, widest = Math.max(...layers.map(l => l.offsetWidth));
  if (widest > RW - 8) { fs = Math.floor(fs * (RW - 8) / widest * 10) / 10; stage.style.fontSize = fs + 'px'; widest = Math.max(...layers.map(l => l.offsetWidth)); }
  const X0 = Math.max(0, (RW - widest) / 2);
  stage.style.height = Math.max(...layers.map(l => l.offsetHeight)) + 'px';
  layers.forEach((l, i) => { l.style.left = X0 + 'px'; if (S[i].at === 'top') l.style.top = (cfg.top ?? 8) - stage.offsetTop + 'px'; });
  const scale = () => stage.getBoundingClientRect().width / stage.offsetWidth || 1;   // of the slide on screen

  // the braces: a curly line over (or under) the parts in question and, beyond it, what they are equal to (or a remark)
  S.forEach((s, i) => {
    if (!s.brace) return;
    const L = layers[i], k = scale(), lr = L.getBoundingClientRect(), B = s.brace;
    // the extent of the parts under the brace, without the space that the maths renderer puts at the end of a part
    const rs = B.over.flatMap(id => { const e = L.querySelector(`[data-part="${id}"]`), kids = [...e.children].filter(c => !c.classList.contains('mspace')); return (kids.length ? kids : [e]).map(c => c.getBoundingClientRect()); }).filter(r => r.width);
    const x0 = (Math.min(...rs.map(r => r.left)) - lr.left) / k, x1 = (Math.max(...rs.map(r => r.right)) - lr.left) / k;
    const top = (Math.min(...rs.map(r => r.top)) - lr.top) / k, bottom = (Math.max(...rs.map(r => r.bottom)) - lr.top) / k;
    const w = x1 - x0, bh = Math.round(fs * 0.5), r = Math.min(bh / 2, w / 4), m = bh / 2, y = v => (B.below ? bh - v : v);   // the brace points away from the formula
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('width', w); svg.setAttribute('height', bh + 2); svg.setAttribute('viewBox', `0 -1 ${w} ${bh + 2}`);
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', `M 0 ${y(bh)} Q 0 ${y(m)} ${r} ${y(m)} L ${w / 2 - r} ${y(m)} Q ${w / 2} ${y(m)} ${w / 2} ${y(0)} Q ${w / 2} ${y(m)} ${w / 2 + r} ${y(m)} L ${w - r} ${y(m)} Q ${w} ${y(m)} ${w} ${y(bh)}`);
    svg.append(path);
    const brace = h('div', { class: 'rl-brace', 'data-part': B.id, style: `left:${x0}px; top:${B.below ? bottom + 3 : top - bh - 3}px; line-height:0` }); brace.append(svg);
    const label = B.text ? h('div', { class: 'rl-label rl-remark', 'data-part': B.id + '-text' }, B.text) : h('div', { class: 'rl-label' });
    if (!B.text) label.innerHTML = tex2html(B.label.map(part).join(' '));
    L.append(brace, label);
    const lw = label.offsetWidth, lh = label.offsetHeight;   // centred on the brace, but kept inside the column
    label.style.left = Math.max(4 - X0, Math.min(RW - X0 - lw - 4, (x0 + x1) / 2 - lw / 2)) + 'px'; label.style.top = (B.below ? Math.max(bottom + bh + 8, L.offsetHeight + 2) : top - bh - 8 - lh) + 'px';   // a remark goes below everything in the line, the limits of a sum included
  });

  const st = { layer: 0, stage: 0 };
  const parts = l => [...l.querySelectorAll('[data-part]')];
  let timer = 0, seq = 0, runTimer = 0;
  // everything at rest: only the current state is visible, nothing is moving
  function settle() {
    clearTimeout(timer);
    layers.forEach((l, i) => { l.style.visibility = i === st.layer ? 'visible' : 'hidden'; for (const e of parts(l)) { e.getAnimations().forEach(a => a.cancel()); e.style.visibility = ''; } });
  }
  // from the current state to state b
  function morph(b, dur) {
    settle();
    if (b === st.layer) return;
    const A = layers[st.layer], B = layers[b], k = scale();
    const where = l => new Map(parts(l).map(e => [e.dataset.part, e.getBoundingClientRect()])), ra = where(A), rb = where(B);
    B.style.visibility = 'visible';
    for (const e of parts(B)) {
      const o = ra.get(e.dataset.part), n = rb.get(e.dataset.part);
      if (o) e.animate([{ transform: `translate(${(o.left - n.left) / k}px, ${(o.top - n.top) / k}px)` }, { transform: 'translate(0px, 0px)' }], { duration: dur, easing: 'cubic-bezier(0.45, 0, 0.2, 1)' });   // stays: from its old place to its new one
      else e.animate([{ opacity: 0 }, { opacity: 0, offset: 0.4 }, { opacity: 1 }], { duration: dur, easing: 'ease-out' });   // new: fades in
    }
    for (const e of parts(A)) {
      if (rb.has(e.dataset.part)) e.style.visibility = 'hidden';   // its twin in the next state has taken over
      else e.animate([{ opacity: 1 }, { opacity: 0, offset: 0.45 }, { opacity: 0 }], { duration: dur, fill: 'forwards' });   // goes: fades out
    }
    st.layer = b; timer = setTimeout(settle, dur + 30);
  }
  // to stage s of the slide; animate: false puts it there at once
  function toStage(s, animate = true) {
    const from = st.stage, token = ++seq; clearTimeout(runTimer);
    st.stage = s;
    if (!animate) { st.layer = rest[s]; settle(); drawNet(S[st.layer].active); return; }
    if (s === runStage && from === s - 1) {   // the remaining layers, one after the other
      let i = 0;
      const next = () => {
        if (token !== seq || !canvas.isConnected) return;
        const dur = i ? 380 : 800; morph(run[i], dur); drawNet(S[run[i]].active); i++;
        runTimer = setTimeout(i < run.length ? next : () => { if (token === seq) drawNet(-1); }, dur + (i < run.length ? 260 : 700));
      };
      next(); return;
    }
    const b = rest[s], a = st.layer;
    morph(b, S[b].key !== S[a].key ? 900 : S[b].at !== S[a].at ? 850 : 500);   // the same formula with or without its brace: a short step
    drawNet(S[b].active);
  }

  if (fixed) { toStage(Math.max(0, Math.min(rest.length - 1, cfg.stage)), false); return; }
  // the stages are the fragments of the slide
  const deck = el.closest('.reveal'), sec = el.closest('section');
  const fromDom = () => { let n = 0; sec?.querySelectorAll('.fragment[data-stage].visible').forEach(f => { n = Math.max(n, +f.dataset.stage); }); return Math.min(rest.length - 1, n); };
  toStage(fromDom(), false);
  for (const type of ['fragmentshown', 'fragmenthidden'])
    deck?.addEventListener(type, ev => { const f = ev.fragment; if (canvas.isConnected && f?.dataset.stage && sec?.contains(f)) toStage(fromDom()); });
  deck?.addEventListener('slidechanged', () => { if (canvas.isConnected) toStage(fromDom(), false); });
}
