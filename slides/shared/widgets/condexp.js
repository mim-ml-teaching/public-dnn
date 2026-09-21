// Conditional expectation as a camera. A picture with less information averages over bigger cells; a coarse picture of a
// fine picture is the coarse picture itself: E[E[X | B] | A] = E[X | A] when A ⊆ B (every coarse cell is made of fine cells).
// Left, an image: X (full resolution), E[X | B] (16 × 16 cells), E[X | A] (4 × 4 cells) and E[E[X | B] | A] (the coarse camera
// on the fine picture). Right, the same for a function on [0, 1] with 4 and 2 cells (the figure this slide had before).
// At first only the function, with its fine picture. Fragments data-stage "1" … "3": the image and its fine picture (the camera);
// the coarse picture, in both; the coarse picture of the fine one, which is the coarse one.
// config: { width: 1200, height: 380, src (the image), fine: 16, coarse: 4 }
import { C, h, isPrint } from './util.js';

// X on [0, 1]: 120 values at the middles of 120 equal cells, between 0 (bottom) and 1 (top)
const XS = [0.2053, 0.2134, 0.2222, 0.2316, 0.2417, 0.2525, 0.2641, 0.2765, 0.2894, 0.3028, 0.3169, 0.3316, 0.3465, 0.3619, 0.3778, 0.3942, 0.4109, 0.4278, 0.4452, 0.4626, 0.4801, 0.4977, 0.5154, 0.5331, 0.5508, 0.5684, 0.5861, 0.6035, 0.6207, 0.6376, 0.6543, 0.6705, 0.6861, 0.7018, 0.7169, 0.7313, 0.7452, 0.7586, 0.7715, 0.7836, 0.7949, 0.8058, 0.8159, 0.8253, 0.8338, 0.8417, 0.8485, 0.8545, 0.8598, 0.8641, 0.8677, 0.8705, 0.8725, 0.8735, 0.8735, 0.8725, 0.8707, 0.8682, 0.8649, 0.8606, 0.8553, 0.8495, 0.8429, 0.8356, 0.8275, 0.8184, 0.8088, 0.7987, 0.7879, 0.7763, 0.7641, 0.7515, 0.7384, 0.725, 0.7111, 0.6967, 0.6821, 0.6672, 0.652, 0.6366, 0.621, 0.6053, 0.5896, 0.5737, 0.5578, 0.5422, 0.5268, 0.5116, 0.4965, 0.4816, 0.4669, 0.4525, 0.4386, 0.4253, 0.4121, 0.3995, 0.3876, 0.3763, 0.3654, 0.3553, 0.346, 0.3371, 0.329, 0.3217, 0.3152, 0.3093, 0.3043, 0.3003, 0.2972, 0.2949, 0.2932, 0.2924, 0.2927, 0.2937, 0.2957, 0.2985, 0.302, 0.3066, 0.3121, 0.3184];

export async function mount(el, cfg) {
  el.classList.add('widget');
  const W = cfg.width || 1200, H = cfg.height || 380, S = cfg.size ?? 128, FINE = cfg.fine ?? 16, COARSE = cfg.coarse ?? 4;
  const canvas = h('canvas', { width: W, height: H, style: `width:${W}px; height:${H}px` }), g = canvas.getContext('2d');
  el.style.width = W + 'px'; el.append(canvas);
  // the image, cut to a square, and its pictures: block averages over FINE × FINE and COARSE × COARSE cells
  const img = await new Promise(res => { const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = cfg.src; });
  const base = document.createElement('canvas'); base.width = base.height = S; const bc = base.getContext('2d');
  if (img) { const s = Math.min(img.width, img.height); bc.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, S, S); }
  const raw = bc.getImageData(0, 0, S, S).data, X = new Float32Array(S * S * 3);
  for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) X[i * 3 + c] = raw[i * 4 + c];
  function blocks(src, n) {   // the average over each of n × n cells
    const b = S / n, out = new Float32Array(src.length);
    for (let by = 0; by < n; by++) for (let bx = 0; bx < n; bx++) {
      const m = [0, 0, 0];
      for (let y = by * b; y < (by + 1) * b; y++) for (let x = bx * b; x < (bx + 1) * b; x++) for (let c = 0; c < 3; c++) m[c] += src[(y * S + x) * 3 + c];
      for (let y = by * b; y < (by + 1) * b; y++) for (let x = bx * b; x < (bx + 1) * b; x++) for (let c = 0; c < 3; c++) out[(y * S + x) * 3 + c] = m[c] / (b * b);
    }
    return out;
  }
  const toCanvas = arr => { const cv = document.createElement('canvas'); cv.width = cv.height = S; const cx = cv.getContext('2d'), id = cx.createImageData(S, S); for (let i = 0; i < S * S; i++) { for (let c = 0; c < 3; c++) id.data[i * 4 + c] = Math.round(arr[i * 3 + c]); id.data[i * 4 + 3] = 255; } cx.putImageData(id, 0, 0); return cv; };
  const fB = blocks(X, FINE), fA = blocks(X, COARSE), fAB = blocks(fB, COARSE);
  const pics = { X: toCanvas(X), B: toCanvas(fB), A: toCanvas(fA), AB: toCanvas(fAB) };
  let diff = 0; for (let i = 0; i < fA.length; i++) diff = Math.max(diff, Math.abs(fA[i] - fAB[i]));
  // the function: cell averages of the 120 values (4 cells of 30, 2 cells of 60)
  const cells = (v, n) => Array.from({ length: n }, (_, k) => { const m = v.length / n; let s = 0; for (let i = k * m; i < (k + 1) * m; i++) s += v[i]; return s / m; });
  const expand = (c, len) => Array.from({ length: len }, (_, i) => c[Math.floor(i * c.length / len)]);
  const vB = cells(XS, 4), vA = cells(XS, 2), vAB = cells(expand(vB, XS.length), 2);
  const sec = el.closest('section'), deck = el.closest('.reveal');
  const stageOf = () => Math.max(0, ...[...(sec?.querySelectorAll('.fragment[data-stage].visible') || [])].map(f => +f.dataset.stage));
  let stage = 0;
  const GX = 30, GY = 44, DX = S + 104, DY = S + 64;   // the grid of pictures: X | E[X|B] over E[X|A] | E[E[X|B]|A]
  const slot = (k) => [GX + (k % 2) * DX, GY + Math.floor(k / 2) * DY];
  function arrow(x0, y0, x1, y1, label, lx, ly, align) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    g.strokeStyle = C.dim; g.lineWidth = 1.6; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
    for (const s of [-1, 1]) { g.moveTo(x1, y1); g.lineTo(x1 - 8 * Math.cos(a + s * 0.45), y1 - 8 * Math.sin(a + s * 0.45)); }
    g.stroke(); g.font = '12px Inter, Arial'; g.textAlign = align; g.fillStyle = C.dim; g.fillText(label, lx, ly);
  }
  function draw() {
    g.fillStyle = C.bg2; g.fillRect(0, 0, W, H);
    const items = [['X', 'X: full resolution', 0], ['B', `E[X | B]: ${FINE} × ${FINE} cells`, 1], ['A', `E[X | A]: ${COARSE} × ${COARSE} cells`, 2], ['AB', 'E[E[X | B] | A]', 3]];
    for (const [key, label, k] of items) {
      const [x, y] = slot(k); if (stage < Math.max(1, k)) continue;   // (the pictures come in with the steps: X and the fine one together)
      g.strokeStyle = C.line; g.lineWidth = 1; g.strokeRect(x - 0.5, y - 0.5, S + 1, S + 1);
      g.drawImage(pics[key], x, y);
      g.font = '13px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.fg; g.fillText(label, x, y - 8);
    }
    const [x0, y0] = slot(0), [x1, y1] = slot(1), [x2, y2] = slot(2), [x3, y3] = slot(3);
    if (stage >= 1) arrow(x0 + S + 8, y0 + S / 2, x1 - 8, y1 + S / 2, 'fine camera', (x0 + S + x1) / 2, y0 + S / 2 - 8, 'center');
    if (stage >= 2) arrow(x0 + S / 2, y0 + S + 8, x2 + S / 2, y2 - 22, 'coarse camera', x0 + S / 2 + 8, y0 + S + 32, 'left');
    if (stage >= 3) {
      arrow(x1 + S / 2, y1 + S + 8, x3 + S / 2, y3 - 22, 'coarse camera', x1 + S / 2 + 8, y1 + S + 32, 'left');
      g.font = 'bold 30px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.accent; g.fillText('=', (x2 + S + x3) / 2, y2 + S / 2 + 10);
      g.font = '12px Inter, Arial'; g.fillText(diff < 0.01 ? 'the same picture' : `largest difference ${diff.toFixed(3)}`, (x2 + S + x3) / 2, y2 + S / 2 + 30);
    }
    // the function and its pictures
    const FX0 = 520, FX1 = W - 30, FY0 = H - 74, FY1 = 30, fx = u => FX0 + u * (FX1 - FX0), fy = v => FY0 - v * (FY0 - FY1);
    g.strokeStyle = C.dim; g.lineWidth = 1; g.beginPath(); g.moveTo(FX0, FY0); g.lineTo(FX1, FY0); g.moveTo(FX0, FY0); g.lineTo(FX0, FY1); g.stroke();
    g.font = '13px Inter, Arial'; g.textAlign = 'center'; g.fillStyle = C.dim;
    ['0', '¼', '½', '¾', '1'].forEach((s, i) => { const x = fx(i / 4); g.beginPath(); g.moveTo(x, FY0); g.lineTo(x, FY0 + 5); g.stroke(); g.fillText(s, x, FY0 + 20); });
    const steps = (vals, color, width, dash, inset) => { const n = vals.length; g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.lineCap = 'round'; vals.forEach((v, k) => { g.beginPath(); g.moveTo(fx(k / n) + inset, fy(v)); g.lineTo(fx((k + 1) / n) - inset, fy(v)); g.stroke(); }); g.setLineDash([]); };
    if (stage >= 2) steps(vA, C.blue, 4, [], 2);
    steps(vB, C.green, 4, [], 2);
    if (stage >= 3) steps(vAB, C.fg, 2, [7, 6], 2);
    g.strokeStyle = C.red; g.lineWidth = 2.5; g.beginPath(); XS.forEach((v, i) => { const x = fx((i + 0.5) / XS.length); if (i) g.lineTo(x, fy(v)); else g.moveTo(x, fy(v)); }); g.stroke();
    const leg = [[C.red, 'X: full resolution', [], 0], [C.green, 'E[X | B]: 4 cells', [], 0], [C.blue, 'E[X | A]: 2 cells', [], 2], [C.fg, 'E[E[X | B] | A]', [7, 6], 3]];
    let lx = FX0; const ly = H - 22;
    for (const [col, text, dash, k] of leg) { if (stage < k) continue; g.strokeStyle = col; g.lineWidth = 3; g.setLineDash(dash); g.beginPath(); g.moveTo(lx, ly - 4); g.lineTo(lx + 24, ly - 4); g.stroke(); g.setLineDash([]); g.font = '13px Inter, Arial'; g.textAlign = 'left'; g.fillStyle = C.fg; g.fillText(text, lx + 30, ly); lx += 40 + g.measureText(text).width + 18; }
  }
  if (isPrint()) { stage = 3; draw(); return; }
  stage = stageOf(); draw();
  for (const type of ['fragmentshown', 'fragmenthidden'])
    deck?.addEventListener(type, ev => { if (canvas.isConnected && sec?.contains(ev.fragment)) { const s = stageOf(); if (s !== stage) { stage = s; draw(); } } });
  deck?.addEventListener('slidechanged', ev => { if (canvas.isConnected && ev.currentSlide?.contains(el)) { stage = stageOf(); draw(); } });
}
