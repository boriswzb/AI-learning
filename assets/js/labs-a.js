/* ============================================================================
 * 实验 01–04：规则 vs 学习、梯度下降、参数即函数、一个神经元
 * ========================================================================== */

import { MLP, mulberry32, randn } from './nn.js';
import { spamEmails } from './data.js';
import { C, panel, fmtCount, clamp, el } from './labkit.js';

/* ---------------------------------------------------------------------------
 * 工具：把一个半平面（a·x + b·y + c > 0）用线性渐变精确地染色
 * 因为判别函数是线性的，颜色沿法线方向线性变化，所以渐变的中线正好落在
 * 决策边界上。这样染色没有锯齿，也不需要逐像素循环。
 * ------------------------------------------------------------------------- */
function shadeHalfPlane(ctx, w, h, pad, vOf, solid, zero) {
  const cs = [[pad, pad], [w - pad, pad], [w - pad, h - pad], [pad, h - pad]];
  const vs = cs.map(([x, y]) => vOf(x, y));
  const pts = [];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    if ((vs[i] > 0) !== (vs[j] > 0)) {
      const t = vs[i] / (vs[i] - vs[j]);
      pts.push([cs[i][0] + (cs[j][0] - cs[i][0]) * t, cs[i][1] + (cs[j][1] - cs[i][1]) * t]);
    }
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad, pad, w - 2 * pad, h - 2 * pad);
  ctx.clip();
  if (pts.length < 2) {
    if (vs[0] > 0) { ctx.fillStyle = solid; ctx.fillRect(0, 0, w, h); }
    ctx.restore();
    return;
  }
  const [p, q] = pts;
  let nx = -(q[1] - p[1]), ny = q[0] - p[0];
  const nl = Math.hypot(nx, ny) || 1;
  nx /= nl; ny /= nl;
  const L = Math.hypot(w, h);
  const mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;
  let A = [mx - nx * L, my - ny * L], B = [mx + nx * L, my + ny * L];
  if (vOf(A[0], A[1]) < 0) { const t = A; A = B; B = t; }
  const g = ctx.createLinearGradient(A[0], A[1], B[0], B[1]);
  g.addColorStop(0, solid);
  g.addColorStop(0.5, solid);
  g.addColorStop(0.5, zero);
  g.addColorStop(1, zero);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.restore();
}

/* ---------------------------------------------------------------------------
 * 实验 01 · 规则 vs 学习
 * ------------------------------------------------------------------------- */
export function spam(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const data = spamEmails(160);

  const st = { w1: 0.85, w2: 0.65, b: 0.52, ml: null, anim: 0 };

  const acc = (w1, w2, b) => {
    let ok = 0;
    for (let i = 0; i < data.X.length; i++) {
      const [x, y] = data.X[i];
      if ((w1 * x + w2 * y - b > 0 ? 1 : 0) === data.Y[i]) ok++;
    }
    return ok / data.X.length;
  };

  const draw = (ctx, w, h) => {
    const pad = 26;
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    const X = (v) => pad + v * (w - 2 * pad);
    const Y = (v) => h - pad - v * (h - 2 * pad);

    // 网格
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
      ctx.beginPath(); ctx.moveTo(X(g / 4), pad); ctx.lineTo(X(g / 4), h - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, Y(g / 4)); ctx.lineTo(w - pad, Y(g / 4)); ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(237,229,211,0.3)';
    ctx.strokeRect(pad, pad, w - 2 * pad, h - 2 * pad);

    // 你的规则切分的区域
    const vOf = (sx, sy) => {
      const x = (sx - pad) / (w - 2 * pad);
      const y = (h - pad - sy) / (h - 2 * pad);
      return st.w1 * x + st.w2 * y - st.b;
    };
    shadeHalfPlane(ctx, w, h, pad, vOf, 'rgba(201,80,58,0.10)', 'rgba(201,80,58,0)');

    // 点
    for (let i = 0; i < data.X.length; i++) {
      const [x, y] = data.X[i];
      const spamPt = data.Y[i] === 1;
      const hit = (st.w1 * x + st.w2 * y - st.b > 0) === spamPt;
      ctx.beginPath();
      ctx.arc(X(x), Y(y), spamPt ? 4 : 3.6, 0, Math.PI * 2);
      ctx.fillStyle = spamPt ? C.red : C.teal;
      ctx.globalAlpha = 0.92;
      ctx.fill();
      ctx.globalAlpha = 1;
      if (!hit) {
        ctx.beginPath();
        ctx.arc(X(x), Y(y), 7, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(237,229,211,0.55)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // 你的边界
    ctx.save();
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.shadowColor = 'rgba(216,162,63,0.8)';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    if (Math.abs(st.w2) < 0.02) {
      const x = st.b / (st.w1 || 1);
      ctx.moveTo(X(x), pad); ctx.lineTo(X(x), h - pad);
    } else {
      const y0 = (st.b - st.w1 * 0) / st.w2;
      const y1 = (st.b - st.w1 * 1) / st.w2;
      ctx.moveTo(X(0), Y(y0)); ctx.lineTo(X(1), Y(y1));
    }
    ctx.stroke();
    ctx.restore();

    // 机器学到的边界
    if (st.ml) {
      const { w1, w2, b } = st.ml;
      ctx.save();
      ctx.strokeStyle = 'rgba(237,229,211,0.85)';
      ctx.setLineDash([7, 5]);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      if (Math.abs(w2) < 1e-3) {
        const x = b / (w1 || 1);
        ctx.moveTo(X(x), pad); ctx.lineTo(X(x), h - pad);
      } else {
        ctx.moveTo(X(0), Y((b - w1 * 0) / w2)); ctx.lineTo(X(1), Y((b - w1 * 1) / w2));
      }
      ctx.stroke();
      ctx.restore();
    }
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    st.w1 = +q('w1').value; st.w2 = +q('w2').value; st.b = +q('b').value;
    o('w1v').textContent = st.w1.toFixed(2);
    o('w2v').textContent = st.w2.toFixed(2);
    o('bv').textContent = st.b.toFixed(2);
    o('accYou').textContent = (acc(st.w1, st.w2, st.b) * 100).toFixed(1) + '%';
    if (st.ml) o('accMl').textContent = (acc(st.ml.w1, st.ml.w2, st.ml.b) * 100).toFixed(1) + '%';
    o('ruleText').textContent =
      'if (' + st.w1.toFixed(2) + '·链接 + ' + st.w2.toFixed(2) + '·感叹号 > ' + st.b.toFixed(2) + ') → 垃圾';
    pnl.redraw();
    q('dot').classList.add('is-live');
  };

  const animateTo = (target) => {
    cancelAnimationFrame(st.anim);
    const from = { w1: st.w1, w2: st.w2, b: st.b };
    const t0 = performance.now();
    const tick = (t) => {
      const k = clamp((t - t0) / 650, 0, 1);
      const e = 1 - Math.pow(1 - k, 3);
      st.w1 = from.w1 + (target.w1 - from.w1) * e;
      st.w2 = from.w2 + (target.w2 - from.w2) * e;
      st.b = from.b + (target.b - from.b) * e;
      q('w1').value = st.w1; q('w2').value = st.w2; q('b').value = st.b;
      sync();
      if (k < 1) st.anim = requestAnimationFrame(tick);
    };
    st.anim = requestAnimationFrame(tick);
  };

  const learn = () => {
    q('status').textContent = '机器正在搜索参数…';
    q('dot').classList.remove('is-live');
    // 一个没有隐藏层的逻辑回归：它就是"学习一条直线"
    const net = new MLP([2, 1], { seed: 11 });
    for (let i = 0; i < 900; i++) net.trainBatch(data.X, data.Y, 0.25, { opt: 'adam' });
    let w1 = net.W[0][0], w2 = net.W[0][1], b = net.b[0][0];
    // 逻辑回归的权重可以整体缩放而不改变边界；缩放到滑块范围内，画面上才好看
    const m = Math.max(Math.abs(w1), Math.abs(w2));
    if (m > 1.8) { const k = 1.8 / m; w1 *= k; w2 *= k; b *= k; }
    st.ml = { w1, w2, b };
    animateTo(st.ml);
    setTimeout(() => {
      q('status').textContent = '机器：' + (acc(st.ml.w1, st.ml.w2, st.ml.b) * 100).toFixed(1) + '% · 你的规则已存档';
      q('dot').classList.add('is-live');
    }, 700);
  };

  q('w1').addEventListener('input', sync);
  q('w2').addEventListener('input', sync);
  q('b').addEventListener('input', sync);
  q('learn').addEventListener('click', learn);
  q('reset').addEventListener('click', () => {
    st.ml = null;
    st.w1 = 0.85; st.w2 = 0.65; st.b = 0.52;
    q('w1').value = 0.85; q('w2').value = 0.65; q('b').value = 0.52;
    o('accMl').textContent = '–';
    q('status').textContent = '已重置';
    sync();
  });

  sync();
  return () => { pnl.stop(); cancelAnimationFrame(st.anim); };
}

/* ---------------------------------------------------------------------------
 * 实验 02 · 梯度下降工作台
 * ------------------------------------------------------------------------- */
export function descent(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const rnd = mulberry32(21);
  const pts = [];
  for (let i = 0; i < 46; i++) {
    const x = rnd() * 2 - 1;
    pts.push([x, 0.8 * x + 0.3 + randn(rnd) * 0.17]);
  }

  const lossAt = (w, b) => {
    let s = 0;
    for (const [x, y] of pts) { const e = w * x + b - y; s += e * e; }
    return s / pts.length;
  };
  const gradAt = (w, b) => {
    let gw = 0, gb = 0;
    for (const [x, y] of pts) { const e = w * x + b - y; gw += 2 * e * x; gb += 2 * e; }
    return [gw / pts.length, gb / pts.length];
  };

  const WA = [-1.2, 2.4], BA = [-1.4, 1.6];
  const st = { w: 0, b: 0, lr: 0.1, path: [], steps: 0, running: false, raf: 0, diverged: false };

  // 预渲染损失地形（低分辨率 → 放大，得到平滑的等高场 + 等高线）
  const GW = 210, GH = 150;
  const terrain = (() => {
    const c = document.createElement('canvas');
    c.width = GW; c.height = GH;
    const g = c.getContext('2d');
    const img = g.createImageData(GW, GH);
    const vals = new Float64Array(GW * GH);
    let mn = Infinity, mx = -Infinity;
    for (let j = 0; j < GH; j++) {
      for (let i = 0; i < GW; i++) {
        const w = WA[0] + (i / (GW - 1)) * (WA[1] - WA[0]);
        const b = BA[1] - (j / (GH - 1)) * (BA[1] - BA[0]);
        const v = lossAt(w, b);
        vals[j * GW + i] = v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    const lo = Math.log(mn + 1e-6), hi = Math.log(mx + 1e-6);
    const BANDS = 11;
    const bandOf = (k) => Math.floor(((Math.log(vals[k] + 1e-6) - lo) / (hi - lo)) * BANDS);
    for (let j = 0; j < GH; j++) {
      for (let i = 0; i < GW; i++) {
        const k = j * GW + i;
        const u = clamp((Math.log(vals[k] + 1e-6) - lo) / (hi - lo), 0, 1);
        const t = Math.pow(u, 0.95);
        // 低处近乎黑，高处暖褐：山谷是暗的，山脊是亮的
        let r = 9 + 104 * t;
        let gg = 8 + 82 * t;
        let bb = 7 + 58 * t;
        const isEdge =
          (i < GW - 1 && bandOf(k + 1) !== bandOf(k)) ||
          (j < GH - 1 && bandOf(k + GW) !== bandOf(k));
        if (isEdge) {
          r = 0.74 * r + 0.26 * 237;
          gg = 0.74 * gg + 0.26 * 229;
          bb = 0.74 * bb + 0.26 * 211;
        }
        img.data[k * 4] = r;
        img.data[k * 4 + 1] = gg;
        img.data[k * 4 + 2] = bb;
        img.data[k * 4 + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    return c;
  })();

  const mapW = (w, x0, iw) => x0 + ((w - WA[0]) / (WA[1] - WA[0])) * iw;
  const mapB = (b, y0, ih) => y0 + ih - ((b - BA[0]) / (BA[1] - BA[0])) * ih;

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    const split = Math.round(w * 0.54);
    const pad = 30;

    /* ---- 左：数据与直线 ---- */
    const x0 = pad, y0 = pad, iw = split - pad * 2, ih = h - pad * 2;
    const X = (x) => x0 + ((x + 1.2) / 2.4) * iw;
    const Y = (y) => y0 + ih - ((y + 1.8) / 3.8) * ih;

    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let g = -1; g <= 1; g++) {
      ctx.beginPath(); ctx.moveTo(X(g), y0); ctx.lineTo(X(g), y0 + ih); ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(237,229,211,0.18)';
    ctx.beginPath(); ctx.moveTo(X(0), Y(-1.8)); ctx.lineTo(X(0), Y(2)); ctx.stroke();
    ctx.font = C.monoS;
    ctx.fillStyle = 'rgba(237,229,211,0.32)';
    ctx.fillText('数据与当前模型', x0 + 2, y0 + 11);

    // 误差竖线
    ctx.strokeStyle = 'rgba(237,229,211,0.14)';
    for (const [x, y] of pts) {
      ctx.beginPath(); ctx.moveTo(X(x), Y(y)); ctx.lineTo(X(x), Y(st.w * x + st.b)); ctx.stroke();
    }
    // 点
    for (const [x, y] of pts) {
      ctx.beginPath(); ctx.arc(X(x), Y(y), 2.8, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(237,229,211,0.62)'; ctx.fill();
    }
    // 直线
    ctx.beginPath();
    ctx.moveTo(X(-1.2), Y(st.w * -1.2 + st.b));
    ctx.lineTo(X(1.2), Y(st.w * 1.2 + st.b));
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.shadowColor = 'rgba(216,162,63,0.7)'; ctx.shadowBlur = 12;
    ctx.stroke();
    ctx.shadowBlur = 0;

    ctx.fillStyle = 'rgba(237,229,211,0.5)';
    ctx.font = C.mono;
    ctx.fillText('ŷ = ' + st.w.toFixed(2) + ' x + ' + st.b.toFixed(2), x0 + 2, y0 + ih - 4);

    /* ---- 右：损失地形 ---- */
    const rx = split + 8, ry = pad, rw = w - split - pad - 8, rh = h - pad * 2;
    ctx.save();
    ctx.beginPath(); ctx.rect(rx, ry, rw, rh); ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(terrain, rx, ry, rw, rh);

    // 当前点 + 轨迹
    const px = (ww) => mapW(ww, rx, rw);
    const py = (bb) => mapB(bb, ry, rh);
    if (st.path.length > 1) {
      ctx.beginPath();
      for (let i = 0; i < st.path.length; i++) {
        const [ww, bb] = st.path[i];
        if (i === 0) ctx.moveTo(px(ww), py(bb)); else ctx.lineTo(px(ww), py(bb));
      }
      ctx.strokeStyle = 'rgba(216,162,63,0.85)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    // 梯度箭头
    const [gw, gb] = gradAt(st.w, st.b);
    const gnorm = Math.hypot(gw, gb);
    if (gnorm > 1e-9 && isFinite(gnorm)) {
      const sx = -(gw / gnorm) * 30, sy = (gb / gnorm) * 30;
      const cx = px(st.w), cy = py(st.b);
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + sx, cy + sy);
      ctx.strokeStyle = 'rgba(237,229,211,0.8)'; ctx.lineWidth = 1.5; ctx.stroke();
      const ang = Math.atan2(sy, sx);
      ctx.beginPath();
      ctx.moveTo(cx + sx, cy + sy);
      ctx.lineTo(cx + sx - Math.cos(ang - 0.4) * 7, cy + sy - Math.sin(ang - 0.4) * 7);
      ctx.moveTo(cx + sx, cy + sy);
      ctx.lineTo(cx + sx - Math.cos(ang + 0.4) * 7, cy + sy - Math.sin(ang + 0.4) * 7);
      ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(px(st.w), py(st.b), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = C.amber; ctx.fill();
    ctx.restore();

    ctx.strokeStyle = 'rgba(237,229,211,0.2)';
    ctx.strokeRect(rx, ry, rw, rh);
    const chip = (text, x, y, align) => {
      ctx.font = C.monoS;
      const tw = ctx.measureText(text).width;
      const bx = align === 'right' ? x - tw - 8 : x;
      ctx.fillStyle = 'rgba(13,11,10,0.78)';
      ctx.fillRect(bx - 3, y - 9, tw + 7, 13);
      ctx.fillStyle = 'rgba(237,229,211,0.62)';
      ctx.fillText(text, bx, y);
    };
    chip('损失地形 · w → / b ↑', rx + 4, ry + 12, 'left');
    chip('白箭头 = 负梯度方向', rx + rw - 4, ry + rh - 5, 'right');
  };

  const pnl = panel(cv, draw);
  const sync = () => {
    const L = lossAt(st.w, st.b);
    const [gw, gb] = gradAt(st.w, st.b);
    o('wv').textContent = st.w.toFixed(2);
    o('bv').textContent = st.b.toFixed(2);
    o('lrv').textContent = st.lr.toFixed(2);
    o('loss').textContent = L.toFixed(4);
    o('gw').textContent = gw.toFixed(3);
    o('gb').textContent = gb.toFixed(3);
    o('steps').textContent = st.steps;
    q('w').value = st.w; q('b').value = st.b;
    pnl.redraw();
  };

  const oneStep = () => {
    const [gw, gb] = gradAt(st.w, st.b);
    st.w -= st.lr * gw;
    st.b -= st.lr * gb;
    st.steps++;
    st.path.push([st.w, st.b]);
    if (st.path.length > 400) st.path.shift();
    const L = lossAt(st.w, st.b);
    if (!isFinite(L) || Math.abs(st.w) > 1e3 || Math.abs(st.b) > 1e3) {
      st.diverged = true;
      stop();
      q('status').textContent = '发散了：学习率太大，参数冲出地形';
      return;
    }
    if (L < 2e-4) {
      stop();
      q('status').textContent = '收敛于 ' + st.steps + ' 步 · L = ' + L.toExponential(1);
    }
  };

  const tick = () => {
    if (!st.running) return;
    for (let k = 0; k < 2; k++) {
      if (st.diverged) return;
      oneStep();
    }
    sync();
    if (st.running) st.raf = requestAnimationFrame(tick);
  };

  const start = () => {
    if (st.diverged) return;
    st.running = true;
    st.path = [];
    q('auto').textContent = '暂停';
    q('status').textContent = '下降中…';
    q('dot').classList.add('is-live');
    st.raf = requestAnimationFrame(tick);
  };
  const stop = () => {
    st.running = false;
    cancelAnimationFrame(st.raf);
    q('auto').textContent = '自动下降';
    q('dot').classList.remove('is-live');
  };

  q('w').addEventListener('input', () => {
    stop(); st.w = +q('w').value; st.path = []; st.steps = 0; st.diverged = false;
    q('status').textContent = '手动模式';
    sync();
  });
  q('b').addEventListener('input', () => {
    stop(); st.b = +q('b').value; st.path = []; st.steps = 0; st.diverged = false;
    q('status').textContent = '手动模式';
    sync();
  });
  q('lr').addEventListener('input', () => { st.lr = +q('lr').value; sync(); });
  q('auto').addEventListener('click', () => { st.running ? stop() : start(); });
  q('step').addEventListener('click', () => { stop(); oneStep(); q('dot').classList.add('is-live'); sync(); });
  q('truth').addEventListener('click', () => {
    stop();
    st.w = 0.8; st.b = 0.3; st.path = []; st.steps = 0; st.diverged = false;
    q('status').textContent = '真实参数：w = 0.80, b = 0.30';
    sync();
  });
  q('reset').addEventListener('click', () => {
    stop();
    st.w = 0; st.b = 0; st.path = []; st.steps = 0; st.diverged = false;
    q('status').textContent = '已重置';
    sync();
  });

  sync();
  return () => { stop(); pnl.stop(); };
}

/* ---------------------------------------------------------------------------
 * 实验 03 · 参数即函数
 * ------------------------------------------------------------------------- */
export function paramcurve(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { a: 1, b: 1, c: 0, ghosts: [] };
  const f = (x, a, b, c) => a * Math.tanh(b * x + c);

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 30;
    const iw = w - pad * 2, ih = h - pad * 2;
    const X = (x) => pad + ((x + 1.5) / 3) * iw;      // x ∈ [-1.5, 1.5]
    const Y = (y) => pad + ih / 2 - (y / 1.6) * (ih / 2);

    ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    for (let g = -1; g <= 1; g++) {
      ctx.beginPath(); ctx.moveTo(X(g), pad); ctx.lineTo(X(g), pad + ih); ctx.stroke();
    }
    for (let g = -1; g <= 1; g++) {
      ctx.beginPath(); ctx.moveTo(pad, Y(g * 0.8)); ctx.lineTo(pad + iw, Y(g * 0.8)); ctx.stroke();
    }
    // 坐标轴
    ctx.strokeStyle = 'rgba(237,229,211,0.25)';
    ctx.beginPath(); ctx.moveTo(pad, Y(0)); ctx.lineTo(pad + iw, Y(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(0), pad); ctx.lineTo(X(0), pad + ih); ctx.stroke();

    // 影子（保存下来的旧模型）
    st.ghosts.forEach((g, idx) => {
      ctx.beginPath();
      for (let i = 0; i <= 120; i++) {
        const x = -1.5 + (i / 120) * 3;
        const y = f(x, g.a, g.b, g.c);
        if (i === 0) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
      }
      ctx.strokeStyle = 'rgba(237,229,211,' + (0.12 + idx * 0.03) + ')';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // 当前模型
    const grad = ctx.createLinearGradient(0, pad, 0, pad + ih);
    grad.addColorStop(0, 'rgba(216,162,63,0.22)');
    grad.addColorStop(0.5, 'rgba(216,162,63,0.05)');
    grad.addColorStop(1, 'rgba(216,162,63,0)');
    ctx.beginPath();
    ctx.moveTo(X(-1.5), Y(f(-1.5, st.a, st.b, st.c)));
    for (let i = 1; i <= 200; i++) {
      const x = -1.5 + (i / 200) * 3;
      ctx.lineTo(X(x), Y(f(x, st.a, st.b, st.c)));
    }
    ctx.lineTo(X(1.5), Y(-1.6));
    ctx.lineTo(X(-1.5), Y(-1.6));
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = -1.5 + (i / 200) * 3;
      const y = f(x, st.a, st.b, st.c);
      if (i === 0) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2.2;
    ctx.shadowColor = 'rgba(216,162,63,0.6)'; ctx.shadowBlur = 12;
    ctx.stroke();
    ctx.shadowBlur = 0;

    ctx.fillStyle = 'rgba(237,229,211,0.55)';
    ctx.font = C.mono;
    ctx.fillText('y = ' + st.a.toFixed(2) + ' · tanh(' + st.b.toFixed(2) + 'x + ' + st.c.toFixed(2) + ')', pad + 2, pad + 12);
  };

  const pnl = panel(cv, draw);
  const sync = () => {
    st.a = +q('a').value; st.b = +q('b').value; st.c = +q('c').value;
    o('av').textContent = st.a.toFixed(2);
    o('bv').textContent = st.b.toFixed(2);
    o('cv').textContent = st.c.toFixed(2);
    o('ghosts').textContent = st.ghosts.length;
    q('status').textContent = '当前模型 #' + (st.ghosts.length + 1);
    pnl.redraw();
  };

  q('a').addEventListener('input', sync);
  q('b').addEventListener('input', sync);
  q('c').addEventListener('input', sync);
  q('snap').addEventListener('click', () => {
    if (st.ghosts.length >= 6) st.ghosts.shift();
    st.ghosts.push({ a: st.a, b: st.b, c: st.c });
    sync();
  });
  q('clear').addEventListener('click', () => { st.ghosts = []; sync(); });

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 实验 04 · 一个神经元
 * ------------------------------------------------------------------------- */
export function neuron(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const tableEl = root.querySelector('[data-el="table"]');

  const st = { w1: 0.6, w2: 0.6, b: -1, tgt: 'and', hover: 3 };
  const CORNERS = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const target = (x1, x2) => st.tgt === 'and' ? (x1 && x2) : st.tgt === 'or' ? (x1 || x2) : (x1 !== x2);
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const zAt = (x1, x2) => st.w1 * x1 + st.w2 * x2 + st.b;

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 54;
    const iw = w - pad * 2;
    const X = (x) => pad + x * iw;
    const Y = (y) => h - pad - y * iw;

    ctx.strokeStyle = 'rgba(237,229,211,0.12)';
    ctx.strokeRect(pad, pad, iw, iw);
    ctx.font = C.monoS;
    ctx.fillStyle = 'rgba(237,229,211,0.3)';

    // 半平面染色
    const vOf = (sx, sy) => {
      const x1 = (sx - pad) / iw;
      const x2 = (h - pad - sy) / iw;
      return zAt(x1, x2);
    };
    shadeHalfPlane(ctx, w, h, pad, vOf, 'rgba(201,80,58,0.14)', 'rgba(201,80,58,0)');

    // 决策边界
    ctx.save();
    ctx.strokeStyle = C.amber; ctx.lineWidth = 2;
    ctx.shadowColor = 'rgba(216,162,63,0.8)'; ctx.shadowBlur = 10;
    ctx.beginPath();
    if (Math.abs(st.w2) < 1e-6) {
      const x = -st.b / st.w1;
      ctx.moveTo(X(x), pad); ctx.lineTo(X(x), pad + iw);
    } else {
      ctx.moveTo(X(-0.2), Y(-(st.w1 * -0.2 + st.b) / st.w2));
      ctx.lineTo(X(1.2), Y(-(st.w1 * 1.2 + st.b) / st.w2));
    }
    ctx.stroke();
    ctx.restore();

    // 四个角
    CORNERS.forEach(([x1, x2], i) => {
      const t = target(x1, x2);
      const a = sig(zAt(x1, x2));
      const ok = (a > 0.5 ? 1 : 0) === t;
      const px = X(x1), py = Y(x2);
      if (i === st.hover) {
        ctx.beginPath(); ctx.arc(px, py, 16, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(237,229,211,0.35)'; ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.fillStyle = t ? C.red : 'rgba(63,143,134,0.9)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(13,11,10,0.9)'; ctx.lineWidth = 2; ctx.stroke();
      if (!ok) {
        ctx.beginPath(); ctx.arc(px, py, 15, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(237,229,211,0.75)'; ctx.setLineDash([3, 3]);
        ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.fillStyle = 'rgba(237,229,211,0.85)';
      ctx.font = C.monoS;
      const rightSide = x1 === 1;
      const topSide = x2 === 1;
      ctx.textAlign = rightSide ? 'left' : 'right';
      const lx = rightSide ? px + 15 : px - 15;
      const ly = topSide ? py - 18 : py + 22;
      ctx.fillText(x1 + ',' + x2, lx, ly);
      ctx.fillStyle = ok ? C.paper : C.amber;
      ctx.fillText(a.toFixed(2), lx, ly + 11);
      ctx.textAlign = 'left';
    });
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    st.w1 = +q('w1').value; st.w2 = +q('w2').value; st.b = +q('b').value;
    o('w1v').textContent = st.w1.toFixed(2);
    o('w2v').textContent = st.w2.toFixed(2);
    o('bv').textContent = st.b.toFixed(2);

    let ok = 0;
    CORNERS.forEach(([x1, x2]) => { if ((sig(zAt(x1, x2)) > 0.5 ? 1 : 0) === target(x1, x2)) ok++; });

    const hc = CORNERS[st.hover];
    o('z').textContent = zAt(hc[0], hc[1]).toFixed(2);
    o('a').textContent = sig(zAt(hc[0], hc[1])).toFixed(3);
    o('acc').textContent = Math.round((ok / 4) * 100) + '%';

    tableEl.innerHTML = CORNERS.map(([x1, x2]) => {
      const t = target(x1, x2);
      const a = sig(zAt(x1, x2));
      const good = (a > 0.5 ? 1 : 0) === t;
      return '<div>' +
        '<div style="font-family:var(--mono);font-size:9.5px;color:var(--panel-dim);letter-spacing:.04em">x₁=' + x1 + ' · x₂=' + x2 + '</div>' +
        '<div style="font-family:var(--mono);font-size:12px;line-height:1.6;color:' + (good ? '#9fc9a0' : '#e0a05a') + '">' +
        '目标 ' + t + ' · 输出 ' + a.toFixed(2) + (good ? ' ✓' : ' ✗') + '</div></div>';
    }).join('');

    if (st.tgt === 'xor' && ok < 4) {
      q('status').textContent = 'XOR · 最高只能 ' + Math.round((ok / 4) * 100) + '% —— 一条线分不开';
    } else {
      q('status').textContent = '目标 ' + st.tgt.toUpperCase() + ' · 准确率 ' + Math.round((ok / 4) * 100) + '%';
    }
    pnl.redraw();
  };

  const solveAndOr = () => {
    if (st.tgt === 'xor') {
      q('status').textContent = 'XOR：单神经元无解（需要隐藏层）';
      return;
    }
    const W = st.tgt === 'and' ? [1, 1] : [1, 1];
    const B = st.tgt === 'and' ? -1.5 : -0.5;
    q('w1').value = W[0]; q('w2').value = W[1]; q('b').value = B;
    sync();
  };

  q('w1').addEventListener('input', () => { st.hover = 3; sync(); });
  q('w2').addEventListener('input', () => { st.hover = 3; sync(); });
  q('b').addEventListener('input', () => { st.hover = 3; sync(); });
  q('solve').addEventListener('click', solveAndOr);
  q('reset').addEventListener('click', () => {
    q('w1').value = 0.6; q('w2').value = 0.6; q('b').value = -1; sync();
  });
  root.querySelectorAll('[data-el="tgt"]').forEach((btn) => {
    btn.addEventListener('click', () => {
      root.querySelectorAll('[data-el="tgt"]').forEach((b) => b.classList.remove('is-on'));
      btn.classList.add('is-on');
      st.tgt = btn.dataset.t;
      sync();
    });
  });

  cv.addEventListener('pointermove', (e) => {
    const r = cv.getBoundingClientRect();
    const pad = 54, iw = r.width - pad * 2;
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = -1, bd = Infinity;
    CORNERS.forEach(([x1, x2], i) => {
      const px = pad + x1 * iw, py = r.height - pad - x2 * iw;
      const d = Math.hypot(px - mx, py - my);
      if (d < bd) { bd = d; best = i; }
    });
    if (bd < 60 && best !== st.hover) { st.hover = best; sync(); }
  });

  sync();
  return () => pnl.stop();
}
