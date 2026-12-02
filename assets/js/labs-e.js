/* ============================================================================
 * 实验 05 · 从函数到神经网络
 *   matrixmap  矩阵把平面怎么变（线性层 = 一次矩阵乘）
 *   conv       3×3 卷积核扫过一张图（局部连接 + 权重共享）
 * ========================================================================== */

import { C, panel, clamp } from './labkit.js';

/* ---------------------------------------------------------------------------
 * 05a · 矩阵：一次乘，把整个平面搬走
 * ------------------------------------------------------------------------- */
export function matrixmap(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { a: 1, b: 0.5, c: 0, d: 1 };

  const PRESETS = {
    rot: [0, -1, 1, 0],
    shear: [1, 1, 0, 1],
    proj: [1, 0, 0, 0],
    scale: [1.6, 0, 0, 0.6],
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 24;
    const size = Math.min(w, h) - pad * 2;
    const ox = (w - size) / 2, oy = (h - size) / 2;
    const R = 2.2; // 世界坐标 [-R, R]
    const X = (x) => ox + size / 2 + (x / R) * (size / 2);
    const Y = (y) => oy + size / 2 - (y / R) * (size / 2);

    const M = [st.a, st.b, st.c, st.d];
    const T = ([x, y]) => [M[0] * x + M[1] * y, M[2] * x + M[3] * y];

    // 原网格
    ctx.strokeStyle = 'rgba(237,229,211,0.10)';
    ctx.lineWidth = 1;
    for (let g = -2; g <= 2; g += 0.5) {
      ctx.beginPath(); ctx.moveTo(X(g), Y(-R)); ctx.lineTo(X(g), Y(R)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(-R), Y(g)); ctx.lineTo(X(R), Y(g)); ctx.stroke();
    }

    // 变换后的网格
    ctx.strokeStyle = 'rgba(216,162,63,0.55)';
    ctx.lineWidth = 1;
    for (let g = -2; g <= 2; g += 0.5) {
      ctx.beginPath();
      for (let t = -2; t <= 2; t += 0.1) {
        const [x, y] = T([g, t]);
        if (t === -2) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
      }
      ctx.stroke();
      ctx.beginPath();
      for (let t = -2; t <= 2; t += 0.1) {
        const [x, y] = T([t, g]);
        if (t === -2) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
      }
      ctx.stroke();
    }

    // 单位正方形（变换后）
    const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map(T);
    ctx.beginPath();
    sq.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.closePath();
    ctx.fillStyle = 'rgba(216,162,63,0.14)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(216,162,63,0.8)';
    ctx.stroke();

    // 基向量
    const arrow = (v, color, label) => {
      const [x, y] = T(v);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(x), Y(y)); ctx.stroke();
      const ang = Math.atan2(Y(y) - Y(0), X(x) - X(0));
      ctx.beginPath();
      ctx.moveTo(X(x), Y(y));
      ctx.lineTo(X(x) - Math.cos(ang - 0.4) * 8, Y(y) - Math.sin(ang - 0.4) * 8);
      ctx.moveTo(X(x), Y(y));
      ctx.lineTo(X(x) - Math.cos(ang + 0.4) * 8, Y(y) - Math.sin(ang + 0.4) * 8);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = C.monoS;
      ctx.fillText(label, X(x) + 6, Y(y) - 4);
    };
    arrow([1, 0], C.red, 'M·e₁');
    arrow([0, 1], C.teal, 'M·e₂');

    // 坐标轴
    ctx.strokeStyle = 'rgba(237,229,211,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(-R), Y(0)); ctx.lineTo(X(R), Y(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(0), Y(-R)); ctx.lineTo(X(0), Y(R)); ctx.stroke();

    const det = st.a * st.d - st.b * st.c;
    ctx.fillStyle = det < -0.01 ? C.red : 'rgba(237,229,211,0.6)';
    ctx.font = C.mono;
    ctx.fillText('det = ' + det.toFixed(2) + '  ·  面积 ×' + Math.abs(det).toFixed(2) +
      (Math.abs(det) < 0.05 ? '  ·  压成一条线' : ''), 10, 16);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    st.a = +q('a').value; st.b = +q('b').value; st.c = +q('c').value; st.d = +q('d').value;
    o('av').textContent = st.a.toFixed(2);
    o('bv').textContent = st.b.toFixed(2);
    o('cv').textContent = st.c.toFixed(2);
    o('dv').textContent = st.d.toFixed(2);
    const det = st.a * st.d - st.b * st.c;
    o('det').textContent = det.toFixed(2);
    o('rank').textContent = Math.abs(det) < 0.02 ? '1（降维）' : '2（满秩）';
    q('status').textContent = '[' + st.a.toFixed(1) + ' ' + st.b.toFixed(1) + '; ' +
      st.c.toFixed(1) + ' ' + st.d.toFixed(1) + ']';
    pnl.redraw();
  };

  ['a', 'b', 'c', 'd'].forEach((k) => q(k).addEventListener('input', sync));
  root.querySelectorAll('[data-el="preset"]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = PRESETS[btn.dataset.p];
      q('a').value = p[0]; q('b').value = p[1]; q('c').value = p[2]; q('d').value = p[3];
      sync();
    });
  });
  q('reset').addEventListener('click', () => {
    q('a').value = 1; q('b').value = 0; q('c').value = 0; q('d').value = 1;
    sync();
  });

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 05b · 卷积：一个 3×3 的核扫过整张图
 * ------------------------------------------------------------------------- */
const KERNELS = {
  edge: { name: '边缘', k: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]] },
  blur: { name: '模糊', k: [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map((r) => r.map((v) => v / 9)) },
  sharp: { name: '锐化', k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  emboss: { name: '浮雕', k: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]] },
};

export function conv(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const N = 12;              // 输入 12×12
  const M = N - 2;           // 输出 10×10
  const st = { key: 'edge', ci: 4, cj: 4, scan: false, raf: 0, t: 0 };

  // 造一张图：亮圆 + 一条斜边
  const IMG = [];
  for (let i = 0; i < N; i++) {
    const row = [];
    for (let j = 0; j < N; j++) {
      const dx = i - 5.2, dy = j - 5.2;
      let v = Math.max(0, 1 - Math.sqrt(dx * dx + dy * dy) / 4.2);
      if (i + j > 15) v = Math.max(v, 0.55);
      row.push(clamp(v, 0, 1));
    }
    IMG.push(row);
  }

  const kernel = () => KERNELS[st.key].k;
  const outAt = (i, j) => {
    const k = kernel();
    let s = 0;
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) s += k[u][v] * IMG[i + u][j + v];
    return s;
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    ctx.font = C.monoS;

    const padX = 16, padTop = 26, padBot = 26;
    const cell = Math.min((w - padX * 2 - 150) / (N + M + 2), (h - padTop - padBot) / N, 30);
    const inX = padX;
    const inY = padTop + (h - padTop - padBot - N * cell) / 2;
    const outX = inX + N * cell + 116;
    const outY = inY + (N - M) * cell / 2;

    // 输入
    ctx.fillStyle = 'rgba(237,229,211,0.45)';
    ctx.font = C.monoS;
    ctx.fillText('输入 12×12', inX, inY - 9);
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const v = IMG[i][j];
        ctx.fillStyle = 'rgba(' + Math.round(237 * v + 20) + ',' + Math.round(229 * v + 18) + ',' + Math.round(211 * v + 16) + ',1)';
        ctx.fillRect(inX + j * cell, inY + i * cell, cell - 1, cell - 1);
      }
    }

    // 卷积窗口
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.strokeRect(inX + st.cj * cell - 1, inY + st.ci * cell - 1, cell * 3, cell * 3);

    // 核（竖直居中在输入旁边）
    const kc = Math.min(cell * 1.5, 34);
    const kx = inX + N * cell + 26;
    const ky = inY + (N * cell - kc * 3) / 2;
    ctx.fillStyle = 'rgba(237,229,211,0.45)';
    ctx.font = C.monoS;
    ctx.fillText('核 3×3', kx, ky - 9);
    const k = kernel();
    for (let u = 0; u < 3; u++) {
      for (let v = 0; v < 3; v++) {
        const val = k[u][v];
        ctx.fillStyle = val >= 0 ? 'rgba(216,162,63,' + (0.12 + Math.min(val, 2) * 0.22) + ')'
          : 'rgba(63,143,134,' + (0.12 + Math.min(-val, 2) * 0.22) + ')';
        ctx.fillRect(kx + v * kc, ky + u * kc, kc - 1, kc - 1);
        ctx.fillStyle = 'rgba(237,229,211,0.8)';
        ctx.font = '10px "JetBrains Mono", monospace';
        const txt = val.toFixed(1).replace('.0', '');
        ctx.fillText(txt, kx + v * kc + (kc - txt.length * 6) / 2, ky + u * kc + kc * 0.66);
      }
    }
    ctx.fillStyle = 'rgba(63,143,134,0.85)';
    ctx.font = '14px "JetBrains Mono", monospace';
    ctx.fillText('→', kx + kc * 1.5 - 6, ky + kc * 4.4);

    // 输出
    ctx.fillStyle = 'rgba(237,229,211,0.45)';
    ctx.font = C.monoS;
    ctx.fillText('输出 10×10（特征图）', outX, outY - 9);
    let mn = Infinity, mx = -Infinity;
    const outs = [];
    for (let i = 0; i < M; i++) {
      outs.push([]);
      for (let j = 0; j < M; j++) {
        const v = outAt(i, j);
        outs[i].push(v);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < M; j++) {
        const t = mx - mn > 1e-6 ? (outs[i][j] - mn) / (mx - mn) : 0.5;
        const r = Math.round(20 + 217 * t), g = Math.round(18 + 211 * t), b = Math.round(16 + 195 * t);
        ctx.fillStyle = 'rgb(' + r + ',' + g + ',' + b + ')';
        ctx.fillRect(outX + j * cell, outY + i * cell, cell - 1, cell - 1);
        if (i === st.ci && j === st.cj) {
          ctx.strokeStyle = C.amber;
          ctx.lineWidth = 2;
          ctx.strokeRect(outX + j * cell - 1, outY + i * cell - 1, cell + 1, cell + 1);
        }
      }
    }

    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.font = C.monoS;
    ctx.fillText('同一个核扫过每个位置：9 个参数，权重共享', inX, h - 8);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    o('cur').textContent = outAt(st.ci, st.cj).toFixed(2);
    o('pos').textContent = '(' + st.ci + ', ' + st.cj + ')';
    o('kname').textContent = KERNELS[st.key].name;
    q('status').textContent = KERNELS[st.key].name + ' 核 · 窗口 (' + st.ci + ',' + st.cj + ')';
    root.querySelectorAll('[data-el="k"]').forEach((b) => b.classList.toggle('is-on', b.dataset.k === st.key));
    pnl.redraw();
  };

  cv.addEventListener('pointermove', (e) => {
    const r = cv.getBoundingClientRect();
    const padX = 16, padY = 34 + 8;
    const cell = Math.min((r.width - padX * 2 - 120) / (N + M + 3), (r.height - padY - 40) / N, 22);
    const outX = padX + N * cell + 96;
    const outY = padY + cell;
    const j = Math.floor((e.clientX - r.left - outX) / cell);
    const i = Math.floor((e.clientY - r.top - outY) / cell);
    if (i >= 0 && i < M && j >= 0 && j < M) { st.ci = i; st.cj = j; sync(); }
  });

  root.querySelectorAll('[data-el="k"]').forEach((btn) => {
    btn.addEventListener('click', () => { st.key = btn.dataset.k; sync(); });
  });

  q('scan').addEventListener('click', () => {
    if (st.scan) { st.scan = false; cancelAnimationFrame(st.raf); q('scan').textContent = '自动扫描'; return; }
    st.scan = true;
    q('scan').textContent = '停止';
    const step = () => {
      if (!st.scan) return;
      st.cj++;
      if (st.cj >= M) { st.cj = 0; st.ci = (st.ci + 1) % M; }
      sync();
      st.raf = requestAnimationFrame(() => setTimeout(step, 90));
    };
    step();
  });

  sync();
  return () => { cancelAnimationFrame(st.raf); pnl.stop(); };
}
