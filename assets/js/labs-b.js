/* ============================================================================
 * 实验 05–07：神经网络训练台、参数计算器、字符级语言模型
 * ========================================================================== */

import { MLP } from './nn.js';
import { DATASETS, CORPUS, makeCharSamples, sampleText } from './data.js';
import { C, panel, lineChart, fmtCount, fmtBytes, fmtFlops, clamp, el } from './labkit.js';

/* ---------------------------------------------------------------------------
 * 实验 05 · 神经网络训练台
 * ------------------------------------------------------------------------- */
export function mlpLab(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = {
    ds: 'moons', width: 8, depth: 2, lr: 0.03, seed: 7,
    net: null, data: null, hist: [], epoch: 0, running: false, raf: 0, frame: 0,
  };

  const sizes = () => [2, ...Array(st.depth).fill(st.width), 1];

  const build = (seed) => {
    st.seed = seed;
    st.net = new MLP(sizes(), { seed, act: 'tanh' });
    st.hist = [];
    st.epoch = 0;
    st.frame = 0;
  };
  const loadData = () => { st.data = DATASETS[st.ds].make(); };

  /* ---------------- 结构图 ---------------- */
  const archCv = q('arch');
  const archPnl = panel(archCv, (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const S = st.net ? st.net.sizes : sizes();
    const padX = 34;
    const top = 20, bottom = 26;
    const avail = h - top - bottom;
    const xs = S.map((_, i) => padX + (i / (S.length - 1)) * (w - padX * 2));
    const maxN = Math.max(...S);
    const gap = Math.min(14, avail / Math.max(maxN - 1, 1));
    const cy = top + avail / 2;
    const yAt = (i, n) => cy + (i - (n - 1) / 2) * gap;

    // 连线
    ctx.strokeStyle = 'rgba(237,229,211,0.10)';
    ctx.lineWidth = 0.7;
    for (let l = 0; l < S.length - 1; l++) {
      if (S[l] * S[l + 1] > 400) continue;
      for (let i = 0; i < S[l]; i++) {
        for (let j = 0; j < S[l + 1]; j++) {
          ctx.beginPath();
          ctx.moveTo(xs[l], yAt(i, S[l]));
          ctx.lineTo(xs[l + 1], yAt(j, S[l + 1]));
          ctx.stroke();
        }
      }
    }

    // 节点
    const R = clamp(gap * 0.34, 2, 5);
    S.forEach((n, l) => {
      for (let i = 0; i < n; i++) {
        const isOut = l === S.length - 1;
        const isIn = l === 0;
        ctx.beginPath();
        ctx.arc(xs[l], yAt(i, n), R, 0, Math.PI * 2);
        ctx.fillStyle = isOut ? C.red : isIn ? C.teal : C.amber;
        ctx.globalAlpha = isOut || isIn ? 0.95 : 0.75;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.font = C.monoS;
      ctx.fillStyle = 'rgba(237,229,211,0.42)';
      const label = l === 0 ? '输入' : l === S.length - 1 ? '输出' : '隐藏';
      ctx.fillText(label + ' ' + n, xs[l] - 13, h - 8);
    });

    ctx.font = C.mono;
    ctx.fillStyle = 'rgba(237,229,211,0.7)';
    const shape = S.join(' → ');
    ctx.fillText(shape, 8, 14);
    const nP = st.net ? st.net.countParams() : 0;
    ctx.fillStyle = C.amber;
    ctx.fillText(nP.toLocaleString('en-US') + ' 个参数', w - 96, 14);
  });

  /* ---------------- 决策边界 ---------------- */
  const bdCv = q('canvas');
  const N = 48;
  let bdImg = null;
  let bdP = null;
  const bdPnl = panel(bdCv, (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 18;
    const iw = w - pad * 2;
    const X = (x) => pad + ((x + 1.15) / 2.3) * iw;
    const Y = (y) => h - pad - ((y + 1.15) / 2.3) * iw;

    if (st.net) {
      if (!bdImg || st.frame % 3 === 0) {
        const off = document.createElement('canvas');
        off.width = N; off.height = N;
        const g = off.getContext('2d');
        const im = g.createImageData(N, N);
        const grid = new Float32Array(N * N);
        for (let j = 0; j < N; j++) {
          for (let i = 0; i < N; i++) {
            const x = -1.15 + (i / (N - 1)) * 2.3;
            const y = 1.15 - (j / (N - 1)) * 2.3;
            const p = st.net.predict([x, y]);
            grid[j * N + i] = p;
            const k = (j * N + i) * 4;
            const conf = Math.abs(p - 0.5) * 2;
            if (p > 0.5) {
              im.data[k] = 201; im.data[k + 1] = 80; im.data[k + 2] = 58;
            } else {
              im.data[k] = 63; im.data[k + 1] = 143; im.data[k + 2] = 134;
            }
            im.data[k + 3] = Math.round(16 + conf * 84);
          }
        }
        g.putImageData(im, 0, 0);
        bdImg = off;
        bdP = grid;
      }
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.globalAlpha = 0.95;
      ctx.drawImage(bdImg, pad, pad, iw, iw);
      ctx.restore();

      // 画 p = 0.5 的等值线：这是网络"改变主意"的地方
      if (bdP) {
        const gx = (i) => -1.15 + (i / (N - 1)) * 2.3;
        const gy = (j) => 1.15 - (j / (N - 1)) * 2.3;
        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(237,229,211,0.72)';
        ctx.lineWidth = 1.3;
        for (let j = 0; j < N - 1; j++) {
          for (let i = 0; i < N - 1; i++) {
            const p00 = bdP[j * N + i], p10 = bdP[j * N + i + 1];
            const p01 = bdP[(j + 1) * N + i], p11 = bdP[(j + 1) * N + i + 1];
            const seg = [];
            if ((p00 > 0.5) !== (p10 > 0.5)) seg.push([i + (0.5 - p00) / (p10 - p00), j]);
            if ((p10 > 0.5) !== (p11 > 0.5)) seg.push([i + 1, j + (0.5 - p10) / (p11 - p10)]);
            if ((p01 > 0.5) !== (p11 > 0.5)) seg.push([i + (0.5 - p01) / (p11 - p01), j + 1]);
            if ((p00 > 0.5) !== (p01 > 0.5)) seg.push([i, j + (0.5 - p00) / (p01 - p00)]);
            if (seg.length === 2) {
              ctx.moveTo(X(gx(seg[0][0])), Y(gy(seg[0][1])));
              ctx.lineTo(X(gx(seg[1][0])), Y(gy(seg[1][1])));
            }
          }
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // 数据点
    if (st.data) {
      for (let i = 0; i < st.data.X.length; i++) {
        const [x, y] = st.data.X[i];
        ctx.beginPath();
        ctx.arc(X(x), Y(y), 3, 0, Math.PI * 2);
        ctx.fillStyle = st.data.Y[i] ? C.red : C.teal;
        ctx.fill();
        ctx.strokeStyle = 'rgba(13,11,10,0.7)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    if (st.epoch === 0) {
      ctx.fillStyle = 'rgba(237,229,211,0.42)';
      ctx.font = C.monoS;
      ctx.fillText('随机初始化：此时的边界还没有意义', pad + 6, pad + 14);
    }
    ctx.strokeStyle = 'rgba(237,229,211,0.18)';
    ctx.strokeRect(pad, pad, iw, iw);
  });

  /* ---------------- 损失曲线 ---------------- */
  const lossCv = q('loss');
  const lossPnl = panel(lossCv, (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    if (st.hist.length < 2) {
      ctx.font = C.monoS;
      ctx.fillStyle = 'rgba(237,229,211,0.3)';
      ctx.fillText('点"开始训练"后出现曲线', 14, h / 2);
      return;
    }
    const stride = Math.max(1, Math.floor(st.hist.length / 240));
    const data = [];
    for (let i = 0; i < st.hist.length; i += stride) data.push(st.hist[i]);
    if (data[data.length - 1] !== st.hist[st.hist.length - 1]) data.push(st.hist[st.hist.length - 1]);
    lineChart(ctx, w, h, data, { color: C.amber, fill: true, yMin: 0 });
  });

  /* ---------------- 训练 ---------------- */
  const epochOnce = () => {
    const r = st.net.trainBatch(st.data.X, st.data.Y, st.lr, { opt: 'adam', l2: 1e-4 });
    st.epoch++;
    st.hist.push(r.loss);
    if (st.hist.length > 3000) st.hist = st.hist.filter((_, i) => i % 2 === 0);
    return r;
  };

  const tick = () => {
    if (!st.running) return;
    for (let k = 0; k < 4; k++) epochOnce();
    st.frame++;
    bdPnl.redraw();
    lossPnl.redraw();
    syncReadout();
    if (st.epoch > 6000) stop();
    else st.raf = requestAnimationFrame(tick);
  };

  const start = () => {
    if (st.running) return;
    st.running = true;
    q('train').textContent = '暂停训练';
    q('dot').classList.add('is-live');
    q('status').textContent = '训练中 · 第 ' + st.epoch + ' 轮';
    st.raf = requestAnimationFrame(tick);
  };
  const stop = () => {
    st.running = false;
    cancelAnimationFrame(st.raf);
    q('train').textContent = '继续训练';
    q('dot').classList.remove('is-live');
    syncReadout();
  };

  function syncReadout() {
    const ev = st.net.evaluate(st.data.X, st.data.Y);
    o('params').textContent = st.net.countParams().toLocaleString('en-US');
    o('loss').textContent = ev.loss.toFixed(4);
    o('acc').textContent = (ev.acc * 100).toFixed(1) + '%';
    o('epoch').textContent = st.epoch;
    o('wv').textContent = st.width;
    o('dv').textContent = st.depth;
    o('lrv').textContent = st.lr.toFixed(3);
    if (!st.running) q('status').textContent = '第 ' + st.epoch + ' 轮 · 准确率 ' + (ev.acc * 100).toFixed(1) + '%';
    else q('status').textContent = '训练中 · 第 ' + st.epoch + ' 轮';
    archPnl.redraw();
  }

  /* ---------------- 交互 ---------------- */
  root.querySelectorAll('[data-el="ds"]').forEach((btn) => {
    btn.addEventListener('click', () => {
      root.querySelectorAll('[data-el="ds"]').forEach((b) => b.classList.remove('is-on'));
      btn.classList.add('is-on');
      st.ds = btn.dataset.d;
      stop();
      loadData();
      build(st.seed + 1);
      bdImg = null;
      bdPnl.redraw(); lossPnl.redraw(); syncReadout();
    });
  });

  q('width').addEventListener('input', () => {
    stop();
    st.width = +q('width').value;
    build(st.seed);
    bdImg = null;
    bdPnl.redraw(); lossPnl.redraw(); syncReadout();
  });
  q('depth').addEventListener('input', () => {
    stop();
    st.depth = +q('depth').value;
    build(st.seed);
    bdImg = null;
    bdPnl.redraw(); lossPnl.redraw(); syncReadout();
  });
  q('lr').addEventListener('input', () => { st.lr = +q('lr').value; syncReadout(); });
  q('train').addEventListener('click', () => { st.running ? stop() : start(); });
  q('step').addEventListener('click', () => {
    stop();
    for (let k = 0; k < 20; k++) epochOnce();
    bdImg = null;
    bdPnl.redraw(); lossPnl.redraw(); syncReadout();
  });
  q('reset').addEventListener('click', () => {
    stop(); build(st.seed); bdImg = null;
    bdPnl.redraw(); lossPnl.redraw(); syncReadout();
  });
  q('newseed').addEventListener('click', () => {
    stop(); build(Math.floor(Math.random() * 1e6)); bdImg = null;
    bdPnl.redraw(); lossPnl.redraw(); syncReadout();
  });

  loadData();
  build(st.seed);
  syncReadout();
  return () => { stop(); archPnl.stop(); bdPnl.stop(); lossPnl.stop(); };
}

/* ---------------------------------------------------------------------------
 * 实验 06 · 大模型参数计算器
 * ------------------------------------------------------------------------- */
export function gptLab(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { d: 4096, L: 32, V: 128000, ctx: 8192, expanded: false, tied: true };

  const calc = () => {
    const { d, L, V, ctx } = st;
    const attn = 4 * d * d + 4 * d;
    const ffn = 8 * d * d + 5 * d;
    const norm = 4 * d;
    const per = attn + ffn + norm;
    const emb = V * d;
    const pos = ctx * d;
    const head = st.tied ? 0 : V * d + V;
    const total = emb + pos + L * per + head;
    const kv = 2 * L * d * 2 * ctx;              // 每 token 2 层 K/V，fp16
    const memInfer = total * 2 + kv;
    const memTrain = total * 16 + total * 2;     // fp32 权重+梯度+Adam 动量，粗估
    const tokens = total * 20;                   // Chinchilla
    const flops = 6 * total * tokens;
    const tokPerSec = 3.35e12 / (total * 2);     // 单卡 H100 显存带宽下限
    return { d, L, V, ctx, attn, ffn, norm, per, emb, pos, head, total, kv, memInfer, memTrain, tokens, flops, tokPerSec };
  };

  /* ---------------- 结构图 ---------------- */
  const archCv = q('arch');
  const archPnl = panel(archCv, (ctx, w, h) => {
    const p = calc();
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 12;
    const topH = st.expanded ? h * 0.46 : h;

    const u = clamp((Math.log2(p.d) - 8) / 6, 0, 1.6);
    const hb = clamp(26 + 74 * u, 28, Math.min(128, topH * 0.44));
    const cy = pad + (topH - pad) / 2;

    let x = pad + 4;
    ctx.font = C.monoS;
    ctx.fillStyle = 'rgba(237,229,211,0.4)';

    // token 输入
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = 'rgba(237,229,211,' + (0.16 + i * 0.06) + ')';
      ctx.fillRect(x, cy - hb / 2 + i * 9, 13, 6);
    }
    ctx.fillStyle = 'rgba(237,229,211,0.45)';
    ctx.fillText('token × ' + fmtCount(p.ctx), x - 2, cy + hb / 2 + 14);
    x += 22;

    const arrow = (x0, y0, len) => {
      ctx.strokeStyle = 'rgba(237,229,211,0.3)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + len, y0); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x0 + len, y0); ctx.lineTo(x0 + len - 4, y0 - 3); ctx.lineTo(x0 + len - 4, y0 + 3);
      ctx.closePath(); ctx.fillStyle = 'rgba(237,229,211,0.3)'; ctx.fill();
    };
    arrow(x, cy, 10); x += 14;

    // 词嵌入
    ctx.fillStyle = 'rgba(63,143,134,0.16)';
    ctx.strokeStyle = 'rgba(63,143,134,0.6)';
    ctx.fillRect(x, cy - hb / 2, 34, hb);
    ctx.strokeRect(x, cy - hb / 2, 34, hb);
    ctx.fillStyle = C.teal;
    ctx.fillText('Embed', x + 2, cy - hb / 2 - 4);
    ctx.fillStyle = 'rgba(237,229,211,0.55)';
    ctx.fillText('V×d', x + 4, cy + 3);
    x += 34;
    arrow(x, cy, 10); x += 14;

    // 块堆叠：数量由 L 决定，宽度由 d 决定，位置随画布自适应
    const showAll = p.L <= 10;
    const nShow = showAll ? p.L : 5;
    const extra = showAll ? 0 : 26;
    const avail = Math.max(36, w - x - 118 - pad - extra);
    const slot = Math.min(avail / nShow, Math.max(46, hb * 0.42));
    const groupW = slot * nShow;
    const bx0 = x + (avail - groupW) / 2;
    for (let i = 0; i < nShow; i++) {
      const bx = bx0 + i * slot;
      const bw = Math.max(slot - 8, 8);
      ctx.fillStyle = 'rgba(216,162,63,0.10)';
      ctx.strokeStyle = 'rgba(216,162,63,0.55)';
      ctx.fillRect(bx, cy - hb / 2, bw, hb);
      ctx.strokeRect(bx, cy - hb / 2, bw, hb);
      ctx.fillStyle = 'rgba(216,162,63,0.9)';
      const fs = Math.round(clamp(hb * 0.14, 8, 14));
      ctx.font = fs + 'px "JetBrains Mono", Consolas, monospace';
      const num = String(i + 1);
      const tw = ctx.measureText(num).width;
      ctx.fillText(num, bx + (bw - tw) / 2, cy + fs * 0.36);
      ctx.font = C.monoS;
    }
    if (!showAll && groupW < avail - 18) {
      const ex = bx0 + groupW + 5;
      ctx.fillStyle = 'rgba(237,229,211,0.55)';
      ctx.font = '13px "JetBrains Mono", Consolas, monospace';
      ctx.fillText('⋯', ex, cy + 4);
      ctx.font = C.monoS;
    }
    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.fillText(showAll ? p.L + ' 块' : '共 ' + p.L + ' 块 · 每块结构相同', bx0, cy + hb / 2 + 13);
    x += avail;

    arrow(x, cy, 10); x += 14;

    // 输出头
    ctx.fillStyle = 'rgba(201,80,58,0.16)';
    ctx.strokeStyle = 'rgba(201,80,58,0.6)';
    ctx.fillRect(x, cy - hb / 2, 34, hb);
    ctx.strokeRect(x, cy - hb / 2, 34, hb);
    ctx.fillStyle = C.red;
    ctx.fillText('Head', x + 4, cy - hb / 2 - 4);
    ctx.fillStyle = 'rgba(237,229,211,0.55)';
    ctx.fillText(st.tied ? 'tied' : 'd×V', x + 6, cy + 3);
    x += 34;
    arrow(x, cy, 10); x += 14;

    ctx.fillStyle = 'rgba(237,229,211,0.6)';
    ctx.font = C.monoS;
    ctx.fillText('softmax', x, cy - 3);
    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.fillText('→ next', x, cy + 9);

    // 顶部注释
    ctx.font = C.mono;
    ctx.fillStyle = 'rgba(237,229,211,0.75)';
    ctx.fillText(fmtCount(p.total) + ' 参数', pad + 4, 14);
    ctx.fillStyle = 'rgba(237,229,211,0.4)';
    ctx.font = C.monoS;
    ctx.fillText('d=' + p.d + ' · L=' + p.L + ' · V=' + fmtCount(p.V) + ' · ctx=' + fmtCount(p.ctx), pad + 88, 14);

    /* ---- 展开：一个块内部 ---- */
    if (st.expanded) {
      const y0 = topH + 6;
      const rows = [
        ['LayerNorm', '2d = ' + fmtCount(2 * p.d), 0.10],
        ['多头注意力  Q · K · V · O', '4d² + 4d = ' + fmtCount(p.attn), 0.35],
        ['＋ 残差', '—', 0.05],
        ['LayerNorm', '2d = ' + fmtCount(2 * p.d), 0.10],
        ['前馈网络  d → 4d → d', '8d² + 5d = ' + fmtCount(p.ffn), 0.55],
        ['＋ 残差', '—', 0.05],
      ];
      const rh = (h - y0 - 10) / rows.length;
      ctx.strokeStyle = 'rgba(237,229,211,0.18)';
      ctx.strokeRect(pad, y0, w - pad * 2, h - y0 - 6);
      rows.forEach(([label, val, wgt], i) => {
        const ry = y0 + i * rh;
        ctx.fillStyle = 'rgba(216,162,63,' + (0.04 + wgt * 0.16) + ')';
        ctx.fillRect(pad + 6, ry + 2, (w - pad * 2 - 12) * (0.25 + wgt), rh - 4);
        ctx.fillStyle = 'rgba(237,229,211,0.82)';
        ctx.font = C.monoS;
        ctx.fillText(label, pad + 12, ry + rh / 2 + 3);
        ctx.fillStyle = C.amber;
        ctx.fillText(val, w - pad - 8 - ctx.measureText(val).width, ry + rh / 2 + 3);
      });
      ctx.fillStyle = 'rgba(237,229,211,0.35)';
      ctx.font = C.monoS;
      ctx.fillText('第 1 个 Transformer 块内部 · 共 ' + p.L + ' 个，结构完全相同', pad + 8, y0 - 2);
    }
  });

  /* ---------------- 参数构成条 ---------------- */
  const barsEl = q('bars');
  const catDefs = [
    ['词嵌入', (p) => p.emb, C.teal],
    ['注意力', (p) => p.L * p.attn, C.amber],
    ['前馈网络', (p) => p.L * p.ffn, '#b98a4a'],
    ['LayerNorm 与偏置', (p) => p.L * p.norm, '#7f8c7a'],
    ['位置嵌入', (p) => p.pos, '#5c7f7a'],
    ['输出头（未共享）', (p) => p.head, C.red],
  ];
  const barRows = catDefs.map(([label, , color]) => {
    const row = el('div', 'bar');
    row.innerHTML = '<span class="bar__label">' + label + '</span>' +
      '<span class="bar__track"><i style="background:' + color + '"></i></span>' +
      '<span class="bar__val">–</span>';
    barsEl.appendChild(row);
    return row;
  });

  const sync = () => {
    const p = calc();
    o('dv').textContent = p.d.toLocaleString('en-US');
    o('lv').textContent = p.L;
    o('vv').textContent = p.V.toLocaleString('en-US');
    o('ctxv').textContent = p.ctx.toLocaleString('en-US');
    o('total').textContent = fmtCount(p.total);
    o('perLayer').textContent = fmtCount(p.per);
    o('emb').textContent = fmtCount(p.emb);
    o('memInfer').textContent = fmtBytes(p.memInfer);
    o('memTrain').textContent = fmtBytes(p.memTrain);
    o('tokens').textContent = fmtCount(p.tokens);
    o('flops').textContent = fmtFlops(p.flops);
    o('inferTime').textContent = p.tokPerSec >= 1
      ? Math.round(p.tokPerSec) + ' tok/s'
      : (1 / p.tokPerSec).toFixed(1) + ' s/tok';
    q('status').textContent = fmtCount(p.total) + ' 参数';

    barRows.forEach((row, i) => {
      const v = catDefs[i][1](p);
      const pct = (v / p.total) * 100;
      row.querySelector('i').style.width = Math.max(0.3, pct) + '%';
      row.querySelector('.bar__val').textContent = pct >= 0.05 ? pct.toFixed(1) + '%' : '<0.1%';
      row.title = fmtCount(v);
    });

    const parts = [];
    if (p.L * p.attn > p.emb) parts.push('注意力占了最大头（' + ((p.L * p.attn / p.total) * 100).toFixed(0) + '%）');
    else parts.push('词嵌入占了最大头（' + ((p.emb / p.total) * 100).toFixed(0) + '%）');
    if (p.head === 0) parts.push('输出头与词嵌入共享权重，省了 ' + fmtCount(p.emb) + ' 个参数');
    if (p.ctx > 32768) parts.push('ctx 已很长：参数没变多少，但 KV cache 达到 ' + fmtBytes(p.kv) + '，注意力计算量随 ctx² 增长');
    q('insight').textContent = '观察：' + parts.join('；') + '。';
    archPnl.redraw();
  };

  const presets = {
    gpt2: { d: 768, L: 12, V: 50257, ctx: 1024, tied: true },
    llama8: { d: 4096, L: 32, V: 128256, ctx: 8192, tied: false },
    gpt3: { d: 12288, L: 96, V: 50257, ctx: 2048, tied: false },
    qwen: { d: 8192, L: 80, V: 152064, ctx: 32768, tied: false },
  };

  q('d').addEventListener('input', () => { st.d = +q('d').value; sync(); });
  q('L').addEventListener('input', () => { st.L = +q('L').value; sync(); });
  q('V').addEventListener('input', () => { st.V = +q('V').value; sync(); });
  q('ctx').addEventListener('input', () => { st.ctx = +q('ctx').value; sync(); });
  q('expand').addEventListener('click', () => {
    st.expanded = !st.expanded;
    q('expand').textContent = st.expanded ? '收起块结构 ▾' : '展开一个块 ▸';
    archPnl.redraw();
  });
  root.querySelectorAll('[data-el="preset"]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = presets[btn.dataset.p];
      st.d = p.d; st.L = p.L; st.V = p.V; st.ctx = p.ctx; st.tied = p.tied;
      q('d').value = p.d; q('L').value = p.L; q('V').value = p.V; q('ctx').value = p.ctx;
      sync();
    });
  });

  sync();
  return () => archPnl.stop();
}

/* ---------------------------------------------------------------------------
 * 实验 07 · 字符级语言模型
 * ------------------------------------------------------------------------- */
export function lmLab(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const CTX = 2;
  const HID = 32;
  const ds = makeCharSamples(CORPUS, CTX);
  const st = { net: null, hist: [], steps: 0, queue: 0, running: false, raf: 0, temp: 0.7, seen: 0 };

  const build = () => {
    st.net = new MLP([CTX * ds.V, HID, ds.V], { out: 'softmax', seed: 13 });
    st.hist = []; st.steps = 0; st.seen = 0; st.queue = 0;
  };

  const lossPnl = panel(q('loss'), (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    if (st.hist.length < 2) {
      ctx.font = C.monoS;
      ctx.fillStyle = 'rgba(237,229,211,0.32)';
      ctx.fillText('尚未训练：损失 ≈ log(V) = ' + Math.log(ds.V).toFixed(2), 14, h / 2);
      return;
    }
    lineChart(ctx, w, h, st.hist, { color: C.amber, fill: true, yLabel: 'loss' });
  });

  const sample = () => {
    const t = sampleText(st.net, '床前', 22, ds.vocab, ds.stoi, CTX, st.temp);
    o('poem').textContent = t;
  };

  const sync = () => {
    o('params').textContent = st.net.countParams().toLocaleString('en-US');
    o('vocab').textContent = ds.V;
    o('steps').textContent = st.steps;
    o('loss').textContent = st.hist.length ? st.hist[st.hist.length - 1].toFixed(3) : '–';
    o('seen').textContent = st.seen.toLocaleString('en-US');
    o('tempv').textContent = st.temp.toFixed(2);
  };

  const stepOnce = () => {
    const B = 16;
    const idx = [];
    for (let k = 0; k < B; k++) idx.push(Math.floor(Math.random() * ds.X.length));
    const Xb = idx.map((i) => ds.X[i]);
    const Yb = idx.map((i) => ds.Y[i]);
    const r = st.net.trainBatch(Xb, Yb, 0.02, { opt: 'adam' });
    st.steps++;
    st.seen += B;
    st.hist.push(r.loss);
    if (st.hist.length > 2000) st.hist.shift();
    return r.loss;
  };

  const pump = () => {
    if (!st.running) return;
    const t0 = performance.now();
    while (st.queue > 0 && performance.now() - t0 < 26) {
      stepOnce();
      st.queue--;
    }
    sync();
    lossPnl.redraw();
    if (st.steps % 15 < 1) sample();
    if (st.queue <= 0) {
      st.running = false;
      q('status').textContent = '训练完成 · ' + st.steps + ' 步 · loss ' + st.hist[st.hist.length - 1].toFixed(3);
      q('dot').classList.remove('is-live');
      q('train200').textContent = '再训 200 步';
      sample();
      return;
    }
    st.raf = requestAnimationFrame(pump);
  };

  const run = (n) => {
    if (st.running) { st.queue += n; return; }
    st.queue = n;
    st.running = true;
    q('dot').classList.add('is-live');
    q('status').textContent = '训练中…';
    q('train200').textContent = '训练中…';
    st.raf = requestAnimationFrame(pump);
  };

  q('train200').addEventListener('click', () => run(200));
  q('train800').addEventListener('click', () => run(800));
  q('sample').addEventListener('click', sample);
  q('temp').addEventListener('input', () => { st.temp = +q('temp').value; sync(); sample(); });
  q('reset').addEventListener('click', () => {
    cancelAnimationFrame(st.raf);
    st.running = false; st.queue = 0;
    build();
    o('poem').textContent = '（还没有训练）';
    q('status').textContent = '未训练';
    q('dot').classList.remove('is-live');
    q('train200').textContent = '训练 200 步';
    sync(); lossPnl.redraw();
  });

  build();
  sync();
  lossPnl.redraw();
  return () => { cancelAnimationFrame(st.raf); lossPnl.stop(); };
}
