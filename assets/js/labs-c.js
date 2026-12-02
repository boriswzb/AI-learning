/* ============================================================================
 * 附录 A 的两个实验：
 *   compare —— JS 与 PyTorch 在同任务上的损失曲线对照（数据来自实测）
 *   cpucost —— 在浏览器里测这台机器的算力，并外推"能训多大的模型"
 * ========================================================================== */

import { MEASURED } from './measured.js';
import { C, panel } from './labkit.js';

const pad2 = (n) => String(n).padStart(2, '0');

/* ---------------------------------------------------------------------------
 * 曲线对照：两块小图，log 纵轴
 * ------------------------------------------------------------------------- */
export function compare(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  // 有些数字写在实验盒子外面（比如"结论四"里的线程基准），所以找不到时回退到全页
  const o = (s) => root.querySelector('[data-out="' + s + '"]') || document.querySelector('[data-out="' + s + '"]');

  const drawPanel = (ctx, x, y, w, h, series, title, yLabel) => {
    const padL = 38, padR = 10, padT = 26, padB = 20;
    const iw = w - padL - padR, ih = h - padT - padB;
    if (iw <= 10 || ih <= 10) return;

    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (const v of s.data) {
      const l = Math.log10(Math.max(v, 1e-6));
      if (l < lo) lo = l;
      if (l > hi) hi = l;
    }
    lo = Math.floor(lo); hi = Math.ceil(hi);
    if (hi - lo < 1) hi = lo + 1;

    const X = (i, n) => x + padL + (n <= 1 ? 0 : (i / (n - 1)) * iw);
    const Y = (v) => y + padT + ih - ((Math.log10(Math.max(v, 1e-6)) - lo) / (hi - lo)) * ih;

    // 网格（每个数量级一条）
    ctx.font = C.monoS;
    for (let d = lo; d <= hi; d++) {
      const gy = Y(Math.pow(10, d));
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x + padL, gy); ctx.lineTo(x + padL + iw, gy); ctx.stroke();
      ctx.fillStyle = 'rgba(237,229,211,0.32)';
      ctx.fillText(d === 0 ? '1' : '1e' + d, x + 4, gy + 3);
    }

    ctx.fillStyle = 'rgba(237,229,211,0.55)';
    ctx.font = C.monoS;
    ctx.fillText(title, x + padL, y + 12);
    ctx.fillStyle = 'rgba(237,229,211,0.28)';
    ctx.fillText(yLabel, x + padL + iw - 34, y + 12);

    for (const s of series) {
      ctx.beginPath();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.7;
      for (let i = 0; i < s.data.length; i++) {
        const px = X(i, s.data.length), py = Y(s.data[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      // 终点
      const lx = X(s.data.length - 1, s.data.length);
      const ly = Y(s.data[s.data.length - 1]);
      ctx.beginPath(); ctx.arc(lx, ly, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = s.color; ctx.fill();
    }

    // 图例
    let lx = x + padL + 4;
    for (const s of series) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, y + h - 9, 8, 3);
      ctx.fillStyle = 'rgba(237,229,211,0.5)';
      ctx.fillText(s.name, lx + 11, y + h - 6);
      lx += 58;
    }
  };

  const pnl = panel(cv, (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const half = w / 2;
    drawPanel(ctx, 0, 0, half, h, [
      { name: '手写 JS', color: C.amber, data: MEASURED.moons.js.loss_curve },
      { name: 'PyTorch', color: C.teal, data: MEASURED.moons.torch.loss_curve },
    ], '双月牙 · 损失', 'log');
    drawPanel(ctx, half, 0, half, h, [
      { name: '手写 JS', color: C.amber, data: MEASURED.lm.js.loss_curve },
      { name: 'PyTorch', color: C.teal, data: MEASURED.lm.torch.loss_curve },
    ], '诗模型 · 损失', 'log');
    ctx.strokeStyle = 'rgba(237,229,211,0.12)';
    ctx.beginPath(); ctx.moveTo(half, 10); ctx.lineTo(half, h - 10); ctx.stroke();
  });

  // 数字表
  const mjs = MEASURED.moons.js, mt = MEASURED.moons.torch;
  const ljs = MEASURED.lm.js, lt = MEASURED.lm.torch;
  o('moonsJs').textContent = mjs.final_loss.toFixed(5);
  o('moonsTorch').textContent = mt.final_loss.toFixed(5);
  o('moonsAccJs').textContent = (mjs.acc * 100).toFixed(0) + '%';
  o('moonsAccTorch').textContent = (mt.acc * 100).toFixed(0) + '%';
  o('moonsMsJs').textContent = mjs.time_ms + ' ms';
  o('moonsMsTorch').textContent = mt.time_ms + ' ms';
  o('moonsStepJs').textContent = mjs.ms_per_epoch + ' ms/轮';
  o('moonsStepTorch').textContent = mt.ms_per_epoch + ' ms/轮';
  o('lmLossJs').textContent = ljs.final_loss.toFixed(5);
  o('lmLossTorch').textContent = lt.final_loss.toFixed(5);
  o('lmMsJs').textContent = ljs.time_ms + ' ms';
  o('lmMsTorch').textContent = lt.time_ms + ' ms';
  o('lmSampleJs').textContent = ljs.sample;
  o('lmSampleTorch').textContent = lt.sample;
  o('machine').textContent = MEASURED.machine.cpu.replace(/\s*\(.*/, '') + ' · ' + MEASURED.machine.threads +
    ' 线程 · torch ' + MEASURED.machine.torch;
  o('ratioMoons').textContent = (mt.ms_per_epoch / mjs.ms_per_epoch).toFixed(1) + '×';
  if (o('generated')) o('generated').textContent = '实测生成于 ' + MEASURED.generated + '（UTC）';

  // 页面正文里"四个结论"引用的数字，也由数据填，避免文案漂移
  const setT = (id, v) => { const n = o(id); if (n) n.textContent = v; };
  setT('tMoonsLossJs', mjs.final_loss.toFixed(5));
  setT('tMoonsLossTorch', mt.final_loss.toFixed(5));
  setT('tMoonsStepJs', mjs.ms_per_epoch.toFixed(3) + ' ms');
  setT('tMoonsStepTorch', mt.ms_per_epoch.toFixed(3) + ' ms');
  setT('tMoonsRatio', (mt.ms_per_epoch / mjs.ms_per_epoch).toFixed(1));
  setT('tLmTimeJs', ljs.time_ms + ' ms');
  setT('tLmTimeTorch', lt.time_ms + ' ms');

  // 线程基准（结论四）
  const t1 = MEASURED.threads['1'], tN = MEASURED.threads[String(MEASURED.machine.threads)];
  if (t1 && tN) {
    o('thMat1').textContent = t1.matmul_1024_ms + ' ms';
    o('thMat6').textContent = tN.matmul_1024_ms + ' ms';
    o('thGflops1').textContent = t1.matmul_gflops + ' GFLOPS';
    o('thGflops6').textContent = tN.matmul_gflops + ' GFLOPS';
    o('thTiny1').textContent = t1.tiny_ms_per_step.toFixed(2) + ' ms/step';
    o('thTiny6').textContent = tN.tiny_ms_per_step.toFixed(2) + ' ms/step';
  }

  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 交叉点：同一任务形状下，两边每步耗时随参数量的变化（log-log）
 * ------------------------------------------------------------------------- */
export function crossover(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const js = MEASURED.sweep.js, tp = MEASURED.sweep.torch;

  // 在相邻两点之间按对数插值，找出 js 慢于 torch 的位置
  let cross = null;
  for (let i = 1; i < js.length; i++) {
    if (js[i].ms > tp[i].ms) {
      const r0 = Math.log(js[i - 1].ms / tp[i - 1].ms);
      const r1 = Math.log(js[i].ms / tp[i].ms);
      const t = (0 - r0) / (r1 - r0);
      const lx = Math.log10(js[i - 1].params) + t * (Math.log10(js[i].params) - Math.log10(js[i - 1].params));
      cross = Math.pow(10, lx);
      break;
    }
  }

  const pnl = panel(cv, (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const padL = 44, padR = 14, padT = 30, padB = 30;
    const iw = w - padL - padR, ih = h - padT - padB;
    const X0 = 20, X1 = 200000, Y0 = 0.02, Y1 = 20;
    const X = (p) => padL + ((Math.log10(p) - Math.log10(X0)) / (Math.log10(X1) - Math.log10(X0))) * iw;
    const Y = (v) => padT + ih - ((Math.log10(v) - Math.log10(Y0)) / (Math.log10(Y1) - Math.log10(Y0))) * ih;

    // 网格
    ctx.font = C.monoS;
    ctx.fillStyle = 'rgba(237,229,211,0.32)';
    for (const p of [100, 1000, 10000, 100000]) {
      const gx = X(p);
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + ih); ctx.stroke();
      const t = p >= 1000 ? (p / 1000) + 'k' : String(p);
      ctx.fillText(t, gx - (p === 100000 ? 12 : 7), padT + ih + 14);
    }
    for (const v of [0.01, 0.1, 1, 10]) {
      const gy = Y(v);
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + iw, gy); ctx.stroke();
      ctx.fillStyle = 'rgba(237,229,211,0.32)';
      ctx.fillText(v < 1 ? String(v) : String(v), 8, gy + 3);
    }

    // 课程里那两个模型的坐标
    const marks = [[105, '实验 05'], [17686, '诗模型']];
    for (const [p, name] of marks) {
      const gx = X(p);
      ctx.strokeStyle = 'rgba(237,229,211,0.18)';
      ctx.setLineDash([2, 4]);
      ctx.beginPath(); ctx.moveTo(gx, padT + 8); ctx.lineTo(gx, padT + ih); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(237,229,211,0.38)';
      ctx.fillText(name, gx + 3, padT + 4);
    }

    // 两条线
    const series = [
      { data: js, color: C.amber, name: '手写 JS' },
      { data: tp, color: C.teal, name: 'PyTorch' },
    ];
    for (const s of series) {
      ctx.beginPath();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.8;
      s.data.forEach((d, i) => {
        const px = X(d.params), py = Y(d.ms);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      for (const d of s.data) {
        ctx.beginPath();
        ctx.arc(X(d.params), Y(d.ms), 2.6, 0, Math.PI * 2);
        ctx.fillStyle = s.color;
        ctx.fill();
      }
    }

    // 交叉点
    if (cross) {
      const gx = X(cross);
      const gyJs = Y(interpAt(js, cross)), gyT = Y(interpAt(tp, cross));
      const gy = (gyJs + gyT) / 2;
      ctx.strokeStyle = 'rgba(237,229,211,0.55)';
      ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx, padT + ih); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(gx, gy, 4, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(237,229,211,0.9)'; ctx.fill();
      ctx.fillStyle = 'rgba(237,229,211,0.85)';
      ctx.font = C.monoS;
      ctx.fillText('交叉点 ≈ ' + Math.round(cross).toLocaleString('en-US') + ' 参数', gx + 8, gy - 8);
      ctx.fillStyle = 'rgba(237,229,211,0.28)';
      ctx.fillText('手写更快 ←', padL + 6, padT + ih - 8);
      ctx.fillText('→ 框架更快', padL + iw - 62, padT + ih - 8);
    }

    // 轴名
    ctx.fillStyle = 'rgba(237,229,211,0.4)';
    ctx.fillText('每步耗时 ms', 4, padT - 8);
    ctx.fillText('参数量 →', padL + iw - 50, padT - 8);
  });

  function interpAt(arr, p) {
    for (let i = 1; i < arr.length; i++) {
      if (arr[i].params >= p) {
        const t = (Math.log(p) - Math.log(arr[i - 1].params)) /
                  (Math.log(arr[i].params) - Math.log(arr[i - 1].params));
        return Math.exp(Math.log(arr[i - 1].ms) + t * Math.log(arr[i].ms / arr[i - 1].ms));
      }
    }
    return arr[arr.length - 1].ms;
  }

  const small = js[1], smallT = tp[1];               // 105 参数
  const big = js[js.length - 1], bigT = tp[tp.length - 1];
  o('cross').textContent = cross ? Math.round(cross).toLocaleString('en-US') + ' 参数' : '未交叉';
  o('smallJs').textContent = small.ms.toFixed(3) + ' ms';
  o('smallTorch').textContent = smallT.ms.toFixed(3) + ' ms';
  o('smallRatio').textContent = 'PyTorch 慢 ' + (smallT.ms / small.ms).toFixed(0) + ' 倍';
  o('bigJs').textContent = big.ms.toFixed(2) + ' ms';
  o('bigTorch').textContent = bigT.ms.toFixed(2) + ' ms';
  o('bigRatio').textContent = 'PyTorch 快 ' + (big.ms / bigT.ms).toFixed(1) + ' 倍';

  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 算力账本：先测浏览器，再外推
 * ------------------------------------------------------------------------- */
function fmtDuration(s) {
  if (!isFinite(s)) return '–';
  const trim = (v, d) => {
    const t = v.toFixed(d);
    return t.endsWith('.0') ? t.slice(0, -2) : t;
  };
  if (s < 1e-6) return trim(s * 1e9, 1) + ' ns';
  if (s < 1e-3) return trim(s * 1e6, 1) + ' µs';
  if (s < 1) return trim(s * 1e3, 1) + ' ms';
  if (s < 60) return trim(s, s < 10 ? 1 : 0) + ' 秒';
  if (s < 3600) return trim(s / 60, 1) + ' 分钟';
  if (s < 86400) return trim(s / 3600, 1) + ' 小时';
  if (s < 86400 * 365) return trim(s / 86400, 1) + ' 天';
  const y = s / (86400 * 365);
  if (y < 1e4) return Math.round(y).toLocaleString('en-US') + ' 年';
  return (y / 1e4).toFixed(0) + ' 万年';
}

export function cpucost(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { gflops: 0, done: false };

  // 5 个场景：前两个用实测，后三个用外推
  const scenarios = () => {
    const js = MEASURED.moons.js, lm = MEASURED.lm.js;
    return [
      { label: '训练实验 05 的网络', flops: 6 * 105 * 260 * 400, measured: js.time_ms / 1000, note: '105 参数 · 400 轮' },
      { label: '训练实验 07 的诗模型', flops: 6 * 17686 * 16 * 800, measured: lm.time_ms / 1000, note: '1.7 万参数 · 800 步' },
      { label: '微调 1.2 亿参数模型', flops: 6 * 1.24e8 * 1e8, note: '1 亿 token' },
      { label: '预训练 Llama-3 8B', flops: 6 * 8e9 * 1.5e13, note: '15 万亿 token' },
      { label: 'CPU 推理 70B · 1000 token', flops: null, bandwidth: 2 * 70e9 * 1000, note: '带宽限制，与算力无关' },
    ];
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const rows = scenarios();
    const narrow = w < 540;
    const padL = narrow ? 8 : 180;
    const padR = narrow ? 10 : 158;
    const padT = narrow ? 16 : 26, padB = narrow ? 24 : 28;
    const iw = w - padL - padR;
    const ih = h - padT - padB;
    const rowH = ih / rows.length;

    const secOf = (r) => {
      if (r.measured != null) return r.measured;
      if (r.bandwidth) return r.bandwidth / 40e9;
      return st.done ? r.flops / (st.gflops * 1e9) : 1;
    };
    // 横轴范围跟着最大耗时走，避免长条冲出画布
    const maxSec = Math.max(...rows.map(secOf));
    const MAX = Math.max(6, Math.ceil(Math.log10(maxSec)) + 0.4);
    const X = (sec) => padL + ((Math.log10(Math.max(sec, 1e-6)) + 3) / (MAX + 3)) * iw;

    ctx.font = C.monoS;

    // 竖向网格 + 时间刻度（窄屏只画两个刻度，否则会糊成一片）
    const step = narrow ? 6 : 3;
    for (let d = 0; d <= MAX; d += step) {
      const gx = X(Math.pow(10, d));
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(gx, padT - 4); ctx.lineTo(gx, padT + ih); ctx.stroke();
      ctx.fillStyle = 'rgba(237,229,211,0.3)';
      const label = fmtDuration(Math.pow(10, d));
      const tw = ctx.measureText(label).width;
      ctx.fillText(label, Math.min(Math.max(gx - tw / 2, 2), w - tw - 2), padT + ih + 14);
    }

    rows.forEach((r, i) => {
      const cy = padT + i * rowH + rowH / 2;
      const vals = [];
      if (r.measured != null) {
        vals.push({ sec: r.measured, color: C.amber });
      } else if (r.bandwidth) {
        vals.push({ sec: r.bandwidth / 40e9, color: C.red });
      } else {
        const secJs = secOf(r);
        vals.push({ sec: secJs, color: C.amber });
        vals.push({ sec: secJs / 30, color: C.teal });
      }

      if (narrow) {
        // 紧凑版式：任务名在上，条形在下，数值跟在条尾
        ctx.fillStyle = 'rgba(237,229,211,0.78)';
        ctx.fillText(r.label, padL, cy - 12);
        const baseY = cy - 4;
        vals.forEach((v, k) => {
          const by = baseY + k * 12;
          const text = fmtDuration(v.sec);
          const tw = ctx.measureText(text).width;
          let bw = Math.min(iw, Math.max(2, X(v.sec) - padL));
          bw = Math.min(bw, Math.max(4, iw - tw - 10)); // 给数值留出位置，避免压在条上
          ctx.fillStyle = v.color;
          ctx.globalAlpha = 0.9;
          ctx.fillRect(padL, by, bw, 6);
          ctx.globalAlpha = 1;
          ctx.fillStyle = 'rgba(237,229,211,0.85)';
          ctx.fillText(text, padL + bw + 5, by + 6);
        });
        return;
      }

      ctx.fillStyle = 'rgba(237,229,211,0.78)';
      ctx.fillText(r.label, 6, cy - 1);
      ctx.fillStyle = 'rgba(237,229,211,0.3)';
      ctx.fillText(r.note, 6, cy + 11);

      const vx = w - padR + 10;
      vals.forEach((v, k) => {
        const by = cy - (vals.length === 2 ? 8 : 3) + k * 10;
        const bw = Math.min(iw, Math.max(2, X(v.sec) - padL));
        ctx.fillStyle = v.color;
        ctx.globalAlpha = 0.9;
        ctx.fillRect(padL, by, bw, 7);
        ctx.globalAlpha = 1;
        ctx.fillStyle = v.color;
        ctx.fillRect(vx, by + 1, 5, 5);
        ctx.fillStyle = 'rgba(237,229,211,0.82)';
        ctx.fillText(fmtDuration(v.sec), vx + 9, by + 7);
      });
    });

    if (!st.done) {
      ctx.fillStyle = 'rgba(13,11,10,0.62)';
      ctx.fillRect(padL, padT, iw, ih);
      ctx.fillStyle = 'rgba(237,229,211,0.8)';
      ctx.font = C.mono;
      const tip = narrow ? '先按下面「测一测」' : '先按下方「测一测这台机器」→ 用本机实测的 GFLOPS 做外推';
      ctx.fillText(tip, padL + 16, padT + ih / 2);
    }
  };

  const pnl = panel(q('chart'), draw);

  const bench = () => {
    q('status').textContent = '测量中…';
    q('dot').classList.add('is-live');
    requestAnimationFrame(() => {
      const n = 192;
      const A = new Float64Array(n * n);
      const B = new Float64Array(n * n);
      const Cm = new Float64Array(n * n);
      for (let i = 0; i < n * n; i++) { A[i] = Math.random(); B[i] = Math.random(); }
      const mul = () => {
        Cm.fill(0);
        for (let i = 0; i < n; i++) {
          for (let k = 0; k < n; k++) {
            const a = A[i * n + k];
            const bo = k * n, co = i * n;
            for (let j = 0; j < n; j++) Cm[co + j] += a * B[bo + j];
          }
        }
      };
      mul(); mul(); // 预热，等引擎优化
      const t0 = performance.now();
      let runs = 0;
      while (performance.now() - t0 < 500) { mul(); runs++; }
      const sec = (performance.now() - t0) / 1000;
      st.gflops = (runs * 2 * n * n * n) / sec / 1e9;
      st.done = true;

      o('gflops').textContent = st.gflops.toFixed(2) + ' GFLOPS';
      o('perop').textContent = (2 / st.gflops).toFixed(2) + ' ns'; // 一次乘加 = 2 次浮点运算
      o('runs').textContent = runs + ' 次 192³ 矩阵乘';
      q('status').textContent = '已测量 · 外推完成';
      q('dot').classList.remove('is-live');

      const box = q('table');
      box.innerHTML = '<div class="readout__row" style="color:var(--panel-dim)"><span>任务</span><span>你的 JS</span><span>BLAS 估算</span></div>' +
        scenarios().map((r) => {
          let js, blas;
          if (r.measured) {
            js = fmtDuration(r.measured);
            blas = fmtDuration(r.measured / 3);
          } else if (r.bandwidth) {
            js = fmtDuration(r.bandwidth / 40e9);
            blas = '同样';
          } else {
            const s = r.flops / (st.gflops * 1e9);
            js = fmtDuration(s);
            blas = fmtDuration(s / 30);
          }
          return '<div class="readout__row"><span>' + r.label + ' <span style="color:var(--panel-dim)">· ' + r.note + '</span></span><span>' + js + '</span><span style="color:var(--panel-dim)">' + blas + '</span></div>';
        }).join('');

      pnl.redraw();
    });
  };

  q('bench').addEventListener('click', bench);
  return () => pnl.stop();
}
