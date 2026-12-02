/* ============================================================================
 * labkit.js —— 所有实验共用的小工具：画布、格式化、折线图
 * ========================================================================== */

export const C = {
  paper: '#ede5d3',
  dim: '#9a9081',
  faint: 'rgba(237,229,211,0.16)',
  grid: 'rgba(237,229,211,0.10)',
  red: '#c9503a',
  redSoft: 'rgba(201,80,58,0.16)',
  teal: '#3f8f86',
  tealSoft: 'rgba(63,143,134,0.16)',
  amber: '#d8a23f',
  amberSoft: 'rgba(216,162,63,0.22)',
  bg: '#0d0b0a',
  mono: '10px "JetBrains Mono", Consolas, monospace',
  monoS: '9px "JetBrains Mono", Consolas, monospace',
  serif: '13px "Songti SC", "SimSun", serif',
};

/** 让 canvas 适配 DPR，返回绘图上下文与逻辑尺寸 */
export function fit(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.round(rect.width), h = Math.round(rect.height);
  if (!w || !h) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** 绑定"尺寸变化就重画"，并在下一帧先画一次 */
export function panel(canvas, draw) {
  let raf = 0;
  const run = () => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => {
      const s = fit(canvas);
      if (s) draw(s.ctx, s.w, s.h);
    });
  };
  const ro = new ResizeObserver(run);
  ro.observe(canvas);
  run();
  return {
    redraw: run,
    now() { const s = fit(canvas); if (s) draw(s.ctx, s.w, s.h); },
    stop() { ro.disconnect(); cancelAnimationFrame(raf); },
  };
}

/** 数字 → 中文数量级。175000000000 → 1750 亿 */
export function fmtCount(n) {
  if (!isFinite(n)) return '–';
  if (n >= 1e12) return (n / 1e12).toFixed(2) + ' 万亿';
  if (n >= 1e8) return (n / 1e8).toFixed(n / 1e8 >= 100 ? 0 : 2) + ' 亿';
  if (n >= 1e4) return (n / 1e4).toFixed(n / 1e4 >= 100 ? 0 : 1) + ' 万';
  return Math.round(n).toLocaleString('en-US');
}

export function fmtBytes(b) {
  if (b >= 1e15) return (b / 1e15).toFixed(2) + ' PB';
  if (b >= 1e12) return (b / 1e12).toFixed(2) + ' TB';
  if (b >= 1e9) return (b / 1e9).toFixed(1) + ' GB';
  if (b >= 1e6) return (b / 1e6).toFixed(1) + ' MB';
  return (b / 1e3).toFixed(1) + ' KB';
}

export function fmtFlops(f) {
  if (f >= 1e24) return (f / 1e24).toFixed(2) + ' YFLOPs';
  if (f >= 1e21) return (f / 1e21).toFixed(2) + ' ZFLOPs';
  if (f >= 1e18) return (f / 1e18).toFixed(1) + ' EFLOPs';
  return (f / 1e15).toFixed(1) + ' PFLOPs';
}

export function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

/** 简单折线图：自动 y 轴范围，带网格与当前值 */
export function lineChart(ctx, w, h, data, opts = {}) {
  const { color = C.amber, fill = false, yMin: forceMin, yLabel = '' } = opts;
  const padL = 34, padR = 8, padT = 12, padB = 16;
  const iw = w - padL - padR, ih = h - padT - padB;
  if (iw <= 0 || ih <= 0) return;

  ctx.save();
  let yMin = forceMin !== undefined ? forceMin : Infinity;
  let yMax = -Infinity;
  for (const v of data) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
  if (!isFinite(yMin) || !isFinite(yMax)) { yMin = 0; yMax = 1; }
  if (yMax - yMin < 1e-6) yMax = yMin + 1e-3;
  const span = yMax - yMin;
  const X = (i) => padL + (data.length <= 1 ? 0 : (i / (data.length - 1)) * iw);
  const Y = (v) => padT + ih - ((v - yMin) / span) * ih;

  // 网格
  ctx.strokeStyle = C.grid;
  ctx.lineWidth = 1;
  ctx.font = C.monoS;
  ctx.fillStyle = 'rgba(237,229,211,0.35)';
  for (let g = 0; g <= 3; g++) {
    const v = yMin + (span * g) / 3;
    const y = Y(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(v < 1 ? 3 : 1), 4, y + 3);
  }
  ctx.fillStyle = 'rgba(237,229,211,0.28)';
  ctx.fillText(yLabel, padL + 2, h - 4);

  if (data.length > 1) {
    if (fill) {
      const grad = ctx.createLinearGradient(0, padT, 0, padT + ih);
      grad.addColorStop(0, 'rgba(216,162,63,0.28)');
      grad.addColorStop(1, 'rgba(216,162,63,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(X(0), padT + ih);
      for (let i = 0; i < data.length; i++) ctx.lineTo(X(i), Y(data[i]));
      ctx.lineTo(X(data.length - 1), padT + ih);
      ctx.closePath(); ctx.fill();
    }
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    for (let i = 0; i < data.length; i++) {
      const x = X(i), y = Y(data[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // 当前点
    const lx = X(data.length - 1), ly = Y(data[data.length - 1]);
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(lx, ly, 2.6, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}

/** 画一个带标题的小标签 */
export function tag(ctx, text, x, y, color = C.dim) {
  ctx.save();
  ctx.font = C.monoS;
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
  ctx.restore();
}

/** DOM 小工具 */
export function el(tagName, cls, html) {
  const n = document.createElement(tagName);
  if (cls) n.className = cls;
  if (html != null) n.innerHTML = html;
  return n;
}
