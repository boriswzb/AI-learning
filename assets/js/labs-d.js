/* ============================================================================
 * 实验 08–13（第二篇）
 *   attn      注意力：谁在看谁
 *   sample    语言模型：温度、top-k 与采样
 *   diffusion 2D 扩散：从噪声里采样出两个月亮
 *   match     多模态：图文相似度矩阵
 *   pipeline  训练流水线：五个阶段的 token 量级
 *   agent     Agent 循环：模型、工具、harness
 * 全部纯前端、CPU 上毫秒级。
 * ========================================================================== */

import { MLP, mulberry32 } from './nn.js';
import { twoMoons } from './data.js';
import { C, panel, clamp } from './labkit.js';

/* ---------------------------------------------------------------------------
 * 08 · 注意力：每个词去看别的词
 * 为了看清"词与词"的关系，这里把每个词自己那一份权重去掉；
 * 真实的注意力会保留自己（通常是权重最大的一项）。
 * ------------------------------------------------------------------------- */
const WORDS = [
  { w: '猫', x: 0.72, y: 0.82 },
  { w: '狗', x: 0.92, y: 0.44 },
  { w: '鱼', x: 0.28, y: 0.52 },
  { w: '跑', x: 0.58, y: -0.28 },
  { w: '吃', x: -0.05, y: -0.62 },
  { w: '沙发', x: -0.78, y: 0.18 },
  { w: '我', x: -0.55, y: -0.92 },
  { w: '很', x: 0.05, y: 0.08 },
];

export function attention(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { from: 0, causal: false, weights: [], out: { x: 0, y: 0 } };

  const compute = () => {
    const a = WORDS[st.from];
    const scores = WORDS.map((b, j) => {
      if (j === st.from) return -Infinity;                 // 去掉"看自己"
      if (st.causal && j > st.from) return -Infinity;      // 因果遮罩：只能看左边
      return (a.x * b.x + a.y * b.y) / Math.SQRT2;
    });
    const mx = Math.max(...scores);
    const ex = scores.map((s) => (isFinite(s) ? Math.exp(s - mx) : 0));
    const sum = ex.reduce((p, c) => p + c, 0) || 1;
    st.weights = ex.map((e) => e / sum);
    st.out = { x: 0, y: 0 };
    WORDS.forEach((b, j) => {
      st.out.x += st.weights[j] * b.x;
      st.out.y += st.weights[j] * b.y;
    });
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 34;
    const size = Math.min(w, h) - pad * 2;
    const ox = (w - size) / 2, oy = (h - size) / 2;
    const X = (v) => ox + pad / 2 + ((v + 1.1) / 2.2) * size;
    const Y = (v) => oy + size + pad / 2 - ((v + 1.1) / 2.2) * size;

    // 坐标网格
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let g = -1; g <= 1; g += 0.5) {
      ctx.beginPath(); ctx.moveTo(X(g), Y(-1.1)); ctx.lineTo(X(g), Y(1.1)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(-1.1), Y(g)); ctx.lineTo(X(1.1), Y(g)); ctx.stroke();
    }

    // 从查询词连向每个词的注意力线
    WORDS.forEach((b, j) => {
      const wt = st.weights[j] || 0;
      if (wt < 0.005) return;
      ctx.strokeStyle = 'rgba(216,162,63,' + (0.08 + wt * 0.55) + ')';
      ctx.lineWidth = 0.6 + wt * 9;
      ctx.beginPath();
      ctx.moveTo(X(WORDS[st.from].x), Y(WORDS[st.from].y));
      ctx.lineTo(X(b.x), Y(b.y));
      ctx.stroke();
    });

    // 加权平均得到的"新向量"
    ctx.beginPath();
    ctx.moveTo(X(WORDS[st.from].x), Y(WORDS[st.from].y));
    ctx.lineTo(X(st.out.x), Y(st.out.y));
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(237,229,211,0.55)';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(X(st.out.x), Y(st.out.y), 6, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(237,229,211,0.92)';
    ctx.fill();
    ctx.fillStyle = 'rgba(237,229,211,0.85)';
    ctx.font = C.monoS;
    ctx.fillText('注意力输出', X(st.out.x) + 9, Y(st.out.y) - 5);

    // 词向量
    WORDS.forEach((b, j) => {
      const isQ = j === st.from;
      const wt = st.weights[j] || 0;
      ctx.beginPath();
      ctx.arc(X(b.x), Y(b.y), isQ ? 7 : 4 + wt * 8, 0, Math.PI * 2);
      ctx.fillStyle = isQ ? C.red : 'rgba(63,143,134,' + (0.35 + wt * 0.65) + ')';
      ctx.fill();
      if (isQ) {
        ctx.strokeStyle = 'rgba(237,229,211,0.5)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(X(b.x), Y(b.y), 11, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.fillStyle = isQ ? C.paper : 'rgba(237,229,211,0.72)';
      ctx.font = C.monoS;
      ctx.fillText(b.w, X(b.x) + 10, Y(b.y) + 3);
    });

    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.font = C.monoS;
    ctx.fillText('人造的 2 维词向量空间 · 越近 = 越相关', 8, h - 8);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    compute();
    const top = WORDS.map((b, j) => ({ w: b.w, p: st.weights[j] || 0 }))
      .sort((a, b) => b.p - a.p).slice(0, 2);
    o('top').textContent = top.map((t) => t.w + ' ' + (t.p * 100).toFixed(0) + '%').join(' · ');
    o('vec').textContent = '(' + st.out.x.toFixed(2) + ', ' + st.out.y.toFixed(2) + ')';
    q('status').textContent = '查询：' + WORDS[st.from].w + (st.causal ? ' · 因果遮罩' : '');
    pnl.redraw();
  };

  const chips = root.querySelector('[data-el="chips"]');
  chips.innerHTML = WORDS.map((b, i) => '<button class="seg-btn' + (i === 0 ? ' is-on' : '') + '" data-i="' + i + '">' + b.w + '</button>').join('');
  chips.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    chips.querySelectorAll('button').forEach((b) => b.classList.remove('is-on'));
    btn.classList.add('is-on');
    st.from = +btn.dataset.i;
    sync();
  });

  q('causal').addEventListener('click', () => {
    st.causal = !st.causal;
    q('causal').classList.toggle('is-on', st.causal);
    q('causal').textContent = '因果遮罩：' + (st.causal ? '开' : '关');
    sync();
  });

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 09 · 语言模型：温度、top-k 与采样
 * 这里的概率分布是教学构造的（"床前明月"之后），不是真实模型的输出。
 * ------------------------------------------------------------------------- */
const NEXT = [
  { t: '光', p: 0.34 }, { t: '夜', p: 0.14 }, { t: '松', p: 0.11 },
  { t: '照', p: 0.09 }, { t: '色', p: 0.08 }, { t: '下', p: 0.07 },
  { t: '来', p: 0.06 }, { t: '里', p: 0.05 }, { t: '前', p: 0.03 }, { t: '明', p: 0.03 },
];

export function sampling(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { temp: 1, topk: 10, probs: [], picked: [], hist: new Array(NEXT.length).fill(0), last: '—' };
  const rnd = mulberry32(2024);

  const shape = () => {
    const T = st.temp;
    let ps = NEXT.map((d) => Math.pow(d.p, 1 / T));
    const order = ps.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, st.topk).map((x) => x[1]);
    const keep = new Set(order);
    ps = ps.map((p, i) => (keep.has(i) ? p : 0));
    const s = ps.reduce((a, b) => a + b, 0) || 1;
    st.probs = ps.map((p) => p / s);
  };

  const pick = () => {
    let r = rnd();
    for (let i = 0; i < st.probs.length; i++) {
      r -= st.probs[i];
      if (r <= 0) return i;
    }
    return st.probs.length - 1;
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const padL = 30, padR = 12, padT = 18;
    const chartH = h * 0.58;
    const ih = chartH - padT - 14;
    const iw = w - padL - padR;
    const bw = iw / NEXT.length;
    const mx = Math.max(...st.probs, 0.01);

    ctx.font = C.monoS;
    NEXT.forEach((d, i) => {
      const p = st.probs[i];
      const bh = (p / mx) * ih;
      const x = padL + i * bw + bw * 0.16;
      const y = padT + ih - bh;
      const hit = st.picked.includes(i);
      ctx.fillStyle = p === 0 ? 'rgba(237,229,211,0.12)'
        : hit ? C.red : 'rgba(216,162,63,0.75)';
      ctx.fillRect(x, y, bw * 0.68, Math.max(bh, p > 0 ? 1.5 : 1));
      ctx.fillStyle = 'rgba(237,229,211,0.4)';
      ctx.fillText((p * 100).toFixed(0), x, y - 3);
      ctx.fillStyle = 'rgba(237,229,211,0.8)';
      ctx.font = '13px "Songti SC", "SimSun", serif';
      ctx.fillText(d.t, x + bw * 0.2, padT + ih + 15);
      ctx.font = C.monoS;
    });

    // 采样直方图
    const hy = chartH + 22;
    const hh = h - hy - 16;
    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.fillText('最近 200 次采样落在哪', padL, hy - 6);
    const total = st.hist.reduce((a, b) => a + b, 0);
    if (!total) {
      ctx.fillStyle = 'rgba(237,229,211,0.22)';
      ctx.fillText('点「采样 200 次」之后，这里会出现直方图', padL + 4, hy + hh / 2);
    }
    const hmax = Math.max(1, ...st.hist);
    NEXT.forEach((d, i) => {
      const bh = total ? (st.hist[i] / hmax) * (hh - 6) : 0;
      if (bh > 0) {
        ctx.fillStyle = 'rgba(63,143,134,0.75)';
        ctx.fillRect(padL + i * bw + bw * 0.16, hy + hh - bh, bw * 0.68, bh);
      }
    });
    ctx.strokeStyle = 'rgba(237,229,211,0.14)';
    ctx.beginPath(); ctx.moveTo(padL, hy + hh); ctx.lineTo(padL + iw, hy + hh); ctx.stroke();
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    shape();
    o('tv').textContent = st.temp.toFixed(2);
    o('kv').textContent = st.topk;
    o('last').textContent = st.last;
    if (!st.picked.length) o('conf').textContent = '—';
    pnl.redraw();
  };

  const one = () => {
    st.picked = [pick()];
    st.last = NEXT[st.picked[0]].t;
    o('conf').textContent = (st.probs[st.picked[0]] * 100).toFixed(1) + '%';
    sync();
  };

  const many = () => {
    st.hist.fill(0);
    for (let i = 0; i < 200; i++) st.hist[pick()]++;
    st.picked = [];
    o('conf').textContent = '—';
    sync();
  };

  q('temp').addEventListener('input', () => { st.temp = +q('temp').value; st.picked = []; sync(); });
  q('topk').addEventListener('input', () => { st.topk = +q('topk').value; st.picked = []; st.hist.fill(0); sync(); });
  q('one').addEventListener('click', one);
  q('many').addEventListener('click', many);

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 10 · 2D 扩散：用真实的 score 做反向采样
 * 正向过程：x_t = √ᾱ·x0 + √(1-ᾱ)·ε
 * 反向：每一步先估计 x̂0 = E[x0 | x_t]（对 200 个数据点求责任值），再重新加噪
 * 这不是训练好的网络，而是"如果模型完美"，它会在每一步输出什么。
 * ------------------------------------------------------------------------- */
export function diffusion(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const N = 220, S = 40;
  const { X } = twoMoons(160);
  const DATA = X.map(([x, y]) => [x * 0.95, y * 0.95]);
  const abar = (t) => Math.pow(Math.cos(((t + 0.008) / 1.008) * Math.PI / 2), 2);

  const rnd = mulberry32(7);
  const noise = () => {
    let u = 0, v = 0;
    while (u === 0) u = rnd();
    while (v === 0) v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  const st = { t: 0, running: false, raf: 0, step: 0, pts: [], eps: [] };

  const resetForward = () => {
    st.pts = Array.from({ length: N }, () => [0, 0]);
    st.eps = Array.from({ length: N }, () => [noise(), noise()]);
    st.t = 0; st.step = 0;
  };

  const forwardAt = (t) => {
    const a = abar(t);
    for (let i = 0; i < N; i++) {
      const d = DATA[i % DATA.length];
      st.pts[i][0] = Math.sqrt(a) * d[0] + Math.sqrt(1 - a) * st.eps[i][0];
      st.pts[i][1] = Math.sqrt(a) * d[1] + Math.sqrt(1 - a) * st.eps[i][1];
    }
  };

  // 一步反向：用 KDE 后验估计 x̂0，再按下一档噪声重新加噪
  const reverseOnce = () => {
    const t = 1 - st.step / S;
    const tn = 1 - (st.step + 1) / S;
    const a = abar(t), an = abar(tn);
    const varT = Math.max(1 - a, 1e-4);
    const sx = Math.sqrt(an), sn = Math.sqrt(1 - an);
    for (let i = 0; i < N; i++) {
      let wsum = 0, mx = 0, my = 0, best = 1e9, bx = 0, by = 0;
      for (let j = 0; j < DATA.length; j++) {
        const mxj = Math.sqrt(a) * DATA[j][0], myj = Math.sqrt(a) * DATA[j][1];
        const dx = st.pts[i][0] - mxj, dy = st.pts[i][1] - myj;
        const d2 = dx * dx + dy * dy;
        const w = Math.exp(-d2 / (2 * varT));
        wsum += w; mx += w * mxj; my += w * myj;
        if (d2 < best) { best = d2; bx = mxj; by = myj; }
      }
      let x0x, x0y;
      if (wsum < 1e-12) { x0x = bx; x0y = by; } else { x0x = mx / wsum; x0y = my / wsum; }
      st.pts[i][0] = sx * x0x + sn * noise();
      st.pts[i][1] = sx * x0y + sn * noise();
    }
    st.step++;
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const pad = 26;
    const size = Math.min(w, h) - pad * 2;
    const ox = (w - size) / 2, oy = (h - size) / 2;
    const X0 = (v) => ox + pad / 2 + ((v + 1.2) / 2.4) * size;
    const Y0 = (v) => oy + size + pad / 2 - ((v + 1.2) / 2.4) * size;

    // 原始数据当背景参照
    for (const d of DATA) {
      ctx.beginPath();
      ctx.arc(X0(d[0]), Y0(d[1]), 1.6, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(237,229,211,0.16)';
      ctx.fill();
    }
    // 当前样本
    for (const p of st.pts) {
      ctx.beginPath();
      ctx.arc(X0(p[0]), Y0(p[1]), 2.6, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(216,162,63,0.85)';
      ctx.fill();
    }

    ctx.fillStyle = 'rgba(237,229,211,0.45)';
    ctx.font = C.monoS;
    ctx.fillText('t = ' + st.t.toFixed(2) + ' · ᾱ = ' + abar(st.t).toFixed(3), 8, 14);
    ctx.fillStyle = 'rgba(237,229,211,0.28)';
    ctx.fillText('灰点 = 真实数据 · 金点 = 当前样本', 8, h - 8);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    q('t').value = st.t * 1000;
    o('tv').textContent = st.t.toFixed(2);
    o('step').textContent = st.step + ' / ' + S;
    q('status').textContent = st.running ? '反向采样中…' : (st.step ? '已采样 ' + st.step + '/' + S : '未开始');
    pnl.redraw();
  };

  const anim = () => {
    if (!st.running) return;
    for (let k = 0; k < 2 && st.step < S; k++) reverseOnce();
    st.t = 1 - st.step / S;
    sync();
    if (st.step >= S) {
      st.running = false;
      q('dot').classList.remove('is-live');
      q('run').textContent = '再来一次';
      q('status').textContent = '采样完成：噪声变成了两个月亮';
      return;
    }
    st.raf = requestAnimationFrame(anim);
  };

  const start = () => {
    resetForward();
    // 从纯噪声出发
    for (let i = 0; i < N; i++) st.pts[i] = [noise() * 1.2, noise() * 1.2];
    st.step = 0; st.t = 1;
    st.running = true;
    q('dot').classList.add('is-live');
    q('run').textContent = '暂停';
    sync();
    st.raf = requestAnimationFrame(anim);
  };

  q('t').addEventListener('input', () => {
    cancelAnimationFrame(st.raf);
    st.running = false;
    q('dot').classList.remove('is-live');
    q('run').textContent = '开始反向采样';
    st.t = +q('t').value / 1000;
    forwardAt(st.t);
    st.step = 0;
    o('conf') && (o('conf').textContent = '—');
    sync();
  });
  q('run').addEventListener('click', () => {
    if (st.running) { st.running = false; cancelAnimationFrame(st.raf); q('run').textContent = '继续'; q('dot').classList.remove('is-live'); return; }
    if (st.step >= S || st.step === 0) start();
    else { st.running = true; q('run').textContent = '暂停'; q('dot').classList.add('is-live'); st.raf = requestAnimationFrame(anim); }
  });
  q('reset').addEventListener('click', () => {
    cancelAnimationFrame(st.raf);
    st.running = false;
    q('dot').classList.remove('is-live');
    q('run').textContent = '开始反向采样';
    resetForward(); forwardAt(0);
    sync();
  });

  resetForward(); forwardAt(0);
  sync();
  return () => { cancelAnimationFrame(st.raf); pnl.stop(); };
}

/* ---------------------------------------------------------------------------
 * 11 · 多模态：图文相似度矩阵
 * 特征是人手写的（颜色 3 维 + 形状 3 维），真实的 CLIP 是从 4 亿对图文里学的。
 * ------------------------------------------------------------------------- */
const IMGS = [
  { color: 'r', shape: 'o' }, { color: 't', shape: 's' }, { color: 'y', shape: 't' },
  { color: 't', shape: 'o' }, { color: 'y', shape: 's' }, { color: 'r', shape: 't' },
];
const CAPS = [
  { t: '红色的圆', color: 'r', shape: 'o' },
  { t: '青色的方块', color: 't', shape: 's' },
  { t: '黄色的三角', color: 'y', shape: 't' },
  { t: '青色的圆', color: 't', shape: 'o' },
];
const COL = { r: '#c9503a', t: '#3f8f86', y: '#d8a23f' };

const vec = (o) => [
  o.color === 'r' ? 1 : 0, o.color === 't' ? 1 : 0, o.color === 'y' ? 1 : 0,
  o.shape === 'o' ? 1 : 0, o.shape === 's' ? 1 : 0, o.shape === 't' ? 1 : 0,
];
const cos = (a, b) => {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / (Math.sqrt(na) * Math.sqrt(nb) || 1);
};

export function matching(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');

  const st = { cap: 0, sim: [] };
  const compute = () => {
    st.sim = IMGS.map((img) => CAPS.map((c) => cos(vec(img), vec(c))));
  };

  const icon = (ctx, x, y, r, img) => {
    ctx.fillStyle = COL[img.color];
    ctx.beginPath();
    if (img.shape === 'o') ctx.arc(x, y, r, 0, Math.PI * 2);
    else if (img.shape === 's') ctx.rect(x - r, y - r, r * 2, r * 2);
    else { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r); ctx.lineTo(x - r, y + r); ctx.closePath(); }
    ctx.fill();
  };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const leftW = 66, topH = 40, pad = 12;
    const cw = (w - leftW - pad) / CAPS.length;
    const ch = (h - topH - pad) / IMGS.length;

    ctx.font = C.monoS;
    CAPS.forEach((c, j) => {
      const x = leftW + j * cw;
      const on = j === st.cap;
      if (on) {
        ctx.fillStyle = 'rgba(216,162,63,0.12)';
        ctx.fillRect(x, 0, cw, h);
      }
      ctx.fillStyle = on ? C.amber : 'rgba(237,229,211,0.55)';
      ctx.fillText(c.t, x + 4, 16);
      ctx.fillStyle = 'rgba(237,229,211,0.25)';
      ctx.fillText('文本 ' + (j + 1), x + 4, 29);
    });

    IMGS.forEach((img, i) => {
      const cy = topH + i * ch + ch / 2;
      icon(ctx, leftW / 2, cy, Math.min(ch * 0.28, 13), img);
      for (let j = 0; j < CAPS.length; j++) {
        const s = st.sim[i][j];
        const x = leftW + j * cw + 2, y = topH + i * ch + 2;
        const t = Math.max(0, Math.min(1, s));
        ctx.fillStyle = 'rgba(' + Math.round(30 + t * 180) + ',' + Math.round(28 + t * 130) + ',' + Math.round(26 + t * 40) + ',' + (0.25 + t * 0.55) + ')';
        ctx.fillRect(x, y, cw - 4, ch - 4);
        ctx.fillStyle = s > 0.9 ? '#1a1611' : 'rgba(237,229,211,0.7)';
        ctx.fillText(s.toFixed(2), x + 6, y + ch / 2 + 3);
        if (j === st.cap && s === Math.max(...st.sim[i])) {
          ctx.strokeStyle = C.amber;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x, y, cw - 4, ch - 4);
        }
      }
    });
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    const col = IMGS.map((img, i) => ({ i, s: st.sim[i][st.cap] })).sort((a, b) => b.s - a.s);
    o('best').textContent = '图 ' + (col[0].i + 1) + '（' + col[0].s.toFixed(2) + '）';
    o('bad').textContent = '图 ' + (col[5].i + 1) + '（' + col[5].s.toFixed(2) + '）';
    o('cap').textContent = CAPS[st.cap].t;
    pnl.redraw();
  };

  const chips = root.querySelector('[data-el="chips"]');
  chips.innerHTML = CAPS.map((c, j) => '<button class="seg-btn' + (j === 0 ? ' is-on' : '') + '" data-i="' + j + '">' + c.t + '</button>').join('');
  chips.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    chips.querySelectorAll('button').forEach((x) => x.classList.remove('is-on'));
    b.classList.add('is-on');
    st.cap = +b.dataset.i;
    sync();
  });

  compute();
  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 08a · 完整架构：从文本到下一个 token 的九步
 * ------------------------------------------------------------------------- */
const FLOW = [
  {
    t: '① 输入文本', s: '"床前明月"',
    d: '模型不认识汉字。它看到的永远是一串数字，所以第一步必须先把文本切成 token。',
  },
  {
    t: '② Tokenizer', s: 'BPE → [23, 881, 442, 9]',
    d: 'BPE 把高频的字符组合合并成一个 token。一个 token 大约 0.75 个英文词、1–2 个汉字。词表大小通常在 3 万到 15 万之间。',
  },
  {
    t: '③ Embedding 查表', s: 'V × d 的矩阵，取对应行',
    d: '每个 token id 查一行 d 维向量。这张表本身也是参数（V·d 个），训练时一起更新。此时向量里还没有"位置"信息。',
  },
  {
    t: '④ Transformer 块 × L', s: 'LN → 注意力（+RoPE/因果遮罩/KV cache）→ ⊕ → LN → FFN（d→4d→d 或 MoE）→ ⊕',
    d: '模型的主体。注意力负责 token 之间的通信（q·k 相似度 → 加权混合 v），FFN 负责每个 token 自己的加工。两条残差让梯度能穿过几十层。RoPE 在这里把位置"转"进 q/k；KV cache 把已经算过的 K/V 存下来，生成下一个 token 时只算新的。',
  },
  {
    t: '⑤ 最终 LayerNorm', s: 'RMSNorm',
    d: '把最后一层的输出重新标准化。少了它，输出头收到的数值尺度会随训练漂移。',
  },
  {
    t: '⑥ LM Head', s: 'd × V 的线性层',
    d: '把 d 维隐向量映射成词表上的 V 个分数（logits）。很多模型让它和 embedding 共享权重（tied），省掉 V·d 个参数。',
  },
  {
    t: '⑦ Softmax', s: 'logits → 概率',
    d: '归一化成概率分布。温度在这里（或采样时）起作用：除以 T 再 softmax，T 越小分布越尖。',
  },
  {
    t: '⑧ 采样', s: 'top-k / top-p / 贪心',
    d: '按概率抽一个 token，而不是永远取最大——这是"同一个问题每次回答不同"的原因，也是"创造力"的来源。',
  },
  {
    t: '⑨ 输出并回环', s: '"光" 拼回输入 → 回到 ①',
    d: '把新 token 接到序列末尾，整条流水线再跑一遍。这就是自回归生成：每多一个字，就要多一次完整的前向。',
  },
];

export function fullArch(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { sel: 3, rects: [] };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    ctx.font = C.monoS;

    const weights = [1, 1, 1, 3.2, 0.9, 1, 0.9, 0.9, 1];
    const gapW = 0.45;
    const totalW = weights.reduce((a, b) => a + b, 0) + gapW * (FLOW.length - 1);
    const avail = h - 24;
    const unit = avail / totalW;

    const bx = 18;
    const bw = w - 92;
    let y = 12;
    st.rects = [];

    FLOW.forEach((stg, i) => {
      const bh = weights[i] * unit;
      const on = i === st.sel;
      ctx.globalAlpha = on ? 1 : 0.45;

      // 盒子
      const isBlock = i === 3;
      ctx.fillStyle = isBlock ? 'rgba(216,162,63,0.10)' : 'rgba(255,255,255,0.025)';
      ctx.fillRect(bx, y, bw, bh);
      ctx.strokeStyle = on ? C.amber : 'rgba(237,229,211,0.22)';
      ctx.lineWidth = on ? 1.6 : 1;
      ctx.strokeRect(bx, y, bw, bh);

      // 标题 + 说明
      const pad = 9;
      const fs = bh > 60 ? 11 : 10;
      ctx.fillStyle = on ? C.amber : C.paper;
      ctx.font = fs + 'px "JetBrains Mono", Consolas, monospace';
      ctx.fillText(stg.t, bx + pad, y + 15);
      ctx.fillStyle = 'rgba(237,229,211,0.5)';
      ctx.font = '9px "JetBrains Mono", Consolas, monospace';
      if (isBlock) {
        ctx.fillText('LN → 注意力（q·k → softmax → 加权混合 v）→ ⊕ → LN → FFN → ⊕', bx + pad, y + 32);
        ctx.fillText('RoPE 注入位置 · 因果遮罩挡住未来 · KV cache 缓存历史', bx + pad, y + 46);
        ctx.fillStyle = 'rgba(237,229,211,0.3)';
        ctx.fillText('× L 层（L 通常是 32 – 96）', bx + pad, y + bh - 8);
      } else {
        const s = stg.s;
        ctx.fillText(s.length > 46 ? s.slice(0, 45) + '…' : s, bx + pad, y + 31);
      }

      // 箭头
      if (i < FLOW.length - 1) {
        const ax = bx + bw / 2;
        ctx.strokeStyle = 'rgba(237,229,211,0.3)';
        ctx.beginPath(); ctx.moveTo(ax, y + bh); ctx.lineTo(ax, y + bh + gapW * unit - 3); ctx.stroke();
        ctx.beginPath();
        const ay = y + bh + gapW * unit - 2;
        ctx.moveTo(ax, ay); ctx.lineTo(ax - 3, ay - 4); ctx.lineTo(ax + 3, ay - 4);
        ctx.closePath(); ctx.fillStyle = 'rgba(237,229,211,0.3)'; ctx.fill();
      }

      st.rects.push({ i, y0: y, y1: y + bh });
      y += bh + gapW * unit;
      ctx.globalAlpha = 1;
    });

    // 回环箭头
    const top = st.rects[0], bot = st.rects[st.rects.length - 1];
    const lx = w - 34;
    ctx.strokeStyle = 'rgba(63,143,134,0.8)';
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(bx + bw, (bot.y0 + bot.y1) / 2);
    ctx.lineTo(lx, (bot.y0 + bot.y1) / 2);
    ctx.lineTo(lx, (top.y0 + top.y1) / 2);
    ctx.lineTo(bx + bw + 2, (top.y0 + top.y1) / 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(bx + bw, (top.y0 + top.y1) / 2);
    ctx.lineTo(bx + bw + 7, (top.y0 + top.y1) / 2 - 4);
    ctx.lineTo(bx + bw + 7, (top.y0 + top.y1) / 2 + 4);
    ctx.closePath();
    ctx.fillStyle = 'rgba(63,143,134,0.8)';
    ctx.fill();

    ctx.save();
    ctx.translate(lx - 14, (top.y0 + bot.y1) / 2);
    ctx.rotate(Math.PI / 2);
    ctx.fillStyle = 'rgba(63,143,134,0.75)';
    ctx.font = '9px "JetBrains Mono", Consolas, monospace';
    ctx.fillText('自回归回环', 0, 0);
    ctx.restore();
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    const s = FLOW[st.sel];
    o('title').textContent = s.t;
    o('detail').textContent = s.d;
    q('status').textContent = s.t + ' · ' + (st.sel + 1) + '/' + FLOW.length;
    pnl.redraw();
  };

  cv.addEventListener('click', (e) => {
    const r = cv.getBoundingClientRect();
    const y = e.clientY - r.top; // ctx 已按 dpr 缩放，画布坐标就是 CSS 坐标
    const hit = st.rects.find((b) => y >= b.y0 && y <= b.y1);
    if (hit) { st.sel = hit.i; sync(); }
  });

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 08b · 架构剖面：一个 Transformer 块里到底有什么
 * ------------------------------------------------------------------------- */
const MODELS = [
  {
    id: 'gpt3', name: 'GPT-3 175B', layers: 96, d: 12288, attn: 'MHA 96 头', attnNote: '每头独立的 K/V',
    ffn: 'dense 4d', ffnNote: '49152 维', norm: 'LayerNorm', pos: '学习式绝对位置',
    vocab: '50,257', params: '1750 亿', active: '1750 亿',
    note: '2020 年的原型：纯 dense、MHA、绝对位置。今天看它已经算"古典"了，但每一个现代变体都是在它的骨架上换零件。',
  },
  {
    id: 'llama3', name: 'Llama-3 70B', layers: 80, d: 8192, attn: 'GQA 64/8', attnNote: '8 组 K/V 共享',
    ffn: 'SwiGLU', ffnNote: '28672 维（3.5d）', norm: 'RMSNorm', pos: 'RoPE 旋转位置',
    vocab: '128,256', params: '706 亿', active: '706 亿',
    note: '开源 dense 的代表。GQA 把 KV cache 压到 1/8，SwiGLU + RoPE + RMSNorm 是现在的"标配三件套"。',
  },
  {
    id: 'dsv3', name: 'DeepSeek-V3', layers: 61, d: 7168, attn: 'MLA 128 头', attnNote: 'KV 压成 512 维潜向量',
    ffn: 'MoE 256+1', ffnNote: '每 token 激活 8 个专家', norm: 'RMSNorm', pos: 'RoPE',
    vocab: '129,280', params: '6710 亿', active: '370 亿',
    note: 'MoE + MLA 的组合：总参数 671B，每个 token 只激活 37B；MLA 把 KV 压成低秩潜向量，长上下文便宜很多。',
  },
  {
    id: 'dsv4', name: 'DeepSeek-V4-Pro', layers: 61, d: 7168,
    attn: 'CSA + HCA 混合', attnNote: '128 头，稀疏选 top-1024',
    ffn: 'MoE 384+1 取 6', ffnNote: '专家中间维 3072',
    norm: 'RMSNorm', pos: 'RoPE · YaRN 外推到 1M',
    vocab: '129,280', params: '1.6 万亿', active: '490 亿',
    note: '2026 年的旗舰：1.6T 总参数、49B 激活、100 万 token 上下文。注意力换成 CSA + HCA 的混合稀疏结构，官方数字是 1M 上下文下单 token 推理 FLOPs 只有 V3.2 的 27%、KV cache 只剩 10%。残差升级成 mHC（流形约束超连接），训练用 Muon 优化器。同代还有 V4-Flash（284B / 13B）。',
  },
  {
    id: 'mixtral', name: 'Mixtral 8x7B', layers: 32, d: 4096, attn: 'GQA 32/8', attnNote: '8 组 K/V 共享',
    ffn: 'MoE 8 选 2', ffnNote: '8 个专家，用 2 个', norm: 'RMSNorm', pos: 'RoPE',
    vocab: '32,000', params: '467 亿', active: '129 亿',
    note: '第一个被广泛使用的开源 MoE：速度像 13B，能力接近更大的 dense 模型。总参数 ≠ 激活参数，从它开始成为常识。',
  },
  {
    id: 'qwen', name: 'Qwen2.5 72B', layers: 80, d: 8192, attn: 'GQA 64/8', attnNote: '8 组 K/V 共享',
    ffn: 'SwiGLU', ffnNote: '29568 维（3.6d）', norm: 'RMSNorm', pos: 'RoPE',
    vocab: '152,064', params: '727 亿', active: '727 亿',
    note: 'dense 路线的另一代表：词表更大（15 万），中文覆盖更好；FFN 用 3.6d 而不是 4d，省一点算力。',
  },
];

export function archLab(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { i: 1 };

  const draw = (ctx, w, h) => {
    const m = MODELS[st.i];
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    ctx.font = C.monoS;

    const narrow = w < 560;

    if (narrow) {
      // 窄屏：竖排，一行一个部件
      const rows = [
        ['LayerNorm', m.norm, C.teal], ['注意力', m.attn, C.amber], ['＋ 残差', '', 'rgba(237,229,211,0.4)'],
        ['LayerNorm', '', C.teal], ['FFN', m.ffn, C.amber], ['＋ 残差', '', 'rgba(237,229,211,0.4)'],
      ];
      const pad = 10;
      const gap = 6;
      const rh = Math.min(32, (h - 30 - gap * (rows.length - 1)) / rows.length);
      const totalH = rows.length * rh + gap * (rows.length - 1);
      let y = Math.max(8, (h - totalH) / 2);
      rows.forEach((r) => {
        const isPlus = r[2] === 'rgba(237,229,211,0.4)';
        ctx.fillStyle = isPlus ? 'rgba(237,229,211,0.04)' : 'rgba(216,162,63,0.08)';
        ctx.strokeStyle = r[2];
        ctx.lineWidth = 1;
        ctx.fillRect(pad, y, w - pad * 2, rh);
        ctx.strokeRect(pad, y, w - pad * 2, rh);
        ctx.fillStyle = C.paper;
        ctx.fillText(r[0], pad + 8, y + rh / 2 + 3);
        if (r[1]) {
          ctx.textAlign = 'right';
          ctx.fillStyle = 'rgba(237,229,211,0.6)';
          ctx.fillText(r[1], w - pad - 8, y + rh / 2 + 3);
          ctx.textAlign = 'left';
        }
        y += rh + gap;
      });
      ctx.fillStyle = 'rgba(237,229,211,0.35)';
      ctx.fillText('× ' + (m.layers || 'L') + ' 层（权重不共享）', pad, h - 8);
      return;
    }

    const cy = h * 0.42;
    const bh = Math.min(52, h * 0.26);
    const gap = 20;
    const boxes = [
      { t: 'LayerNorm', s: m.norm, c: C.teal, w: 86 },
      { t: '注意力', s: m.attn, c: C.amber, w: 104 },
      { t: '＋', s: '残差', c: 'rgba(237,229,211,0.45)', w: 40, round: true },
      { t: 'LayerNorm', s: '', c: C.teal, w: 86 },
      { t: 'FFN', s: m.ffn, c: C.amber, w: 116 },
      { t: '＋', s: '', c: 'rgba(237,229,211,0.45)', w: 40, round: true },
    ];
    const total = boxes.reduce((a, b) => a + b.w, 0) + gap * (boxes.length + 1);
    let x = Math.max(10, (w - total) / 2) + gap;

    // 输入
    ctx.fillStyle = 'rgba(237,229,211,0.5)';
    ctx.fillText('x', Math.max(10, (w - total) / 2) - 4, cy + 3);

    boxes.forEach((b, i) => {
      const on = b.round;
      ctx.beginPath();
      if (on) {
        ctx.arc(x + b.w / 2, cy, 13, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(237,229,211,0.06)';
        ctx.fill();
        ctx.strokeStyle = b.c; ctx.lineWidth = 1; ctx.stroke();
        ctx.fillStyle = b.c;
        ctx.font = '14px "JetBrains Mono", monospace';
        ctx.fillText('+', x + b.w / 2 - 4, cy + 5);
        ctx.font = C.monoS;
      } else {
        ctx.fillStyle = 'rgba(216,162,63,0.08)';
        ctx.strokeStyle = b.c;
        ctx.lineWidth = 1;
        ctx.fillRect(x, cy - bh / 2, b.w, bh);
        ctx.strokeRect(x, cy - bh / 2, b.w, bh);
        ctx.fillStyle = b.c;
        ctx.fillText(b.t, x + 7, cy - 3);
        ctx.fillStyle = 'rgba(237,229,211,0.6)';
        ctx.fillText(b.s, x + 7, cy + 11);
      }
      // 箭头
      if (i < boxes.length - 1) {
        const ax = x + b.w + 3, ay = cy;
        ctx.strokeStyle = 'rgba(237,229,211,0.25)';
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax + gap - 8, ay); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ax + gap - 6, ay); ctx.lineTo(ax + gap - 11, ay - 3); ctx.lineTo(ax + gap - 11, ay + 3);
        ctx.closePath(); ctx.fillStyle = 'rgba(237,229,211,0.25)'; ctx.fill();
      }
      x += b.w + gap;
    });

    // 右侧：× L 层（放右上角，避免和最后一个块打架）
    ctx.textAlign = 'right';
    ctx.fillStyle = C.amber;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillText('× ' + (m.layers || 'L') + ' 层', w - 12, 18);
    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.font = C.monoS;
    ctx.fillText('权重不共享', w - 12, 32);
    ctx.textAlign = 'left';

    // 下方说明
    ctx.fillStyle = 'rgba(237,229,211,0.32)';
    ctx.font = C.monoS;
    ctx.fillText('一个 Transformer 块：两次归一化、一次注意力、一次前馈，两条残差', 10, h - 10);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    const m = MODELS[st.i];
    const N = (v) => (v == null ? '—' : v);
    o('layers').textContent = N(m.layers);
    o('d').textContent = m.d ? m.d.toLocaleString('en-US') : '—';
    o('attn').textContent = N(m.attn);
    o('ffn').textContent = N(m.ffn);
    o('norm').textContent = N(m.norm);
    o('pos').textContent = N(m.pos);
    o('vocab').textContent = N(m.vocab);
    o('params').textContent = N(m.params);
    o('active').textContent = N(m.active);
    o('note').textContent = m.note;
    q('status').textContent = m.name + (m.pending ? ' · 细节未公开' : '');
    root.querySelectorAll('[data-el="chips"] button').forEach((b, i) => b.classList.toggle('is-on', i === st.i));
    pnl.redraw();
  };

  const chips = root.querySelector('[data-el="chips"]');
  chips.innerHTML = MODELS.map((m, i) => '<button data-i="' + i + '">' + m.name + '</button>').join('');
  chips.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    st.i = +b.dataset.i;
    sync();
  });

  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 08c · 循环深度：同一组权重用 N 次
 * ------------------------------------------------------------------------- */
export function loopLab(root) {
  const cv = root.querySelector('[data-el="canvas"]');
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { n: 4, params: 3.5e9 };

  const draw = (ctx, w, h) => {
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const n = st.n;
    const gapY = 8;
    const bh = Math.max(18, Math.min(40, (h - 70) / n - gapY));
    const bw = Math.min(190, w * 0.44);
    const groupW = bw + 78;
    const x = Math.max(14, (w - groupW) / 2);
    const totalH = n * bh + (n - 1) * gapY;
    let y = Math.max(24, (h - totalH) / 2);
    const y0 = y;

    for (let i = 0; i < n; i++) {
      ctx.fillStyle = 'rgba(216,162,63,0.09)';
      ctx.strokeStyle = 'rgba(216,162,63,0.55)';
      ctx.lineWidth = 1;
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeRect(x, y, bw, bh);
      ctx.fillStyle = 'rgba(216,162,63,0.85)';
      ctx.font = C.monoS;
      ctx.fillText('第 ' + (i + 1) + ' 次', x + 6, y + bh / 2 + 3);
      if (i < n - 1) {
        ctx.strokeStyle = 'rgba(237,229,211,0.22)';
        ctx.beginPath(); ctx.moveTo(x + bw / 2, y + bh); ctx.lineTo(x + bw / 2, y + bh + gapY); ctx.stroke();
      }
      y += bh + gapY;
    }

    // 回环箭头
    const ax = x + bw + 18;
    const yTop = y0 + bh / 2, yBot = y0 + (n - 1) * (bh + gapY) + bh / 2;
    ctx.strokeStyle = 'rgba(63,143,134,0.85)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x + bw, yBot);
    ctx.bezierCurveTo(ax + 26, yBot, ax + 26, yTop, x + bw, yTop);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x + bw + 1, yTop);
    ctx.lineTo(x + bw + 9, yTop - 4);
    ctx.lineTo(x + bw + 9, yTop + 4);
    ctx.closePath();
    ctx.fillStyle = 'rgba(63,143,134,0.85)';
    ctx.fill();

    ctx.fillStyle = 'rgba(63,143,134,0.9)';
    ctx.font = C.monoS;
    ctx.fillText('同一组权重', ax + 2, (yTop + yBot) / 2 - 6);
    ctx.fillStyle = 'rgba(237,229,211,0.35)';
    ctx.fillText('循环 ' + n + ' 次', ax + 2, (yTop + yBot) / 2 + 8);

    ctx.fillStyle = 'rgba(237,229,211,0.3)';
    ctx.font = C.monoS;
    ctx.fillText('输入', x, y0 - 7);
    ctx.fillText('输出', x, y0 + totalH + 14);
  };

  const pnl = panel(cv, draw);

  const sync = () => {
    o('nv').textContent = st.n;
    o('depth').textContent = st.n + '（1 层 × ' + st.n + '）';
    o('params').textContent = (st.params / 1e9).toFixed(1) + 'B（不变）';
    o('compute').textContent = st.n + '×';
    q('status').textContent = '循环 ' + st.n + ' 次';
    pnl.redraw();
  };

  q('n').addEventListener('input', () => { st.n = +q('n').value; sync(); });
  sync();
  return () => pnl.stop();
}

/* ---------------------------------------------------------------------------
 * 12 · 训练流水线：五个阶段的量级
 * ------------------------------------------------------------------------- */
const STAGES = [
  {
    id: 'pre', name: '预训练', tokens: 1.5e13, tokensTxt: '15 万亿',
    goal: '预测下一个 token', data: '网页、书籍、代码、论文',
    params: '全部参数', cost: '数千张卡 × 数月', color: C.amber,
    note: '模型 99% 的知识来自这里。目标只有一个：把下一个 token 猜得更准。',
  },
  {
    id: 'mid', name: '中训练', tokens: 5e11, tokensTxt: '5000 亿',
    goal: '继续预训练（领域 / 长上下文）', data: '高质量领域语料、长文档',
    params: '全部或部分', cost: '数十张卡 × 数天', color: '#c08a3e',
    note: '也叫 continued pre-training。补领域知识、把上下文从 8K 拉到 128K，通常在这一步做。',
  },
  {
    id: 'sft', name: '后训练 · SFT', tokens: 5e6, tokensTxt: '500 万',
    goal: '模仿人类写的好答案', data: '人工标注的「问题—答案」对',
    params: '全部参数', cost: '数张卡 × 数天', color: C.teal,
    note: '教它「按对话格式回答」。这一步数据量只有预训练的百万分之一，但决定了它好不好用。',
  },
  {
    id: 'rl', name: '后训练 · 偏好对齐', tokens: 2e5, tokensTxt: '20 万',
    goal: '按人类偏好排序（RLHF / DPO）', data: '同一问题的多个回答 + 人类排序',
    params: '全部或 LoRA', cost: '数张卡 × 数天', color: '#4f8f88',
    note: 'RLHF 三步：SFT → 训奖励模型 → PPO 优化；DPO 把这套简化成一次分类损失。',
  },
  {
    id: 'ft', name: '增训 / 微调', tokens: 2e4, tokensTxt: '2 万',
    goal: '适配具体任务或企业知识', data: '你的业务数据',
    params: 'LoRA（0.1%–1%）', cost: '一张卡 × 数小时', color: C.red,
    note: 'LoRA 只训练两个小矩阵，代价极低。这也是你在自己电脑上唯一跑得动的一步。',
  },
];

export function pipeline(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { idx: 0 };

  const bars = q('bars');
  const maxLog = Math.log10(STAGES[0].tokens);

  const render = () => {
    bars.innerHTML = STAGES.map((s, i) => {
      const w = (Math.log10(s.tokens) / maxLog) * 100;
      return '<button class="stage-row' + (i === st.idx ? ' is-on' : '') + '" data-i="' + i + '">' +
        '<span class="stage-name">' + s.name + '</span>' +
        '<span class="stage-track"><i style="width:' + w.toFixed(1) + '%;background:' + s.color + '"></i></span>' +
        '<span class="stage-val">' + s.tokensTxt + '</span></button>';
    }).join('');
  };

  const sync = () => {
    const s = STAGES[st.idx];
    render();
    o('name').textContent = s.name;
    o('goal').textContent = s.goal;
    o('data').textContent = s.data;
    o('params').textContent = s.params;
    o('cost').textContent = s.cost;
    o('note').textContent = s.note;
    q('status').textContent = s.name + ' · ' + s.tokensTxt + ' token';
  };

  bars.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    st.idx = +b.dataset.i;
    sync();
  });

  sync();
  return () => {};
}

/* ---------------------------------------------------------------------------
 * 13 · Agent 循环：模型、工具、harness
 * ------------------------------------------------------------------------- */
const TRACE = [
  { role: 'user', label: '用户', text: '帮我看一下 D:\\AIlearning 里有多少个 JS 文件', ctx: 12 },
  { role: 'model', label: '模型', text: '我需要先看看目录里有什么。调用工具 list_dir("D:/AIlearning")', ctx: 48 },
  { role: 'tool', label: 'harness 执行', text: '→ 返回 5 个目录：assets, docs, tools, node_modules, .git', ctx: 132 },
  { role: 'model', label: '模型', text: '目录结构清楚了。调用工具 find("**/*.js", root="D:/AIlearning")', ctx: 180 },
  { role: 'tool', label: 'harness 执行', text: '→ 返回 12 个文件路径（含 node_modules 里的 9 个）', ctx: 420 },
  { role: 'model', label: '模型', text: '12 个里有 9 个在 node_modules，那是依赖不是源码。用排除条件再查一次。', ctx: 486 },
  { role: 'tool', label: 'harness 执行', text: '→ 返回 3 个文件：app.js, nn.js, labs.js …', ctx: 540 },
  { role: 'model', label: '模型', text: '答案是 3 个（不含依赖）。任务完成。', ctx: 560 },
  { role: 'harness', label: 'harness', text: '停止条件满足：模型给出最终回答且没有新的工具调用 → 把结果回给用户', ctx: 560 },
];

export function agentLoop(root) {
  const q = (s) => root.querySelector('[data-el="' + s + '"]');
  const o = (s) => root.querySelector('[data-out="' + s + '"]');
  const st = { n: 0 };

  const render = () => {
    const box = q('trace');
    box.innerHTML = TRACE.slice(0, st.n).map((s) => {
      const cls = s.role === 'user' ? 'tr-user' : s.role === 'model' ? 'tr-model' : s.role === 'tool' ? 'tr-tool' : 'tr-harness';
      return '<div class="trace-row ' + cls + '"><span class="trace-tag">' + s.label + '</span><span class="trace-txt">' + s.text + '</span></div>';
    }).join('') + (st.n === 0 ? '<div class="trace-empty">按「下一步」开始，看看一层 harness 到底做了什么</div>' : '');
    o('ctx').textContent = st.n ? TRACE[st.n - 1].ctx + ' token' : '12 token';
    o('rounds').textContent = st.n;
    q('status').textContent = st.n === TRACE.length ? '结束：答案已返回' : (st.n ? '第 ' + st.n + ' 步' : '未开始');
    q('next').disabled = st.n >= TRACE.length;
    q('next').textContent = st.n >= TRACE.length ? '已结束' : '下一步 →';
    box.scrollTop = box.scrollHeight;
  };

  q('next').addEventListener('click', () => { if (st.n < TRACE.length) { st.n++; render(); } });
  q('reset').addEventListener('click', () => { st.n = 0; render(); });

  render();
  return () => {};
}
