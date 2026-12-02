/* ============================================================================
 * 数据：所有实验共用的"教材"
 * ----------------------------------------------------------------------------
 * 机器学习里最重要的东西不是模型，是数据。这一章的所有实验都从这几个数据集
 * 出发，让学员看到：同一份数据，不同参数 → 不同的模型。
 * ========================================================================== */

import { mulberry32 } from './nn.js';

/** 把点标准化到 [-1, 1] 附近，训练更稳 */
function normalize(points) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of points) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  const sx = Math.max(maxX - minX, 1e-6), sy = Math.max(maxY - minY, 1e-6);
  return points.map(([x, y]) => [(x - minX) / sx * 2 - 1, (y - minY) / sy * 2 - 1]);
}

/** 两类点：一条斜线两侧，加噪声 */
export function twoGaussians(n = 240, noise = 0.12, seed = 7) {
  const rnd = mulberry32(seed);
  const pts = [], ys = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const x = rnd() * 2 - 1, y = rnd() * 2 - 1;
    // 真实边界：x + y > 0.1 属于类别 1
    const label = x + y + (rnd() - 0.5) * noise > 0.12 ? 1 : 0;
    pts.push([x, y]); ys.push(label);
    void c;
  }
  return { X: pts, Y: ys, name: '线性可分' };
}

/** 双月牙：经典的"单层网络学不会"的数据集（两个交错的半圆） */
export function twoMoons(n = 260, noise = 0.09, seed = 11) {
  const rnd = mulberry32(seed);
  const pts = [], ys = [];
  const half = Math.floor(n / 2);
  for (let i = 0; i < n; i++) {
    const c = i < half ? 0 : 1;
    const t = (Math.PI * (i % half)) / half;
    const x = c === 0 ? Math.cos(t) : 1 - Math.cos(t);
    const y = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
    pts.push([x + (rnd() - 0.5) * noise * 2, y + (rnd() - 0.5) * noise * 2]);
    ys.push(c);
  }
  return { X: normalize(pts), Y: ys, name: '双月牙' };
}

/** 螺旋：更难，需要更多参数 */
export function spiral(n = 300, noise = 0.06, seed = 5) {
  const rnd = mulberry32(seed);
  const pts = [], ys = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const r = (i / n) * 1.1 + 0.05;
    const t = (i / n) * 3.6 * Math.PI + (c ? Math.PI : 0);
    pts.push([r * Math.cos(t) + (rnd() - 0.5) * noise,
              r * Math.sin(t) + (rnd() - 0.5) * noise]);
    ys.push(c);
  }
  return { X: normalize(pts), Y: ys, name: '双螺旋' };
}

/** 圆圈：内圈 vs 外圈，展示"需要非线性" */
export function circle(n = 260, noise = 0.08, seed = 3) {
  const rnd = mulberry32(seed);
  const pts = [], ys = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rnd() * Math.PI * 2;
    const r = c === 0 ? 0.28 + (rnd() - 0.5) * noise : 0.85 + (rnd() - 0.5) * noise;
    pts.push([Math.cos(t) * r, Math.sin(t) * r]);
    ys.push(c);
  }
  return { X: pts, Y: ys, name: '同心圆' };
}

export const DATASETS = {
  gauss: { label: '线性可分', make: () => twoGaussians() },
  moons: { label: '双月牙', make: () => twoMoons() },
  circle: { label: '同心圆', make: () => circle() },
  spiral: { label: '双螺旋', make: () => spiral() },
};

/* ---------------------------------------------------------------------------
 * 规则 vs 学习：一封邮件是不是垃圾邮件？
 * 用两个可感知的特征：链接数、感叹号密度。真实标签由一条隐藏的边界生成，
 * 并加入 8% 的标注噪声——现实里的标签从来不是干净的。
 * ------------------------------------------------------------------------- */
export function spamEmails(n = 160, seed = 2024) {
  const rnd = mulberry32(seed);
  const X = [], Y = [];
  for (let i = 0; i < n; i++) {
    const links = rnd();                 // 0..1 链接密度
    const bangs = rnd();                 // 0..1 感叹号密度
    const score = 0.85 * links + 0.65 * bangs - 0.52;
    let y = score > 0 ? 1 : 0;
    if (rnd() < 0.08) y = 1 - y;         // 标注噪声
    X.push([links, bangs]);
    Y.push(y);
  }
  return { X, Y };
}

/* ---------------------------------------------------------------------------
 * 语言模型语料：几首耳熟能详的诗。
 * 字符级建模的好处是词表极小（几十个字），浏览器里几秒就能训出一个
 * "会写歪诗"的小模型 —— 它和大模型的训练方式完全一样，只是小 100 万倍。
 * ------------------------------------------------------------------------- */
export const POEMS = [
  '床前明月光，疑是地上霜。举头望明月，低头思故乡。',
  '春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。',
  '白日依山尽，黄河入海流。欲穷千里目，更上一层楼。',
  '锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。',
  '千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。',
  '空山不见人，但闻人语响。返景入深林，复照青苔上。',
  '红豆生南国，春来发几枝。愿君多采撷，此物最相思。',
  '国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。',
  '海内存知己，天涯若比邻。无为在歧路，儿女共沾巾。',
  '明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。',
  '大漠孤烟直，长河落日圆。萧关逢候骑，都护在燕然。',
  '会当凌绝顶，一览众山小。',
];

export const CORPUS = POEMS.join('');

/** 把语料变成 (前 ctx 个字 → 下一个字) 的训练样本 */
export function makeCharSamples(corpus, ctx = 3) {
  const vocab = [...new Set(corpus.split(''))].sort();
  const stoi = new Map(vocab.map((ch, i) => [ch, i]));
  const V = vocab.length;
  const X = [], Y = [];
  const chars = corpus.split('');
  for (let i = ctx; i < chars.length; i++) {
    // 输入用 one-hot 拼接：3 个字 × V 维，这就是最早期的"词向量"
    const x = new Float64Array(ctx * V);
    for (let k = 0; k < ctx; k++) {
      x[k * V + stoi.get(chars[i - ctx + k])] = 1;
    }
    X.push(x);
    Y.push(stoi.get(chars[i]));
  }
  return { X, Y, vocab, stoi, itos: vocab, V, ctx };
}

/** 从不完整的文本采样：每次挑概率最高的（贪心）或按概率抽（带温度） */
export function sampleText(net, seedText, n, vocab, stoi, ctx, temperature = 0.6, rand = Math.random) {
  const chars = seedText.split('').slice(0, ctx);
  while (chars.length < ctx) chars.unshift(vocab[Math.floor(rand() * vocab.length)]);
  const out = chars.slice();
  for (let i = 0; i < n; i++) {
    const x = new Float64Array(ctx * vocab.length);
    for (let k = 0; k < ctx; k++) x[k * vocab.length + stoi.get(out[out.length - ctx + k])] = 1;
    const p = net.predict(x);
    let idx;
    if (temperature <= 0.01) {
      idx = 0;
      for (let c = 1; c < p.length; c++) if (p[c] > p[idx]) idx = c;
    } else {
      // 温度：<1 更保守，>1 更疯
      const q = new Float64Array(p.length);
      let sum = 0;
      for (let c = 0; c < p.length; c++) { q[c] = Math.pow(Math.max(p[c], 1e-9), 1 / temperature); sum += q[c]; }
      let r = rand() * sum;
      idx = p.length - 1;
      for (let c = 0; c < p.length; c++) { r -= q[c]; if (r <= 0) { idx = c; break; } }
    }
    out.push(vocab[idx]);
  }
  return out.join('');
}
