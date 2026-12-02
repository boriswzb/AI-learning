/* 跑与 pytorch_cpu.py 完全相同的两个实验，然后把两边结果合并成 assets/js/measured.js
 * 用法: node tools/make_measured.mjs
 * 前置: python tools/pytorch_cpu.py --json tools/measured.json
 */
import fs from 'node:fs';
import { MLP, mulberry32 } from '../assets/js/nn.js';
import { twoMoons, CORPUS, makeCharSamples, sampleText } from '../assets/js/data.js';

const py = JSON.parse(fs.readFileSync(new URL('./measured.json', import.meta.url), 'utf8'));

const downsample = (seq, k = 100) => {
  if (seq.length <= k) return seq.map((v) => +v.toFixed(5));
  const step = seq.length / k;
  return Array.from({ length: k }, (_, i) => +seq[Math.min(Math.floor(i * step), seq.length - 1)].toFixed(5));
};

/* ---------------- 实验一：双月牙（与 torch 同结构、同超参、同种子） ---------------- */
let t0 = performance.now();
const { X, Y } = twoMoons();
const net = new MLP([2, 8, 8, 1], { seed: 7 });
const curve = [];
for (let e = 0; e < 400; e++) {
  const r = net.trainBatch(X, Y, 0.03, { opt: 'adam', l2: 1e-4 });
  curve.push(r.loss);
}
const moonsMs = performance.now() - t0;
const ev = net.evaluate(X, Y);

const jsMoons = {
  params: net.countParams(),
  epochs: 400,
  lr: 0.03,
  loss_curve: downsample(curve),
  final_loss: +curve[curve.length - 1].toFixed(5),
  acc: +ev.acc.toFixed(4),
  time_ms: +moonsMs.toFixed(1),
  ms_per_epoch: +(moonsMs / 400).toFixed(3),
};

/* ---------------- 实验二：字符级语言模型 ---------------- */
t0 = performance.now();
const ds = makeCharSamples(CORPUS, 2);
const lm = new MLP([ds.ctx * ds.V, 32, ds.V], { out: 'softmax', seed: 13 });
const lmCurve = [];
const g = mulberry32(13);
for (let s = 0; s < 800; s++) {
  const idx = [];
  for (let k = 0; k < 16; k++) idx.push(Math.floor(g() * ds.X.length));
  const r = lm.trainBatch(idx.map((i) => ds.X[i]), idx.map((i) => ds.Y[i]), 0.02, { opt: 'adam' });
  lmCurve.push(r.loss);
}
const lmMs = performance.now() - t0;
const sample = sampleText(lm, '床前', 22, ds.vocab, ds.stoi, ds.ctx, 0.7, mulberry32(99));

const jsLm = {
  steps: 800,
  batch: 16,
  params: lm.countParams(),
  vocab: ds.V,
  loss_curve: downsample(lmCurve),
  final_loss: +lmCurve[lmCurve.length - 1].toFixed(5),
  time_ms: +lmMs.toFixed(1),
  sample,
};

/* ---------------- 规模扫描：与 python 完全相同的 7 档宽度 ---------------- */
const WIDTHS = [4, 8, 16, 32, 64, 128, 256];
const BATCH = 32;
const BUDGET = 150; // ms
const sweepJs = [];
for (const h of WIDTHS) {
  const net = new MLP([2, h, h, 1], { seed: 3 });
  const X = Array.from({ length: BATCH }, () => [Math.random() * 2 - 1, Math.random() * 2 - 1]);
  const Y = Array.from({ length: BATCH }, () => (Math.random() < 0.5 ? 0 : 1));
  for (let i = 0; i < 20; i++) net.trainBatch(X, Y, 1e-3, { opt: 'adam' }); // 热身
  const t0 = performance.now();
  let k = 0;
  while (performance.now() - t0 < BUDGET) {
    net.trainBatch(X, Y, 1e-3, { opt: 'adam' });
    k++;
  }
  const ms = (performance.now() - t0) / k;
  sweepJs.push({ width: h, params: net.countParams(), ms: +ms.toFixed(4), steps: k });
}

/* ---------------- 合并 ---------------- */
const out = {
  generated: new Date().toISOString().slice(0, 16).replace('T', ' '),
  machine: {
    cpu: 'Intel Core i7-10750H (6 核 12 线程)',
    threads: py.threads,
    python: py.python,
    torch: py.torch,
    node: process.version,
  },
  moons: { js: jsMoons, torch: py.moons },
  lm: { js: jsLm, torch: py.lm },
  threads: py.threads_bench,
  sweep: { js: sweepJs, torch: py.sweep },
};

fs.writeFileSync(
  new URL('../assets/js/measured.js', import.meta.url),
  '/* 自动生成 —— 运行 python tools/pytorch_cpu.py --json tools/measured.json && node tools/make_measured.mjs 重新生成。请勿手改。 */\n' +
  'export const MEASURED = ' + JSON.stringify(out, null, 2) + ';\n'
);

console.log(`JS  双月牙  ${jsMoons.final_loss}  acc ${(jsMoons.acc * 100).toFixed(1)}%  ${jsMoons.time_ms} ms（${jsMoons.ms_per_epoch} ms/轮）`);
console.log(`TORCH 双月牙 ${py.moons.final_loss}  acc ${(py.moons.acc * 100).toFixed(1)}%  ${py.moons.time_ms} ms（${py.moons.ms_per_epoch} ms/轮）`);
console.log(`JS  诗模型  ${jsLm.final_loss}  ${jsLm.time_ms} ms  ${jsLm.sample}`);
console.log(`TORCH 诗模型 ${py.lm.final_loss}  ${py.lm.time_ms} ms  ${py.lm.sample}`);
console.log('规模扫描 (params: js ms / torch ms)');
for (let i = 0; i < sweepJs.length; i++) {
  const j = sweepJs[i], t = py.sweep[i];
  console.log(`  ${String(j.params).padStart(6)}  ${String(j.ms).padStart(8)}  /  ${String(t.ms).padStart(8)}`);
}
console.log('已写出 assets/js/measured.js');
