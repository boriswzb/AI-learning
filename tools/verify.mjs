/* 验收脚本：在 Node 里把平台真正用到的数学跑一遍，确认反向传播没写错。 */
import { MLP, numericGradCheck } from '../assets/js/nn.js';
import { twoMoons, makeCharSamples, CORPUS, sampleText, DATASETS } from '../assets/js/data.js';

let failures = 0;
const ok = (name, cond, extra = '') => {
  console.log(`${cond ? '  PASS' : '  FAIL'}  ${name}${extra ? '  ' + extra : ''}`);
  if (!cond) failures++;
};

console.log('\n[1] 梯度检查：反向传播 vs 数值微分（误差应 < 1e-4）');
{
  const net = new MLP([2, 6, 1], { seed: 3 });
  const checks = numericGradCheck(net, [0.3, -0.7], 1);
  const worst = Math.max(...checks.map((c) => Math.abs(c.numeric - c.analytic)));
  ok('analytic ≈ numeric', worst < 1e-4, `max|Δ| = ${worst.toExponential(2)}`);
}

console.log('\n[2] 训练：双月牙数据，200 轮后准确率应 > 0.9');
{
  const { X, Y } = twoMoons();
  const net = new MLP([2, 12, 12, 1], { seed: 5 });
  const lr = 0.12;
  let first = null, last = null;
  for (let e = 0; e < 400; e++) {
    const r = net.trainBatch(X, Y, lr, { opt: 'adam', l2: 1e-4 });
    if (e === 0) first = r.loss;
    last = r.loss;
  }
  const ev = net.evaluate(X, Y);
  ok('loss 明显下降', last < first * 0.25, `${first.toFixed(3)} → ${last.toFixed(3)}`);
  ok('准确率 > 0.9', ev.acc > 0.9, `acc = ${(ev.acc * 100).toFixed(1)}%`);
}

console.log('\n[3] XOR：证明单层网络做不到、两层可以做到');
{
  const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const Y = [0, 1, 1, 0];
  const single = new MLP([2, 1], { seed: 1 });
  for (let e = 0; e < 3000; e++) single.trainBatch(X, Y, 0.5);
  const ev1 = single.evaluate(X, Y);
  ok('单层（无线性可分）学不会 XOR', ev1.acc <= 0.75, `acc = ${(ev1.acc * 100).toFixed(0)}%`);

  const deep = new MLP([2, 6, 1], { seed: 2 });
  for (let e = 0; e < 4000; e++) deep.trainBatch(X, Y, 0.2, { opt: 'adam' });
  const ev2 = deep.evaluate(X, Y);
  ok('加一个隐藏层就学会了 XOR', ev2.acc === 1, `acc = ${(ev2.acc * 100).toFixed(0)}%`);
}

console.log('\n[4] 语言模型：字符级小模型 loss 应下降，并能生成文本');
{
  const ds = makeCharSamples(CORPUS, 3);
  const V = ds.V;
  const net = new MLP([ds.ctx * V, 32, V], { out: 'softmax', seed: 9 });
  ok('词表大小合理', V > 40 && V < 200, `V = ${V}`);
  let first = null, last = null;
  const B = 32;
  for (let step = 0; step < 400; step++) {
    const idx = [];
    for (let k = 0; k < B; k++) idx.push(Math.floor(Math.random() * ds.X.length));
    const Xb = idx.map((i) => ds.X[i]);
    const Yb = idx.map((i) => ds.Y[i]);
    const r = net.trainBatch(Xb, Yb, 0.02, { opt: 'adam' });
    if (step === 0) first = r.loss;
    last = r.loss;
  }
  ok('loss 下降', last < first, `${first.toFixed(2)} → ${last.toFixed(2)}`);
  const text = sampleText(net, '床前', 20, ds.vocab, ds.stoi, ds.ctx, 0.7);
  ok('能采样出文本', typeof text === 'string' && text.length >= 20, JSON.stringify(text));
}

console.log('\n[5] 数据集健全性');
{
  for (const [k, def] of Object.entries(DATASETS)) {
    const d = def.make();
    const finite = d.X.every((p) => p.every(Number.isFinite));
    const labels = new Set(d.Y);
    ok(`${k}: 数值有限、两类都有`, finite && labels.size === 2, `n=${d.X.length}`);
  }
}

console.log(`\n${failures === 0 ? '全部通过 ✓' : failures + ' 项失败 ✗'}\n`);
process.exit(failures === 0 ? 0 : 1);
