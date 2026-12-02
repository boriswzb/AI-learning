/* ============================================================================
 * nn.js —— 一个不用任何框架、纯手写的最小神经网络引擎
 * ----------------------------------------------------------------------------
 * 这个文件就是课程第 05 章的"实物"。它只有 200 多行，却包含了一个神经网络
 * 训练时需要的全部部件：
 *
 *   1. 参数（矩阵 W 和偏置 b）        —— 模型"记住"的东西
 *   2. 前向传播 forward()             —— 输入一层层算到输出
 *   3. 损失 loss                      —— 用一个数字衡量"错得多离谱"
 *   4. 反向传播 backward()            —— 用链式法则算出每个参数的梯度
 *   5. 优化器 step()                  —— 沿梯度反方向挪动参数
 *
 * 读代码时请记住一句话：
 *     训练 = 反复做「前向 → 算损失 → 反向 → 更新」这四步。
 * ========================================================================== */

/* ---------------------------------------------------------------------------
 * 0. 随机数与初始化
 * 为什么不用 Math.random？因为我们要可复现：同一个种子 → 同样的初始参数。
 * 学习者点"重置"，应该看到一模一样的实验，而不是每次都不一样。
 * ------------------------------------------------------------------------- */

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box–Muller：把均匀分布变成标准正态分布。深度学习的初始化几乎都用正态/均匀。
export function randn(rnd) {
  let u = 0, v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export function softmax(z) {
  let max = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i] > max) max = z[i];
  const out = new Float64Array(z.length);
  let sum = 0;
  for (let i = 0; i < z.length; i++) {
    out[i] = Math.exp(z[i] - max); // 减去最大值只为数值稳定，不改变结果
    sum += out[i];
  }
  for (let i = 0; i < z.length; i++) out[i] /= sum;
  return out;
}

/* ---------------------------------------------------------------------------
 * 1. 全连接网络 MLP
 * ------------------------------------------------------------------------- */

export class MLP {
  /**
   * @param {number[]} sizes 每层的宽度，例如 [2, 8, 8, 1]：输入 2 维，两个 8 维隐藏层，输出 1 维
   * @param {object} opts
   *   act: 'tanh' | 'relu'   隐藏层激活函数
   *   out: 'sigmoid' | 'softmax'  输出层。二分类用 sigmoid，多分类用 softmax
   *   seed: 初始化随机种子（可复现）
   */
  constructor(sizes, { act = 'tanh', out = 'sigmoid', seed = 42 } = {}) {
    this.sizes = sizes.slice();
    this.depth = sizes.length - 1;
    this.act = act;
    this.out = out;

    const rnd = mulberry32(seed);
    this.W = [];   // W[l] 形状：sizes[l+1] × sizes[l]，按行优先展开成一维数组
    this.b = [];
    this.dW = [];  // 梯度，和 W 同形状
    this.db = [];

    for (let l = 0; l < this.depth; l++) {
      const ni = sizes[l], no = sizes[l + 1];
      // Xavier 初始化：初始权重不能太大（会饱和）也不能全为零（神经元会对称死掉）
      const lim = Math.sqrt(6 / (ni + no));
      const W = new Float64Array(ni * no);
      for (let k = 0; k < W.length; k++) W[k] = (rnd() * 2 - 1) * lim;
      this.W.push(W);
      this.b.push(new Float64Array(no));
      this.dW.push(new Float64Array(ni * no));
      this.db.push(new Float64Array(no));
    }

    this.stepCount = 0;      // 已经更新过多少次参数
    this.sampleCount = 0;    // 已经"看过"多少个样本
    this._opt = null;
  }

  /** 参数总量：这就是第 06 章说的"参数量"在一张小网络里的样子 */
  countParams() {
    let n = 0;
    for (let l = 0; l < this.depth; l++) n += this.sizes[l] * this.sizes[l + 1] + this.sizes[l + 1];
    return n;
  }

  /** 前向传播：返回每一层的激活值 as[0..depth]，as[0] 就是输入 */
  forward(x) {
    const as = [x];
    let a = x;
    for (let l = 0; l < this.depth; l++) {
      const ni = this.sizes[l], no = this.sizes[l + 1];
      const W = this.W[l], b = this.b[l];
      const z = new Float64Array(no);
      for (let j = 0; j < no; j++) {
        let s = b[j];
        const off = j * ni;
        for (let i = 0; i < ni; i++) s += W[off + i] * a[i];
        z[j] = s;
      }
      const next = new Float64Array(no);
      if (l === this.depth - 1) {
        if (this.out === 'softmax') {
          const p = softmax(z);
          for (let j = 0; j < no; j++) next[j] = p[j];
        } else {
          for (let j = 0; j < no; j++) next[j] = sigmoid(z[j]);
        }
      } else if (this.act === 'relu') {
        for (let j = 0; j < no; j++) next[j] = z[j] > 0 ? z[j] : 0;
      } else {
        for (let j = 0; j < no; j++) next[j] = Math.tanh(z[j]);
      }
      as.push(next);
      a = next;
    }
    return as;
  }

  /** 只要输出：二分类返回概率标量，多分类返回概率数组 */
  predict(x) {
    const as = this.forward(x);
    const last = as[as.length - 1];
    return this.out === 'softmax' ? last : last[0];
  }

  /**
   * 反向传播：给定输出层的梯度 dOut（对最后一个线性层的 z 求导），
   * 把梯度累积到 this.dW / this.db 上。
   *
   * 关键公式（链式法则）：
   *   δ_out = dL/dz_out                    （sigmoid+BCE 时正好是 p − y）
   *   dW = δ · a_prevᵀ ,  db = δ
   *   δ_prev = Wᵀ · δ ⊙ f'(a_prev)
   */
  backward(as, dOut) {
    let delta = dOut;
    for (let l = this.depth - 1; l >= 0; l--) {
      const ni = this.sizes[l], no = this.sizes[l + 1];
      const W = this.W[l], dW = this.dW[l], db = this.db[l], aIn = as[l];

      for (let j = 0; j < no; j++) {
        const dj = delta[j];
        if (dj === 0) continue;
        db[j] += dj;
        const off = j * ni;
        for (let i = 0; i < ni; i++) dW[off + i] += dj * aIn[i];
      }

      if (l > 0) {
        const nprev = this.sizes[l];
        const prev = new Float64Array(nprev);
        for (let i = 0; i < nprev; i++) {
          let s = 0;
          for (let j = 0; j < no; j++) s += W[j * ni + i] * delta[j];
          prev[i] = s;
        }
        // 乘上激活函数的导数：tanh'(z) = 1 − tanh²(z)，relu'(z) = 1(z>0)
        for (let i = 0; i < nprev; i++) {
          if (this.act === 'relu') prev[i] = aIn[i] > 0 ? prev[i] : 0;
          else prev[i] *= 1 - aIn[i] * aIn[i];
        }
        delta = prev;
      }
    }
  }

  zeroGrad() {
    for (let l = 0; l < this.depth; l++) {
      this.dW[l].fill(0);
      this.db[l].fill(0);
    }
  }

  /** 单个样本的损失与输出层梯度（sigmoid + 二元交叉熵 / softmax + 交叉熵） */
  lossAndDelta(x, target) {
    const as = this.forward(x);
    const p = as[as.length - 1];
    let loss, dOut;
    if (this.out === 'softmax') {
      const V = p.length;
      const y = typeof target === 'number' ? Int32Array.of(target) : target;
      loss = 0;
      dOut = new Float64Array(V);
      for (let k = 0; k < V; k++) dOut[k] = p[k];
      const t = y[0];
      loss = -Math.log(Math.max(p[t], 1e-12));
      dOut[t] -= 1;
    } else {
      const yv = typeof target === 'number' ? target : target[0];
      const pc = Math.min(Math.max(p[0], 1e-9), 1 - 1e-9);
      loss = -(yv * Math.log(pc) + (1 - yv) * Math.log(1 - pc));
      dOut = Float64Array.of(p[0] - yv);
    }
    return { as, loss, dOut };
  }

  /**
   * 在一个 mini-batch 上做一步更新。
   * @param {Array<ArrayLike<number>>} X 输入样本
   * @param {Array<number>} Y 标签（二分类 0/1；多分类为类别下标）
   * @param {number} lr 学习率
   * @param {object} opts { l2, clip, opt: 'sgd'|'adam' }
   * @returns {{loss:number, gradNorm:number, pLast:Float64Array}}
   */
  trainBatch(X, Y, lr, { l2 = 0, clip = 0, opt = 'sgd' } = {}) {
    this.zeroGrad();
    let lossSum = 0;
    let lastP = null, lastDelta = null, lastAs = null;

    for (let k = 0; k < X.length; k++) {
      const { as, loss, dOut } = this.lossAndDelta(X[k], Y[k]);
      lossSum += loss;
      this.backward(as, dOut);
      if (k === X.length - 1) { lastAs = as; lastP = as[as.length - 1]; lastDelta = dOut; }
    }
    const m = X.length;
    for (let l = 0; l < this.depth; l++) {
      const dW = this.dW[l], db = this.db[l], W = this.W[l];
      for (let i = 0; i < dW.length; i++) dW[i] /= m;
      for (let j = 0; j < db.length; j++) db[j] /= m;
      if (l2 > 0) for (let i = 0; i < dW.length; i++) dW[i] += l2 * W[i];
    }

    // 梯度范数：判断训练是否健康的小仪表（爆炸 / 消失）
    let gradNorm = 0;
    for (let l = 0; l < this.depth; l++) {
      const dW = this.dW[l];
      for (let i = 0; i < dW.length; i++) gradNorm += dW[i] * dW[i];
    }
    gradNorm = Math.sqrt(gradNorm);

    if (clip > 0 && gradNorm > clip) {
      const s = clip / gradNorm;
      for (let l = 0; l < this.depth; l++) {
        const dW = this.dW[l], db = this.db[l];
        for (let i = 0; i < dW.length; i++) dW[i] *= s;
        for (let j = 0; j < db.length; j++) db[j] *= s;
      }
    }

    if (opt === 'adam') {
      // 注意：参数与梯度必须一一对应（W0,b0,W1,b1…），顺序错了就会训练出 NaN
      const params = [], grads = [];
      for (let l = 0; l < this.depth; l++) { params.push(this.W[l], this.b[l]); grads.push(this.dW[l], this.db[l]); }
      if (!this._opt) this._opt = new Adam(params, lr);
      else this._opt.lr = lr;
      this._opt.apply(params, grads);
    } else {
      for (let l = 0; l < this.depth; l++) {
        const W = this.W[l], b = this.b[l], dW = this.dW[l], db = this.db[l];
        for (let i = 0; i < W.length; i++) W[i] -= lr * dW[i];
        for (let j = 0; j < b.length; j++) b[j] -= lr * db[j];
      }
    }

    this.stepCount++;
    this.sampleCount += m;
    return { loss: lossSum / m, gradNorm, pLast: lastP, delta: lastDelta, as: lastAs };
  }

  /** 在数据集上的平均损失与准确率 */
  evaluate(X, Y) {
    let loss = 0, correct = 0;
    for (let k = 0; k < X.length; k++) {
      if (this.out === 'softmax') {
        const as = this.forward(X[k]);
        const p = as[as.length - 1];
        const t = Y[k];
        loss += -Math.log(Math.max(p[t], 1e-12));
        let best = 0;
        for (let c = 1; c < p.length; c++) if (p[c] > p[best]) best = c;
        if (best === t) correct++;
      } else {
        const p = this.predict(X[k]);
        const t = Y[k];
        loss += -(t * Math.log(Math.max(p, 1e-9)) + (1 - t) * Math.log(Math.max(1 - p, 1e-9)));
        if ((p > 0.5 ? 1 : 0) === t) correct++;
      }
    }
    return { loss: loss / X.length, acc: correct / X.length };
  }
}

/* ---------------------------------------------------------------------------
 * 2. Adam 优化器：工业界训练的默认选择
 * 相比朴素 SGD，它给每个参数维护"梯度的一阶动量 + 二阶动量"，
 * 相当于给每个参数配了自己的、会自适应的学习率。
 * ------------------------------------------------------------------------- */
export class Adam {
  constructor(params, lr = 0.01, { b1 = 0.9, b2 = 0.999, eps = 1e-8 } = {}) {
    this.lr = lr; this.b1 = b1; this.b2 = b2; this.eps = eps;
    this.t = 0;
    this.m = params.map((p) => new Float64Array(p.length));
    this.v = params.map((p) => new Float64Array(p.length));
  }

  apply(params, grads) {
    this.t++;
    const c1 = 1 - Math.pow(this.b1, this.t);
    const c2 = 1 - Math.pow(this.b2, this.t);
    for (let k = 0; k < params.length; k++) {
      const p = params[k], g = grads[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.length; i++) {
        const gi = g[i];
        m[i] = this.b1 * m[i] + (1 - this.b1) * gi;
        v[i] = this.b2 * v[i] + (1 - this.b2) * gi * gi;
        p[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + this.eps);
      }
    }
  }
}

/* ---------------------------------------------------------------------------
 * 3. 数值梯度：用来"验收"上面的反向传播有没有写错
 * 完整训练里不会用（太慢），但它是最诚实的检查工具：
 *   ∂L/∂w ≈ [L(w+ε) − L(w−ε)] / 2ε
 * ------------------------------------------------------------------------- */
export function numericGradCheck(net, x, y, eps = 1e-4, maxChecks = 12) {
  const results = [];
  let checked = 0;
  for (let l = 0; l < net.depth && checked < maxChecks; l++) {
    for (let i = 0; i < net.W[l].length && checked < maxChecks; i += 7, checked++) {
      const W = net.W[l];
      const orig = W[i];
      W[i] = orig + eps;
      const lp = net.lossAndDelta(x, y).loss;
      W[i] = orig - eps;
      const lm = net.lossAndDelta(x, y).loss;
      W[i] = orig;

      const analytic = (() => {
        net.zeroGrad();
        const { as, dOut } = net.lossAndDelta(x, y);
        net.backward(as, dOut);
        return net.dW[l][i];
      })();
      results.push({ layer: l, index: i, numeric: (lp - lm) / (2 * eps), analytic });
    }
  }
  return results;
}
