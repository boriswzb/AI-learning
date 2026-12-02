/* ============================================================================
 * 附录 A：从 JS 到 PyTorch（CPU 版）
 * 所有数字来自 tools/pytorch_cpu.py + tools/make_measured.mjs 的真机实测。
 * ========================================================================== */

export const CHAPTERS_C = [
  {
    id: 'pytorch',
    no: 'A',
    kicker: '附录 A · FROM JS TO PYTORCH',
    title: '那 200 行，框架替你做了什么',
    lede: '同一份数据、同一个网络、同一台只有 CPU 的电脑。两边各跑一遍，终点一模一样——但快慢的方向，和大多数人猜的相反。',
    body: `
<p>第 06 章你用 200 行手写了一个神经网络。换成 PyTorch，同样的训练只要 12 行。这一页回答两个问题：<strong>那 188 行去哪了？</strong> 以及 —— <strong>只有 CPU 的机器，到底能跑到什么程度？</strong></p>

<p>先说结论：框架没有替你思考，它替你做了三件事 —— <em>把循环变成矩阵运算</em>、<em>把求导变成自动微分</em>、<em>把矩阵交给 BLAS</em>。第三件事是它唯一"更快"的地方，而且要矩阵足够大才成立。</p>

<h2>一、你写的四步，PyTorch 有四个名字</h2>

<table class="tbl">
  <thead><tr><th>手写 nn.js</th><th>PyTorch</th><th>这一步在做什么</th></tr></thead>
  <tbody>
    <tr><td><code>net.W[l]</code> / <code>net.b[l]</code></td><td><code>nn.Linear(...).weight/.bias</code></td><td>参数就存在这些张量里，形状 <span class="code-inline">out×in</span></td></tr>
    <tr><td><code>net.forward(x)</code></td><td><code>net(x)</code></td><td>逐层 <span class="code-inline">W·a + b</span>，再过激活函数</td></tr>
    <tr><td><code>crossEntropy</code> / <code>lossAndDelta</code></td><td><code>nn.CrossEntropyLoss()</code></td><td>把预测和标签的差距压成一个数</td></tr>
    <tr><td><code>net.backward(as, dOut)</code></td><td><code>loss.backward()</code></td><td>链式法则，把梯度算到每个参数上</td></tr>
    <tr><td><code>net.zeroGrad()</code></td><td><code>opt.zero_grad()</code></td><td>清空上一步累积的梯度（忘了这步会累加）</td></tr>
    <tr><td><code>Adam.apply()</code></td><td><code>torch.optim.Adam</code></td><td>按动量和自适应学习率更新参数</td></tr>
    <tr><td><code>net.trainBatch()</code></td><td><code>opt.step()</code></td><td>更新并前进一步</td></tr>
  </tbody>
</table>

<p>差别在于：你的 <span class="code-inline">backward()</span> 是你手推的公式，PyTorch 的 <span class="code-inline">backward()</span> 是自动微分——它记录了前向时的每一个运算，然后倒着走一遍链式法则。对同样的公式，两者结果一致到浮点误差（这就是第 06 章那个 <span class="code-inline">numericGradCheck</span> 在做的事）。</p>

<div class="duo">
  <div class="duo__col">
    <div class="duo__tag">assets/js/nn.js · 手写</div>
<pre class="code">const net = new MLP([2, 8, 8, 1], { seed: 7 });

for (let e = 0; e &lt; 400; e++) {
  <span class="c">// trainBatch 内部依次做：</span>
  <span class="c">//   zeroGrad → forward → lossAndDelta</span>
  <span class="c">//   → backward → Adam.apply</span>
  net.trainBatch(X, Y, 0.03, {
    opt: 'adam', l2: 1e-4,
  });
}</pre>
  </div>
  <div class="duo__col">
    <div class="duo__tag">PyTorch · 框架</div>
<pre class="code">net = nn.Sequential(
    nn.Linear(2, 8), nn.Tanh(),
    nn.Linear(8, 8), nn.Tanh(),
    nn.Linear(8, 1),
)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(
    net.parameters(), lr=0.03,
    weight_decay=1e-4)

for e in range(400):
    opt.zero_grad()            <span class="c"># 1</span>
    loss = loss_fn(net(X), Y)  <span class="c"># 2</span>
    loss.backward()            <span class="c"># 3</span>
    opt.step()                 <span class="c"># 4</span></pre>
  </div>
</div>

<div class="note"><b>一个细节</b>PyTorch 版本用的是 <span class="code-inline">BCEWithLogitsLoss</span>（直接吃 logits），而不是先 sigmoid 再算 BCE。数学上完全等价，但数值上更稳——这是框架替你做的第一个"工程优化"：把 <span class="code-inline">sigmoid</span> 和 <span class="code-inline">log</span> 合并成一个稳定公式，避免极端值溢出。</div>

<h2>二、实测：同一份数据，两边各跑一遍</h2>

<p>下面这张图不是示意，是这台机器上真实跑出来的两条损失曲线（纵轴为对数刻度）。左边是第 06 章的双月牙（105 参数，400 轮），右边是第 08 章的诗模型（1.7 万参数，800 步）。</p>

<div class="lab" data-lab="compare">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实测</b> · 手写 JS vs PyTorch CPU</span>
    <span class="lab__status" data-out="machine">–</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="canvas" style="aspect-ratio:2.1/1"></canvas>
    </div>
    <div class="lab__span" style="display:grid;grid-template-columns:repeat(2,1fr);gap:14px">
      <div class="readout">
        <div class="readout__row"><span>双月牙 · 最终损失</span><span><b data-out="moonsJs">–</b> / <span data-out="moonsTorch">–</span></span></div>
        <div class="readout__row"><span>准确率</span><span><b data-out="moonsAccJs">–</b> / <span data-out="moonsAccTorch">–</span></span></div>
        <div class="readout__row"><span>总耗时</span><span><b data-out="moonsMsJs">–</b> / <span data-out="moonsMsTorch">–</span></span></div>
        <div class="readout__row"><span>每轮耗时</span><span><b data-out="moonsStepJs">–</b> / <span data-out="moonsStepTorch">–</span></span></div>
        <div class="readout__row"><span>PyTorch 慢</span><span data-out="ratioMoons">–</span></div>
      </div>
      <div class="readout">
        <div class="readout__row"><span>诗模型 · 最终损失</span><span><b data-out="lmLossJs">–</b> / <span data-out="lmLossTorch">–</span></span></div>
        <div class="readout__row"><span>总耗时</span><span><b data-out="lmMsJs">–</b> / <span data-out="lmMsTorch">–</span></span></div>
        <div style="font-family:var(--mono);font-size:9px;letter-spacing:.1em;color:var(--panel-dim);margin-top:8px">手写 JS 生成</div>
        <div style="font-family:var(--serif);font-size:13.5px;line-height:1.55;color:var(--amber);margin:2px 0 7px" data-out="lmSampleJs">–</div>
        <div style="font-family:var(--mono);font-size:9px;letter-spacing:.1em;color:var(--panel-dim)">PyTorch 生成</div>
        <div style="font-family:var(--serif);font-size:13.5px;line-height:1.55;color:#74b3a9;margin-top:2px" data-out="lmSampleTorch">–</div>
      </div>
    </div>
    <div class="lab__span" style="font-family:var(--mono);font-size:9.5px;color:var(--panel-dim);letter-spacing:.06em;line-height:1.7">
      每格格式：手写 JS / PyTorch。两边的初始化随机数不同，所以曲线形状不同；但同一个任务，终点一致。<br><span data-out="generated"></span>
    </div>
  </div>
</div>

<h3>四个反直觉的结论</h3>

<div class="terms">
  <dl>
    <dt>结论一 · 终点完全一致</dt>
    <dd>最终损失 <b data-out="tMoonsLossJs">–</b> vs <b data-out="tMoonsLossTorch">–</b>，准确率都是 100%。<strong>框架没有魔法</strong>：同样的数据、同样的结构、同样的超参，收敛到同一个解。</dd>
    <dt>结论二 · 小网络上，PyTorch 反而更慢</dt>
    <dd>每轮 <b data-out="tMoonsStepJs">–</b> vs <b data-out="tMoonsStepTorch">–</b>，慢了 <b data-out="tMoonsRatio">–</b> 倍。原因很朴素：105 个参数的一次训练只有几万次浮点运算，而每调用一次 <span class="code-inline">nn.Linear</span> 都有微秒级的调度开销，400 轮 × 3 层 × 2 次（前向+反向）累积起来就超过了计算本身。你手写的那一个 <span class="code-inline">for</span> 循环没有这份税。</dd>
    <dt>结论三 · 到 1.7 万参数，框架开始反超</dt>
    <dd>诗模型：<b data-out="tLmTimeJs">–</b> vs <b data-out="tLmTimeTorch">–</b>。计算量终于盖过了调度开销。交叉点到底在哪？第五节把它测出来了。</dd>
    <dt>结论四 · 真正的差距在"矩阵够不够大"</dt>
    <dd>1024×1024 的矩阵乘，1 线程 <b data-out="thMat1">–</b>（<span data-out="thGflops1">–</span>），6 线程 <b data-out="thMat6">–</b>（<span data-out="thGflops6">–</span>）——<strong>快约 3 倍</strong>。但同一个进程里，那个 105 参数的小网络用 6 线程反而更慢（<b data-out="thTiny1">–</b> → <b data-out="thTiny6">–</b>），同步开销吃掉了全部收益。</dd>
  </dl>
</div>

<div class="note warn"><b>CPU 学习者最该记住的一句</b>并行不是免费的。<strong>只有当一块计算大到一个线程"喂不饱"时，多线程才有意义。</strong>你在 CPU 上做实验，先问"这块矩阵有多大"，再问"要不要开线程"。</div>

<h2>三、CPU 上真正决定快慢的三件事</h2>

<ol>
  <li><strong>batch 大小。</strong>把 260 个样本一次喂成 260×2 的矩阵，比循环 260 次快一个数量级以上。每次算子调用有固定开销，而大矩阵能让 BLAS 用满 SIMD 指令和多核。这也是为什么第 06 章的实验用"全批量"训练——数据小的时候，批量越大越划算。</li>
  <li><strong>矩阵尺寸。</strong>决定你能否吃到多线程和缓存。512×512 以下，往往单线程更快；2048 以上，多线程才开始线性加速。</li>
  <li><strong>内存带宽。</strong>大模型推理的瓶颈不是算力，是带宽：每个 token 都要把全部参数从内存读一遍。70B 参数 fp16 = 140 GB，你的 DDR4 双通道约 40 GB/s，于是<em>每个 token 至少 3.5 秒</em>——不管 CPU 有多少个核。</li>
</ol>

<h2>四、算力账本：这台机器能干什么</h2>

<p>下面这个实验会在你的浏览器里真的跑一段矩阵乘法，测出这台机器的实际算力，然后推算五个任务的耗时。前两个是课程里的实验（实测值），后三个是外推。</p>

<div class="lab" data-lab="cpucost">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 A</b> · 你的 CPU 算力账本</span>
    <span class="lab__status" data-el="status">未测量</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="chart" class="is-wide" style="aspect-ratio:2.35/1"></canvas>
    </div>
    <div class="lab__span" style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start">
      <button class="btn btn--solid" data-el="bench">测一测这台机器</button>
      <div class="readout" style="flex:1;min-width:260px">
        <div class="readout__row"><span>实测算力（纯 JS 朴素循环）</span><b data-out="gflops">–</b></div>
        <div class="readout__row"><span>一次乘加耗时</span><span data-out="perop">–</span></div>
        <div class="readout__row"><span>测量负载</span><span data-out="runs">–</span></div>
      </div>
    </div>
    <div class="lab__span readout readout--table" data-el="table" style="font-size:11px">
      <div class="readout__row" style="color:var(--panel-dim)"><span>任务</span><span>你的 JS</span><span>BLAS 估算</span></div>
    </div>
  </div>
  <div class="lab__foot"><p>算力按"纯 JS 的朴素三重循环"实测，比 BLAS 慢 20–50 倍是正常的——那不是 CPU 不行，是没用上向量化指令和多线程。<strong>所以"我的 CPU 能不能训大模型"这个问题，答案从来不取决于 CPU 型号，而取决于矩阵尺寸和实现方式。</strong></p></div>
</div>

<h2>五、交叉点：什么时候该把代码交给框架</h2>

<p>"1.7 万参数时两边打平"这句话，其实可以测得更准。把任务形状固定（2 → h → h → 1，batch 32），只改宽度 h，从 37 个参数一路扫到 6.7 万个，两边各跑 150 毫秒，记录每步训练的耗时。</p>

<div class="lab" data-lab="crossover">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实测</b> · 每步耗时 vs 参数量</span>
    <span class="lab__status">2→h→h→1 · batch 32</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="canvas" style="aspect-ratio:2.2/1"></canvas>
    </div>
    <div class="lab__span readout readout--dense">
      <div class="readout__row"><span>交叉点</span><b data-out="cross">–</b></div>
      <div class="readout__row"><span>105 参数 · 手写</span><span data-out="smallJs">–</span></div>
      <div class="readout__row"><span>105 参数 · PyTorch</span><span data-out="smallTorch">–</span></div>
      <div class="readout__row"><span>小模型谁更快</span><b data-out="smallRatio">–</b></div>
      <div class="readout__row"><span>6.7 万参数 · 手写</span><span data-out="bigJs">–</span></div>
      <div class="readout__row"><span>6.7 万参数 · PyTorch</span><span data-out="bigTorch">–</span></div>
      <div class="readout__row"><span>大模型谁更快</span><b data-out="bigRatio">–</b></div>
    </div>
  </div>
  <div class="lab__foot"><p>两个轴都是对数刻度，所以"直"和"平"分别意味着：手写的耗时随参数量线性增长，PyTorch 的耗时基本是个常数。<strong>两条线的形状，比它们的交点更重要。</strong></p></div>
</div>

<p>三条读法：</p>

<ol>
  <li><strong>手写的那条线是直的。</strong>参数量从 37 涨到 66,817（约 1800 倍），每步耗时从 0.035 ms 涨到 13 ms（约 370 倍）——双对数坐标上是一条斜线。因为你的代码只做运算，没有额外开销。</li>
  <li><strong>PyTorch 那条线几乎是平的。</strong>大约 1 ms/步，到 6.7 万参数也才 1.3 ms。这不是它"慢"，而是它每步要付一笔固定成本：算子调度、Python 循环、Adam 对每个张量逐一更新。计算量小的时候，这笔固定成本就是全部。</li>
  <li><strong>两条线在约 6 千参数处相交。</strong>左边手写更快（105 个参数时快约 20 倍），右边框架更快（6.7 万参数时快约 10 倍），而且差距随规模继续拉大——因为 BLAS 会用 SIMD 和多线程，而你那个朴素三重循环不会。</li>
</ol>

<div class="note"><b>所以到底该用哪个</b>看规模，不看信仰。<em>学习、验证想法、小数据实验</em> → 手写更快、更透明，这也是这门课全程用 JS 的原因；<em>真实模型（百万参数起）</em> → 框架是唯一选择，因为你不可能手写一个能跑满多核的矩阵乘。</div>

<div class="note warn"><b>关于这个数字的诚实说明</b>交叉点的位置取决于实现质量。这里的手写版是"朴素三重循环 + Float64Array"，PyTorch 是"BLAS + float32 + 多线程"。把任意一边换掉（JS 换 WASM、PyTorch 调大 batch），交叉点都会移动。<strong>这个实验教你的不是"6000"这个数，而是"怎么量"。</strong></div>

<h2>六、CPU 实战八条</h2>

<ol>
  <li><strong>先量，再调。</strong>打印每 100 步的耗时和 loss，比盯着 loss 有用。每步 1.4 ms 还是 14 ms，决定了你该调 batch 还是调模型。</li>
  <li><strong>小模型关掉多线程。</strong><span class="code-inline">torch.set_num_threads(1)</span> 常常更快——上面的实测就是证据。</li>
  <li><strong>batch 是 CPU 上最有效的旋钮。</strong>内存放得下就加大，别用 <span class="code-inline">batch=1</span> 循环。</li>
  <li><strong>用 float32。</strong>bf16/fp16 在大多数 CPU 上没有加速，还可能更慢（缺原生指令时会被模拟）。</li>
  <li><strong>推理时加 <span class="code-inline">with torch.no_grad():</span></strong>，省掉计算图的构建和存储。</li>
  <li><strong>Windows 上别开 DataLoader 多进程。</strong><span class="code-inline">num_workers&gt;0</span> 会 spawn 进程，小数据集上纯亏；直接切片喂给模型更快。</li>
  <li><strong>别追 SOTA 模型。</strong>ResNet-50 在 CPU 上单图几十毫秒，训练一轮 ImageNet 要几天。入门阶段用 MLP、小 CNN、字符级模型——它们的数学和 GPT 完全一样。</li>
  <li><strong>想跑 7B 模型？走量化。</strong>int4 量化把 7B 压到约 4 GB，一台 32 GB 内存的笔记本能跑，但每秒只有几个 token。这就是带宽账的必然结果。</li>
</ol>

<h2>七、这些数字是怎么来的</h2>

<p>这一页的所有实测值都由两个脚本生成，你可以自己重跑一遍，页面会跟着更新：</p>

<pre class="code" data-label="复现">python tools/pytorch_cpu.py          <span class="c"># 打印报告：双月牙 + 诗模型 + 线程基准</span>
python tools/pytorch_cpu.py --json tools/measured.json
node tools/make_measured.mjs         <span class="c"># 跑 JS 侧同样的实验，合并写入 assets/js/measured.js</span></pre>

<p>脚本的设计约束就是"只有 CPU"：数据 260 个点 / 300 个字，模型 105 / 17686 个参数，全程 float32、单进程、固定种子，整个基准跑完约 2 秒。想验证"同一件事两种写法"，不需要显卡，也不需要等。</p>

<div class="lede-quote">框架不是魔法，是一层把矩阵运算、自动微分、内存管理都做对了的封装。你手写过一遍之后，再去看它的源码，会发现里面全是你认识的东西。<cite>附录 A 的结论</cite></div>
`
  }
];
