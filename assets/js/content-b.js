/* ============================================================================
 * 课程内容（下）：05–08 章
 * ========================================================================== */

export const CHAPTERS_B = [
  /* ------------------------------------------------------------------ 05 */
  {
    id: 'neural-net',
    no: '06',
    kicker: '第六章 · BUILD A NETWORK',
    title: '手写一个神经网络：30 行前向，30 行反向',
    lede: '这一章没有任何黑箱。你会看到每一层怎么算、梯度怎么回传、参数怎么被改，然后用这套代码训练一个真正能分类的网络。',
    body: `
<p>把第 04 章的神经元排成列，就得到了神经网络。三个词定义它的形状：</p>

<div class="terms">
  <dl>
    <dt>层（layer）</dt><dd>一列神经元。相邻两层之间全连接：上一层的每个输出，都连到下一层的每个输入。</dd>
    <dt>宽度（width）</dt><dd>每层有多少个神经元。宽度决定"一层里能同时画几条线"。</dd>
    <dt>深度（depth）</dt><dd>有多少层。深度决定"能把线条组合到多复杂的形状"。</dd>
  </dl>
</div>

<p>这三样<b>都不是训练出来的</b>。它们是你（工程师）事先定好的，叫<strong>超参数</strong>。训练只改变权重和偏置。这是初学者最容易混的一点：<em>你设计结构，数据决定数值。</em></p>

<h2>一、前向传播：把一次乘法加法的洪水推过去</h2>

<p>每一层做的事，用矩阵写出来只有一行：</p>

<div class="formula">a⁽ˡ⁾ = f( W⁽ˡ⁾ · a⁽ˡ⁻¹⁾ + b⁽ˡ⁾ )<small>W 是矩阵，a 是向量，f 是激活函数。第 l 层的输出，就是第 l+1 层的输入</small></div>

<p>一个 2 → 8 → 1 的网络，第一层的 W 是 8×2 的矩阵（16 个数），第二层是 1×8（8 个数），加上 9 个偏置，一共 <strong>33 个参数</strong>。就这么点数。大模型的"参数量"是同一件事，只是矩阵大得多、层多得多。</p>

<p>前向传播的代码，核心就是一个双重循环：</p>

<pre class="code" data-label="前向传播 · 一层">for (let j = 0; j &lt; 输出宽度; j++) {
  let z = b[j];                          <span class="c">// 从偏置开始</span>
  for (let i = 0; i &lt; 输入宽度; i++)
    z += W[j * 输入宽度 + i] * a[i];      <span class="c">// 加权求和</span>
  a_next[j] = Math.tanh(z);              <span class="c">// 激活</span>
}</pre>

<p>真实框架里这一行是 <span class="code-inline">x @ W.T + b</span>，靠 GPU 并行。但数学上，它和你看到的这个循环一模一样。</p>

<h2>二、反向传播：把"谁的错"分摊回去</h2>

<p>输出层错了，我们知道错多少（损失）。但隐藏层里那 8 个神经元，谁的错？反向传播的回答是：<strong>按权重分摊</strong>。某个权重越大，它对错误的责任越大，它的梯度就越大。</p>

<p>用链式法则写出来，只有三个公式：</p>

<div class="formula">
δ<sub>输出</sub> = p − y<br>
dW = δ · a<sub>上一层</sub><sup>T</sup><br>
δ<sub>上一层</sub> = W<sup>T</sup>δ ⊙ f′(a)<small>⊙ 是逐元素相乘。注意第一行：输出层的梯度恰好就是 p − y</small>
</div>

<p>第二条是"责任分摊"：把 δ 按 W 的大小加权，反向传回上一层。第三条乘上激活函数的导数——这就是为什么激活函数必须可导。</p>

<pre class="code" data-label="反向传播 · 一层">delta = dOut;
for (层 = 最后一层; 层 &gt;= 0; 层--) {
  dW += delta ⊗ a_prev;        <span class="c">// 这一层的权重该负多少责任</span>
  db += delta;
  if (层 &gt; 0) {
    delta = W.T · delta;       <span class="c">// 传回上一层</span>
    delta *= f'(a_prev);       <span class="c">// 乘激活函数的导数</span>
  }
}</pre>

<p>这就是全部。没有魔法，没有"AI 在想什么"。一段二十行的循环，跑在几万张显卡上，就成了今天的大模型。</p>

<h2>三、为什么必须用反向传播？</h2>

<p>你可能会想：求梯度，直接用数值微分不就行了——把每个参数加一点，看损失变多少。可以，但代价是：<strong>每个参数都要完整跑一次前向</strong>。1750 亿参数，就是 1750 亿次前向。反向传播的聪明之处在于，它用<em>一次</em>前向 + <em>一次</em>反向，就算出了<strong>所有</strong>参数的梯度。这是深度学习能存在的工程前提。</p>

<div class="note"><b>我们真的验证过</b>这个平台的 <span class="code-inline">nn.js</span> 里有一个 <span class="code-inline">numericGradCheck()</span>：它随机挑几个参数，用数值微分算一遍梯度，再和反向传播的结果对比。当前误差约 <span class="code-inline">2.6e-11</span>——比浮点精度高一点点的噪声。这是所有深度学习框架发布前都会做的检查。</div>

<h2>实验 05 · 训练一个真正的网络</h2>

<p>顶部是当前模型的结构图，它会随你调整宽度、深度实时重画。中间左边是决策边界（网络认为哪里是红类、哪里是青类），右边是损失曲线。先看默认的"双月牙"，直接点"训练"。</p>

<div class="lab" data-lab="mlp">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 05</b> · 神经网络训练台</span>
    <span class="lab__status" data-el="status">就绪</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="arch" class="arch--compact" style="aspect-ratio:4.4/1"></canvas>
    </div>
    <div class="lab__grid2 lab__span">
      <div class="lab__stage">
        <canvas data-el="canvas" class="is-square"></canvas>
        <span class="stage__cap">决策边界：金色 = 判为红类，青 = 判为青类</span>
      </div>
      <div class="lab__stage">
        <canvas data-el="loss"></canvas>
        <span class="stage__cap">损失曲线（横轴：训练轮数）</span>
      </div>
    </div>
    <div class="lab__ctls-4 lab__span">
      <div class="ctl">
        <span class="ctl__top"><span class="ctl__label">数据集</span></span>
        <div class="seg" role="group" aria-label="数据集">
          <button data-el="ds" data-d="gauss">线性</button>
          <button data-el="ds" data-d="moons" class="is-on">双月牙</button>
          <button data-el="ds" data-d="circle">圆环</button>
          <button data-el="ds" data-d="spiral">螺旋</button>
        </div>
      </div>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">隐藏层宽度</span><span class="ctl__val" data-out="wv">8</span></span>
        <input type="range" data-el="width" min="1" max="16" step="1" value="8" aria-label="隐藏层宽度"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">隐藏层深度</span><span class="ctl__val" data-out="dv">2</span></span>
        <input type="range" data-el="depth" min="1" max="3" step="1" value="2" aria-label="隐藏层深度"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">学习率 η</span><span class="ctl__val" data-out="lrv">0.03</span></span>
        <input type="range" data-el="lr" min="0.005" max="0.3" step="0.005" value="0.03" aria-label="学习率"></label>
      <div class="readout">
        <div class="readout__row"><span>参数量</span><span data-out="params">–</span></div>
        <div class="readout__row"><span>损失</span><span data-out="loss">–</span></div>
        <div class="readout__row"><span>准确率</span><span data-out="acc">–</span></div>
        <div class="readout__row"><span>已训练轮数</span><span data-out="epoch">0</span></div>
      </div>
    </div>
    <div class="lab__span btn-row">
      <button class="btn btn--solid" data-el="train">开始训练</button>
      <button class="btn" data-el="step">训练 20 轮</button>
      <button class="btn" data-el="reset">重置参数</button>
      <button class="btn btn--ghost" data-el="newseed">重新初始化</button>
    </div>
  </div>
  <div class="lab__foot"><p>训练时留意右侧那四个读数：参数量、损失、准确率、轮数。它们全部由同一个网络、同一次训练算出来——<strong>参数量是结构定的，损失和准确率是数据定的</strong>。第 08 章会把这条流水线放大成一个完整的训练循环。</p></div>
</div>

<div class="note"><b>四个观察任务</b>
① 数据集选"双月牙"，把宽度调到 <b>1</b>，点训练，等 400 轮。准确率卡在 50% 左右——因为整个网络仍等价于一条直线（欠拟合）。<br>
② 调回宽度 8、深度 2，重新初始化再训练。看决策边界怎样从一条直线"卷"成月牙的形状。<br>
③ 换成"双螺旋"，宽度保持 8。你会发现边界开始破碎——这时把宽度加到 16，或者把深度加到 3，再训一次。<br>
④ 把学习率拉到 0.3 以上，看损失曲线怎样剧烈震荡甚至变成 NaN（数值爆炸）。</div>

<h2>四、你刚刚做完了什么</h2>

<p>你刚刚完成了一个完整的监督学习闭环：<strong>数据 → 前向 → 损失 → 反向 → 更新</strong>，重复了几百次。这个循环和训练 GPT-4 用的是同一个循环，区别只在三处：网络大了 10⁹ 倍，数据多了 10⁷ 倍，以及——他们用的不是 SGD，是 Adam（代码里也有，默认已经开着）。</p>

<p>还有一件事值得注意：<em>你没有告诉网络"月牙是弯的"</em>。你只给了它 260 个点和标签，它自己找到了那组把两类分开的参数。这些参数就是"知识"的全部载体。下一章，我们把参数量放大到真实尺度。</p>

<div class="note"><b>想看看同一段代码在框架里长什么样？</b>附录 A 把它逐行翻译成了 PyTorch，并在同一台只有 CPU 的机器上做了实测对照——结论有点反直觉：这个 105 个参数的小网络，PyTorch 反而比手写慢约 3 倍。<a href="#/pytorch" style="color:var(--accent-2);border-bottom:1px solid currentColor">去附录 A →</a></div>
`
  },

  /* ------------------------------------------------------------------ 06 */
  {
    id: 'parameters',
    no: '07',
    kicker: '第七章 · PARAMETERS AT SCALE',
    title: '大模型参数：把几十亿个数一遍',
    lede: '"70B 参数"不是营销词，是一道可以手算的算术题。学会这道题，你就能自己估算任何一个模型的显存、训练成本和推理速度。',
    body: `
<p>第 06 章那个 2→8→8→1 的网络有 <strong>105 个参数</strong>。GPT-3 有 <strong>1750 亿</strong>。差了约 17 亿倍。这个差距听起来不可思议，但拆开看，它只来自四个数字：<em>层数 L、宽度 d、词表大小 V、上下文长度 ctx</em>。</p>

<h2>一、参数藏在哪些矩阵里</h2>

<p>现代大模型几乎都是 Transformer 的"解码器堆叠"。它的参数分成四堆：</p>

<div class="terms">
  <dl>
    <dt>词嵌入（Embedding）</dt><dd>一张 V × d 的表。词表里每个 token 对应一行 d 维向量。<strong>这是"每个字长什么样"的全部知识入口。</strong></dd>
    <dt>位置嵌入（Position）</dt><dd>ctx × d。告诉模型"第几个位置"。</dd>
    <dt>每个 Transformer 块</dt><dd>注意力：4 个 d×d 矩阵（Q、K、V、输出投影）= 4d²；前馈网络：d→4d→d = 8d²；两个 LayerNorm 和偏置 ≈ 13d。<strong>合计每层 12d² + 13d。</strong></dd>
    <dt>输出头（LM Head）</dt><dd>d × V，把隐藏向量映射回词表上的概率分布。常与词嵌入共享权重（tied），省掉 V·d。</dd>
  </dl>
</div>

<div class="formula">
N ≈ V·d + ctx·d + L·(12d² + 13d)<small>背下这个公式，你就掌握了估算任何 LLM 参数量的能力（真实模型的中间层常不是 4d，误差约 5%，够用了）</small>
</div>

<p>注意 d² 这一项。<strong>参数量对宽度是平方关系</strong>：宽度翻倍，参数量大约翻四倍。这就是为什么"更宽"比"更深"贵得多，也是为什么现在的模型都在 d = 4096 ∼ 8192 这个区间里做权衡。</p>

<h2>实验 06 · 参数计算器（结构实时重绘）</h2>

<p>拖动下面的滑块，上方的模型结构图会实时重画：块的数量跟着 L 变，块的宽度跟着 d 变，词表条的厚度跟着 V 变。右边是参数量的分解——你会直观看到<strong>钱花在哪里</strong>。</p>

<div class="lab" data-lab="gpt">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 06</b> · 把大模型拆开</span>
    <span class="lab__status" data-el="status">–</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="arch" style="aspect-ratio:2.9/1"></canvas>
    </div>
    <div class="lab__span btn-row">
      <button class="btn" data-el="preset" data-p="gpt2">GPT-2 124M</button>
      <button class="btn" data-el="preset" data-p="llama8">Llama-3 8B</button>
      <button class="btn" data-el="preset" data-p="gpt3">GPT-3 175B</button>
      <button class="btn" data-el="preset" data-p="qwen">Qwen-2.5 72B</button>
      <button class="btn btn--ghost" data-el="expand">展开一个块 ▸</button>
    </div>
    <div class="lab__ctls-4 lab__span">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">宽度 d</span><span class="ctl__val" data-out="dv">4096</span></span>
        <input type="range" data-el="d" min="256" max="16384" step="128" value="4096" aria-label="模型宽度"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">层数 L</span><span class="ctl__val" data-out="lv">32</span></span>
        <input type="range" data-el="L" min="2" max="96" step="1" value="32" aria-label="层数"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">词表 V</span><span class="ctl__val" data-out="vv">128000</span></span>
        <input type="range" data-el="V" min="1000" max="256000" step="1000" value="128000" aria-label="词表大小"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">上下文 ctx</span><span class="ctl__val" data-out="ctxv">8192</span></span>
        <input type="range" data-el="ctx" min="512" max="131072" step="512" value="8192" aria-label="上下文长度"></label>
    </div>
    <div class="lab__span readout readout--dense">
      <div class="readout__row"><span>总参数</span><b data-out="total">–</b></div>
      <div class="readout__row"><span>每个块</span><span data-out="perLayer">–</span></div>
      <div class="readout__row"><span>词嵌入</span><span data-out="emb">–</span></div>
      <div class="readout__row"><span>推理显存 fp16</span><span data-out="memInfer">–</span></div>
      <div class="readout__row"><span>训练显存（Adam）</span><span data-out="memTrain">–</span></div>
      <div class="readout__row"><span>训练 token 数</span><span data-out="tokens">–</span></div>
      <div class="readout__row"><span>训练算力</span><span data-out="flops">–</span></div>
      <div class="readout__row"><span>1000 token 推理</span><span data-out="inferTime">–</span></div>
    </div>
    <div class="lab__span" data-el="bars" style="display:flex;flex-direction:column;gap:7px"></div>
  </div>
  <div class="lab__foot"><p data-el="insight">提示：把 d 从 4096 拖到 8192，参数量会变成约 4 倍——因为注意力和前馈都是 d² 的。</p></div>
</div>

<div class="note"><b>观察任务</b>① 点 GPT-3 预设，记住总参数。② 只把层数 L 从 96 降到 48，参数量大约怎么变？（线性）③ 只把 d 减半，参数量怎么变？（约 1/4）④ 点"展开一个块"，看那 12d² 具体长什么样。⑤ 把 ctx 从 8192 拉到 131072，注意<strong>总参数几乎没变，但训练显存和注意力计算量暴涨</strong>——这是长上下文贵的原因。</div>

<h2>二、参数量决定了什么</h2>

<p>四个可以直接算的后果：</p>

<ul>
  <li><strong>显存</strong>：推理时 fp16 每参数 2 字节，70B ≈ 140 GB，需要两张 80G 卡；int4 量化后约 35 GB，一张卡就能跑。</li>
  <li><strong>训练显存</strong>：还要存梯度、Adam 的一阶二阶动量、激活值。<em>粗略 16 字节/参数</em>，175B 就是 2.8 TB，必须切分到上千张卡上。</li>
  <li><strong>训练数据</strong>：Chinchilla 的经验法则是每个参数配 20 个 token。70B 模型需要 1.4 万亿 token。</li>
  <li><strong>训练算力</strong>：约 6 × N × D 次浮点运算（前向 2ND，反向 4ND）。175B × 300B token ≈ 3×10²³ FLOPs。</li>
</ul>

<p>下面这张对照表可以帮你建立数量级直觉：</p>

<div class="terms">
  <dl>
    <dt>我们的小网络</dt><dd>105 个参数 · 一部手机就能训 · 训练时间：0.3 秒</dd>
    <dt>GPT-2 small</dt><dd>1.24 亿 · 一张游戏显卡 · 约 40 GB 文本 · 几天</dd>
    <dt>Llama-3 8B</dt><dd>80 亿 · 8 张 H100 · 15 万亿 token · 数百万 GPU 小时</dd>
    <dt>GPT-3</dt><dd>1750 亿 · 数千张卡 · 3000 亿 token · 数百万美元</dd>
    <dt>前沿模型</dt><dd>数千亿到数万亿（MoE 架构）· 数万张卡 · 千万美元级</dd>
  </dl>
</div>

<h2>三、参数多 = 更聪明吗？</h2>

<p>不完全是。参数是<strong>容量</strong>，不是智能。三个反例：</p>

<ol>
  <li><strong>一个 1750 亿参数的随机初始化模型，什么都不会。</strong>能力来自参数的<em>取值</em>，而取值来自训练。</li>
  <li><strong>参数太多而数据太少，会过拟合。</strong>模型把训练集背下来，在新数据上一塌糊涂。</li>
  <li><strong>同样的参数量，数据质量和训练方法能差出一个数量级的表现。</strong>这就是为什么各家的"配方"是核心机密。</li>
</ol>

<p>更准确的说法是：<em>参数量决定了能力的上限，数据与训练决定了你离上限有多近。</em> 这就是 scaling law 的全部含义——它不是魔法，是经验曲线。</p>

<div class="note warn"><b>"参数量"和"模型大小"不是一回事</b>MoE（混合专家）模型总参数可能是 671B，但每个 token 只激活 37B。所以宣传里的"总参数"和"激活参数"要分开看：前者决定显存，后者决定速度。</div>

<p>下一章，我们把最后一个空白填上：这些参数，到底是怎么被"训"出来的？</p>
`
  },

  /* ------------------------------------------------------------------ 07 */
  {
    id: 'training',
    no: '08',
    kicker: '第八章 · WHAT TRAINING MEANS',
    title: '训练模型：四步循环，一万次重复',
    lede: '训练不是一个动作，是一个循环。理解了循环，你就理解了大模型公司为什么需要那么多显卡、那么多数据，以及为什么"训练一次"要几个月。',
    body: `
<p>把前面所有章节收拢，训练一个模型就是下面这四步，重复很多很多次：</p>

<div class="cards" style="grid-template-columns:repeat(2,1fr)">
  <div class="card"><div class="card__tag">STEP 1 · FORWARD</div><h4>前向</h4><p>取一小批数据（batch），逐层算出预测值。</p></div>
  <div class="card"><div class="card__tag">STEP 2 · LOSS</div><h4>算损失</h4><p>用交叉熵或均方误差，把"错得多离谱"压成一个数。</p></div>
  <div class="card"><div class="card__tag">STEP 3 · BACKWARD</div><h4>反向</h4><p>用链式法则，算出每个参数的梯度。</p></div>
  <div class="card"><div class="card__tag">STEP 4 · UPDATE</div><h4>更新</h4><p>θ ← θ − η·∇L（或 Adam 的自适应版本）。回到第 1 步。</p></div>
</div>

<pre class="code" data-label="训练循环 · 完整形状">for (epoch = 0; epoch &lt; 总轮数; epoch++) {
  for (batch of 数据.shuffle().chunks(batchSize)) {
    pred = model.forward(batch.x);          <span class="c">// 1 前向</span>
    loss = crossEntropy(pred, batch.y);     <span class="c">// 2 损失</span>
    grads = model.backward(loss);           <span class="c">// 3 反向</span>
    optimizer.step(grads);                  <span class="c">// 4 更新</span>
  }
}</pre>

<p>三个名词，经常被混用：</p>
<ul>
  <li><strong>step（步）</strong>：处理完一个 batch、更新一次参数。GPT-3 训练了约 50 万步。</li>
  <li><strong>batch（批）</strong>：一次同时处理多少条样本。大的更稳但更吃显存，常见 512 ~ 400 万 token。</li>
  <li><strong>epoch（轮）</strong>：把整个数据集看一遍。大模型通常<em>连一个 epoch 都跑不完</em>——数据太多，看一遍要几个月。</li>
</ul>

<h2>语言模型在训练什么？</h2>

<p>这是最反直觉、也最值得反复讲的一点：<strong>GPT 的训练任务只有一个——预测下一个 token。</strong></p>

<p>给它"床前明月"，让它预测下一个字。答案是"光"。错了就调参数。就这样，用几万亿个 token 重复几百万次。没有人标注"什么是诗"、"什么是逻辑"、"什么是因果"——这些能力是<em>为了把下一个字猜得更准</em>而被迫长出来的副产品。这就是"涌现"。</p>

<p>所以语言模型的损失叫<strong>困惑度</strong>（perplexity）：模型在下一个 token 上有多"困惑"。损失 1.8 大致相当于"平均在 6 个候选字之间犹豫"。</p>

<h2>实验 07 · 训练一个会写歪诗的小模型</h2>

<p>下面这个模型和 GPT 是同一个架构思路（输入 → 全连接 → 输出词表概率），只是小了一百万倍：词表只有一百多个字，层只有一层，参数十几万。它读的是十二首唐诗。点"训练 200 步"，看它从乱码变成"像诗的东西"。</p>

<div class="lab" data-lab="lm">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 07</b> · 字符级语言模型</span>
    <span class="lab__status" data-el="status">未训练</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="loss"></canvas>
    </div>
    <div class="ctls">
      <div class="readout">
        <div class="readout__row"><span>参数量</span><span data-out="params">–</span></div>
        <div class="readout__row"><span>词表大小</span><span data-out="vocab">–</span></div>
        <div class="readout__row"><span>已训练步数</span><span data-out="steps">0</span></div>
        <div class="readout__row"><span>当前损失</span><span data-out="loss">–</span></div>
        <div class="readout__row"><span>已读字符</span><span data-out="seen">0</span></div>
      </div>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">采样温度</span><span class="ctl__val" data-out="tempv">0.70</span></span>
        <input type="range" data-el="temp" min="0.1" max="1.5" step="0.05" value="0.7" aria-label="采样温度"></label>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="train200">训练 200 步</button>
        <button class="btn" data-el="train800">训练 800 步</button>
        <button class="btn" data-el="sample">再写一首</button>
        <button class="btn btn--ghost" data-el="reset">重置</button>
      </div>
    </div>
  </div>
  <div class="lab__body lab__body--stack" style="padding-top:0">
    <div class="readout" style="min-height:76px">
      <div style="font-family:var(--mono);font-size:10px;letter-spacing:.1em;color:var(--panel-dim);margin-bottom:5px">模型生成的"诗"（以「床前」开头）</div>
      <div style="font-family:var(--serif);font-size:20px;line-height:1.6;color:var(--amber);letter-spacing:.06em" data-out="poem">（还没有训练）</div>
    </div>
  </div>
  <div class="lab__foot"><p>每一步它只看到 32 个样本、每个样本 3 个字的上下文。它<strong>不知道什么是押韵</strong>，也没有"诗"的概念——它只是学会了在"明月"之后，哪个字出现的概率最高。</p></div>
</div>

<div class="note"><b>三个必须亲眼看到的阶段</b>
① <b>0 步</b>：输出是均匀随机的字，因为参数是随机的。这就是"未经训练的模型"——它什么都不懂，但结构已经完备。<br>
② <b>200 步</b>：开始出现「明月光」「思故乡」这类片段，但句子会突然跳到另一首诗。它在学<em>局部搭配</em>。<br>
③ <b>1000 步以上</b>：损失接近 0，生成内容几乎一字不差地复现训练集。这不是"变聪明了"，这是<strong>过拟合</strong>——它把十二首诗背下来了。大模型训练中最难的事，就是既不让它考零分，也不让它背答案。</div>

<h2>训练失败的三种经典方式</h2>

<div class="terms">
  <dl>
    <dt>学习率太大</dt><dd>损失震荡、发散、变成 NaN。你在第 06 章已经见过了。</dd>
    <dt>过拟合</dt><dd>训练损失一路下降，验证损失开始上升。你刚才也见过了。</dd>
    <dt>数据问题</dt><dd>脏数据、重复数据、标签错误。模型会忠实地学会这些错误——而且学得比正确的东西更牢。</dd>
  </dl>
</div>

<h2>但真正的"训练一个大模型"还有三步</h2>

<p>这一章讲的是<strong>预训练</strong>（pre-training）：在大量文本上做下一个 token 预测。它只完成了"读万卷书"。要变成你能用的助手，还有：</p>

<ol>
  <li><strong>监督微调（SFT）</strong>：用人写的"问题—好答案"对，教它按对话格式回答。</li>
  <li><strong>偏好对齐（RLHF / DPO）</strong>：让人给多个回答排序，训练它更偏向人喜欢的那种。</li>
  <li><strong>推理优化</strong>：量化、蒸馏、KV cache、投机解码……让它跑得动、跑得快。</li>
</ol>

<p>但请注意：<em>这三步的数据量通常只有预训练的千分之一</em>。模型 99% 的"知识"来自预训练，也就是来自那个朴素得不能再朴素的循环。</p>
`
  },

  /* ------------------------------------------------------------------ 08 */
  {
    id: 'wrap-up',
    no: '15',
    kicker: '结课 · WRAP UP',
    title: '结课：把整张地图收起来',
    lede: '十五个章节，两个尺度：从 105 个参数的手写网络，到 1750 亿参数的工业模型。现在把它们串成一条线——你手里应该有一张能自己往下走的地图了。',
    body: `
<h2>全流程：从数据到智能</h2>

<div class="pathmap">
  <div class="pathmap__row"><span class="pathmap__no">数据</span><span class="pathmap__t">成千上万个 (x, y) 样本<small>数据的边界，就是模型能力的边界</small></span></div>
  <div class="pathmap__row"><span class="pathmap__no">结构</span><span class="pathmap__t">你设计的网络：层数、宽度、激活函数<small>超参数。人定，不被训练</small></span></div>
  <div class="pathmap__row"><span class="pathmap__no">参数</span><span class="pathmap__t">随机初始化的一大堆数 θ<small>此刻它什么都不会</small></span></div>
  <div class="pathmap__row"><span class="pathmap__no">循环</span><span class="pathmap__t">前向 → 损失 → 反向 → 更新<small>重复 10⁵ ~ 10⁷ 次；这才是"训练"</small></span></div>
  <div class="pathmap__row"><span class="pathmap__no">模型</span><span class="pathmap__t">训练好的参数 + 结构<small>一组数，冻结成一份能力。可以保存、复制、部署</small></span></div>
  <div class="pathmap__row"><span class="pathmap__no">推理</span><span class="pathmap__t">只做前向传播，一次，得到输出<small>不再更新参数。你每次对话都是这一步</small></span></div>
</div>

<h2>六句话</h2>
<ol>
  <li><strong>AI 不是写规则，是从数据里估参数。</strong>规则由人写，参数由优化器找。</li>
  <li><strong>学习 = 让损失变小。</strong>损失是唯一的方向标；梯度告诉你往哪边拧。</li>
  <li><strong>算法是菜谱，模型是那道菜。</strong>菜谱几 KB 可以开源，菜几个 GB 得自己炒。</li>
  <li><strong>一个神经元只会画一条直线。</strong>深度和非线性，是让它画出任意形状的唯一办法。</li>
  <li><strong>参数量是容量，不是智能。</strong>它决定上限，数据与训练决定你离上限多近。</li>
  <li><strong>训练就是四步循环。</strong>大模型和小模型之间没有本质区别，只有规模区别。</li>
</ol>

<h2>第二篇的六句话</h2>
<ol>
  <li><strong>Transformer 的核心是通信。</strong>让每个 token 先按相关性混合其他 token 的信息，再各自动手。代价是 O(n²)。</li>
  <li><strong>语言模型是接龙器。</strong>它输出的是概率分布，生成靠采样。温度调的是"稳定 ↔ 发散"。</li>
  <li><strong>幻觉来自目标函数。</strong>它被训练成"像人写的"，不是"说得对"。要它克制，得靠后训练。</li>
  <li><strong>扩散模型是在去噪，不是画画。</strong>一千个简单小步，胜过一个困难大步。</li>
  <li><strong>多模态的本质是同一个向量空间。</strong>图和文一旦可比，检索、描述、问答都是距离问题。</li>
  <li><strong>模型是大脑，harness 是身体和规矩。</strong>agent 的完成率，一半取决于模型，一半取决于那层调度。</li>
</ol>

<div class="note"><b>一条主线</b>如果把整门课压缩成一句：<em>所有现代 AI 都在做同一件事——用大量数据把参数调到"预测得准"，然后用不同的结构（注意力 / 去噪 / 对比）把这个"准"用到不同的模态上。</em></div>

<h2>自测：九道题</h2>

<div class="quiz" data-quiz>
  <div class="q" data-answer="1">
    <p class="q__stem"><b>Q1</b>训练一个神经网络时，下面哪个<em>不会</em>被梯度更新？</p>
    <div class="q__opts">
      <button class="q__opt">第一层的权重矩阵</button>
      <button class="q__opt">隐藏层的数量</button>
      <button class="q__opt">输出层的偏置</button>
      <button class="q__opt">词嵌入表里的数值</button>
    </div>
    <p class="q__exp">隐藏层的数量是<strong>超参数</strong>——它在训练开始前就定好了，决定网络的形状，不参与梯度更新。权重、偏置、嵌入都是参数。</p>
  </div>

  <div class="q" data-answer="2">
    <p class="q__stem"><b>Q2</b>一个单层（无隐藏层）的感知机，最不可能学会下面哪个函数？</p>
    <div class="q__opts">
      <button class="q__opt">AND（两者都为真才为真）</button>
      <button class="q__opt">OR（任一为真即为真）</button>
      <button class="q__opt">XOR（两者不同才为真）</button>
      <button class="q__opt">NOT（取反）</button>
    </div>
    <p class="q__exp">XOR 的两个类别无法被一条直线分开。单层感知机的决策边界永远是一条直线，所以它做不到——这正是 1969 年让神经网络进入寒冬的那个结论。</p>
  </div>

  <div class="q" data-answer="0">
    <p class="q__stem"><b>Q3</b>模型宽度 d 从 4096 增加到 8192，其他不变，参数量大约会：</p>
    <div class="q__opts">
      <button class="q__opt">变成约 4 倍</button>
      <button class="q__opt">变成约 2 倍</button>
      <button class="q__opt">基本不变</button>
      <button class="q__opt">变成约 16 倍</button>
    </div>
    <p class="q__exp">Transformer 每层的参数是 12d² + 13d，主导项是 d²。宽度翻倍 → 参数量约 4 倍。这也是为什么"更宽"比"更深"贵得多。</p>
  </div>

  <div class="q" data-answer="3">
    <p class="q__stem"><b>Q4</b>训练损失一路降到接近 0，但换一批新数据后效果很差。这是什么现象？</p>
    <div class="q__opts">
      <button class="q__opt">欠拟合</button>
      <button class="q__opt">梯度消失</button>
      <button class="q__opt">学习率太小</button>
      <button class="q__opt">过拟合</button>
    </div>
    <p class="q__exp">模型把训练集"背下来"了（包括噪声），所以训练损失很低，泛化很差。你在实验 07 里训练到 1000 步以上时，看到的就是这个——它开始一字不差地复现训练集里的诗。</p>
  </div>

  <div class="q" data-answer="2">
    <p class="q__stem"><b>Q5</b>GPT 类模型预训练时，本质上在做的任务是：</p>
    <div class="q__opts">
      <button class="q__opt">判断一段话是真是假</button>
      <button class="q__opt">把句子翻译成另一种语言</button>
      <button class="q__opt">根据前文预测下一个 token</button>
      <button class="q__opt">给文本打上情感标签</button>
    </div>
    <p class="q__exp">只有一个任务：下一个 token 预测。翻译、写作、推理这些能力，是为了把这个任务做得更好而"涌现"出来的副产品——没有人单独教过它。</p>
  </div>

  <div class="q" data-answer="1">
    <p class="q__stem"><b>Q6</b>为什么反向传播是必需的，而不能用数值微分（每个参数加一点点看损失变化）？</p>
    <div class="q__opts">
      <button class="q__opt">因为数值微分的结果不准确</button>
      <button class="q__opt">因为参数量太大，每个参数跑一次前向的成本无法承受</button>
      <button class="q__opt">因为数值微分只能用于凸函数</button>
      <button class="q__opt">因为 GPU 不支持数值微分</button>
    </div>
    <p class="q__exp">数值微分本身是准的（我们用它来验证反向传播），但它需要为<strong>每个参数</strong>跑两次前向。1750 亿参数就是 3500 亿次前向。反向传播用一次前向 + 一次反向，算出<em>所有</em>参数的梯度。</p>
  </div>

  <div class="q" data-answer="2">
    <p class="q__stem"><b>Q7</b>Transformer 里"除以 √d"的目的是什么？</p>
    <div class="q__opts">
      <button class="q__opt">让注意力权重的总和等于 1</button>
      <button class="q__opt">减少参数量</button>
      <button class="q__opt">把点积的方差拉回可控范围，避免 softmax 饱和、梯度消失</button>
      <button class="q__opt">让计算可以并行</button>
    </div>
    <p class="q__exp">维度越高，点积的方差越大，softmax 会被推到接近 one-hot 的饱和区，梯度几乎为零。除以 √d<sub>k</sub> 是把分数拉回一个"还能学习"的尺度。权重归一化是 softmax 本身做的事。</p>
  </div>

  <div class="q" data-answer="3">
    <p class="q__stem"><b>Q8</b>扩散模型的训练目标，本质上是在学什么？</p>
    <div class="q__opts">
      <button class="q__opt">学一个判别器，分辨真假图片</button>
      <button class="q__opt">学一个分类器，给图片打标签</button>
      <button class="q__opt">学一个编码器，把图片压成向量</button>
      <button class="q__opt">给定加噪后的图和时间步，预测加进去的噪声</button>
    </div>
    <p class="q__exp">损失就是 ‖ε − ε<sub>θ</sub>(x<sub>t</sub>, t)‖²。预测噪声等价于估计数据分布的分数（指向数据更密的方向），所以反向采样就是每一步朝"更像真实图像"的方向挪一点。</p>
  </div>

  <div class="q" data-answer="0">
    <p class="q__stem"><b>Q9</b>关于 agent 和 harness，下面哪个说法是错的？</p>
    <div class="q__opts">
      <button class="q__opt">模型自己会执行工具调用，harness 只负责记录日志</button>
      <button class="q__opt">harness 决定每一步往上下文里放什么，窗口满了要压缩</button>
      <button class="q__opt">停止条件（最大步数、连续失败）必须由 harness 判断</button>
      <button class="q__opt">工具权限不能交给模型自己决定</button>
    </div>
    <p class="q__exp">模型只会输出 token，它无法执行任何东西。真正的文件读写、网络请求都由 harness 完成，模型输出的只是一段"调用意图"。这也是为什么 agent 的能力上限同时取决于模型和那层工程。</p>
  </div>
</div>

<div class="note" data-quiz-score style="display:none"><b>得分</b><span data-out="score">–</span></div>

<h2>接下来往哪走</h2>

<div class="cards">
  <div class="card"><div class="card__tag">基础</div><h4>三件数学</h4><p>线性代数（矩阵乘法就是前向）、微积分（链式法则就是反向）、概率（交叉熵就是最大似然）。不需要学完再用，边用边补。</p></div>
  <div class="card"><div class="card__tag">工具</div><h4>PyTorch</h4><p>把本课程的 nn.js 换成 torch.nn，把 backward 换成 autograd。你会发现自己已经懂了框架里的每一行。</p></div>
  <div class="card"><div class="card__tag">动手</div><h4>三个项目</h4><p>从零训练一个 MNIST 分类器；微调一个小语言模型；复现一篇论文的核心实验。按这个顺序。</p></div>
</div>

<p class="lede-quote">不要从"调包"开始，要从"手写一遍"开始。手写过一次反向传播的人，看任何框架的源码都不再害怕。<cite>给继续前行的你</cite></p>

<p>这个平台本身就是一份可以拆开的教材：<span class="code-inline">assets/js/nn.js</span> 是那个 200 行的引擎，<span class="code-inline">assets/js/data.js</span> 是数据，<span class="code-inline">assets/js/labs.js</span> 是这些仪器的接线图。读它们，改它们，把它们弄坏再修好——那才是真正学会的时刻。</p>

<p>如果你准备把第 06 章的代码搬进真实框架，<a href="#/pytorch" style="border-bottom:1px solid var(--accent-2)">附录 A</a> 有一份逐行翻译，以及在纯 CPU 机器上跑出来的实测数据：同一件事，两种写法，终点一致，快慢不同。</p>
`
  }
];
