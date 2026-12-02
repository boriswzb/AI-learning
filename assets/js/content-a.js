/* ============================================================================
 * 课程内容（上）：00–04 章
 * 写作原则：每章只解决一个认知障碍；每个抽象概念后面立刻跟一个能动手的实验。
 * ========================================================================== */

export const CHAPTERS_A = [
  /* ------------------------------------------------------------------ 00 */
  {
    id: 'intro',
    no: '00',
    kicker: '序章 · ORIENTATION',
    title: '你手机里的 AI，并不认识猫',
    lede: '它只认识数字。所谓"学习"，是在一张巨大的表格里，把几亿个数字慢慢拧到合适的值。这门课要做的，就是让你亲手拧一次。',
    body: `
<p class="lede-quote">把一张猫的照片变成一串数字，再把这串数字乘上几亿个数字、加起来、过一次函数——如果最后那个数很接近 1，它就"认为"这是猫。<cite>本课程的核心事实</cite></p>

<p>这句话听起来像在贬低 AI，其实相反：它是理解 AI 最短的一条路。今天所有被称为"大模型"的东西，无论它能写诗、写代码还是通过考试，内部做的都是同一件事——<strong>把输入变成数字，做大量的乘法与加法，再把结果变成输出</strong>。没有例外。</p>

<p>那么"智能"从哪来？从<em>那些乘上去的数字</em>来。这些数字有一个统一的名字：<strong>参数</strong>。一个 70 亿参数的大模型，就是 70 亿个这样的数字，被安排在大约几百个矩阵里。</p>

<p>而这些数字不是程序员写进去的。程序员写的是另一件东西：<strong>算法</strong>——一套"如何把这些数字调到合适值"的流程。真正把数字调好的，是机器自己，靠的是数据。</p>

<div class="cards">
  <div class="card"><div class="card__tag">人写的</div><h4>算法</h4><p>几十到几千行代码：网络长什么样、怎么算损失、怎么更新参数。它是菜谱。</p></div>
  <div class="card"><div class="card__tag">机器算的</div><h4>参数</h4><p>几百万到几万亿个数：浮点数，人看不懂，但决定了模型的一切行为。它是那道菜。</p></div>
  <div class="card"><div class="card__tag">人准备的</div><h4>数据</h4><p>几万到几十万亿个 token。数据的边界，就是模型能力的边界。</p></div>
</div>

<h2>这门课要你亲手做的事</h2>

<ol>
  <li><strong>写一条规则</strong>，然后看着它被"从数据里学出来的参数"打败（第 01 章）。</li>
  <li><strong>手动拧参数</strong>，看着损失下降，理解"下坡"到底在下什么（第 02 章）。</li>
  <li><strong>搭一个神经元</strong>，发现它只能画一条直线，因此永远学不会 XOR（第 04 章）。</li>
  <li><strong>看矩阵怎么搬走整个平面</strong>，再看一个 3×3 的卷积核怎么扫过一张图（第 05 章）。</li>
  <li><strong>亲手实现前向传播与反向传播</strong>，训练一个两层网络把双月牙分开（第 06 章）。</li>
  <li><strong>数一遍大模型的参数</strong>，再亲手训练一个会写歪诗的小语言模型（第 07、08 章）。</li>
</ol>

<p>第二篇再补六件事：<strong>让 token 互相通信</strong>（Transformer）、<strong>从概率分布里采样</strong>（语言模型）、<strong>从噪声里生成图</strong>（扩散模型）、<strong>把图文放进同一个空间</strong>（多模态）、<strong>拆开五个训练阶段</strong>（流水线）、<strong>看清 agent 的循环</strong>（harness）。</p>

<p>所有实验都在这个网页里真实运行：没有服务器、没有预录视频、没有"此处结果已省略"。你调一个滑块，梯度就真的重算一遍；你点"训练"，那几百次矩阵乘法就真的在你的 CPU 上发生。代码是手写的，没有第三方库。</p>

<h2>不需要什么，需要什么</h2>

<p><strong>不需要：</strong>微积分、线性代数、Python 环境、显卡、安装任何东西。<br>
<strong>需要：</strong>会做加法和乘法；愿意在滑块上浪费十分钟；以及一个很重要的心态——<em>先接受"它就是在做乘加"，再去理解为什么乘加能产生智能</em>。</p>

<div class="note"><b>怎么用这个平台</b>左侧是课程目录，进度会自动保存。每章末尾有"下一章"。深色面板是可以操作的东西：拖滑块、点按钮、把鼠标放到画布上。面板右上角的 <span class="code-inline">⛶</span> 可以把实验放大到整个窗口（按 Esc 退出）——屏幕小的时候特别好用。带 <span class="code-inline">观察任务</span> 的地方，请真的动手做一遍再看结论。</div>

<div class="pathmap">
  <a class="pathmap__row" href="#/what-is-ai"><span class="pathmap__no">01</span><span class="pathmap__t">什么是 AI<small>规则、统计、学习：三种做法的分水岭</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/how-learning"><span class="pathmap__no">02</span><span class="pathmap__t">机器怎么学习<small>损失、梯度、下坡：学习的力学</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/algorithm-model"><span class="pathmap__no">03</span><span class="pathmap__t">算法与模型<small>菜谱与那道菜，以及"参数"到底是什么</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/neuron"><span class="pathmap__no">04</span><span class="pathmap__t">一个神经元<small>加权、求和、点火；以及它为什么学不会 XOR</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/matrix-nn"><span class="pathmap__no">05</span><span class="pathmap__t">从函数到神经网络<small>矩阵是线性变换，卷积是带先验的矩阵</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/neural-net"><span class="pathmap__no">06</span><span class="pathmap__t">手写神经网络<small>前向传播、反向传播，以及一次真实的训练</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/parameters"><span class="pathmap__no">07</span><span class="pathmap__t">大模型参数<small>把 70 亿个数一遍数清楚</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/training"><span class="pathmap__no">08</span><span class="pathmap__t">训练是什么<small>四步循环，一万次重复，以及一个会写歪诗的模型</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/transformer"><span class="pathmap__no">09</span><span class="pathmap__t">Transformer<small>让每个 token 先看看别的 token</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/llm"><span class="pathmap__no">10</span><span class="pathmap__t">语言模型<small>概率、采样、温度，以及幻觉从哪来</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/diffusion"><span class="pathmap__no">11</span><span class="pathmap__t">扩散模型<small>AI 生图：从噪声里一步一步雕出来</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/multimodal"><span class="pathmap__no">12</span><span class="pathmap__t">多模态与世界模型<small>把图和文放进同一个空间，再让它预测未来</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/pipeline"><span class="pathmap__no">13</span><span class="pathmap__t">训练流水线<small>预训练、中训练、后训练、增训、微调、强化学习</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/agent"><span class="pathmap__no">14</span><span class="pathmap__t">Agent 与 Harness<small>模型的手、脚和刹车</small></span><span class="pathmap__arrow">→</span></a>
  <a class="pathmap__row" href="#/wrap-up"><span class="pathmap__no">15</span><span class="pathmap__t">结课<small>两张地图、十二句话、九道题</small></span><span class="pathmap__arrow">→</span></a>
</div>

<p>如果你只有二十分钟，读第 02、05 两章；如果你想知道大模型为什么贵，直接去第 07 章拖滑块。</p>
`
  },

  /* ------------------------------------------------------------------ 01 */
  {
    id: 'what-is-ai',
    no: '01',
    kicker: '第一章 · WHAT IS AI',
    title: '什么是 AI：三种做法，一条主线',
    lede: '人类试过三种方式让机器"聪明"：把规则写死、把特征交给人、把一切都交给数据。今天的主流，是第三种。',
    body: `
<p>假设你要做一个判断"这封邮件是不是垃圾邮件"的程序。历史上，人们尝试过三种做法，它们的分界线，就是 AI 这门学科的三次转向。</p>

<h3>做法一 · 把规则写死（符号主义，1950s–1980s）</h3>
<p>你观察垃圾邮件的特征，写下 <span class="code-inline">如果 含"中奖" 且 发件人未知 → 垃圾</span>。这就是专家系统。它透明、可解释、不需要数据。问题是：<strong>现实世界里的"如果"太多了</strong>。骗子换个词，规则就失效；规则写到几千条，它们开始互相矛盾；而写规则的人，永远追不上骗子的想象力。</p>

<h3>做法二 · 人给特征，机器学权重（传统机器学习，1990s–2010s）</h3>
<p>你不再写判断，而是提取特征：链接密度、感叹号比例、发件人信誉。然后让机器从标注数据里，自己找每个特征的<em>权重</em>。你负责"看什么"，机器负责"怎么权衡"。这一步的关键转变是：<strong>规则不是人写的，是从数据里估出来的数</strong>。</p>

<h3>做法三 · 连特征也交给机器（深度学习，2012–）</h3>
<p>对于图片、语音、语言，人根本不知道该提取什么特征——你能用三句话说清"猫"的视觉特征吗？于是我们把原始像素、原始字符直接喂进去，让机器自己一层层构造特征：边缘 → 纹理 → 部件 → 物体。这就是"深度"的含义：<strong>特征的层级</strong>。</p>

<div class="terms">
  <dl>
    <dt>AI（人工智能）</dt><dd>让机器在不确定条件下做出有用判断的方法总称。今天口语里的 AI，几乎特指"用数据估参数"的机器学习，尤其是深度学习。</dd>
    <dt>机器学习</dt><dd>不写判断规则，而是给机器一堆例子，让它自己找规律。</dd>
    <dt>深度学习</dt><dd>机器学习的一种，模型由多层神经网络构成，特征也由模型自己学。</dd>
  </dl>
</div>

<h2>所以，"学习"到底发生了什么？</h2>

<p>把它压缩成一句话：<strong>学习 = 在一大堆可能的参数里，找到让"预测错得最少"的那一组。</strong></p>

<p>公式化一点：你有一个模型 <span class="code-inline">f(x; θ)</span>，θ 是参数；你有一堆 (x, y) 样本；你定义一个损失 <span class="code-inline">L(θ)</span> 衡量"错得多离谱"；学习就是解一个优化问题：</p>

<div class="formula">θ* = arg min<sub>θ</sub> L(θ)<small>读作：在所有可能的参数里，找那个让损失最小的</small></div>

<p>注意这个定义里没有"理解"、"意识"、"思考"。只有一个搜索问题。<em>智能是这个搜索过程的副产品</em>，而它之所以经常奏效，是因为世界确实有规律，而数据把这些规律暴露了出来。</p>

<div class="note warn"><b>一个必须打破的误解</b>AI 不是"更快的数据库查询"。数据库是"我存了什么，就取出什么"；模型是"我看了几百万个例子，归纳出了一个函数，然后用这个函数去猜没见过的东西"。它会错，而且错得很自信——因为它做的是<strong>内插与外推</strong>，不是检索。</div>

<h2>实验 01 · 你先写规则，再让机器写</h2>

<p>下面是 160 封邮件，横轴是链接密度，纵轴是感叹号密度。红点是垃圾邮件，青点不是。请先当一次"专家系统"：拖三个滑块，写出一条判定规则，尽量提高准确率。</p>

<div class="lab" data-lab="spam">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 01</b> · 规则 vs 学习</span>
    <span class="lab__status" data-el="status">等待操作</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" class="is-square"></canvas>
      <span class="stage__cap">横轴 链接密度 → / 纵轴 感叹号密度 ↑</span>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">链接权重 w₁</span><span class="ctl__val" data-out="w1v">0.85</span></span>
        <input type="range" data-el="w1" min="0" max="2" step="0.01" value="0.85" aria-label="链接权重"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">感叹号权重 w₂</span><span class="ctl__val" data-out="w2v">0.65</span></span>
        <input type="range" data-el="w2" min="0" max="2" step="0.01" value="0.65" aria-label="感叹号权重"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">门槛 b</span><span class="ctl__val" data-out="bv">0.52</span></span>
        <input type="range" data-el="b" min="0" max="2" step="0.01" value="0.52" aria-label="判定门槛"></label>
      <div class="readout readout--split">
        <div class="readout__row"><span>你的准确率</span><span data-out="accYou">–</span></div>
        <div class="readout__row"><span>机器准确率</span><span data-out="accMl">–</span></div>
      </div>
      <div class="readout">
        <div style="font-family:var(--mono);font-size:10px;letter-spacing:.1em;color:var(--panel-dim);margin-bottom:4px">你写的规则（等价代码）</div>
        <div style="font-family:var(--mono);font-size:11px;line-height:1.6;color:var(--amber)" data-out="ruleText">—</div>
      </div>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="learn">让机器学</button>
        <button class="btn" data-el="reset">重置</button>
      </div>
    </div>
  </div>
  <div class="legend">
    <span><i style="background:#c9503a"></i>垃圾邮件</span>
    <span><i style="background:#3f8f86"></i>正常邮件</span>
    <span><i style="background:#d8a23f"></i>你的判定边界</span>
    <span><i style="background:#ede5d3"></i>机器学到的边界</span>
  </div>
  <div class="lab__foot"><p>先自己调到最高，再按"让机器学"。注意机器给出的三个数字——它并没有比你"聪明"，它只是<strong>把三万个候选组合都试了一遍</strong>。这正是现代 AI 的全部秘密：搜索。</p></div>
</div>

<div class="note"><b>观察任务</b>① 先随便调，找到你能达到的最高准确率。② 点"让机器学"，比较两个数。③ 想一想：如果我再加一个特征（比如"发件人是否是熟人"），你需要改几行代码？机器需要改几行？</div>

<h2>你会带走的三句话</h2>
<ul>
  <li><strong>AI 的主线是"从数据估参数"</strong>，不是"人工写规则"，也不是"数据库检索"。</li>
  <li><strong>你写的规则 = 算法的雏形；机器找到的数 = 参数；两者合起来 = 模型。</strong></li>
  <li><strong>准确率高不代表可靠</strong>：160 封邮件里 90% 的准确率，意味着 16 封被误判，其中可能有你老板的邮件。</li>
</ul>

<p>下一章，我们把这个"找参数"的过程拆开：机器怎么知道自己错了？它往哪个方向改？改多少？</p>
`
  },

  /* ------------------------------------------------------------------ 02 */
  {
    id: 'how-learning',
    no: '02',
    kicker: '第二章 · HOW LEARNING WORKS',
    title: '机器怎么学习：损失、梯度、下坡',
    lede: '如果说 AI 有一个"灵魂"，那就是这四个字：沿梯度下降。它朴素得令人失望，却支撑着从线性回归到 GPT 的一切。',
    body: `
<p>上一章结尾留了一个问题：机器怎么知道哪组参数更好？答案朴素到近乎无聊——<strong>算一个数，衡量它错得多离谱；然后试着把它变小。</strong></p>

<p>这个数叫<strong>损失</strong>（loss）。它是整个深度学习里唯一的方向标。模型不知道什么叫"猫"，也不知道你想要什么，它只知道一件事：<em>把损失降下去</em>。</p>

<h2>一、损失：把"错"变成一个数</h2>

<p>假设你要用一条直线 <span class="code-inline">ŷ = w·x + b</span> 去拟合一堆点。给定 w 和 b，每个点都有一个误差 <span class="code-inline">ŷᵢ − yᵢ</span>。把这些误差汇总成一个数，最常用的做法是<strong>平方后取平均</strong>：</p>

<div class="formula">L(w, b) = (1/n) Σ (w·xᵢ + b − yᵢ)²<small>均方误差 MSE：偏差越大，平方后罚得越重</small></div>

<p>为什么要平方？三个理由：正负误差不会互相抵消；大错被罚得更重（符合直觉）；它在数学上光滑可导，方便下一步求梯度。</p>

<p>关键认知：<strong>一旦你把"错"定义成一个数，学习就变成了一个纯数学问题</strong>——找这个数的最小值。所有关于"AI 有没有理解力"的玄学讨论，都被这一行公式挡在门外。</p>

<h2>二、梯度：往哪个方向拧，错得更少</h2>

<p>现在你有两个旋钮 w 和 b，还有一个随旋钮变化的损失 L。想象一张地形图：横轴是 w，纵轴是 b，高度是 L。你要找最低的那个山谷。</p>

<p>在任何一个位置，你都能问一个问题：<em>如果我把 w 稍微调大一点，L 会变大还是变小？变多少？</em> 这个"变多少"就是<strong>偏导数</strong> ∂L/∂w。把两个偏导放在一起，就是<strong>梯度</strong> ∇L = (∂L/∂w, ∂L/∂b)。</p>

<p>梯度的方向是"上升最快的方向"，所以<em>反方向就是下降最快的方向</em>。这就是梯度下降：</p>

<div class="formula">θ ← θ − η · ∇L(θ)<small>η（学习率）是你每步走多远；负号表示往低处走</small></div>

<p>把它展开成这个实验里的样子，只有两行：</p>

<pre class="code" data-label="梯度下降 · 两行核心">w = w - lr * dL_dw
b = b - lr * dL_db   <span class="c">// 一步下坡</span></pre>

<p>真实网络里有几十亿个旋钮，公式一模一样——只是 ∇L 要用反向传播算（第 06 章），而不是像这里这样手推。</p>

<h2>三、学习率：这门手艺里最重要的一个数</h2>

<p>η 太大会怎样？你一步跨过山谷，落到对面的山坡上，下一步跨回来，越跨越高，损失爆炸。η 太小会怎样？你走得像蜗牛，训练三天还没到山脚。这个权衡不是理论问题，是每个从业者每天都要面对的工程问题。</p>

<h2>实验 02 · 亲手把损失降下去</h2>

<p>左边是数据与当前的拟合直线，右边是损失地形图（等高线），金色轨迹是优化器走过的路。先用手拖滑块——你在做的事，就是优化器在做的事。</p>

<div class="lab" data-lab="descent">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 02</b> · 梯度下降工作台</span>
    <span class="lab__status" data-el="status">手动模式</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__stage--wide">
      <canvas data-el="canvas" class="is-wide"></canvas>
      <span class="stage__cap">左：数据与拟合直线 / 右：损失地形与下降轨迹</span>
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">斜率 w</span><span class="ctl__val" data-out="wv">0.00</span></span>
        <input type="range" data-el="w" min="-1.5" max="2.5" step="0.01" value="0" aria-label="斜率"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">截距 b</span><span class="ctl__val" data-out="bv">0.00</span></span>
        <input type="range" data-el="b" min="-1.5" max="1.5" step="0.01" value="0" aria-label="截距"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">学习率 η</span><span class="ctl__val" data-out="lrv">0.10</span></span>
        <input type="range" data-el="lr" min="0.01" max="1.2" step="0.01" value="0.1" aria-label="学习率"></label>
      <div class="readout">
        <div class="readout__row"><span>损失 L</span><span data-out="loss">–</span></div>
        <div class="readout__row"><span>∂L/∂w</span><span data-out="gw">–</span></div>
        <div class="readout__row"><span>∂L/∂b</span><span data-out="gb">–</span></div>
        <div class="readout__row"><span>步数</span><span data-out="steps">0</span></div>
      </div>
    </div>
    <div class="btn-row" style="grid-column:1/-1">
      <button class="btn btn--solid" data-el="auto">自动下降</button>
      <button class="btn" data-el="step">走一步</button>
      <button class="btn" data-el="truth">看真实答案</button>
      <button class="btn btn--ghost" data-el="reset">重置</button>
    </div>
  </div>
  <div class="lab__foot"><p>试试把 η 调到 1.1 以上再点"自动下降"：轨迹会开始来回横跳，甚至越跳越高。<strong>这不是 bug，这是所有大模型训练时都要人手盯着的原因。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 用滑块手动走到最低点，感受"损失"这个数字怎么变。② 重置，把 η 设成 0.02，点自动，数一数多少步收敛。③ 重置，把 η 设成 1.1，点自动，观察轨迹怎么办。④ 找到"真实答案"按钮，看看你差多少。</div>

<h2>四、为什么"下坡"能解决智能问题</h2>

<p>到这里你可能会有一个疑问：拟合一条直线，这也叫 AI？</p>

<p>叫。因为把它放大 10¹¹ 倍，结构完全一样：</p>

<ul>
  <li>直线换成了一个有几百层的网络；</li>
  <li>两个旋钮换成了几千亿个参数；</li>
  <li>均方误差换成了交叉熵（对分类更合适）；</li>
  <li>手推的导数换成了反向传播自动算出的梯度；</li>
  <li><strong>但"算损失 → 求梯度 → 沿负梯度挪一小步"这个循环，一个字都没变。</strong></li>
</ul>

<p>GPT 的训练日志里，你看到的就是那个 L 在往下掉。它从 10.9 掉到 1.8，掉了 18 个月，烧掉几万张显卡——本质上是同一条金色轨迹，只是地形有一万亿维。</p>

<div class="note warn"><b>诚实的补充</b>高维地形里没有"全局最低点"这种奢侈概念。你只能找到一个足够好的局部低点。深度学习之所以能工作，一半靠数学，一半靠"高维空间里糟糕的局部极小其实很少"这个经验事实——至今没有完整理论解释。这也是这门学科最迷人的地方：它能用，但没人能完全说清为什么。</div>

<p>下一章，我们把两个最容易混淆的词分开：<strong>算法</strong>和<strong>模型</strong>。你刚才做的"梯度下降"，是算法；你最后得到的那两个数，是模型。</p>
`
  },

  /* ------------------------------------------------------------------ 03 */
  {
    id: 'algorithm-model',
    no: '03',
    kicker: '第三章 · ALGORITHM VS MODEL',
    title: '算法是菜谱，模型是那道菜',
    lede: '"你们这个模型用的什么算法？"——这句话里其实混着两个不同的东西。分清它们，你就跨过了 AI 从业者的第一道门槛。',
    body: `
<p>这两个词在日常对话里经常被混用，但它们回答的是完全不同的问题：</p>

<div class="terms">
  <dl>
    <dt>算法（Algorithm）</dt><dd>人设计的一套流程：模型长什么样、怎么算损失、怎么更新参数。它是<strong>结构 + 规则</strong>，不含任何从数据里学来的东西。几 KB，可以用 Git 管理，可以开源。</dd>
    <dt>模型（Model）</dt><dd>算法 + 一组具体的参数值。它是<strong>训练的产品</strong>。几 GB 到几 TB，是一堆浮点数，人读不懂，但决定了模型的所有行为。</dd>
    <dt>参数（Parameter）</dt><dd>模型内部那些被训练出来的数。GPT-3 有 1750 亿个。</dd>
    <dt>超参数（Hyperparameter）</dt><dd>训练<strong>之前</strong>由人设定的数：学习率、层数、宽度、batch 大小。<em>它不被梯度更新</em>，只能靠人试。</dd>
  </dl>
</div>

<p>用做饭打比方：算法是菜谱（"大火爆炒三分钟"），参数是这次炒出来的味道（咸淡、火候）。同一份菜谱，不同厨师、不同灶台，出来的是不同的菜。<strong>菜谱可以复制，菜不能。</strong></p>

<p>这个区分不是文字游戏，它有三个非常实际的后果：</p>

<ol>
  <li><strong>算法可以共享，模型要重新训练。</strong>你把 PyTorch 的源码给我，我没有你的数据，训不出你的模型。</li>
  <li><strong>算法很小，模型很大。</strong>llama.cpp 的推理代码几百 KB，模型权重几个 GB。真正被"下载"的是参数。</li>
  <li><strong>算法可以被理解，模型不能。</strong>你能读懂梯度下降的每一行；你没法读懂第 3 层的第 1847 个权重为什么是 0.0371。这就是"可解释性"难题的根源。</li>
</ol>

<h2>同一份"菜谱"，无穷多道"菜"</h2>

<p>下面这个实验把"算法 → 模型"的关系压到了最小：算法规定曲线的<em>形状家族</em>是 <span class="code-inline">y = a · tanh(b·x + c)</span>，三个参数 a、b、c 决定这条曲线具体长什么样。</p>

<p>算法只有一个，参数组合有无限多。你每拖一次滑块，就等于<strong>换了一个模型</strong>。</p>

<div class="lab" data-lab="paramcurve">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 03</b> · 参数即函数</span>
    <span class="lab__status" data-el="status">当前模型 #1</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas"></canvas>
      <span class="stage__cap">同一个算法家族 y = a·tanh(b·x+c)，不同的参数</span>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">振幅 a</span><span class="ctl__val" data-out="av">1.00</span></span>
        <input type="range" data-el="a" min="-1.5" max="1.5" step="0.01" value="1" aria-label="振幅"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">陡度 b</span><span class="ctl__val" data-out="bv">1.00</span></span>
        <input type="range" data-el="b" min="0.1" max="8" step="0.01" value="1" aria-label="陡度"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">平移 c</span><span class="ctl__val" data-out="cv">0.00</span></span>
        <input type="range" data-el="c" min="-4" max="4" step="0.01" value="0" aria-label="平移"></label>
      <div class="btn-row">
        <button class="btn" data-el="snap">留下这个模型的影子</button>
        <button class="btn btn--ghost" data-el="clear">清空影子</button>
      </div>
      <div class="readout">
        <div class="readout__row"><span>参数量</span><span>3</span></div>
        <div class="readout__row"><span>算法</span><span>梯度下降 + MLP</span></div>
        <div class="readout__row"><span>影子数</span><span data-out="ghosts">0</span></div>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>影子就是"保存下来的模型"。现实中它们不是三条灰线，而是三个几百 MB 的权重文件——本质完全一样：<strong>一组数，冻结成一份能力。</strong></p></div>
</div>

<h2>模型的"体积"意味着什么</h2>

<p>参数量不只是个营销数字。它大致决定了三件事：</p>

<div class="cards">
  <div class="card"><div class="card__tag">容量 / CAPACITY</div><h4>能记住多少</h4><p>参数越多，能表达的规律越复杂。但容量大不等于学得好——没有足够数据，它会把训练集背下来。</p></div>
  <div class="card"><div class="card__tag">成本 / COST</div><h4>要多少显存</h4><p>推理时每个参数约 2 字节（fp16）。70 亿参数 ≈ 14 GB，一张消费级显卡刚好装下。</p></div>
  <div class="card"><div class="card__tag">速度 / SPEED</div><h4>要多少算力</h4><p>每生成一个 token，几乎每个参数都要参与一次乘加。参数翻倍，速度大约减半。</p></div>
</div>

<h2>欠拟合与过拟合：参数量的两端</h2>

<p>参数太少 → 模型太"笨"，连训练集都学不会，这叫<strong>欠拟合</strong>。<br>
参数太多 → 模型太"聪明"，把训练集里的噪声也背下来了，换个数据就崩，这叫<strong>过拟合</strong>。</p>

<p>你会在第 06 章亲眼看到欠拟合（把隐藏层调到 1 个神经元），在第 08 章亲眼看到过拟合（把小语言模型训练到 loss ≈ 0，它开始一字不差地背诗）。这两个现象是机器学习里所有"玄学"的源头。</p>

<div class="note"><b>最容易混的一组词</b>「学习率是参数还是超参数？」——超参数。它不被梯度更新，是你手调的。「权重是参数吗？」——是，它是参数的主体。判断标准只有一条：<strong>这个数是被训练出来的，还是人定的？</strong></div>

<p>下一章开始动手。我们先造一个最小的零件：一个神经元。你会看到它其实只会做一件事——画一条直线；然后亲手撞上它 60 年前就撞过的那堵墙。</p>
`
  },

  /* ------------------------------------------------------------------ 04 */
  {
    id: 'neuron',
    no: '04',
    kicker: '第四章 · ONE NEURON',
    title: '一个神经元：加权、求和、点火',
    lede: '神经网络的最小零件，只用三步：给每个输入乘一个权重，全部加起来，过一道非线性函数。就这三步，重复几十亿次之后，叫智能。',
    body: `
<p>1943 年，McCulloch 和 Pitts 提出了一个极简的数学模型来描述神经元。今天所有深度网络里的"神经元"，本质上还是它：</p>

<div class="formula">z = w₁x₁ + w₂x₂ + … + wₙxₙ + b &nbsp;&nbsp;→&nbsp;&nbsp; a = σ(z)<small>加权求和，再过一次激活函数。z 叫"预激活"，a 叫"激活值"</small></div>

<p>三个部件，各司其职：</p>

<div class="terms">
  <dl>
    <dt>权重 w（weight）</dt><dd>每个输入有多重要。正权重是"支持"，负权重是"反对"。<strong>它就是要被训练的那个数。</strong></dd>
    <dt>偏置 b（bias）</dt><dd>一个门槛。b 很大，神经元很容易被激活；b 很负，它很"难取悦"。</dd>
    <dt>激活函数 σ</dt><dd>把 z 压进 0–1（sigmoid）或者做一次折线（ReLU）。<em>没有它，多层网络会塌缩成一层。</em></dd>
  </dl>
</div>

<p>为什么没有激活函数就塌缩？因为线性函数的线性组合还是线性函数：<span class="code-inline">W₂(W₁x) = (W₂W₁)x</span>。你叠一百层，数学上等价于一层。非线性是"深度"存在的前提。</p>

<h2>这个神经元在几何上是什么？</h2>

<p>关键洞察：<span class="code-inline">w₁x₁ + w₂x₂ + b = 0</span> 是一条直线。直线一侧 z &gt; 0（激活），另一侧 z &lt; 0（不激活）。所以<strong>一个神经元 = 一条决策边界</strong>。它能回答的问题，本质上都是"这个点在直线的哪一边"。</p>

<p>1969 年，Minsky 和 Papert 在《Perceptrons》里指出：这条直线画不出 XOR。神经网络由此进入长达十几年的寒冬。这个实验会让你亲手撞上这堵墙——以及看到翻墙的办法。</p>

<h2>实验 04 · 神经元工作台</h2>

<p>两个输入只能是 0 或 1（对应四个角上的点）。下面的真值表显示：当输入为这一行时，神经元输出多少。你的任务：调 w₁、w₂、b，让输出匹配目标函数。</p>

<div class="lab" data-lab="neuron">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 04</b> · 一个神经元能学会什么</span>
    <span class="lab__status" data-el="status">目标：AND</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" class="is-square"></canvas>
    </div>
    <div class="ctls">
      <div class="seg" role="group" aria-label="目标函数">
        <button data-el="tgt" data-t="and" class="is-on">AND</button>
        <button data-el="tgt" data-t="or">OR</button>
        <button data-el="tgt" data-t="xor">XOR</button>
      </div>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">权重 w₁</span><span class="ctl__val" data-out="w1v">0.60</span></span>
        <input type="range" data-el="w1" min="-3" max="3" step="0.05" value="0.6" aria-label="权重一"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">权重 w₂</span><span class="ctl__val" data-out="w2v">0.60</span></span>
        <input type="range" data-el="w2" min="-3" max="3" step="0.05" value="0.6" aria-label="权重二"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">偏置 b</span><span class="ctl__val" data-out="bv">-1.00</span></span>
        <input type="range" data-el="b" min="-3" max="3" step="0.05" value="-1" aria-label="偏置"></label>
      <div class="readout">
        <div class="readout__row"><span>z = w₁x₁+w₂x₂+b</span><span data-out="z">–</span></div>
        <div class="readout__row"><span>σ(z)</span><span data-out="a">–</span></div>
        <div class="readout__row"><span>准确率</span><span data-out="acc">–</span></div>
      </div>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="solve">帮我解 AND / OR</button>
        <button class="btn btn--ghost" data-el="reset">重置</button>
      </div>
    </div>
  </div>
  <div class="lab__body" style="grid-template-columns:1fr;padding-top:0">
    <div class="readout" style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px 18px" data-el="table"></div>
  </div>
  <div class="lab__foot"><p>切到 XOR 试试：四个点交替着色，你需要的不是一条直线，而是一个"X"形。把滑块拖遍整个范围，你会发现准确率最高只能到 75%——<strong>不是你不会调，是它做不到。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 在 AND 上手动求解（提示：w₁=w₂=1, b=−1.5）。② 点"帮我解"。③ 切到 XOR，随便怎么调，能超过 75% 吗？④ 想一想：如果我用<em>两个</em>这样的神经元，就能画出几段折线？三个呢？</div>

<h2>翻墙的办法：不止一个神经元</h2>

<p>XOR 可以被拆成三个逻辑：<span class="code-inline">(x₁ AND NOT x₂) OR (NOT x₁ AND x₂)</span>。每一项都需要一个神经元，最后再用一个神经元把两个结果 OR 起来。这就是<strong>隐藏层</strong>：第一层的神经元各自画一条线，第二层把这几条线组合成一个区域。</p>

<p>1986 年，反向传播让这件事变得可自动化：你不再需要手工设计那三条线，只要告诉网络"我要 XOR"，梯度下降会自己找到它们。下一章，我们就把这个算法写出来。</p>

<div class="note warn"><b>一个常见误解</b>"神经元像大脑神经元"——只是名字像。生物神经元有复杂的时序动态、树突计算、神经调质；这里的模型是一个加权求和加一个非线性函数。它有用的原因不是"仿生"，而是"可微"：可以求导，因而可以优化。</div>
`
  },

  /* ------------------------------------------------------------------ 05 */
  {
    id: 'matrix-nn',
    no: '05',
    kicker: '第五章 · FROM FUNCTIONS TO CONVOLUTIONS',
    title: '从函数到神经网络：矩阵与卷积',
    lede: '机器学习说到底只做一件事：找一个函数。这一章把"函数"这个词拆开——从一条直线，到一次矩阵乘，到一层卷积，你会发现它们是同一个东西在不同尺度上的样子。',
    body: `
<p>前面四章你见过了神经元、权重、损失、梯度。但有一个视角一直没摆正：<strong>神经网络归根到底是一个函数</strong>。它吃进一个向量，吐出一个向量，中间没有别的东西。</p>

<h2>一、一切都是在学一个函数</h2>

<p>回归是在学 <span class="code-inline">y = f(x)</span>；分类是在学 <span class="code-inline">P(类别 | x)</span>；语言模型是在学 <span class="code-inline">P(下一个 token | 前文)</span>。形式不同，本质相同：<strong>拿一堆 (x, y)，找一个 θ 让 f(x; θ) 尽量接近 y。</strong></p>

<p>最朴素的函数是一条直线：<span class="code-inline">y = wx + b</span>。两个参数。输入变成 n 维，就写成 <span class="code-inline">y = w·x + b</span>（点积）：<em>n 个输入各乘一个权重，加起来，再加偏置</em>——这就是第 04 章那个神经元。</p>

<h2>二、矩阵：把"一批同样的运算"写成一次</h2>

<p>一个神经元算一个 <span class="code-inline">w·x + b</span>。一百个神经元呢？写一百行循环当然可以，但数学上它们是同一个动作，于是写成一次矩阵乘：</p>

<div class="formula">y = W x + b<small>W 是 m×n 的矩阵：m 个神经元、n 个输入。一次乘法，m 个神经元同时算完</small></div>

<p>这件事的意义不只是"写得短"。<strong>矩阵乘是 GPU 唯一擅长的事</strong>——它把几千个乘加并行起来，而这正是神经网络 99% 的计算。所以"神经网络的参数量"就是"矩阵元素的总个数"：一个 <span class="code-inline">n→m</span> 的全连接层有 <span class="code-inline">m×n</span> 个权重，加上 m 个偏置。</p>

<div class="note"><b>换个说法</b>矩阵是一个<em>线性变换</em>：它把输入空间整个搬过去——拉伸、旋转、剪切、压扁。神经网络的每一层，就是"先做一次这样的搬运，再过一次非线性"。</div>

<h2>实验 05a · 矩阵把平面怎么变</h2>

<p>拖四个数字，看它们怎么把整个平面搬走。红箭头和青箭头分别是两个基向量被搬到了哪里——<strong>这两支箭头就是矩阵的两列</strong>。</p>

<div class="lab" data-lab="matrixmap">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 05a</b> · 矩阵是一个线性变换</span>
    <span class="lab__status" data-el="status">[1.0 0.5; 0.0 1.0]</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" class="is-square"></canvas>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">a（左上）</span><span class="ctl__val" data-out="av">1.00</span></span>
        <input type="range" data-el="a" min="-1.6" max="1.6" step="0.05" value="1" aria-label="a"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">b（右上）</span><span class="ctl__val" data-out="bv">0.50</span></span>
        <input type="range" data-el="b" min="-1.6" max="1.6" step="0.05" value="0.5" aria-label="b"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">c（左下）</span><span class="ctl__val" data-out="cv">0.00</span></span>
        <input type="range" data-el="c" min="-1.6" max="1.6" step="0.05" value="0" aria-label="c"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">d（右下）</span><span class="ctl__val" data-out="dv">1.00</span></span>
        <input type="range" data-el="d" min="-1.6" max="1.6" step="0.05" value="1" aria-label="d"></label>
      <div class="btn-row">
        <button class="btn" data-el="preset" data-p="rot">旋转 90°</button>
        <button class="btn" data-el="preset" data-p="shear">剪切</button>
        <button class="btn" data-el="preset" data-p="scale">缩放</button>
        <button class="btn" data-el="preset" data-p="proj">投影</button>
      </div>
      <div class="readout">
        <div class="readout__row"><span>行列式 det</span><b data-out="det">–</b></div>
        <div class="readout__row"><span>秩</span><span data-out="rank">–</span></div>
      </div>
      <button class="btn btn--ghost" data-el="reset">重置为单位矩阵</button>
    </div>
  </div>
  <div class="lab__foot"><p>试试点「投影」：det 变成 0，整个平面被压成一条线——<strong>信息丢了，而且再也回不来</strong>。这就是为什么矩阵不满秩时不可逆，也是"瓶颈层"要小心设计的原因。</p></div>
</div>

<h2>三、非线性：没有它，一百层等于一层</h2>

<p>如果每一层都只是 <span class="code-inline">Wx + b</span>，那么两层就是 <span class="code-inline">W₂(W₁x + b₁) + b₂ = (W₂W₁)x + …</span>——还是一个大矩阵。叠一百层，数学上仍然是一层。第 04 章那个"单神经元只能画一条直线"的结论，会原样搬到一百层的网络上。</p>

<p>所以每层之间必须夹一个非线性函数：<span class="code-inline">tanh</span>、<span class="code-inline">ReLU</span>、<span class="code-inline">GELU</span>。它的作用是把直线<em>掰弯</em>，让下一层能画更复杂的形状。<strong>深度之所以有用，全靠这一点。</strong></p>

<div class="formula">网络 = 线性 → 非线性 → 线性 → 非线性 → …<small>线性部分负责"搬运"，非线性部分负责"掰弯"</small></div>

<h2>四、图像：直接展平会爆炸</h2>

<p>一张 224×224 的彩色图有 <span class="code-inline">224×224×3 = 150,528</span> 个像素。把它拉成一维，接一个 1000 类的全连接层，光这一层就是 <strong>1.5 亿个参数</strong>——而这只是第一层。</p>

<p>更糟的是另一个问题：<strong>展平把空间结构扔了</strong>。左上角的像素和右下角的像素，在向量里只是"第 1 个数"和"第 150528 个数"，网络得从零学会"它们本来是邻居"。</p>

<h2>五、卷积：把"局部"和"重复"写进结构</h2>

<p>卷积换了一种连接方式，就两条：</p>

<div class="terms">
  <dl>
    <dt>局部连接</dt>
    <dd>每个输出只看输入的一个 3×3 小块，而不是全部 150,528 个像素。<strong>因为图像的规律是局部的</strong>——一条边就是相邻像素的亮度差，不需要看全图。</dd>
    <dt>权重共享</dt>
    <dd>这 9 个权重在整张图上重复使用。同一个"边缘检测器"扫过左上角、也扫过右下角。<strong>因为"边缘"这个东西在图像的任何位置都是同一种模式。</strong></dd>
  </dl>
</div>

<p>两条合起来，一层 3×3 卷积只有 <strong>9 个参数</strong>（加一个偏置是 10 个），而同样大小的全连接层要几千到上亿个。</p>

<h2>实验 05b · 一个 3×3 的核扫过整张图</h2>

<p>左边是输入，中间是这个核，右边是卷积后的<strong>特征图</strong>。把鼠标移到右边的格子上，左边会框出它读到的那 3×3 区域——<em>每个输出只由 9 个输入决定</em>。</p>

<div class="lab" data-lab="conv">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 05b</b> · 卷积：局部连接 + 权重共享</span>
    <span class="lab__status" data-el="status">边缘 核</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="canvas" style="aspect-ratio:1.6/1"></canvas>
    </div>
    <div class="lab__span" style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start">
      <div class="ctl" style="min-width:220px">
        <span class="ctl__top"><span class="ctl__label">换一个核</span></span>
        <div class="chips">
          <button data-el="k" data-k="edge" class="is-on">边缘</button>
          <button data-el="k" data-k="blur">模糊</button>
          <button data-el="k" data-k="sharp">锐化</button>
          <button data-el="k" data-k="emboss">浮雕</button>
        </div>
      </div>
      <button class="btn" data-el="scan">自动扫描</button>
      <div class="readout" style="flex:1;min-width:200px">
        <div class="readout__row"><span>当前核</span><b data-out="kname">–</b></div>
        <div class="readout__row"><span>窗口位置</span><span data-out="pos">–</span></div>
        <div class="readout__row"><span>这个输出的值</span><span data-out="cur">–</span></div>
      </div>
      <div class="readout" style="font-size:10.5px;color:var(--panel-dim);line-height:1.7;min-width:190px">
        全连接同样大小要 6,400 个权重；<br>卷积只要 <b style="color:var(--amber)">9</b> 个。
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>换成「模糊」核，输出变得柔和；换成「边缘」核，只有亮暗交界处留下响应。<strong>同一个 3×3 的核，因为 9 个数字不同，就成了不同的特征提取器</strong>——而训练要做的，正是找这 9 个数字。</p></div>
</div>

<div class="note"><b>观察任务</b>① 用「边缘」核，看输出里哪些地方最亮？（亮暗交界处）② 换成「模糊」，输出和输入有什么差别？③ 按住鼠标在输出图上移动，注意左边的窗口<em>始终是 3×3，且用的都是同一组数字</em>。这就是权重共享。</div>

<h2>六、堆叠：用深度换视野</h2>

<p>一个 3×3 的核只能看见 3×3。但叠起来就不一样了：</p>

<div class="formula">3×3 → 3×3 → 3×3 &nbsp;&nbsp;⇒&nbsp;&nbsp; 感受野 7×7<small>每多一层 3×3 卷积，感受野加 2。层数越深，"看得越远"</small></div>

<p>而"看得越远"的同时，特征也在变抽象：第一层看到<strong>边缘</strong>，第二层看到由边缘组成的<strong>纹理</strong>，第三层看到纹理组成的<strong>部件</strong>，更深的层看到<strong>物体</strong>。这正是第 01 章说的"深度 = 特征的层级"，也是第 09 章 Transformer 里"越深的层越抽象"的同一个现象。</p>

<p>再配合<strong>池化</strong>（每 2×2 取最大值）或<strong>步长 2</strong>，特征图会不断缩小，感受野进一步变大——代价是位置精度下降。</p>

<div class="note warn"><b>卷积和注意力的关系</b>两者都是"按权重把邻域的信息加权求和"，区别在于<em>权重从哪来</em>：卷积的权重是学出来的、固定的、所有位置共享；注意力（第 09 章）的权重是<strong>由当前内容现算的</strong>，每个位置都不一样。所以卷积是"带先验的局部算子"，注意力是"无先验的全局算子"——先验对了就省数据，先验错了就受限。</div>

<h2>七、今天还需要 CNN 吗</h2>

<p>需要。虽然 Transformer 统治了语言，但卷积仍然活在很多地方：图像分类的骨干网络、扩散模型里的 U-Net（第 11 章）、手机和摄像头里的实时小模型——因为它<strong>参数少、算得快、对图像的先验刚好对</strong>。很多"混合架构"也是卷积 + 注意力一起用。</p>

<p>下一章，我们把这些矩阵真正写成代码：前向、反向、训练一个能分开双月牙的网络。</p>
`
  }
];
