/* ============================================================================
 * 第二篇：现代 AI 是怎么造出来的（08–13）
 * ========================================================================== */

export const CHAPTERS_D = [
  /* ------------------------------------------------------------------ 08 */
  {
    id: 'transformer',
    no: '09',
    kicker: '第二篇 · TRANSFORMER',
    title: 'Transformer：让每个词先看看别的词',
    lede: '第 06 章的网络里，每个输入只和自己的那一列权重相乘，词与词之间没有任何交流。Transformer 的全部创新就是一句话：先让每个 token 看看其他 token，再决定自己是什么。',
    body: `
<p>看这句话：<em>「小明把书放在桌上，因为它太重了。」</em> 你会立刻知道"它"指书。但一个全连接网络看到的只是固定位置的数字——第 5 个位置就是第 5 个位置，它没有任何机制去"回头看"前面的词。</p>

<p>2017 年的 Transformer 解决的就是这件事。它的核心叫<strong>自注意力</strong>（self-attention），三步：</p>

<ol>
  <li><strong>每个 token 生成三个向量</strong>：用三个矩阵把输入投影成 <span class="code-inline">q</span>（我在找什么）、<span class="code-inline">k</span>（我能提供什么）、<span class="code-inline">v</span>（我实际携带的信息）。</li>
  <li><strong>算相关度</strong>：拿自己的 q 和所有 token 的 k 做点积，得到一个分数。分数越高 = 越相关。</li>
  <li><strong>按权重混合</strong>：softmax 把分数变成权重，然后用这些权重把所有 v 加权平均，得到这个 token 的新向量。</li>
</ol>

<div class="formula">Attention(Q, K, V) = softmax( Q·Kᵀ / √d<sub>k</sub> ) · V<small>一次矩阵乘算出所有 token 两两之间的关系，再乘回去——这就是"通信"</small></div>

<p>为什么除以 √d？因为维度一高，点积的方差就变大，softmax 会被推到一个几乎 one-hot 的饱和区，梯度几乎消失。除以维度的平方根，是把分数拉回一个"还能学习"的尺度。</p>

<h2>多头：一次看一种关系</h2>

<p>一组 q/k/v 只能捕捉一种关系。所以真实模型会并行做 32 组（叫 32 个头），每组有自己的投影矩阵：有的头学"它指代谁"，有的头学"形容词修饰谁"，有的头学"前后位置"。最后把 32 个头的结果拼起来，再过一个输出矩阵。</p>

<p>这就是为什么第 07 章里每个 Transformer 块的注意力部分是 <span class="code-inline">4d²</span>：Q、K、V、输出投影，四个 d×d 矩阵。</p>

<h2>完整架构：从"床前明月"到"光"</h2>

<p>在拆零件之前，先把整条流水线拉直。一次前向只有九步——点图里任意一步，下面会显示它在做什么。</p>

<ol>
  <li><strong>输入文本</strong>：<span class="code-inline">"床前明月"</span>。</li>
  <li><strong>Tokenizer</strong>：BPE 切成 token id。模型不认识汉字，只认识整数。</li>
  <li><strong>Embedding</strong>：每个 id 查一行 d 维向量。这张 V×d 的表本身也是参数。</li>
  <li><strong>Transformer 块 × L</strong>：归一化 → 注意力 → 残差 → 归一化 → FFN → 残差。位置编码（RoPE）、因果遮罩、KV cache 都在这一步里。</li>
  <li><strong>最终 LayerNorm</strong>：把尺度拉回正常范围。</li>
  <li><strong>LM Head</strong>：d×V 的线性层，输出词表上每个 token 的分数。</li>
  <li><strong>Softmax</strong>：分数变成概率。</li>
  <li><strong>采样</strong>：按概率抽一个（温度、top-k 在这里起作用）。</li>
  <li><strong>回环</strong>：把新 token 拼回输入，回到第 1 步。这就是自回归。</li>
</ol>

<div class="lab" data-lab="fullarch">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 08a</b> · 完整架构</span>
    <span class="lab__status" data-el="status">④ Transformer 块 × L · 4/9</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__stage lab__span">
      <canvas data-el="canvas" class="fullarch-canvas"></canvas>
    </div>
    <div class="lab__span readout" style="min-height:92px">
      <div style="display:block">
        <b data-out="title" style="display:block;font-size:12px;margin-bottom:5px">④ Transformer 块 × L</b>
        <span data-out="detail" style="display:block;font-size:12.5px;line-height:1.8;color:var(--panel-dim)">点图中任意一步看说明。</span>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>九步里只有第 4 步是"重"的：它占了 99% 的参数和几乎全部计算。<strong>其余八步都是查表、矩阵乘、归一化这类簿记工作</strong>——所以"优化一个大模型"，本质上就是优化第 4 步。</p></div>
</div>

<div class="note"><b>回环不是免费的</b>每生成一个 token，整条流水线都要重跑一遍。这就是为什么输出越长越慢，也是为什么需要 KV cache：把已经算过的 K/V 存下来，第 4 步只算新 token 的那一份。</div>

<h2>一个块的完整解剖</h2>

<p>把一层拆到底，它其实只有四行：</p>

<pre class="code" data-label="一个 Transformer 块">x = x + Attention(LayerNorm(x))   <span class="c">// 注意力子层 + 残差</span>
x = x + FFN(LayerNorm(x))         <span class="c">// 前馈子层 + 残差</span></pre>

<p>四个部件，各自解决一个具体问题：</p>

<div class="terms">
  <dl>
    <dt>残差（+ x）</dt>
    <dd>没有它，梯度要穿过几十层才能回到第一层，会衰减到零。<strong>残差给梯度修了一条高速公路</strong>：每一层只学"增量"，主干信息可以原样流过去。2015 年 ResNet 证明它能让网络深到 100 层，Transformer 直接继承了这个想法。</dd>
    <dt>LayerNorm</dt>
    <dd>把每个 token 的向量重新标准化到均值 0、方差 1（再学一个缩放和偏移）。它保证每一层的输入尺度稳定，训练不会因为某一层数值爆炸而崩掉。</dd>
    <dt>注意力子层</dt>
    <dd>负责 token <em>之间</em>的通信，参数 <span class="code-inline">4d²</span>。</dd>
    <dt>前馈子层（FFN）</dt>
    <dd>负责每个 token <em>自己</em>的加工：<span class="code-inline">d → 4d → d</span> 的两层 MLP，参数 <span class="code-inline">8d²</span>。<strong>它是参数的大头（约 2/3）</strong>，也被认为存放了大部分"知识"。</dd>
  </dl>
</div>

<p>位置很关键：现代模型都是 <strong>Pre-LN</strong>（先归一化再进子层）。2017 年的原始论文是 Post-LN（子层之后再归一化），那个版本训练时必须小心翼翼地预热学习率，一旦层数变深就容易发散。把 LN 挪到前面之后，深层训练一下子变稳了——这是一个几乎零成本、却决定了"能不能堆到 100 层"的工程细节。</p>

<p>整个模型则是：<strong>token 嵌入 → N 个块 → 最后一个 LayerNorm → 输出头</strong>。三种形态按需求选：</p>

<div class="cards">
  <div class="card"><div class="card__tag">Encoder-only</div><h4>BERT 类</h4><p>双向看全文，适合理解、分类、检索。不能直接生成。</p></div>
  <div class="card"><div class="card__tag">Decoder-only</div><h4>GPT / Llama 类</h4><p>因果遮罩，从左往右。今天几乎所有大模型都是这一种。</p></div>
  <div class="card"><div class="card__tag">Encoder-Decoder</div><h4>T5 / 原始 Transformer</h4><p>编码器读输入、解码器生成输出，适合翻译这类"输入→输出"任务。</p></div>
</div>

<h2>三种变奏：今天的模型在换哪些零件</h2>

<p>骨架没变，但每个零件都被换过一遍，动机几乎都是同一句话：<strong>省显存、省带宽、省算力</strong>。</p>

<div class="terms">
  <dl>
    <dt>注意力：MHA → GQA → MLA → 稀疏</dt>
    <dd>标准多头注意力（MHA）每个头都有自己的一组 K/V。推理时要缓存所有历史 token 的 K/V，叫 KV cache——上下文一长，它就是显存杀手。<strong>MQA</strong> 让所有头共享一组 K/V；<strong>GQA</strong> 折中，分成 8 组（Llama-3 70B 是 64 个查询头 / 8 组 K/V，KV cache 直接降到 1/8）；<strong>MLA</strong>（DeepSeek V2/V3）把 K/V 压成一个低秩的"潜向量"，用的时候再投影回来。到了 <strong>V4</strong>，注意力进一步变成<em>混合稀疏</em>：先压缩、再只挑一小部分 token 参与计算——因为 100 万 token 的上下文，稠密注意力根本算不动。</dd>
    <dt>前馈：dense → MoE</dt>
    <dd>稠密 FFN 每个 token 都要过全部参数。MoE（混合专家）把 FFN 拆成几十上百个"专家"，每个 token 只路由到其中几个。<strong>于是"总参数"和"激活参数"分家了</strong>：DeepSeek-V3 总参数 671B，但每个 token 只激活 37B。这也是为什么现在宣传参数必须说清楚是哪一个。</dd>
    <dt>归一化与位置：LayerNorm → RMSNorm，绝对位置 → RoPE</dt>
    <dd>RMSNorm 去掉均值中心化，只除以均方根——省一点计算，效果几乎不变。绝对位置编码（学一张表）换成了 RoPE：把位置"旋转"进 q 和 k 的点积里，天然支持外推，也让长上下文扩展容易得多。</dd>
  </dl>
</div>

<p>还有一条更远的支线：<strong>线性注意力与状态空间模型</strong>（Mamba、Jamba 一类），把 <span class="code-inline">O(n²)</span> 换成 <span class="code-inline">O(n)</span>，代价是表达力和工程成熟度。目前主流仍是 Transformer，但混合架构已经在一些长序列场景里出现。</p>

<h2>两件必须补上的事</h2>

<div class="terms">
  <dl>
    <dt>因果遮罩（causal mask）</dt>
    <dd>GPT 的训练目标是"猜下一个词"，如果允许它看右边，那就是抄答案。所以在算注意力时，把"未来"的位置全部设成 −∞，softmax 之后权重就是 0。<strong>这就是"自回归"的技术含义。</strong></dd>
    <dt>位置编码（position）</dt>
    <dd>注意力是加权求和，交换两个词的顺序，结果不变——它天生对顺序无感。所以必须人为把位置信息加进去：早期用正弦函数，现在多用 RoPE（旋转位置编码），把位置"转"进 q 和 k 的点积里。</dd>
  </dl>
</div>

<h2>它到底贵在哪</h2>

<p>注意力要算所有 token 两两之间的关系，复杂度是 <span class="code-inline">O(n²)</span>。<strong>上下文翻倍，注意力计算量翻四倍。</strong>这就是为什么"把上下文从 8K 提到 128K"不是加个参数的事——它要重新设计训练、推理和显存。</p>

<p>把这一章和前面接起来看：第 04 章的一个神经元是"输入 × 权重"；第 06 章的全连接层是"每个位置各自乘"；Transformer 是"先按关系混合，再各自乘"。<em>矩阵乘还是那个矩阵乘，只是乘的矩阵变成了由 token 之间关系动态决定的。</em></p>

<h2>五个真实模型的架构</h2>

<p>同一张骨架，换零件的组合，长出完全不同的成本结构。下面的数字取自各家公开的技术报告与模型卡（四舍五入）。</p>

<table class="tbl">
  <thead><tr><th>模型</th><th>层数</th><th>宽度 d</th><th>注意力</th><th>FFN</th><th>总参数</th><th>激活</th></tr></thead>
  <tbody>
    <tr><td>GPT-3 175B</td><td>96</td><td>12288</td><td>MHA 96 头</td><td>dense 4d</td><td>1750 亿</td><td>1750 亿</td></tr>
    <tr><td>Llama-3 70B</td><td>80</td><td>8192</td><td>GQA 64/8</td><td>SwiGLU 28672</td><td>706 亿</td><td>706 亿</td></tr>
    <tr><td>DeepSeek-V3</td><td>61</td><td>7168</td><td>MLA</td><td>MoE 256+1，取 8</td><td>6710 亿</td><td><b>370 亿</b></td></tr>
    <tr><td>DeepSeek-V4-Pro</td><td>61</td><td>7168</td><td>CSA + HCA 混合</td><td>MoE 384+1，取 6</td><td>1.6 万亿</td><td><b>490 亿</b></td></tr>
    <tr><td>Mixtral 8x7B</td><td>32</td><td>4096</td><td>GQA 32/8</td><td>MoE 8 选 2</td><td>467 亿</td><td>129 亿</td></tr>
    <tr><td>Qwen2.5 72B</td><td>80</td><td>8192</td><td>GQA 64/8</td><td>SwiGLU 29568</td><td>727 亿</td><td>727 亿</td></tr>
  </tbody>
</table>

<div class="note"><b>V4 到底换掉了什么</b>对比 V3（MLA + 256 个专家），V4-Pro 做了一次结构性换代：注意力从"低秩压缩"变成<strong>混合稀疏</strong>（CSA + HCA）——先把 token 压成更短的表示，再用一个"索引器"（64 个头、每层只挑 <span class="code-inline">top-1024</span> 个 token）决定这次看谁。官方数字：1M 上下文下，单 token 推理 <strong>FLOPs 只有 V3.2 的 27%</strong>，<strong>KV cache 只剩 10%</strong>。残差也换成了 mHC（流形约束超连接），训练用 Muon 优化器，专家数从 256 涨到 384（每 token 取 6 个）。</div>

<div class="note"><b>这些数字从哪来</b>层数 61、宽度 7168、专家 384、词表 129280、128 个注意力头——全部来自官方发布的 <span class="code-inline">config.json</span>；总参数 1.6T / 激活 49B 来自官方技术报告与模型卡。<strong>能查到出处的才写，查不到的留白</strong>——这也是看前沿模型该有的习惯。</div>

<div class="lab" data-lab="arch">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 08b</b> · 架构剖面：换个模型看零件</span>
    <span class="lab__status" data-el="status">Llama-3 70B</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__span chips" data-el="chips"></div>
    <div class="lab__stage lab__span">
      <canvas data-el="canvas" class="arch-canvas"></canvas>
    </div>
    <div class="lab__span readout readout--dense" style="grid-template-columns:repeat(3,1fr)">
      <div class="readout__row"><span>层数</span><b data-out="layers">–</b></div>
      <div class="readout__row"><span>宽度 d</span><span data-out="d">–</span></div>
      <div class="readout__row"><span>注意力</span><span data-out="attn">–</span></div>
      <div class="readout__row"><span>前馈 FFN</span><span data-out="ffn">–</span></div>
      <div class="readout__row"><span>归一化</span><span data-out="norm">–</span></div>
      <div class="readout__row"><span>位置编码</span><span data-out="pos">–</span></div>
      <div class="readout__row"><span>词表</span><span data-out="vocab">–</span></div>
      <div class="readout__row"><span>总参数</span><b data-out="params">–</b></div>
      <div class="readout__row"><span>激活参数</span><b data-out="active">–</b></div>
    </div>
    <div class="lab__span" data-out="note" style="font-size:13px;color:var(--panel-dim);line-height:1.75"></div>
  </div>
  <div class="lab__foot"><p>注意 DeepSeek-V3 那一行：总参数 6710 亿，激活只有 370 亿——<strong>MoE 让"参数多"和"算得多"不再是同一件事</strong>。而 Llama-3 的 64/8 说明它的 KV cache 只有标准多头的 1/8。GPT-4 / Gemini / Claude 的架构没有公开，公开信息只到"MoE + 长上下文"这一层——那不是遗漏，是竞争策略。</p></div>
</div>

<div class="note"><b>看这张表的正确方式</b>不要比"参数量"，要比<strong>成本结构</strong>：同样的 70B 级模型，dense 的每个 token 都要过全部参数，MoE 只过一部分；GQA 把 KV cache 砍到 1/8，MLA 砍得更狠。这些选择决定了它在你的机器上能不能跑、能跑多快。</div>

<h2>把这些写成代码</h2>

<p>上面所有零件，加起来不到 150 行 PyTorch。<span class="code-inline">tools/transformer_lab.py</span> 是一个能跑的微型 GPT：词表 182、d=64、2 层、4 头（2 组 K/V）、上下文 8——CPU 上训练 150 步约 4 秒。</p>

<h3>① 残差块：两次归一化，两条残差</h3>

<pre class="code" data-label="Block · Pre-LN">class Block(nn.Module):
    def __init__(self, d, n_head, n_kv, hidden):
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn, self.ffn = GQA(d, n_head, n_kv), SwiGLU(d, hidden)

    def forward(self, x, mask):
        a, _ = self.attn(self.n1(x), mask)
        x = x + a                       <span class="c"># 残差 1</span>
        x = x + self.ffn(self.n2(x))    <span class="c"># 残差 2</span>
        return x</pre>

<p>注意顺序：<strong>先归一化，再进子层</strong>（Pre-LN），残差走的是原始输入。这就是"能堆到 61 层"的那个细节。</p>

<h3>② GQA + RoPE：64 个查询头，8 组 K/V</h3>

<pre class="code" data-label="GQA · 分组共享 KV">q = self.wq(x).view(B, T, H,  hd).transpose(1, 2)   <span class="c"># (B, 64, T, hd)</span>
k = self.wk(x).view(B, T, KV, hd).transpose(1, 2)   <span class="c"># (B,  8, T, hd)</span>
q, k = rope(q), rope(k)                            <span class="c"># 位置"转"进点积</span>
k = k.repeat_interleave(H // KV, dim=1)            <span class="c"># 8 组 → 64 头</span>

att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
att = att.masked_fill(mask, float('-inf'))         <span class="c"># 因果遮罩</span>
w   = F.softmax(att, dim=-1)                       <span class="c"># 掩掉的正好是 0</span>
out = w @ v</pre>

<p><span class="code-inline">repeat_interleave</span> 那一行就是"省显存"的全部秘密：K/V 只存 8 份，算的时候临时复制成 64 份。<strong>存储按 8 算，计算按 64 算。</strong></p>

<h3>③ SwiGLU：带闸门的前馈</h3>

<pre class="code" data-label="SwiGLU">class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)   <span class="c"># 闸门</span>
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))</pre>

<p>标准 FFN 是 <span class="code-inline">d → 4d → d</span>；SwiGLU 多了一条门控支路，所以中间维要用 8/3·d 左右，参数量才和 4d 的版本持平（Llama-3 用 3.5d，Qwen 用 3.6d——都是这个折中）。</p>

<h3>④ 采样：把 logits 变成一个 token</h3>

<pre class="code" data-label="温度 + 多项式采样">logits = model(x)[0, -1] / temp          <span class="c"># 温度在 softmax 之前</span>
p = F.softmax(logits, dim=-1)
nxt = torch.multinomial(p, 1)            <span class="c"># 按概率抽，不是取最大</span></pre>

<h3>整机：TinyGPT</h3>

<pre class="code" data-label="组装">class TinyGPT(nn.Module):
    def __init__(self, vocab, d=64, n_layer=2, n_head=4, n_kv=2, ctx=8):
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [Block(d, n_head, n_kv, 4 * d) for _ in range(n_layer)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight      <span class="c"># tied：省一份 V×d</span>

    def forward(self, idx):
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.norm(x))          <span class="c"># → (B, T, V) 的 logits</span></pre>

<p>跑一遍的真实输出（不是示意）：</p>

<pre class="codeout">词表 182 · 上下文 8 · d=64 · 2 层 · 4 头（2 组 K/V）
[参数量] embedding(tied) 11,648 + 每块 61,568 × 2 + norm 64 = 134,848
[训练] 150 步 · 最终 loss 0.589（随机基线 log(182)=5.20）· 4210 ms
[形状] input (1, 4) → emb (1, 4, 64) → logits (1, 4, 182)
[注意力] 第 1 块 · 第 1 头 · 4 个 token：
   1.00 0.00 0.00 0.00
   0.62 0.38 0.00 0.00
   0.34 0.47 0.19 0.00
   0.11 0.11 0.37 0.42
[采样] 温度 0.8：床前，花落知多少。白日依山尽，独钓寒江雪。孤
[循环] 1 个块循环 2 次 vs 2 个独立块：参数 73,280 vs 134,848（计算量相同，都是 2 块）</pre>

<p>三个可以对着看的数字：</p>

<ul>
  <li><strong>注意力矩阵</strong>：第 i 行只有前 i 列非零，每行和为 1——这就是因果遮罩在矩阵上的样子。</li>
  <li><strong>loss 0.589</strong>：从随机基线的 5.20 降下来，已经能"写诗"，但句子会串（"花落知多少"接"白日依山尽"）。继续训到 0.13 就会一字不差地背——第 08 章那个过拟合，在 13 万参数上照样发生。</li>
  <li><strong>循环 73,280 vs 独立 134,848</strong>：同样算 2 个块，参数量省了 46%。这就是 Loop Transformer 的全部账。</li>
</ul>

<div class="note"><b>自己跑一遍</b><span class="code-inline">python tools/transformer_lab.py</span>（需要 PyTorch CPU 版）。它和附录 A 用的是同一个思路：把课上讲的每个概念都写成能执行的代码，然后看它的真实输出——而不是看图说话。</div>

<h2>再往前一步：Loop Transformer</h2>

<p>上面所有模型的深度都是"买"来的：加一层就多一份参数和显存。想让它"多想几遍"，最直接的办法是堆更多层——成本线性增长，训练越来越难。</p>

<p>另一个思路很朴素：<strong>同一组层，反复用。</strong> 一张 3 层的网络把权重循环 8 次，就有了 24 层的"有效深度"，而参数还是 3 层的量。这就是 <strong>Loop Transformer</strong>（也叫循环深度 / recurrent depth）。</p>

<div class="terms">
  <dl>
    <dt>它不是新东西</dt>
    <dd>2018 年的 Universal Transformer 就做过：一层共享权重循环多步，还配了一个"想够了就停"的自适应停机机制（ACT）。当时没成为主流，因为并行度差、训练不稳，而且"堆层"那条路还够走。</dd>
    <dt>为什么 2024–2025 又热起来</dt>
    <dd>因为 <strong>test-time compute</strong> 成了关键词：让模型在推理时多花算力，往往比训练时多花算力更划算。循环正好提供了"同一个模型、可变的思考步数"。这两年 Huginn（3.5B，推理时最多迭代 64 次）、Ouro（1.4B / 2.6B，把"循环几次"也变成可学习的）等工作把它重新推上台面；更早还有理论工作证明"循环的 Transformer 能模拟图灵机"。</dd>
    <dt>和思维链（CoT）的区别</dt>
    <dd>CoT 把中间步骤<em>写进上下文</em>——显式、可读、费 token；循环在<em>隐状态里</em>迭代——隐式、不可读、不占上下文。前者你现在就能用，后者还在研究阶段。</dd>
  </dl>
</div>

<div class="lab" data-lab="loop">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 08c</b> · 循环深度</span>
    <span class="lab__status" data-el="status">循环 4 次</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" style="aspect-ratio:1.15/1"></canvas>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">循环次数 N</span><span class="ctl__val" data-out="nv">4</span></span>
        <input type="range" data-el="n" min="1" max="8" step="1" value="4" aria-label="循环次数"></label>
      <div class="readout">
        <div class="readout__row"><span>有效深度</span><b data-out="depth">–</b></div>
        <div class="readout__row"><span>参数量</span><span data-out="params">–</span></div>
        <div class="readout__row"><span>计算量</span><span data-out="compute">–</span></div>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>拖滑块，只有右边的回环在变：<strong>参数一点没涨，算力线性涨</strong>。这就是"用推理时间换能力"最直接的形式。真实系统还会学一个"什么时候停"的判据：简单问题循环少、难题循环多。</p></div>
</div>

<p>代价也很真实：</p>

<ul>
  <li><strong>训练不稳定</strong>：同一组权重被反复求导，梯度会累积放大或消失，通常要靠噪声注入、随机深度、门控来压。</li>
  <li><strong>并行度差</strong>：层内可以并行，层与层之间必须串行。循环 8 次就是 8 倍的串行延迟。</li>
  <li><strong>容量受限</strong>：权重共享意味着所有"思考步骤"共用同一套变换，表达力不如同参数量的深网络。</li>
</ul>

<p>所以它现在的定位是：<em>研究前沿的一条支线，还不是生产架构</em>。但它指出的方向值得记住——<strong>深度不一定等于层数，思考可以是一个循环。</strong></p>

<h2>实验 08 · 谁在看谁</h2>

<p>下面是一个人造的 2 维词向量空间：距离越近，语义越相关。选一个查询词，看它的注意力权重怎么分。右边那个白色圆点，就是"按权重混合之后的新向量"——它已经不是一个词，而是这个词混合了上下文之后的表示。</p>

<div class="lab" data-lab="attn">
  <div class="lab__bar">
    <span class="lab__dot is-live" data-el="dot"></span>
    <span class="lab__title"><b>实验 08</b> · 注意力：谁在看谁</span>
    <span class="lab__status" data-el="status">查询：猫</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" class="is-square"></canvas>
    </div>
    <div class="ctls">
      <div class="ctl">
        <span class="ctl__top"><span class="ctl__label">查询词（它要去看谁）</span></span>
        <div class="chips" data-el="chips"></div>
      </div>
      <button class="btn" data-el="causal">因果遮罩：关</button>
      <div class="readout">
        <div class="readout__row"><span>权重最高的两个</span><span data-out="top">–</span></div>
        <div class="readout__row"><span>输出向量</span><span data-out="vec">–</span></div>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>为了看清"词与词"的关系，这里把每个词看自己的那一份权重去掉了；真实模型会保留自己（而且往往是权重最大的一项）。<strong>线越粗 = 权重越大 = 这个 token 对输出的贡献越多。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 选「猫」，看它主要看向谁；再选「沙发」，比较两者。② 打开「因果遮罩」，让「猫」只能看它左边的词（猫在第 1 位，左边没人），观察输出塌成什么。③ 想一想：如果 32 个头各自看不同的关系，把它们拼起来会发生什么？</div>

<p>下一章，我们把这个"会看上下文"的模型，变成一台"一个字一个字往外吐"的机器。</p>
`
  },

  /* ------------------------------------------------------------------ 09 */
  {
    id: 'llm',
    no: '10',
    kicker: '第二篇 · LANGUAGE MODEL',
    title: '语言模型：一个字一个字地生成',
    lede: '你在第 08 章训练的那个小模型，和 GPT 做的是同一件事：给定前文，输出下一个 token 的概率分布。所有的"智能"，都是把这件事做到极致之后长出来的。',
    body: `
<p>语言模型的定义只有一句话：<strong>给它一段文本，它输出词表上每个 token 出现的概率。</strong>整段文本的概率，就是这些条件概率连乘起来。GPT 的全部预训练目标，就是这个。</p>

<h2>token 不是字，也不是词</h2>

<p>模型处理的最小单位叫 token。它由 BPE（字节对编码）切出来：先把高频的字符组合合并成一个 token，反复合并几千次。于是：</p>

<ul>
  <li>英文里一个 token 大约 0.75 个单词：<span class="code-inline">unbelievable</span> 可能被切成 <span class="code-inline">un + believ + able</span>；</li>
  <li>中文里一个汉字通常 1–2 个 token，取决于词表；</li>
  <li>"1000 token" 大约是一页中文的三分之二。</li>
</ul>

<p>为什么不用字？因为汉字有几万个，用字做词表，输出层会大到离谱；用词又会有无穷多的组合。BPE 是在"词表大小"和"序列长度"之间找的一个平衡点。</p>

<h2>生成 = 采样，不是取最大值</h2>

<p>模型输出的是一个分布，比如"床前明月"之后：光 34%、夜 14%、松 11%……如果每次都取概率最大的（贪心），输出会变得呆板、重复，而且一旦走错就再也回不来。所以真实系统是在<strong>采样</strong>：按概率抽一个。</p>

<div class="terms">
  <dl>
    <dt>温度 T</dt>
    <dd>把概率重新洗一遍：<span class="code-inline">p' ∝ p^(1/T)</span>。T &lt; 1 让分布更尖（更保守），T &gt; 1 让分布更平（更发散），T → 0 就退化成贪心。</dd>
    <dt>top-k / top-p</dt>
    <dd>把长尾切掉：只保留概率最高的 k 个（或累计概率到 p 为止）再重新归一化。<strong>这是为了防止偶尔抽到一个荒谬的 token，把整段话带偏。</strong></dd>
  </dl>
</div>

<h2>它为什么会一本正经地胡说</h2>

<p>因为训练目标是"下一个 token 像不像人写的"，<em>不是"这句话是不是真的"</em>。模型没有任何事实核查机制：它的知识是参数里的一堆统计规律，遇到没学过的问题，它会生成一个"最像答案"的东西——语法正确、语气笃定、内容错误。这就是幻觉。</p>

<p>同理，它不知道自己不知道。要让它说"我不确定"，得靠后训练（第 13 章）去教。</p>

<h2>上下文窗口：它能看见的全部世界</h2>

<p>模型一次能处理的 token 数叫上下文窗口。窗口之外的东西，<strong>它是真的看不见</strong>——不是"忘了"，而是从来没进入过计算。这也解释了为什么长文档问答要先做检索：你得先把相关的那几段塞进窗口。</p>

<h2>实验 09 · 温度、top-k 与采样</h2>

<p>下面的分布是教学构造的（"床前明月"之后的十个候选），但它长得很像真实模型的输出：头部很尖，尾巴很长。拖温度和 top-k，看分布怎么变形，再采样看看会抽到什么。</p>

<div class="lab" data-lab="sample">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 09</b> · 从分布里抽一个字</span>
    <span class="lab__status">p(下一个 token | 床前明月)</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" style="aspect-ratio:4/3"></canvas>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">温度 T</span><span class="ctl__val" data-out="tv">1.00</span></span>
        <input type="range" data-el="temp" min="0.1" max="2" step="0.05" value="1" aria-label="温度"></label>
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">top-k</span><span class="ctl__val" data-out="kv">10</span></span>
        <input type="range" data-el="topk" min="1" max="10" step="1" value="10" aria-label="top-k"></label>
      <div class="readout">
        <div class="readout__row"><span>抽到</span><b data-out="last">–</b></div>
        <div class="readout__row"><span>它的概率</span><span data-out="conf">–</span></div>
      </div>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="one">采样一次</button>
        <button class="btn" data-el="many">采样 200 次</button>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>把温度调到 0.2，再点「采样 200 次」：几乎全落在同一个字上，输出变得可预测但呆板。调到 1.6：长尾被翻出来，"明月"后面开始出现莫名其妙的字。<strong>温度就是在"稳定"和"创造力"之间调一个旋钮。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① T=1、top-k=10，点 20 次「采样一次」，看结果分布。② 把 top-k 降到 3，再采 20 次。③ 把 T 调到 1.8，top-k 保持 10，看看会抽出什么。④ 想一想：为什么没有一个"正确"的温度，只有"适合这个任务"的温度？</div>

<p>到这里，语言模型这条线走完了：token → 概率 → 采样 → 上下文。下一章换一种 modality：怎么从噪声里生出一张图。</p>
`
  },

  /* ------------------------------------------------------------------ 10 */
  {
    id: 'diffusion',
    no: '11',
    kicker: '第二篇 · DIFFUSION',
    title: '扩散模型：从噪声里雕出一张图',
    lede: 'AI 生图的原理不是"画"，而是"去噪"：先给一张纯噪声，然后一步一步把噪声减掉，每一步只改一点点，一百步之后图像浮现出来。',
    body: `
<p>生成图像有两条技术路线。一条是 GAN：一个生成器一步出图，一个判别器打分，两者对抗。它快，但训练极不稳定，容易"模式崩溃"（只会画少数几种图）。另一条是<strong>扩散模型</strong>：慢，但稳，而且能覆盖整个数据分布。今天你用的绘图工具，基本都是后者（或它的变体）。</p>

<h2>前向：把图一步一步毁掉</h2>

<p>扩散模型的训练数据是"加噪"造出来的。取一张真实图片 x₀，按一个固定的日程加噪 T 次（通常 1000 步），最后变成纯高斯噪声：</p>

<div class="formula">x<sub>t</sub> = √ᾱ<sub>t</sub> · x₀ + √(1 − ᾱ<sub>t</sub>) · ε &nbsp;&nbsp;&nbsp; ε ~ N(0, I)<small>ᾱ 是一个预先定好的衰减曲线。t=0 是原图，t=1 是纯噪声</small></div>

<p>注意它是<em>解析</em>的：不需要真的迭代一千次，任意 t 都能一步算出来。所以训练时可以随机抽 t，直接得到对应的噪声图。</p>

<h2>反向：学一个"预测噪声"的网络</h2>

<p>如果知道每一步加了什么噪声，把它减掉就行了。所以网络要学的就是：<strong>给定 x_t 和 t，预测那个 ε。</strong></p>

<div class="formula">L = E<sub>x₀, ε, t</sub> ‖ ε − ε<sub>θ</sub>(x<sub>t</sub>, t) ‖²<small>非常朴素的一个均方误差。整个 Stable Diffusion 就是在最小化它</small></div>

<p>训练好之后，从纯噪声出发，反复做"预测噪声 → 减掉一点 → 加一点点新噪声"，一千步之后，噪声变成了图像。每一步只解决一个很小的任务，所以每一步都不难——这就是扩散模型能work的核心原因。</p>

<div class="note"><b>一个等价的看法</b>预测噪声 ≈ 估计<strong>分数</strong>（score，即数据分布对数的梯度）。分数指向"数据更密的方向"。所以反向采样的本质是：每一步都朝"更像真实图像"的方向挪一小步。两种推导（DDPM 的噪声预测、score-based 的朗之万动力学）在数学上等价。</div>

<h2>文字怎么控制画面</h2>

<p>文本先被编码成一串向量，然后在去噪网络的每一层里，通过<strong>交叉注意力</strong>注入：图像的特征去 query 文本的向量。所以"一只戴帽子的猫"里的"帽子"会作用在画面中间，"猫"作用在整体——这也是为什么改一个词，只有局部会变。</p>

<h2>它为什么比语言模型贵</h2>

<p>生成一个 token 只要一次前向；生成一张图通常要 20–50 次前向，而且每次都要处理整张图（几万到几十万个"像素 token"）。所以同样一句提示词，出一张图的计算量可能是一次几百字回答的几十倍。</p>

<h2>实验 10 · 从噪声里采样出两个月亮</h2>

<p>下面这个实验跳过了训练：我们直接使用数据的<strong>真实分数</strong>（对 200 个数据点做核密度估计，得到精确的后验均值），所以你能看到"如果模型完美，每一步会做什么"。金点是当前样本，灰点是真实分布。</p>

<div class="lab" data-lab="diffusion">
  <div class="lab__bar">
    <span class="lab__dot" data-el="dot"></span>
    <span class="lab__title"><b>实验 10</b> · 反向扩散采样</span>
    <span class="lab__status" data-el="status">未开始</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" class="is-square"></canvas>
    </div>
    <div class="ctls">
      <label class="ctl"><span class="ctl__top"><span class="ctl__label">前向：加噪到第 t 步</span><span class="ctl__val" data-out="tv">0.00</span></span>
        <input type="range" data-el="t" min="0" max="1000" step="1" value="0" aria-label="时间步"></label>
      <div class="readout">
        <div class="readout__row"><span>反向步数</span><span data-out="step">0 / 40</span></div>
      </div>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="run">开始反向采样</button>
        <button class="btn" data-el="reset">重置</button>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>拖动上面的滑块 = 前向过程（数据变成噪声）；点按钮 = 反向过程（噪声变成数据）。<strong>注意反向时点云不是一下子出现，而是慢慢"分叉"成两个月亮</strong>——模型先决定大形状，再补细节。</p></div>
</div>

<div class="note"><b>观察任务</b>① 把 t 慢慢从 0 拖到 1，看两个月亮怎么被噪声吞掉。② 点「开始反向采样」，注意第 5 步、第 20 步、第 40 步的点云形状。③ 想一想：为什么"预测噪声"比"直接生成图像"更容易学？</div>

<p>下一章，我们把图像和文字放进同一个空间——那是多模态的起点。而"预测下一步"这个想法再推一步，就是世界模型。</p>
`
  },

  /* ------------------------------------------------------------------ 11 */
  {
    id: 'multimodal',
    no: '12',
    kicker: '第二篇 · MULTIMODAL & WORLD MODEL',
    title: '多模态与世界模型：把图和文放进同一个空间',
    lede: '一个模型能同时理解图和文，靠的不是"两个模型拼起来"，而是把它们映射到同一个向量空间——在那里，一张猫的照片和"一只猫"这句话离得很近。',
    body: `
<p>语言模型只处理文本。但人不是这样：我们看见图、听见声音、读到文字，并且在同一个脑子里把它们对齐。多模态模型做的第一件事，就是<strong>把不同模态映射到同一个向量空间</strong>。</p>

<h2>CLIP：四亿对图文教出来的"距离感"</h2>

<p>OpenAI 的 CLIP 用了一个极简的训练目标：拿 4 亿对（图片, 描述），让配对的图文向量<strong>靠近</strong>，让不配对的<strong>推远</strong>。这叫对比学习。训完之后，你不需要分类头——把候选描述都编码一遍，取相似度最高的那个，就是零样本分类。</p>

<p>它带来的能力很朴素但很强大：<em>"距离可比"</em>。于是可以做以图搜图、以文搜图、给图片打标签、判断一张图是否符合一段文字。</p>

<h2>VLM：给语言模型装一双眼睛</h2>

<p>今天说的"多模态大模型"，主流结构是：<strong>视觉编码器 → 投影层 → 语言模型</strong>。图像被切成小块（patch），编码成一串向量，投影到语言模型的维度，然后<em>当作"图像 token"拼在文本 token 前面</em>。对语言模型来说，看图就是读一段特殊的文字。</p>

<p>所以它能做 OCR、看图答题、读图表——因为它把图变成了上下文的一部分。</p>

<h2>世界模型：在脑子里试错</h2>

<p>语言模型预测"下一个 token"，世界模型预测"下一个状态"。给它当前帧，它输出下一帧；给它当前状态和动作，它输出下一个状态。有了它，智能体可以在<strong>模型内部</strong>试错，而不必在现实里撞墙——这就是"规划"。</p>

<div class="terms">
  <dl>
    <dt>它解决什么问题</dt>
    <dd>现实世界的试错太贵（自动驾驶撞一次就完了）、太慢（机器人学一个动作要几分钟）。世界模型把试错搬到向量空间里，一次前向就是一次"想象"。</dd>
    <dt>它在哪出现</dt>
    <dd>视频生成模型（Sora 一类）本质上就是世界模型；机器人的"dreamer"在想象中训练策略；自动驾驶用预测模型做轨迹规划。</dd>
    <dt>它为什么危险</dt>
    <dd>误差会累积：一步偏 1%，一百步之后就是另一个世界。而且模型可能学到"讨好评分的捷径"，而不是真实的物理——这叫奖励作弊。</dd>
  </dl>
</div>

<div class="note warn"><b>一句话区分</b>语言模型学的是"人类会怎么说"，世界模型学的是"世界会怎么变"。前者是分布的统计，后者是动力学的近似。两者可以互相借力，但别混为一谈。</div>

<h2>实验 11 · 图文相似度矩阵</h2>

<p>下面 6 张图和 4 句描述，被映射到同一个 6 维空间（颜色 3 维 + 形状 3 维）。格子里的数字是余弦相似度：1.00 = 完全匹配，0.50 = 只对上一个属性，0.00 = 毫无关系。<strong>选一句描述，看它最像哪张图。</strong></p>

<div class="lab" data-lab="match">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 11</b> · 图文匹配</span>
    <span class="lab__status">余弦相似度</span>
  </div>
  <div class="lab__body">
    <div class="lab__stage">
      <canvas data-el="canvas" style="aspect-ratio:4/3"></canvas>
    </div>
    <div class="ctls">
      <div class="ctl">
        <span class="ctl__top"><span class="ctl__label">选一句描述</span></span>
        <div class="chips" data-el="chips"></div>
      </div>
      <div class="readout">
        <div class="readout__row"><span>当前描述</span><span data-out="cap">–</span></div>
        <div class="readout__row"><span>最像</span><b data-out="best">–</b></div>
        <div class="readout__row"><span>最不像</span><span data-out="bad">–</span></div>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>这里的特征是人手写的，所以矩阵干净得像教科书。真实的 CLIP 是从 4 亿对图文里学出来的，它的空间有 512 维，还会把"一只猫在沙发上"和"一只狗在沙发上"分得很开——<strong>但机制是同一条：把两种模态映射到一个空间，再用距离说话。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 选「青色的圆」，看它和哪张图的相似度是 1.00，和「青色的方块」是多少。② 为什么 0.50 这个数字反复出现？（提示：每个向量只有 2 个非零维度，余弦 = 对上的 1 维 ÷ √2·√2）③ 想一想：如果一句描述在图库里没有对应项，矩阵会长什么样？</div>

<p>剩下的问题只有一个：这些模型是怎么被造出来的？下一章把整个训练流水线拆开。</p>
`
  },

  /* ------------------------------------------------------------------ 12 */
  {
    id: 'pipeline',
    no: '13',
    kicker: '第二篇 · TRAINING PIPELINE',
    title: '预训练、中训练、后训练、增训、微调、强化学习',
    lede: '一个能用的模型不是"训一次"就有的，而是一条流水线：先读万卷书，再学说话，再学讨人喜欢，最后才适配到你的业务。每一阶段的数据量差三四个数量级。',
    body: `
<p>"训练一个大模型"这句话太粗了。真实的工业流程至少有五个阶段，每个阶段的数据量、目标函数、改动的参数都不一样。理解这条流水线，你就理解了 90% 的行业黑话。</p>

<h2>五个阶段</h2>

<div class="terms">
  <dl>
    <dt>① 预训练（pre-training）</dt>
    <dd>读整个互联网（十几万亿 token），目标只有一个：预测下一个 token。<strong>改全部参数。</strong>这是唯一一个"从零学知识"的阶段，也是唯一一个贵到只有少数公司做得起的阶段。</dd>
    <dt>② 中训练（mid-training / continued pre-training）</dt>
    <dd>在预训练权重上继续喂数据：高质量领域语料、长文档、代码。常见目的是<em>扩上下文</em>（8K → 128K）或补某个领域的知识。数据量是预训练的几十分之一，但比后训练大得多。</dd>
    <dt>③ 后训练 · SFT（监督微调）</dt>
    <dd>用人工写的「问题 → 好答案」对，教它"按对话格式回答"。数据量只有百万级——是预训练的<strong>百万分之一</strong>，但决定了它好不好用。</dd>
    <dt>④ 后训练 · 偏好对齐（RLHF / DPO）</dt>
    <dd>同一个问题给多个回答，让人排序，训一个奖励模型，再用强化学习（PPO）或直接偏好优化（DPO）把模型往"人更喜欢"的方向推。这一步教的是<em>分寸</em>：什么时候该拒绝、该多短、该多谨慎。</dd>
    <dt>⑤ 增训 · 微调（fine-tune / LoRA）</dt>
    <dd>把你的业务数据喂进去，让它学会你们的术语和格式。通常只训 LoRA（0.1%–1% 的参数），一张消费级显卡几小时就能做完。<strong>这是唯一一个你在自己电脑上跑得动的阶段。</strong></dd>
  </dl>
</div>

<h2>强化学习在这里到底做了什么</h2>

<p>很多人以为 RL 是让模型"学会推理"。在 RLHF 里不是——RL 优化的是<strong>人类偏好</strong>：同样的意思，哪种说法更让人满意。奖励来自一个学出来的奖励模型，而不是"正确答案"。</p>

<p>最近两年多了一类新玩法：<strong>RLVR</strong>（可验证奖励的强化学习）。数学题有标准答案、代码能跑测试，对错可以自动判定，于是可以直接用"对/错"当奖励去训推理。这比 RLHF 可靠得多，也是"推理模型"的训练方式之一。</p>

<div class="note"><b>一句话记住比例</b>预训练 15 万亿 token，中训练几千亿，SFT 几百万，偏好对齐几十万，微调几万。<strong>知识几乎全部来自预训练，"好用"几乎全部来自后训练。</strong></div>

<h2>实验 12 · 流水线的量级</h2>

<p>点每一行，看这个阶段吃什么数据、改哪些参数、要多少卡。条形长度是<strong>对数刻度</strong>——真实的差距是十亿倍，线性刻度画不出来。</p>

<div class="lab" data-lab="pipeline">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 12</b> · 五个阶段</span>
    <span class="lab__status" data-el="status">预训练 · 15 万亿 token</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__span" data-el="bars" style="display:flex;flex-direction:column;gap:2px"></div>
    <div class="lab__span readout readout--dense" style="grid-template-columns:repeat(3,1fr)">
      <div class="readout__row"><span>阶段</span><b data-out="name">–</b></div>
      <div class="readout__row"><span>目标函数</span><span data-out="goal">–</span></div>
      <div class="readout__row"><span>数据</span><span data-out="data">–</span></div>
      <div class="readout__row"><span>改哪些参数</span><span data-out="params">–</span></div>
      <div class="readout__row"><span>典型成本</span><span data-out="cost">–</span></div>
    </div>
    <div class="lab__span" style="font-size:13px;color:var(--panel-dim);line-height:1.7" data-out="note"></div>
  </div>
  <div class="lab__foot"><p>注意第 ⑤ 步的 LoRA：只训练两个小矩阵（低秩分解），参数量是原来的 1%，但效果常常接近全参数微调。<strong>这是普通人唯一能碰的一步。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 对比预训练和 SFT 的数据量，差几个数量级？② 哪个阶段开始用到"人类偏好"？③ 如果我要让模型学会公司内部的报销流程，该走哪一步？</div>

<p>最后一章：模型有了，"用起来"还差一层——它得能动手。</p>
`
  },

  /* ------------------------------------------------------------------ 13 */
  {
    id: 'agent',
    no: '14',
    kicker: '第二篇 · AGENT & HARNESS',
    title: 'Agent 与 Harness：模型的手、脚和刹车',
    lede: '一个只会说话的模型，能写代码但不能运行、能查资料但看不到网页。让它从"会说"变成"会做"，需要两样东西：工具，和一个负责调度、限权、兜底的运行层。',
    body: `
<p>Agent（智能体）不是什么新模型，而是一种<strong>用法</strong>：模型不再只输出文本，而是输出"动作"——调用一个工具、读一个文件、发一个请求。环境返回结果，再喂回模型，模型决定下一步。如此循环，直到任务完成。</p>

<div class="formula">模型 → 动作 → 环境 → 观察 → 模型 → …<small>这个循环里，模型是大脑；工具是手脚；中间的调度层叫 harness</small></div>

<h2>Harness 是什么</h2>

<p>Harness（驾驭层）是跑这个循环的软件。它本身不含智能，但没有它，模型什么也做不了：</p>

<div class="terms">
  <dl>
    <dt>上下文管理</dt>
    <dd>决定每一步往窗口里放什么：系统提示、对话历史、工具结果、文件片段。窗口满了要压缩、要摘要、要丢弃旧内容——这是 agent 能不能跑长任务的关键。</dd>
    <dt>工具执行</dt>
    <dd>把模型输出的"调用意图"变成真实的函数调用，再把结果格式化成模型能读的文本。<em>工具的参数校验、超时、重试，全在这里。</em></dd>
    <dt>权限与安全</dt>
    <dd>哪些工具可以调、哪些路径不能写、要不要人工确认。模型不知道"rm -rf"有多危险，harness 必须知道。</dd>
    <dt>循环控制</dt>
    <dd>什么时候停：模型给出最终回答、达到最大步数、连续失败、或者用户打断。没有这一层，agent 会无限循环烧钱。</dd>
  </dl>
</div>

<h2>为什么模型自己做不到</h2>

<ul>
  <li><strong>它是无状态的</strong>：每次调用都是新的一次，它不记得上一次做了什么——除非 harness 把历史塞回去。</li>
  <li><strong>它不能执行任何东西</strong>：它只会输出 token。真正读写文件、发请求的，永远是外面那层程序。</li>
  <li><strong>它会跑偏</strong>：目标模糊时，它可能反复调用同一个工具，或者把错误的结果当成事实继续往下推。</li>
</ul>

<p>所以"agent 好不好用"，一半取决于模型，一半取决于 harness 的工程质量。同一个模型，换个 harness，完成率能差一倍。</p>

<h2>常见的失败模式</h2>

<div class="terms">
  <dl>
    <dt>死循环</dt><dd>反复调用同一个工具，每次拿到同样的结果。要有"重复检测"和最大步数。</dd>
    <dt>上下文爆掉</dt><dd>工具返回了几万字的日志，把窗口塞满，模型开始遗忘任务目标。</dd>
    <dt>工具误用</dt><dd>参数格式错、路径错、选中了不该碰的文件。要有校验和 dry-run。</dd>
    <dt>越权</dt><dd>模型为了完成目标，绕过了权限边界。这就是"权限不能由模型自己决定"的原因。</dd>
  </dl>
</div>

<h2>实验 13 · 一层 harness 到底做了什么</h2>

<p>下面是一次真实的 agent 执行轨迹。每按一次「下一步」，看一层 harness 在中间做了什么——注意右边的上下文 token 数，它一直在涨。</p>

<div class="lab" data-lab="agent">
  <div class="lab__bar">
    <span class="lab__dot is-live"></span>
    <span class="lab__title"><b>实验 13</b> · Agent 循环</span>
    <span class="lab__status" data-el="status">未开始</span>
  </div>
  <div class="lab__body lab__body--stack">
    <div class="lab__span trace" data-el="trace"></div>
    <div class="lab__span" style="display:flex;gap:14px;flex-wrap:wrap;align-items:center">
      <div class="readout" style="flex:1;min-width:220px">
        <div class="readout__row"><span>上下文已用</span><b data-out="ctx">12 token</b></div>
        <div class="readout__row"><span>已执行步数</span><span data-out="rounds">0</span></div>
      </div>
      <div class="btn-row">
        <button class="btn btn--solid" data-el="next">下一步 →</button>
        <button class="btn" data-el="reset">重来</button>
      </div>
    </div>
  </div>
  <div class="lab__foot"><p>注意第 3 步：模型想直接找 js 文件，harness 只回了"5 个目录"——它决定了模型<strong>能看到什么</strong>。第 5 步返回了 12 个文件，其中 9 个在依赖目录里，模型据此调整了策略。<strong>整条轨迹里，没有一个动作是模型自己执行的。</strong></p></div>
</div>

<div class="note"><b>观察任务</b>① 数一数：模型一共做了几次决策、调了几次工具？② 上下文 token 从 12 涨到 560，如果任务再长十倍会发生什么？③ 想一想：为什么"停止条件"必须由 harness 判断，而不能让模型自己说"我结束了"？</div>

<p>到这里，第二篇结束。你现在有的是一张完整的地图：从参数、梯度，到注意力、采样、扩散、多模态、流水线、agent。<a href="#/wrap-up">去结课页</a>把它串一遍。</p>
`
  }
];
