#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
transformer_lab.py —— 一个能跑的最小 GPT，用来给课程第 08 章当示例代码。

它把 Transformer 的每个零件都写成 10 行左右：
  RMSNorm / GQA（含 RoPE）/ SwiGLU / 残差块 / 权重共享的循环深度 / 采样。

CPU 上跑完约 2 秒：词表 100 多、d=64、2 层、8 个 token 的上下文。
用法： python tools/transformer_lab.py
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

torch.manual_seed(0)
torch.set_num_threads(1)   # 小模型上单线程反而更快（见附录 A）

POEMS = [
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
]


# ---------------------------------------------------------------- 零件
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, base=10000.0):
    """把位置"转"进 q/k：相邻两维当成一个复数旋转。x: (B, H, T, hd)"""
    B, H, T, hd = x.shape
    inv = base ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class GQA(nn.Module):
    """分组查询注意力：64 个查询头共享 8 组 K/V（Llama-3 的做法）。"""

    def __init__(self, d, n_head, n_kv):
        super().__init__()
        assert d % n_head == 0
        self.h, self.kv, self.hd = n_head, n_kv, d // n_head
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x, mask):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        k = k.repeat_interleave(self.h // self.kv, dim=1)   # 8 组 → 64 头
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(mask, float('-inf'))
        w = F.softmax(att, dim=-1)              # 掩掉的位置权重正好是 0
        out = w @ v
        return self.wo(out.transpose(1, 2).reshape(B, T, -1)), w


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d, n_head, n_kv, hidden):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn, self.ffn = GQA(d, n_head, n_kv), SwiGLU(d, hidden)

    def forward(self, x, mask):
        a, _ = self.attn(self.n1(x), mask)
        x = x + a                       # 残差 1
        x = x + self.ffn(self.n2(x))    # 残差 2
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab, d=64, n_layer=2, n_head=4, n_kv=2, ctx=8):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_head, n_kv, 4 * d) for _ in range(n_layer)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight          # tied：省一份 V×d
        self.register_buffer('mask', torch.triu(
            torch.full((ctx, ctx), True), diagonal=1)[None, None])

    def forward(self, idx):
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x, self.mask[:, :, :idx.shape[1], :idx.shape[1]])
        return self.head(self.norm(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- 训练与采样
def build_data():
    corpus = ''.join(POEMS)
    vocab = sorted(set(corpus))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([stoi[c] for c in corpus])
    return ids, vocab, stoi


def train(model, ids, steps=150, ctx=8, bs=8):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1)
    loss = None
    for _ in range(steps):
        i = torch.randint(0, len(ids) - ctx - 1, (bs,), generator=g)
        x = torch.stack([ids[j:j + ctx] for j in i])
        y = torch.stack([ids[j + 1:j + ctx + 1] for j in i])
        out = model(x)
        loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


@torch.no_grad()
def sample(model, vocab, stoi, prompt='床前', n=20, temp=0.8):
    idx = [stoi[c] for c in prompt if c in stoi]
    g = torch.Generator().manual_seed(7)
    for _ in range(n):
        x = torch.tensor([idx[-model.ctx:]])
        logits = model(x)[0, -1] / temp
        p = F.softmax(logits, dim=-1)
        idx.append(int(torch.multinomial(p, 1, generator=g)))
    return ''.join(vocab[i] for i in idx)


def main():
    ids, vocab, stoi = build_data()
    V = len(vocab)
    model = TinyGPT(V)
    n_emb = model.tok.weight.numel()
    n_block = sum(p.numel() for p in model.blocks[0].parameters())
    total = model.n_params()

    print(f'词表 {V} · 上下文 8 · d=64 · 2 层 · 4 头（2 组 K/V）')
    print(f'[参数量] embedding(tied) {n_emb:,} + 每块 {n_block:,} × 2 + norm {64} = {total:,}')

    t0 = time.perf_counter()
    loss = train(model, ids)
    ms = (time.perf_counter() - t0) * 1000
    print(f'[训练] 150 步 · 最终 loss {loss:.3f}（随机基线 log({V})={math.log(V):.2f}）· {ms:.0f} ms')

    # 形状流程
    x = torch.tensor([[stoi['床'], stoi['前'], stoi['明'], stoi['月']]])
    with torch.no_grad():
        e = model.tok(x)
        _, att = model.blocks[0].attn(model.blocks[0].n1(e), model.mask[:, :, :4, :4])
        logits = model(x)
    print(f'[形状] input {tuple(x.shape)} → emb {tuple(e.shape)} → logits {tuple(logits.shape)}')

    # 第一个头的 4×4 注意力（因果遮罩后上三角为 0）
    a = att[0, 0].numpy()
    print('[注意力] 第 1 块 · 第 1 头 · 4 个 token：')
    for row in a:
        print('   ' + ' '.join(f'{v:.2f}' for v in row))
    print('   ↑ 第 i 行只有前 i 列非零 = 因果遮罩；每行和为 1')

    print(f'[采样] 温度 0.8：{sample(model, vocab, stoi)}')

    # 权重共享 vs 独立层
    shared = TinyGPT(V, n_layer=1)
    print(f'[循环] 1 个块循环 2 次 vs 2 个独立块：参数 '
          f'{shared.n_params():,} vs {total:,}（计算量相同，都是 2 块）')


if __name__ == '__main__':
    main()
