#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pytorch_cpu.py —— 用 PyTorch(CPU) 复现网页里那两个实验，并把实测结果写成 JSON。

设计原则（针对"只有 CPU"的机器）：
  * 数据极小：260 个点 / 300 个字，全部放内存，不做 DataLoader 多进程
  * 模型极小：105 个参数 / 1.7 万个参数，单次训练 1 秒内
  * 全程 float32、单进程、可复现（固定种子）
  * 同时测量"线程数对小模型/大矩阵"的不同影响 —— 这是 CPU 训练最容易被误解的一点

用法：
  python tools/pytorch_cpu.py                       # 跑一遍并打印报告
  python tools/pytorch_cpu.py --json tools/m.json   # 同时写出 JSON
"""
import argparse
import json
import math
import platform
import sys
import time

import torch
import torch.nn as nn

# Windows 控制台默认 GBK，先切到 UTF-8，否则中文/上标会抛 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

torch.set_num_threads(max(1, torch.get_num_threads()))


# ---------------------------------------------------------------- 数据（与 data.js 完全一致）
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = (t ^ (t >> 15)) * (t | 1) & 0xFFFFFFFF
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return nxt


def two_moons(n=260, noise=0.09, seed=11):
    rnd = mulberry32(seed)
    half = n // 2
    pts, ys = [], []
    for i in range(n):
        c = 0 if i < half else 1
        t = math.pi * (i % half) / half
        x = math.cos(t) if c == 0 else 1 - math.cos(t)
        y = math.sin(t) if c == 0 else 0.5 - math.sin(t)
        pts.append([x + (rnd() - 0.5) * noise * 2, y + (rnd() - 0.5) * noise * 2])
        ys.append(c)
    xs = [p[0] for p in pts]
    yy = [p[1] for p in pts]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(yy), max(yy)
    sx, sy = max(maxx - minx, 1e-6), max(maxy - miny, 1e-6)
    pts = [[(x - minx) / sx * 2 - 1, (y - miny) / sy * 2 - 1] for x, y in pts]
    return pts, ys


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


def char_samples(corpus, ctx=2):
    vocab = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    X, Y = [], []
    for i in range(ctx, len(corpus)):
        vec = [0.0] * (ctx * V)
        for k in range(ctx):
            vec[k * V + stoi[corpus[i - ctx + k]]] = 1.0
        X.append(vec)
        Y.append(stoi[corpus[i]])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.long), vocab


def downsample(seq, k=100):
    if len(seq) <= k:
        return [round(v, 5) for v in seq]
    step = len(seq) / k
    return [round(seq[min(int(i * step), len(seq) - 1)], 5) for i in range(k)]


# ---------------------------------------------------------------- 实验一：双月牙
def run_moons(epochs=400, lr=0.03, seed=7):
    torch.manual_seed(seed)
    pts, ys = two_moons()
    X = torch.tensor(pts, dtype=torch.float32)
    Y = torch.tensor(ys, dtype=torch.float32).unsqueeze(1)

    net = nn.Sequential(
        nn.Linear(2, 8), nn.Tanh(),
        nn.Linear(8, 8), nn.Tanh(),
        nn.Linear(8, 1),          # 输出 logits；配 BCEWithLogits 比 sigmoid+BCE 更稳
    )
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    curve = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(net(X), Y)
        loss.backward()
        opt.step()
        curve.append(loss.item())
    dt = (time.perf_counter() - t0) * 1000

    with torch.no_grad():
        p = torch.sigmoid(net(X))
        acc = ((p > 0.5).float() == Y).float().mean().item()
    return {
        'epochs': epochs,
        'lr': lr,
        'params': n_params,
        'loss_curve': downsample(curve),
        'final_loss': round(curve[-1], 5),
        'acc': round(acc, 4),
        'time_ms': round(dt, 1),
        'ms_per_epoch': round(dt / epochs, 3),
    }


# ---------------------------------------------------------------- 实验二：字符级语言模型
def run_lm(steps=800, lr=0.02, batch=16, ctx=2, seed=13):
    torch.manual_seed(seed)
    corpus = ''.join(POEMS)
    X, Y, vocab = char_samples(corpus, ctx)
    V = len(vocab)

    net = nn.Sequential(nn.Linear(ctx * V, 32), nn.Tanh(), nn.Linear(32, V))
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    g = torch.Generator().manual_seed(seed)
    curve = []
    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (batch,), generator=g)
        opt.zero_grad()
        loss = loss_fn(net(X[idx]), Y[idx])
        loss.backward()
        opt.step()
        curve.append(loss.item())
    dt = (time.perf_counter() - t0) * 1000

    # 采样：与网页里 sampleText 同样的逻辑（温度 0.7）
    text = list('床前')
    with torch.no_grad():
        for _ in range(22):
            vec = torch.zeros(1, ctx * V)
            for k in range(ctx):
                vec[0, k * V + vocab.index(text[-ctx + k])] = 1.0
            logits = net(vec)[0]
            probs = torch.softmax(logits / 0.7, dim=0)
            nxt = torch.multinomial(probs, 1, generator=g).item()
            text.append(vocab[nxt])
    return {
        'steps': steps,
        'batch': batch,
        'params': n_params,
        'vocab': V,
        'loss_curve': downsample(curve),
        'final_loss': round(curve[-1], 5),
        'time_ms': round(dt, 1),
        'sample': ''.join(text),
    }


# ---------------------------------------------------------------- 线程：小模型 vs 大矩阵
def bench_threads(seed=1):
    def best_ms(fn, n=1, reps=3):
        """跑 reps 轮取最小值：比平均值更能反映"这台机器能做到多快"，
        也能压掉操作系统调度带来的噪声。"""
        best = float('inf')
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            best = min(best, (time.perf_counter() - t0) * 1000)
        return best / n

    torch.manual_seed(seed)
    tiny = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    X = torch.randn(256, 2)
    Y = torch.randint(0, 2, (256, 1)).float()
    loss_fn = nn.BCEWithLogitsLoss()

    def tiny_step():
        loss_fn(tiny(X), Y).backward()

    A = torch.randn(1024, 1024)
    B = torch.randn(1024, 1024)

    out = {}
    for threads in (1, torch.get_num_threads()):
        torch.set_num_threads(threads)
        tiny_ms = best_ms(tiny_step, 200)
        mat_ms = best_ms(lambda: A @ B, 10)
        out[str(threads)] = {
            'tiny_ms_per_step': round(tiny_ms, 4),
            'matmul_1024_ms': round(mat_ms, 2),
            'matmul_gflops': round(2 * 1024 ** 3 / (mat_ms / 1000) / 1e9, 1),
        }
    return out


# ---------------------------------------------------------------- 规模扫描：找交叉点
def run_sweep(widths=(4, 8, 16, 32, 64, 128, 256), batch=32, budget=0.15, seed=3):
    """同一个任务形状（2→h→h→1），只改宽度，测每步训练耗时。
    batch 固定 32，每档先热身 20 步，再在 150ms 预算内尽量多跑，取平均。"""
    out = []
    torch.manual_seed(seed)
    for h in widths:
        net = nn.Sequential(
            nn.Linear(2, h), nn.Tanh(),
            nn.Linear(h, h), nn.Tanh(),
            nn.Linear(h, 1),
        )
        n_params = sum(p.numel() for p in net.parameters())
        X = torch.randn(batch, 2)
        Y = torch.randint(0, 2, (batch, 1)).float()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()

        def step():
            opt.zero_grad()
            loss_fn(net(X), Y).backward()
            opt.step()

        for _ in range(20):
            step()
        t0 = time.perf_counter()
        k = 0
        while time.perf_counter() - t0 < budget:
            step()
            k += 1
        ms = (time.perf_counter() - t0) * 1000 / k
        out.append({'width': h, 'params': n_params, 'ms': round(ms, 4), 'steps': k})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='')
    args = ap.parse_args()

    print(f'Python {platform.python_version()} · torch {torch.__version__} · '
          f'{torch.get_num_threads()} threads · device=cpu')

    moons = run_moons()
    print(f"[1] 双月牙   {moons['params']} 参数 · {moons['epochs']} 轮 · "
          f"loss {moons['final_loss']} · acc {moons['acc'] * 100:.1f}% · "
          f"{moons['time_ms']} ms（{moons['ms_per_epoch']} ms/轮）")

    lm = run_lm()
    print(f"[2] 诗模型   {lm['params']} 参数 · {lm['steps']} 步 · "
          f"loss {lm['final_loss']} · {lm['time_ms']} ms")
    print(f'    生成：{lm["sample"]}')

    th = bench_threads()
    for k, v in th.items():
        print(f'[3] {k:>2} 线程  小网络 {v["tiny_ms_per_step"]} ms/step · '
              f'1024^3 矩阵乘 {v["matmul_1024_ms"]} ms（{v["matmul_gflops"]} GFLOPS）')

    sweep = run_sweep()
    print('[4] 规模扫描（batch=32，每档 150ms 预算）')
    for s in sweep:
        print(f'    宽度 {s["width"]:>3} · {s["params"]:>6} 参数 · {s["ms"]:.4f} ms/step（{s["steps"]} 步）')

    data = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cpu': platform.processor() or platform.machine(),
        'threads': torch.get_num_threads(),
        'moons': moons,
        'lm': lm,
        'threads_bench': th,
        'sweep': sweep,
    }
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f'\n已写出 {args.json}')


if __name__ == '__main__':
    main()
