/* ============================================================================
 * app.js —— 路由、目录、进度、实验挂载
 * ========================================================================== */
import { CHAPTERS_A } from './content-a.js';
import { CHAPTERS_B } from './content-b.js';
import { CHAPTERS_C } from './content-c.js';
import { CHAPTERS_D } from './content-d.js';
import { LABS } from './labs.js';

// 顺序：第一篇（00–07）→ 第二篇（08–13）→ 结课 → 附录
const wrap = CHAPTERS_B.filter((c) => c.id === 'wrap-up');
const firstPart = CHAPTERS_B.filter((c) => c.id !== 'wrap-up');
const CHAPTERS = [...CHAPTERS_A, ...firstPart, ...CHAPTERS_D, ...wrap, ...CHAPTERS_C];

const NAV_LABEL = {
  intro: '序章：为什么是参数',
  'what-is-ai': '什么是 AI',
  'how-learning': '机器怎么学习',
  'algorithm-model': '算法与模型',
  neuron: '一个神经元',
  'matrix-nn': '函数、矩阵与 CNN',
  'neural-net': '手写神经网络',
  parameters: '大模型参数',
  training: '训练是什么',
  transformer: 'Transformer',
  llm: '语言模型',
  diffusion: '扩散模型',
  multimodal: '多模态与世界模型',
  pipeline: '训练流水线',
  agent: 'Agent 与 Harness',
  'wrap-up': '结课与自测',
  pytorch: '附录：JS → PyTorch',
};

// 目录分组：按章节号自动切分，不用给每一章手写 part
function partOf(c) {
  if (c.id === 'pytorch') return { key: 'ap', title: '附录' };
  if (c.id === 'wrap-up') return { key: 'end', title: '结课' };
  const n = Number(c.no);
  if (n <= 8) return { key: 'p1', title: '第一篇 · 从参数到网络' };
  return { key: 'p2', title: '第二篇 · 现代 AI 是怎么造出来的' };
}

function tocEntry(c) {
  return '<a href="#/' + c.id + '" data-nav="' + c.id + '">' +
    '<span class="no">' + c.no + '</span>' +
    '<span class="t">' + (NAV_LABEL[c.id] || c.title) + '</span>' +
    '<span class="dot"></span></a>';
}

const KEY = 'ai-learning:v1';
const visited = new Set();
let cleanups = [];
let observer = null;

/* ---------------- 持久化 ---------------- */
try {
  const raw = localStorage.getItem(KEY);
  if (raw) (JSON.parse(raw).visited || []).forEach((id) => visited.add(id));
} catch (e) { /* 隐私模式下忽略 */ }

function save() {
  try { localStorage.setItem(KEY, JSON.stringify({ visited: [...visited] })); } catch (e) { /* ignore */ }
}

/* ---------------- 目录与进度 ---------------- */
function buildTOC() {
  const toc = document.getElementById('toc');
  let html = '<div class="toc__group">十六个章节 · 约 4.5 小时</div>';
  let lastPart = '';
  for (const c of CHAPTERS) {
    const p = partOf(c);
    if (p.key !== lastPart) {
      if (lastPart) html += '<div class="toc__group" style="margin-top:14px">' + p.title + '</div>';
      lastPart = p.key;
    }
    html += tocEntry(c);
  }
  toc.innerHTML = html;
}

function updateProgress() {
  const total = CHAPTERS.length;
  const done = visited.size;
  document.getElementById('done-n').textContent = done;
  document.getElementById('total-n').textContent = total;
  document.getElementById('meter-fill').style.width = ((done / total) * 100).toFixed(0) + '%';
  document.getElementById('topbar-pct').textContent = Math.round((done / total) * 100) + '%';
}

function setActive(id) {
  document.querySelectorAll('[data-nav]').forEach((a) => {
    const on = a.dataset.nav === id;
    a.classList.toggle('is-active', on);
    a.classList.toggle('is-done', visited.has(a.dataset.nav));
  });
}

/* ---------------- 渲染 ---------------- */
function routeId() {
  const h = decodeURIComponent(location.hash.replace(/^#\/?/, '')).trim();
  return CHAPTERS.some((c) => c.id === h) ? h : CHAPTERS[0].id;
}

function render(id) {
  const idx = CHAPTERS.findIndex((c) => c.id === id);
  const ch = CHAPTERS[idx];
  const prev = CHAPTERS[idx - 1];
  const next = CHAPTERS[idx + 1];

  cleanups.forEach((fn) => { try { fn(); } catch (e) { /* ignore */ } });
  cleanups = [];
  if (fsLab) fsClose();
  if (observer) { observer.disconnect(); observer = null; }

  const view = document.getElementById('view');
  view.innerHTML =
    '<article class="chapter">' +
      '<header class="chapter__head">' +
        '<div class="chapter__meta"><span class="chapter__no">' + ch.no + '</span>' +
        '<span class="chapter__eyebrow">' + ch.kicker + '</span></div>' +
        '<h1>' + ch.title + '</h1>' +
        '<p class="chapter__lede">' + ch.lede + '</p>' +
      '</header>' +
      ch.body +
      '<nav class="chapter-nav">' +
        (prev
          ? '<a href="#/' + prev.id + '"><span class="k">← 上一章</span><span class="v">' + (NAV_LABEL[prev.id] || prev.title) + '</span></a>'
          : '<span></span>') +
        (next
          ? '<a class="next" href="#/' + next.id + '"><span class="k">下一章 →</span><span class="v">' + (NAV_LABEL[next.id] || next.title) + '</span></a>'
          : '<a class="next" href="#/intro"><span class="k">回到开头 ↺</span><span class="v">序章</span></a>') +
      '</nav>' +
    '</article>';

  document.title = ch.title + ' · EM2.0智算团队';
  document.getElementById('topbar-title').textContent = ch.no + ' · ' + (NAV_LABEL[ch.id] || ch.title);

  // 挂载实验
  view.querySelectorAll('[data-lab]').forEach((elNode) => {
    const fn = LABS[elNode.dataset.lab];
    if (!fn) return;
    try {
      const dispose = fn(elNode);
      if (typeof dispose === 'function') cleanups.push(dispose);
    } catch (err) {
      console.error('[lab ' + elNode.dataset.lab + ']', err);
      elNode.insertAdjacentHTML('beforeend',
        '<div class="lab__foot" style="color:#e0a05a">这个实验初始化失败：' + String(err.message || err) + '</div>');
    }
  });

  // 进度
  visited.add(ch.id);
  save();
  updateProgress();
  setActive(ch.id);

  // 每个实验右上角的全屏按钮
  initFullscreenButtons(view);

  // 入场动画
  const reveals = view.querySelectorAll('.lab, .cards, .terms, .pathmap');
  reveals.forEach((n) => n.classList.add('reveal'));
  observer = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (en.isIntersecting) { en.target.classList.add('is-in'); observer.unobserve(en.target); }
    });
  }, { threshold: 0.04, rootMargin: '0px 0px -40px 0px' });
  reveals.forEach((n) => observer.observe(n));
  setTimeout(() => reveals.forEach((n) => n.classList.add('is-in')), 1200);

  // 自测题
  bindQuiz(view);

  window.scrollTo({ top: 0, behavior: 'instant' });
  document.getElementById('view').focus({ preventScroll: true });

  // 深链接：?lab 直接滚到本章的实验（方便分享"从这里开始玩"）
  if (new URLSearchParams(location.search).has('lab')) {
    const firstLab = view.querySelector('.lab');
    if (firstLab) requestAnimationFrame(() => firstLab.scrollIntoView({ block: 'start', behavior: 'instant' }));
  }
  document.body.classList.remove('rail-open');
  document.getElementById('rail-toggle').setAttribute('aria-expanded', 'false');
}

/* ---------------- 实验全屏 ---------------- */
let fsLab = null;

function fsOpen(lab) {
  fsLab = lab;
  lab.classList.add('is-full');
  document.body.classList.add('lab-full');
  const btn = lab.querySelector('.lab__fs');
  if (btn) {
    btn.classList.add('is-on');
    btn.textContent = '✕';
    btn.setAttribute('aria-label', '退出全屏');
    btn.title = '退出全屏（Esc）';
  }
  // 有原生全屏就一起用（更沉浸）；被拒绝也没关系，CSS 覆盖层照样生效
  if (lab.requestFullscreen) lab.requestFullscreen().catch(() => {});
}

function fsClose() {
  if (!fsLab) return;
  const lab = fsLab;
  fsLab = null;
  lab.classList.remove('is-full');
  document.body.classList.remove('lab-full');
  const btn = lab.querySelector('.lab__fs');
  if (btn) {
    btn.classList.remove('is-on');
    btn.textContent = '⛶';
    btn.setAttribute('aria-label', '全屏实验');
    btn.title = '全屏（Esc 退出）';
  }
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}

function initFullscreenButtons(view) {
  view.querySelectorAll('.lab').forEach((lab) => {
    const bar = lab.querySelector('.lab__bar');
    if (!bar || bar.querySelector('.lab__fs')) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'lab__fs';
    btn.textContent = '⛶';
    btn.setAttribute('aria-label', '全屏实验');
    btn.title = '全屏（Esc 退出）';
    btn.addEventListener('click', () => {
      if (fsLab === lab) fsClose();
      else { if (fsLab) fsClose(); fsOpen(lab); }
    });
    bar.appendChild(btn);
  });
}

/* ---------------- 自测题 ---------------- */
function bindQuiz(view) {
  const quiz = view.querySelector('[data-quiz]');
  if (!quiz) return;
  const scoreBox = view.querySelector('[data-quiz-score]');
  const scoreOut = scoreBox ? scoreBox.querySelector('[data-out="score"]') : null;
  let answered = 0, correct = 0;

  quiz.querySelectorAll('.q').forEach((qNode) => {
    const answer = +qNode.dataset.answer;
    const opts = [...qNode.querySelectorAll('.q__opt')];
    opts.forEach((btn, i) => {
      btn.addEventListener('click', () => {
        if (qNode.classList.contains('is-answered')) return;
        qNode.classList.add('is-answered');
        answered++;
        if (i === answer) { btn.classList.add('is-right'); correct++; }
        else {
          btn.classList.add('is-wrong');
          opts[answer].classList.add('is-right');
        }
        opts.forEach((b) => { b.disabled = true; b.style.cursor = 'default'; });
        if (scoreBox) {
          scoreBox.style.display = '';
          const total = quiz.querySelectorAll('.q').length;
          scoreOut.textContent = correct + ' / ' + total +
            (answered === total
              ? (correct >= total - 2 ? ' · 可以出师了' : ' · 建议回看第 02、05、08 章')
              : '');
        }
      });
    });
  });
}

/* ---------------- 全局交互 ---------------- */
function initChrome() {
  const bar = document.getElementById('scrollbar');
  const onScroll = () => {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    bar.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + '%';
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const toggle = document.getElementById('rail-toggle');
  toggle.addEventListener('click', () => {
    const open = document.body.classList.toggle('rail-open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  document.getElementById('scrim').addEventListener('click', () => {
    document.body.classList.remove('rail-open');
    toggle.setAttribute('aria-expanded', 'false');
  });
  document.getElementById('toc').addEventListener('click', (e) => {
    if (e.target.closest('a')) document.body.classList.remove('rail-open');
  });

  // Esc 退出全屏；浏览器原生全屏被 Esc 关掉时也同步收起覆盖层
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && fsLab) { e.preventDefault(); fsClose(); }
  });
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && fsLab) fsClose();
  });
}

/* ---------------- 启动 ---------------- */
buildTOC();
initChrome();
window.addEventListener('hashchange', () => render(routeId()));
render(routeId());
