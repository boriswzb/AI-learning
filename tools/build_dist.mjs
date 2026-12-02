/* 打包：生成 dist/AI-learning-platform/
 *   1) 多文件版（index.html + assets/）—— 需要本地服务器
 *   2) 单文件版（offline.html）—— 所有 CSS/JS 内联，双击即可，file:// 也能跑
 * 用法： node tools/build_dist.mjs
 */
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve('.');
const DIST = path.join(ROOT, 'dist', 'AI-learning-platform');

/* ---------------- 1. 清理与复制 ---------------- */
fs.rmSync(path.join(ROOT, 'dist'), { recursive: true, force: true });
fs.mkdirSync(DIST, { recursive: true });

const copy = (rel) => {
  const src = path.join(ROOT, rel);
  const dst = path.join(DIST, rel);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.cpSync(src, dst, { recursive: true });
};

copy('index.html');
copy('assets');
copy('docs');
copy('README.md');
copy('LICENSE');
for (const f of ['serve.py', 'serve.mjs', 'verify.mjs', 'transformer_lab.py', 'pytorch_cpu.py', 'make_measured.mjs']) {
  copy(path.join('tools', f));
}

/* ---------------- 2. 单文件版 ---------------- */
const ORDER = [
  'assets/js/labkit.js',
  'assets/js/nn.js',
  'assets/js/data.js',
  'assets/js/measured.js',
  'assets/js/labs-a.js',
  'assets/js/labs-b.js',
  'assets/js/labs-c.js',
  'assets/js/labs-d.js',
  'assets/js/labs-e.js',
  'assets/js/labs.js',
  'assets/js/content-a.js',
  'assets/js/content-b.js',
  'assets/js/content-c.js',
  'assets/js/content-d.js',
  'assets/js/app.js',
];

const strip = (src) => src
  .replace(/^\s*import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '')
  .replace(/^\s*export\s+/gm, '');

const js = ORDER.map((rel) => {
  const src = fs.readFileSync(path.join(ROOT, rel), 'utf8');
  return `/* ===== ${rel} ===== */\n` + strip(src);
}).join('\n');

const css = fs.readFileSync(path.join(ROOT, 'assets/css/style.css'), 'utf8');
let html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');

html = html
  .replace('<link rel="stylesheet" href="./assets/css/style.css">', `<style>\n${css}\n</style>`)
  .replace('<script type="module" src="./assets/js/app.js"></script>',
    '<script>\n(function(){\n"use strict";\n' + js + '\n})();\n</script>');

fs.writeFileSync(path.join(DIST, 'offline.html'), html);

/* ---------------- 3. 启动脚本与说明 ---------------- */
fs.writeFileSync(path.join(DIST, 'START-Windows.bat'), [
  '@echo off',
  'chcp 65001 >nul',
  'cd /d "%~dp0"',
  'echo.',
  'echo   Starting local server for the AI learning platform...',
  'echo   Close this window to stop it.',
  'echo.',
  'where python >nul 2>nul',
  'if %errorlevel%==0 (',
  '  start "" /b python tools\\serve.py',
  '  timeout /t 2 >nul',
  '  start "" http://127.0.0.1:4173/',
  '  goto :wait',
  ')',
  'where py >nul 2>nul',
  'if %errorlevel%==0 (',
  '  start "" /b py tools\\serve.py',
  '  timeout /t 2 >nul',
  '  start "" http://127.0.0.1:4173/',
  '  goto :wait',
  ')',
  'where node >nul 2>nul',
  'if %errorlevel%==0 (',
  '  start "" /b node tools\\serve.mjs',
  '  timeout /t 2 >nul',
  '  start "" http://127.0.0.1:4173/',
  '  goto :wait',
  ')',
  'echo   No Python or Node found. Just double-click offline.html instead.',
  'echo.',
  'pause',
  'exit /b',
  ':wait',
  'echo   Server is running at http://127.0.0.1:4173/',
  'echo   Press any key to stop the server and close.',
  'pause >nul',
].join('\r\n'), 'utf8');

fs.writeFileSync(path.join(DIST, 'start-macos.command'), [
  '#!/bin/bash',
  'cd "$(dirname "$0")"',
  'if command -v python3 >/dev/null 2>&1; then',
  '  (sleep 1; open http://127.0.0.1:4173/) &',
  '  python3 tools/serve.py',
  'elif command -v node >/dev/null 2>&1; then',
  '  (sleep 1; open http://127.0.0.1:4173/) &',
  '  node tools/serve.mjs',
  'else',
  '  echo "No python3 or node found. Open offline.html directly."',
  '  open offline.html',
  'fi',
].join('\n'), 'utf8');

fs.writeFileSync(path.join(DIST, 'start-linux.sh'), [
  '#!/bin/bash',
  'cd "$(dirname "$0")"',
  'if command -v python3 >/dev/null 2>&1; then',
  '  (sleep 1; xdg-open http://127.0.0.1:4173/ >/dev/null 2>&1) &',
  '  exec python3 tools/serve.py',
  'elif command -v node >/dev/null 2>&1; then',
  '  (sleep 1; xdg-open http://127.0.0.1:4173/ >/dev/null 2>&1) &',
  '  exec node tools/serve.mjs',
  'else',
  '  echo "No python3 or node found. Open offline.html directly."',
  'fi',
].join('\n'), 'utf8');

fs.writeFileSync(path.join(DIST, 'README.txt'), '\uFEFF' + [
  '从零理解 AI · 交互式学习平台（EM2.0智算团队）',
  '==================================================',
  '',
  '【最快的方式】双击 offline.html',
  '  所有内容和代码都在这一个文件里，不需要联网、不需要装任何东西。',
  '  注意：这是单文件版，学习进度可能不会被浏览器保存（取决于浏览器策略）。',
  '',
  '【完整的方式】双击 START-Windows.bat（macOS 用 start-macos.command）',
  '  它会用 Python 或 Node 起一个本地服务器，再自动打开浏览器。',
  '  Windows 会弹一个黑色窗口，关掉它就停止服务。',
  '  如果提示找不到 Python/Node，就回到第一种方式。',
  '',
  '【内容】15 章 + 附录，16 个可交互实验，全部在你的浏览器里真实运行。',
  '  · 第一篇 00–07：参数、梯度、神经元、手写网络、参数量、训练',
  '  · 第二篇 08–13：Transformer、语言模型、扩散、多模态、训练流水线、Agent',
  '  · 结课 14：两张地图 + 九道自测题',
  '  · 附录 A：同一段代码的手写 JS 版 vs PyTorch 版，CPU 实测对照',
  '',
  '【操作】左侧目录切换章节；深色面板里拖滑块、点按钮；',
  '  面板右上角 ⛶ 可以全屏，Esc 退出。',
  '',
  '【可选】装了 Node 或 Python 的话，tools/ 里还有几个脚本：',
  '  node tools/verify.mjs           —— 数学内核验收（12 项）',
  '  python tools/pytorch_cpu.py     —— 重跑附录 A 的 CPU 基准',
  '  python tools/transformer_lab.py —— 第 08 章的微型 GPT 示例',
  '',
  '【许可】课程内容与代码可自由用于教学。',
].join('\r\n'), 'utf8');

/* ---------------- 4. 汇报 ---------------- */
const kb = (p) => (fs.statSync(p).size / 1024).toFixed(0) + ' KB';
console.log('打包完成：dist/AI-learning-platform/');
console.log('  离线单文件 offline.html   ' + kb(path.join(DIST, 'offline.html')));
console.log('  index.html + assets/     ' + kb(path.join(DIST, 'index.html')));
const total = fs.readdirSync(DIST, { recursive: true })
  .reduce((n, f) => {
    const p = path.join(DIST, f);
    return n + (fs.existsSync(p) && fs.statSync(p).isFile() ? fs.statSync(p).size : 0);
  }, 0);
console.log('  合计                     ' + (total / 1024 / 1024).toFixed(2) + ' MB');
