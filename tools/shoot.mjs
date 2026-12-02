/* 用 Chrome DevTools Protocol 截图 + 收集页面报错。
 * 用法: node tools/shoot.mjs <url> <out.png> [scrollSelector]
 * 例:   node tools/shoot.mjs "http://127.0.0.1:4173/#/neural-net" shot.png ".lab"
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 9333;
const [, , url, out = 'shot.png', selector = ''] = process.argv;

const profile = path.join(os.tmpdir(), 'dsh-ai-learning-shoot');
fs.mkdirSync(profile, { recursive: true });

const WIN = process.env.WIN || '1440,1150';
const proc = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--hide-scrollbars', '--force-prefers-reduced-motion',
  `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  `--window-size=${WIN}`, 'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getWs() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' });
      const t = await r.json();
      if (t.webSocketDebuggerUrl) return t.webSocketDebuggerUrl;
    } catch (e) { /* 还没起来 */ }
    await sleep(200);
  }
  throw new Error('Chrome 调试端口没起来');
}

const wsUrl = await getWs();
const ws = new WebSocket(wsUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

let id = 0;
const pending = new Map();
const errors = [];
const logs = [];

ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(msg.error.message));
    else resolve(msg.result);
    return;
  }
  if (msg.method === 'Runtime.exceptionThrown') {
    const d = msg.params.exceptionDetails;
    errors.push((d.exception && d.exception.description) || d.text);
  } else if (msg.method === 'Runtime.consoleAPICalled') {
    const txt = msg.params.args.map((a) => a.value ?? a.description ?? a.type).join(' ');
    logs.push(msg.params.type + ': ' + txt);
    if (msg.params.type === 'error') errors.push(txt);
  }
};

function send(method, params = {}) {
  const mid = ++id;
  ws.send(JSON.stringify({ id: mid, method, params }));
  return new Promise((resolve, reject) => pending.set(mid, { resolve, reject }));
}

await send('Page.enable');
await send('Runtime.enable');
await send('Page.navigate', { url });
await sleep(2500);

// 可选：先执行一段页面脚本（用于点击按钮、跑训练等交互验证）
if (process.env.EVAL) {
  await send('Runtime.evaluate', { expression: process.env.EVAL, awaitPromise: true });
  await sleep(Number(process.env.WAIT || 2000));
}

const CLIP = process.env.CLIP === '1';
let clip = null;
if (CLIP && selector) {
  const r = await send('Runtime.evaluate', {
    expression: `(() => { const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      const b = el.getBoundingClientRect();
      return { x: b.x + window.scrollX, y: b.y + window.scrollY, width: b.width, height: b.height }; })()`,
    returnByValue: true,
  });
  if (r.result.value) {
    const v = r.result.value;
    clip = { x: Math.max(0, v.x - 8), y: Math.max(0, v.y - 8), width: v.width + 16, height: v.height + 16, scale: 1 };
  }
}

if (!CLIP && selector) {
  await send('Runtime.evaluate', {
    expression: `(() => { const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return 'missing';
      const y = el.getBoundingClientRect().top + window.scrollY - 16;
      window.scrollTo({ top: y, behavior: 'instant' });
      return String(y); })()`,
    returnByValue: true,
  });
  await sleep(600);
}

const shot = await send('Page.captureScreenshot', {
  format: 'png',
  captureBeyondViewport: !!clip,
  ...(clip ? { clip } : {}),
});
fs.writeFileSync(out, Buffer.from(shot.data, 'base64'));

const info = await send('Runtime.evaluate', {
  expression: `JSON.stringify({
    title: document.title,
    h: document.documentElement.scrollHeight,
    scrollY: Math.round(window.scrollY),
    labs: document.querySelectorAll('.lab').length,
    canvases: [...document.querySelectorAll('.lab canvas')].map(c => [c.width, c.height]),
    failed: [...document.querySelectorAll('.lab__foot')].filter(n => n.textContent.includes('初始化失败')).map(n => n.textContent)
  })`,
  returnByValue: true,
});

console.log('INFO ' + info.result.value);
console.log('ERRORS ' + JSON.stringify(errors));
if (logs.length) console.log('LOGS ' + JSON.stringify(logs.slice(0, 8)));

ws.close();
proc.kill();
process.exit(0);
