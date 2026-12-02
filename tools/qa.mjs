/* 逐章加载检查：捕获控制台报错、确认实验挂载成功。
 * 用法: node tools/qa.mjs [baseUrl]
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 9334;
const BASE = process.argv[2] || 'http://127.0.0.1:4173/';
const CHAPTERS = ['intro', 'what-is-ai', 'how-learning', 'algorithm-model', 'neuron',
  'matrix-nn', 'neural-net', 'parameters', 'training', 'transformer', 'llm', 'diffusion',
  'multimodal', 'pipeline', 'agent', 'wrap-up', 'pytorch'];

const profile = path.join(os.tmpdir(), 'dsh-ai-learning-qa');
fs.mkdirSync(profile, { recursive: true });
const proc = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--no-first-run', '--hide-scrollbars',
  `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--window-size=1440,1150', 'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' });
      const t = await r.json();
      if (t.webSocketDebuggerUrl) return t.webSocketDebuggerUrl;
    } catch (e) { /* 等待启动 */ }
    await sleep(200);
  }
  throw new Error('Chrome 未就绪');
}

const ws = new WebSocket(await target());
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

let id = 0;
const pending = new Map();
let errors = [];

ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) {
    const p = pending.get(m.id); pending.delete(m.id);
    m.error ? p.reject(new Error(m.error.message)) : p.resolve(m.result);
    return;
  }
  if (m.method === 'Runtime.exceptionThrown') {
    const d = m.params.exceptionDetails;
    errors.push((d.exception && d.exception.description) || d.text);
  }
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
    errors.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
  }
};

const send = (method, params = {}) => {
  const mid = ++id;
  ws.send(JSON.stringify({ id: mid, method, params }));
  return new Promise((resolve, reject) => pending.set(mid, { resolve, reject }));
};

await send('Page.enable');
await send('Runtime.enable');

let bad = 0;
for (const ch of CHAPTERS) {
  errors = [];
  await send('Page.navigate', { url: BASE + '#/' + ch });
  await sleep(1400);
  const r = await send('Runtime.evaluate', {
    expression: `JSON.stringify({
      title: document.title.split(' · ')[0],
      labs: document.querySelectorAll('.lab').length,
      canvases: document.querySelectorAll('.lab canvas').length,
      zero: [...document.querySelectorAll('.lab canvas')].filter(c => !c.width || !c.height).length,
      failed: document.querySelectorAll('.lab').length
        ? [...document.querySelectorAll('.lab')].filter(l => l.textContent.includes('初始化失败')).length : 0
    })`,
    returnByValue: true,
  });
  const v = JSON.parse(r.result.value);
  const ok = errors.length === 0 && v.failed === 0 && v.zero === 0;
  if (!ok) bad++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${ch.padEnd(16)} labs=${v.labs} canvas=${v.canvases} zero=${v.zero}  ${v.title}`);
  if (errors.length) console.log('      ' + errors.slice(0, 3).join('\n      '));
}

console.log(bad === 0 ? `\n${CHAPTERS.length} 章全部加载正常 ✓` : `\n${bad} 章有问题 ✗`);
ws.close();
proc.kill();
await sleep(400);
try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) { /* Windows 上可能还被占用 */ }
process.exit(bad === 0 ? 0 : 1);
