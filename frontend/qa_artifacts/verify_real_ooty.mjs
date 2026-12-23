import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const outDir = 'e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/qa_artifacts/final';
const exe = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const port = 9644;
const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'fl-real-'));
const proc = spawn(
  exe,
  ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, '--no-first-run', '--disable-gpu', '--window-size=1440,900', 'about:blank'],
  { stdio: 'ignore' },
);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function run() {
  let wsUrl;
  for (let i = 0; i < 30; i++) {
    try {
      const l = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      wsUrl = l.find((t) => t.type === 'page')?.webSocketDebuggerUrl;
      if (wsUrl) break;
    } catch {}
    await sleep(250);
  }
  const ws = new WebSocket(wsUrl);
  await new Promise((r) => ws.addEventListener('open', r, { once: true }));
  let id = 0;
  const pending = new Map();
  const consoleErrors = [];
  ws.addEventListener('message', (e) => {
    const m = JSON.parse(String(e.data));
    if (m.id && pending.has(m.id)) {
      pending.get(m.id)(m.result);
      pending.delete(m.id);
    } else if (m.method === 'Runtime.exceptionThrown') {
      consoleErrors.push(m.params?.exceptionDetails?.text || 'exception');
    } else if (m.method === 'Runtime.consoleAPICalled' && m.params?.type === 'error') {
      consoleErrors.push((m.params?.args || []).map((a) => a.value ?? a.description).join(' '));
    }
  });
  const send = (method, params = {}) =>
    new Promise((r) => {
      const k = ++id;
      pending.set(k, r);
      ws.send(JSON.stringify({ id: k, method, params }));
    });
  const ev = async (expr) =>
    (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true }))
      ?.result?.value;

  try {
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await send('Page.navigate', { url: 'http://127.0.0.1:5173' });

    for (let i = 0; i < 80; i++) {
      if (await ev(`document.body.innerText.includes('Fire Status')`)) break;
      await sleep(400);
    }

    await ev(`Array.from(document.querySelectorAll('button')).find(b => /Scenarios/i.test(b.innerText))?.click()`);
    await sleep(350);
    const clicked = await ev(`(() => {
      const card = Array.from(document.querySelectorAll('[role="dialog"] article')).find(c => c.innerText.includes('Terrain and Non-Burnable Boundaries'));
      const btn = Array.from(card?.querySelectorAll('button') || []).find(b => b.innerText.includes('Start Simulation'));
      if (!btn) return false;
      btn.click();
      return true;
    })()`);

    let loaded = false;
    for (let i = 0; i < 120; i++) {
      if (await ev(`document.body.innerText.includes('Real Terrain · Est. Conditions') && document.body.innerText.includes('Estimated Fire Conditions') && !document.body.innerText.includes('Loading terrain')`)) {
        loaded = true;
        break;
      }
      await sleep(400);
    }
    await sleep(800);
    // Advance to step 18 so fire is visible on Real Ooty terrain
    await ev(`(() => {
      const slider = document.querySelector('#timeline-scrubber');
      if (!slider) return;
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
      setter.call(slider, '18');
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      slider.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await sleep(400);
    const ss1 = await send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(outDir, '10_twin_real_ooty_1440x900.png'), Buffer.from(ss1.data, 'base64'));

    // Check mobile 390x844 with CellInspector open
    await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    await sleep(400);
    await ev(`(() => {
      const c = document.querySelector('canvas[aria-label*="64 by 64"]');
      if (!c) return;
      const r = c.getBoundingClientRect();
      const x = r.left + r.width * 0.5;
      const y = r.top + r.height * 0.5;
      c.dispatchEvent(new PointerEvent('pointerdown', { clientX: x, clientY: y, bubbles: true, button: 0 }));
      c.dispatchEvent(new PointerEvent('pointerup', { clientX: x, clientY: y, bubbles: true, button: 0 }));
    })()`);
    await sleep(400);
    const closeInfo = await ev(`(() => {
      const btns = Array.from(document.querySelectorAll('button[aria-label="Close cell inspector"]'));
      const vis = btns.find(b => b.getBoundingClientRect().width > 0);
      if (!vis) return null;
      const r = vis.getBoundingClientRect();
      return { top: Math.round(r.top), bottom: Math.round(r.bottom), inViewport: r.top >= 0 && r.bottom <= window.innerHeight };
    })()`);
    const ss2 = await send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(outDir, '11_mobile_cell_inspector_390x844.png'), Buffer.from(ss2.data, 'base64'));
    const overflow = await ev(`document.documentElement.scrollWidth > window.innerWidth + 1`);

    console.log(JSON.stringify({ clicked, loaded, closeInfo, overflow, consoleErrors }, null, 2));
  } finally {
    ws.close();
    proc.kill();
    try {
      fs.rmSync(prof, { recursive: true, force: true });
    } catch {}
  }
}

run();
