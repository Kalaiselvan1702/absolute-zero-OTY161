import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const label = process.argv[2] || 'baseline';
const targetUrl = process.argv[3] || 'http://127.0.0.1:5173';
const outDir = path.join(__dirname, label);
fs.mkdirSync(outDir, { recursive: true });

function findBrowser() {
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  return candidates.find((p) => fs.existsSync(p));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getWsEndpoint(debugPort) {
  for (let i = 0; i < 40; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
      const list = await res.json();
      const page = list.find((t) => t.type === 'page');
      if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {
      // retry
    }
    await sleep(250);
  }
  throw new Error('Could not connect to browser CDP endpoint');
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.consoleErrors = [];
    this.failedRequests = [];
  }

  async open() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (evt) => {
      const msg = JSON.parse(String(evt.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const ex = msg.params?.exceptionDetails;
        this.consoleErrors.push(`EXCEPTION: ${ex?.exception?.description || ex?.text}`);
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        if (msg.params?.type === 'error') {
          const text = (msg.params?.args || []).map((a) => a.value ?? a.description).join(' ');
          this.consoleErrors.push(`CONSOLE_ERROR: ${text}`);
        }
      } else if (msg.method === 'Network.loadingFailed') {
        if (msg.params?.canceled) return;
        this.failedRequests.push(`${msg.params?.errorText} (${msg.params?.type})`);
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || 'Eval error');
    }
    return res.result?.value;
  }

  async setViewport(width, height, mobile = false) {
    await this.send('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile,
    });
    await sleep(300);
  }

  async screenshot(name) {
    const res = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(outDir, name), Buffer.from(res.data, 'base64'));
  }

  async waitForTextGone(substring, timeoutMs = 45000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      const has = await this.eval(`document.body.innerText.includes(${JSON.stringify(substring)})`);
      if (!has) return true;
      await sleep(300);
    }
    return false;
  }

  async waitForSelector(selector, timeoutMs = 45000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      const has = await this.eval(`Boolean(document.querySelector(${JSON.stringify(selector)}))`);
      if (has) return true;
      await sleep(300);
    }
    return false;
  }

  async checkOverflow() {
    return this.eval(`({
      scrollW: document.documentElement.scrollWidth,
      innerW: window.innerWidth,
      overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
      mainScrollW: document.querySelector('#main-workspace')?.scrollWidth ?? 0,
      mainClientW: document.querySelector('#main-workspace')?.clientWidth ?? 0,
    })`);
  }

  async clickNav(shortLabel) {
    const ok = await this.eval(`(() => {
      const btns = Array.from(document.querySelectorAll('nav button'));
      const btn = btns.find(b => b.innerText.trim().startsWith(${JSON.stringify(shortLabel)}));
      if (!btn) return false;
      btn.click();
      return true;
    })()`);
    await sleep(450);
    return ok;
  }

  close() {
    this.ws.close();
  }
}

async function main() {
  const exe = findBrowser();
  if (!exe) throw new Error('Chrome/Edge not found');
  const debugPort = 9222 + Math.floor(Math.random() * 500);
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-qa-'));
  const proc = spawn(
    exe,
    [
      '--headless=new',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${profileDir}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-gpu',
      '--window-size=1440,900',
      'about:blank',
    ],
    { stdio: 'ignore' },
  );

  const report = { label, url: targetUrl, views: {}, consoleErrors: [], failedRequests: [] };
  let client;
  try {
    const wsUrl = await getWsEndpoint(debugPort);
    client = new CdpClient(wsUrl);
    await client.open();
    await client.send('Page.enable');
    await client.send('Runtime.enable');
    await client.send('Network.enable');
    await client.setViewport(1440, 900, false);

    await client.send('Page.navigate', { url: targetUrl });
    await client.waitForSelector('header', 60000);
    await sleep(1200);

    // 1. Twin view (1440x900)
    await client.screenshot('01_twin_1440x900.png');
    report.views.twin_1440 = await client.checkOverflow();

    // 2. Plan view
    await client.clickNav('Plan');
    await sleep(500);
    await client.screenshot('02_plan_1440x900.png');
    report.views.plan_1440 = await client.checkOverflow();

    // 3. Charts view
    await client.clickNav('Charts');
    await sleep(600);
    await client.screenshot('03_charts_1440x900.png');
    report.views.charts_1440 = await client.checkOverflow();

    // 4. Intel view (BLACKOUT)
    await client.clickNav('Intel');
    await client.waitForSelector('canvas', 60000);
    await sleep(1500);
    await client.screenshot('04_intel_1440x900.png');
    report.views.intel_1440 = await client.checkOverflow();

    // 5. Data view (Provenance)
    await client.clickNav('Data');
    await sleep(400);
    await client.screenshot('05_data_1440x900.png');
    report.views.data_1440 = await client.checkOverflow();

    // Optional: Scenario picker capture if button exists
    if (label !== 'baseline') {
      await client.clickNav('Twin');
      await sleep(300);
      const opened = await client.eval(`(() => {
        const b = Array.from(document.querySelectorAll('button')).find(el => /Scenarios/i.test(el.innerText));
        if (b) { b.click(); return true; }
        return false;
      })()`);
      if (opened) {
        await sleep(350);
        await client.screenshot('06_scenarios_modal_1440x900.png');
        await client.eval(`(() => {
          const closeBtn = document.querySelector('[aria-label="Close scenario catalogue"]');
          if (closeBtn) closeBtn.click();
        })()`);
        await sleep(250);
      }

      // Click a cell on the map to show CellInspector
      const cellClicked = await client.eval(`(() => {
        const c = document.querySelector('canvas[aria-label*="64 by 64"]');
        if (!c) return false;
        const r = c.getBoundingClientRect();
        const x = r.left + r.width * 0.42;
        const y = r.top + r.height * 0.48;
        c.dispatchEvent(new PointerEvent('pointerdown', { clientX: x, clientY: y, bubbles: true, button: 0 }));
        c.dispatchEvent(new PointerEvent('pointerup', { clientX: x, clientY: y, bubbles: true, button: 0 }));
        return true;
      })()`);
      if (cellClicked) {
        await sleep(300);
        await client.screenshot('07_twin_cell_selected_1440x900.png');
      }

      // Mobile checks
      await client.setViewport(390, 844, true);
      await sleep(400);
      await client.screenshot('08_twin_390x844.png');
      report.views.twin_390 = await client.checkOverflow();

      await client.clickNav('Data');
      await sleep(350);
      await client.screenshot('09_data_390x844.png');
      report.views.data_390 = await client.checkOverflow();
    } else {
      // Mobile baseline
      await client.clickNav('Twin');
      await client.setViewport(390, 844, true);
      await sleep(400);
      await client.screenshot('06_twin_390x844.png');
      report.views.twin_390 = await client.checkOverflow();
    }

    report.consoleErrors = client.consoleErrors;
    report.failedRequests = client.failedRequests;
  } finally {
    if (client) client.close();
    proc.kill();
    try {
      fs.rmSync(profileDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }

  fs.writeFileSync(path.join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
