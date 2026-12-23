import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn } from 'node:child_process';

const targetUrl = process.argv[2] || 'http://127.0.0.1:5173';
const outDir = path.resolve('e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/qa_artifacts/final');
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
      } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
        const text = (msg.params?.args || []).map((a) => a.value ?? a.description).join(' ');
        this.consoleErrors.push(`CONSOLE_ERROR: ${text}`);
      } else if (msg.method === 'Network.loadingFailed' && !msg.params?.canceled) {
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
    const res = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) throw new Error(res.exceptionDetails.text || 'Eval error');
    return res.result?.value;
  }
  async setViewport(w, h, mobile = false) {
    await this.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile });
    await sleep(300);
  }
  async waitFor(expr, timeoutMs = 45000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      if (await this.eval(expr)) return true;
      await sleep(250);
    }
    return false;
  }
  async clickNav(shortLabel) {
    return this.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('nav button')).find(b => b.innerText.trim().startsWith(${JSON.stringify(shortLabel)}));
      if (!btn) return false;
      btn.click();
      return true;
    })()`);
  }
  async screenshot(name) {
    const res = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(outDir, name), Buffer.from(res.data, 'base64'));
  }
  close() { this.ws.close(); }
}

// Start a dead-backend static dist server to verify fail-closed disconnected screen
function startDisconnectedServer() {
  const distDir = path.resolve('e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/dist');
  const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png' };
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      if ((req.url || '').startsWith('/api/')) {
        res.writeHead(502, { 'Content-Type': 'text/plain' });
        res.end('Bad Gateway');
        return;
      }
      let fp = path.join(distDir, req.url === '/' ? 'index.html' : (req.url || '/'));
      if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) fp = path.join(distDir, 'index.html');
      res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
      fs.createReadStream(fp).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => resolve({ srv, port: srv.address().port }));
  });
}

async function main() {
  const exe = findBrowser();
  const debugPort = 9300 + Math.floor(Math.random() * 400);
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-verify-'));
  const proc = spawn(exe, ['--headless=new', `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profileDir}`, '--no-first-run', '--disable-gpu', '--window-size=1440,900', 'about:blank'], { stdio: 'ignore' });
  const results = { checks: {}, consoleErrors: [], failedRequests: [] };
  let client;
  const { srv: deadSrv, port: deadPort } = await startDisconnectedServer();

  try {
    client = new CdpClient(await getWsEndpoint(debugPort));
    await client.open();
    await client.send('Page.enable');
    await client.send('Runtime.enable');
    await client.send('Network.enable');
    await client.setViewport(1440, 900, false);

    // A. Load live app
    await client.send('Page.navigate', { url: targetUrl });
    results.checks.initialLoad = await client.waitFor(`Boolean(document.querySelector('header')) && document.body.innerText.includes('Fire Status')`, 60000);
    await sleep(600);
    results.checks.twinPlaybackVisible = await client.eval(`Boolean(document.querySelector('footer[aria-label*="timeline"]'))`);
    await client.screenshot('01_twin_1440x900.png');

    // B. Step forward + reset check
    const beforeStep = await client.eval(`document.querySelector('#timeline-scrubber')?.value`);
    await client.eval(`document.querySelector('button[aria-label="Next step"]')?.click()`);
    await sleep(250);
    const afterStep = await client.eval(`document.querySelector('#timeline-scrubber')?.value`);
    results.checks.stepForward = { beforeStep, afterStep, ok: Number(afterStep) === Number(beforeStep) + 1 };

    // C. Plan view
    await client.clickNav('Plan');
    await sleep(500);
    await client.screenshot('02_plan_1440x900.png');
    results.checks.planHasRecommendation = await client.eval(`document.body.innerText.includes('Top-Ranked Recommendation')`);
    // Expand technical details accordion
    results.checks.planAccordionToggles = await client.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Ranking Method, Comparison Contract'));
      if (!btn) return false;
      btn.click();
      return true;
    })()`);
    await sleep(200);
    results.checks.planTechExpanded = await client.eval(`document.body.innerText.includes('5-Tier Lexicographic Priority Order')`);

    // D. Charts view
    await client.clickNav('Charts');
    await sleep(600);
    await client.screenshot('03_charts_1440x900.png');
    results.checks.chartsHasStrategyAndUtil = await client.eval(`document.body.innerText.includes('Strategy Comparison') && document.body.innerText.includes('Resource Utilisation')`);

    // E. Intel view (no Twin PlaybackBar!)
    await client.clickNav('Intel');
    await client.waitFor(`Boolean(document.querySelector('canvas[aria-label*="BLACKOUT"]'))`, 60000);
    await sleep(700);
    results.checks.intelPlaybackHidden = await client.eval(`!document.querySelector('footer[aria-label*="timeline"]')`);
    results.checks.intelSingleRowTabs = await client.eval(`(() => {
      const btns = Array.from(document.querySelectorAll('button')).filter(b => ['Burning','Affected','+30m New','+60m New','Entropy','Conflict','Coverage'].includes(b.innerText.trim()));
      const tops = new Set(btns.map(b => Math.round(b.getBoundingClientRect().top)));
      return { count: btns.length, rows: tops.size };
    })()`);
    await client.screenshot('04_intel_1440x900.png');
    // Switch to BLIND01 T30
    await client.eval(`(() => {
      const b1 = Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'BLIND01');
      if (b1) b1.click();
    })()`);
    await client.waitFor(`document.body.innerText.includes('Blind Inference')`, 45000);
    await client.eval(`(() => {
      const t30 = Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'T30');
      if (t30) t30.click();
    })()`);
    await client.waitFor(`document.body.innerText.includes('available_step ≤ 30')`, 45000);
    results.checks.intelBlindSwitchOk = await client.eval(`document.body.innerText.includes('LOW_CONFIDENCE') && document.body.innerText.includes('PRIOR_ONLY') && document.body.innerText.includes('Truth Isolated')`);

    // F. Data view (no Twin PlaybackBar, 6 accordions)
    await client.clickNav('Data');
    await sleep(400);
    results.checks.dataPlaybackHidden = await client.eval(`!document.querySelector('footer[aria-label*="timeline"]')`);
    results.checks.dataSixAccordions = await client.eval(`document.querySelectorAll('button[aria-controls^="audit-panel-"]').length`);
    await client.screenshot('05_data_1440x900.png');
    // Open accordion #1 and verify findings appear
    await client.eval(`document.querySelector('button[aria-controls="audit-panel-validation"]')?.click()`);
    await sleep(200);
    results.checks.dataAccordionOpens = await client.eval(`Boolean(document.querySelector('#audit-panel-validation'))`);

    // G. Scenario modal -> verify 4 scenarios & switch to real Ooty scenario
    await client.clickNav('Twin');
    await sleep(300);
    await client.eval(`Array.from(document.querySelectorAll('button')).find(b => /Scenarios/i.test(b.innerText))?.click()`);
    await sleep(350);
    results.checks.scenarioCount = await client.eval(`document.querySelectorAll('[role="dialog"] article').length`);
    await client.screenshot('06_scenarios_modal_1440x900.png');
    // Click Start Simulation on Terrain and Non-Burnable Boundaries
    const switchedReal = await client.eval(`(() => {
      const cards = Array.from(document.querySelectorAll('[role="dialog"] article'));
      const real = cards.find(c => c.innerText.includes('Terrain and Non-Burnable Boundaries'));
      const btn = real?.querySelector('button:last-of-type');
      if (!btn) return false;
      btn.click();
      return true;
    })()`);
    await client.waitFor(`document.body.innerText.includes('Real Terrain · Est. Conditions')`, 60000);
    await sleep(800);
    results.checks.switchedToRealOoty = switchedReal && (await client.eval(`document.body.innerText.includes('Estimated Fire Conditions')`));
    await client.screenshot('07_twin_real_ooty_1440x900.png');

    // H. Mobile 390x844 with CellInspector selected
    await client.setViewport(390, 844, true);
    await sleep(400);
    await client.eval(`(() => {
      const c = document.querySelector('canvas[aria-label*="64 by 64"]');
      if (!c) return;
      const r = c.getBoundingClientRect();
      const x = r.left + r.width * 0.5;
      const y = r.top + r.height * 0.5;
      c.dispatchEvent(new PointerEvent('pointerdown', { clientX: x, clientY: y, bubbles: true, button: 0 }));
      c.dispatchEvent(new PointerEvent('pointerup', { clientX: x, clientY: y, bubbles: true, button: 0 }));
    })()`);
    await sleep(350);
    results.checks.mobileCloseBtnVisible = await client.eval(`(() => {
      const btns = Array.from(document.querySelectorAll('button[aria-label="Close cell inspector"]'));
      const vis = btns.find(b => b.getBoundingClientRect().width > 0);
      if (!vis) return null;
      const r = vis.getBoundingClientRect();
      return { top: Math.round(r.top), bottom: Math.round(r.bottom), inViewport: r.top >= 0 && r.bottom <= window.innerHeight };
    })()`);
    await client.screenshot('08_twin_mobile_cell_390x844.png');
    results.checks.mobileOverflow = await client.eval(`document.documentElement.scrollWidth > window.innerWidth + 1`);

    // I. Test Reset button on live backend
    await client.eval(`document.querySelector('button[aria-label="Close cell inspector"]')?.click()`);
    await client.setViewport(1440, 900, false);
    await client.eval(`document.querySelector('button[aria-label="Reset backend simulation to step 0"]')?.click()`);
    await client.waitFor(`document.querySelector('#timeline-scrubber')?.value === '0'`, 20000);
    results.checks.resetToZero = (await client.eval(`document.querySelector('#timeline-scrubber')?.value`)) === '0';

    results.consoleErrors = client.consoleErrors;
    results.failedRequests = client.failedRequests;

    // J. Test fail-closed disconnected state (separate navigation so live console errors stay clean)
    const errClient = new CdpClient(await getWsEndpoint(debugPort));
    await errClient.open();
    await errClient.send('Page.enable');
    await errClient.send('Runtime.enable');
    await errClient.setViewport(1440, 900, false);
    await errClient.send('Page.navigate', { url: `http://127.0.0.1:${deadPort}/` });
    results.checks.disconnectedFailClosed = await errClient.waitFor(`document.body.innerText.includes('FIRELINE Backend Disconnected') && document.body.innerText.includes('Retry Backend Handshake')`, 15000);
    await errClient.screenshot('09_disconnected_1440x900.png');
    errClient.close();
  } finally {
    deadSrv.close();
    if (client) client.close();
    proc.kill();
    try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch {}
  }

  fs.writeFileSync(path.join(outDir, 'verify_report.json'), JSON.stringify(results, null, 2));
  console.log(JSON.stringify(results, null, 2));
}

main().catch((err) => { console.error(err); process.exit(1); });
