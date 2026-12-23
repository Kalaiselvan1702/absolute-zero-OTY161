import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn } from 'node:child_process';

const targetUrl = 'http://127.0.0.1:5173';
const outDir = path.resolve('e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/qa_artifacts/verified');
fs.mkdirSync(outDir, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function findBrowser() {
  return [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].find((p) => fs.existsSync(p));
}

async function getWsEndpoint(port) {
  for (let i = 0; i < 40; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      const list = await res.json();
      const page = list.find((t) => t.type === 'page');
      if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(250);
  }
  throw new Error('CDP connect failed');
}

class Cdp {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.id = 0;
    this.pending = new Map();
    this.errors = [];
    this.failedNet = [];
  }
  async open() {
    await new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
    this.ws.addEventListener('message', (e) => {
      const m = JSON.parse(String(e.data));
      if (m.id && this.pending.has(m.id)) {
        const { resolve, reject } = this.pending.get(m.id);
        this.pending.delete(m.id);
        if (m.error) reject(new Error(JSON.stringify(m.error)));
        else resolve(m.result);
      } else if (m.method === 'Runtime.exceptionThrown') {
        this.errors.push(`EX: ${m.params?.exceptionDetails?.exception?.description || m.params?.exceptionDetails?.text}`);
      } else if (m.method === 'Runtime.consoleAPICalled' && m.params?.type === 'error') {
        this.errors.push(`ERR: ${(m.params.args || []).map((a) => a.value ?? a.description).join(' ')}`);
      } else if (m.method === 'Network.loadingFailed' && !m.params?.canceled) {
        this.failedNet.push(`${m.params?.errorText} (${m.params?.type})`);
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
  async eval(expr) {
    const r = await this.send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.text || 'eval error');
    return r.result?.value;
  }
  async waitFor(expr, ms = 45000) {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
      if (await this.eval(expr)) return true;
      await sleep(250);
    }
    return false;
  }
  async setVP(w, h, mobile = false) {
    await this.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile });
    await sleep(300);
  }
  async shot(name) {
    const r = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(outDir, name), Buffer.from(r.data, 'base64'));
  }
  async clickNav(label) {
    return this.eval(`(() => { const b = Array.from(document.querySelectorAll('nav button')).find(x => x.innerText.trim().startsWith(${JSON.stringify(label)})); b?.click(); return !!b; })()`);
  }
  async key(key, code, vk, modifiers = 0) {
    await this.send('Input.dispatchKeyEvent', { type: 'keyDown', key, code, modifiers, windowsVirtualKeyCode: vk });
    await this.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code, modifiers, windowsVirtualKeyCode: vk });
    await sleep(120);
  }
  close() { this.ws.close(); }
}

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
    srv.listen(0, '127.0.0.1', () => resolve({ srv, url: `http://127.0.0.1:${srv.address().port}` }));
  });
}

function startProdProxyServer() {
  const distDir = path.resolve('e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/dist');
  const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.json': 'application/json' };
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      if ((req.url || '').startsWith('/api/')) {
        const proxyReq = http.request(
          { host: '127.0.0.1', port: 8787, path: req.url, method: req.method, headers: { ...req.headers, host: '127.0.0.1:8787' } },
          (proxyRes) => { res.writeHead(proxyRes.statusCode || 500, proxyRes.headers); proxyRes.pipe(res); },
        );
        proxyReq.on('error', (err) => { res.writeHead(502); res.end(String(err)); });
        req.pipe(proxyReq);
        return;
      }
      let fp = path.join(distDir, req.url === '/' ? 'index.html' : (req.url || '/'));
      if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) fp = path.join(distDir, 'index.html');
      res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
      fs.createReadStream(fp).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => resolve({ srv, url: `http://127.0.0.1:${srv.address().port}` }));
  });
}

const port = 9344;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fl-ver-'));
const proc = spawn(findBrowser(), [
  '--headless=new', '--disable-gpu-sandbox', '--no-sandbox',
  `--remote-debugging-port=${port}`, `--user-data-dir=${tmp}`, 'about:blank',
], { stdio: 'ignore' });

const report = {};
let prodSrv;
let disSrv;
try {
  prodSrv = await startProdProxyServer();
  const cdp = new Cdp(await getWsEndpoint(port));
  await cdp.open();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Network.enable');
  await cdp.setVP(1440, 900);
  await cdp.send('Page.navigate', { url: prodSrv.url });

  report.bootLoaded = await cdp.waitFor(`!!document.querySelector('nav') && !document.querySelector('[role="status"][aria-busy="true"]')`, 60000);
  await sleep(600);

  // 1. Twin 2D & 3D
  await cdp.shot('01_twin_1440x900.png');
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === '3D')?.click()`);
  await sleep(800);
  await cdp.shot('01b_twin_3d_1440x900.png');
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === '2D')?.click()`);
  await sleep(300);

  // 2. ScenarioPickerModal focus trap + Escape focus restore + R hotkey blocked
  await cdp.eval(`(() => { const b = Array.from(document.querySelectorAll('button')).find(x => x.innerText.trim() === 'Scenarios'); b.focus(); b.click(); })()`);
  await sleep(250);
  const stepBeforeModalR = await cdp.eval(`document.querySelector('footer')?.innerText?.match(/Step \\d+\\/\\d+/)?.[0]`);
  const focusInsideOnOpen = await cdp.eval(`!!document.querySelector('[role="dialog"]')?.contains(document.activeElement)`);
  await cdp.key('Tab', 'Tab', 9, 8); // Shift+Tab from first button should wrap to LAST button inside dialog!
  const focusAfterShiftTab = await cdp.eval(`({ inDialog: !!document.querySelector('[role="dialog"]')?.contains(document.activeElement), text: document.activeElement?.innerText?.trim() || document.activeElement?.getAttribute('aria-label') })`);
  await cdp.key('r', 'KeyR', 82, 0); // Must NOT reset simulation while dialog is open!
  await cdp.shot('06_scenarios_modal_1440x900.png');
  await cdp.key('Escape', 'Escape', 27, 0);
  await sleep(180);
  const focusAfterEsc = await cdp.eval(`document.activeElement?.innerText?.trim()`);
  const stepAfterModalR = await cdp.eval(`document.querySelector('footer')?.innerText?.match(/Step \\d+\\/\\d+/)?.[0]`);
  report.modalA11y = { focusInsideOnOpen, focusAfterShiftTab, focusAfterEsc, stepBeforeModalR, stepAfterModalR, rBlocked: stepBeforeModalR === stepAfterModalR };

  // 3. Plan view
  await cdp.clickNav('Plan');
  await sleep(500);
  await cdp.shot('02_plan_1440x900.png');
  report.planHasDeltas = await cdp.eval(`/new ignited delta vs baselines/i.test(document.body.innerText) && document.body.innerText.includes('vs Hold Idle')`);

  // 4. Charts view
  await cdp.clickNav('Charts');
  await sleep(500);
  await cdp.shot('03_charts_1440x900.png');
  report.chartsHasEndDelta = await cdp.eval(`document.body.innerText.includes('vs 558 ha') || document.body.innerText.includes('End:')`);

  // 5. Intel view + verify R hotkey blocked on Intel!
  await cdp.clickNav('Intel');
  await cdp.waitFor(`document.body.innerText.includes('Burnable Coverage')`, 30000);
  await sleep(500);
  await cdp.key('r', 'KeyR', 82, 0); // Must NOT reset backend sim from Intel!
  await sleep(300);
  await cdp.shot('04_intel_1440x900.png');
  report.intelChecks = await cdp.eval(`({
    hasAdvisoryOnlyLabel: document.body.innerText.includes('Advisory only') && !document.body.innerText.includes('advisory_only=true'),
    hasHumanToggle: document.body.innerText.includes('Belief-Aware') && document.body.innerText.includes('Baseline'),
    hasLowConf: document.body.innerText.includes('LOW_CONFIDENCE'),
    hasPriorOnly: document.body.innerText.includes('PRIOR_ONLY'),
  })`);

  // Verify step on Twin was NOT reset by R on Intel
  await cdp.clickNav('Twin');
  await sleep(400);
  report.stepAfterIntelR = await cdp.eval(`document.querySelector('footer')?.innerText?.match(/Step \\d+\\/\\d+/)?.[0]`);
  report.intelRBlocked = report.stepAfterIntelR === stepBeforeModalR;

  // 6. Data view (Mode A)
  await cdp.clickNav('Data');
  await sleep(400);
  await cdp.shot('05_data_1440x900.png');

  // 7. Mode B (via Scenario modal) -> verify Charts copy & Data single warning card
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Scenarios')?.click()`);
  await sleep(250);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Inspect Real Terrain'))?.click()`);
  await cdp.waitFor(`document.body.innerText.includes('Simulation overlays are disabled')`, 15000);
  await sleep(400);
  await cdp.clickNav('Charts');
  await sleep(400);
  report.modeBChartsCopyOk = await cdp.eval(`document.body.innerText.includes('Static terrain context carries no forecast or confidence bands.')`);
  await cdp.clickNav('Data');
  await sleep(400);
  await cdp.shot('07_mode_b_data_1440x900.png');

  // 8. Mobile 390x844 Mode C (check clip + inline globe icon!)
  await cdp.clickNav('Twin');
  await sleep(300);
  await cdp.setVP(390, 844, true);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Real + Est'))?.click()`);
  await cdp.waitFor(`document.body.innerText.includes('Estimated Fire Conditions')`, 15000);
  await sleep(500);
  await cdp.shot('08_mobile_mode_c_390x844.png');
  report.mobileModeC = await cdp.eval(`(() => {
    const zoomBtn = document.querySelector('button[aria-label="Zoom in"]')?.getBoundingClientRect();
    const nav = document.querySelector('nav')?.getBoundingClientRect();
    const note = document.querySelector('[role="note"]');
    const svg = note?.querySelector('svg')?.getBoundingClientRect();
    const span = note?.querySelector('span')?.getBoundingClientRect();
    return {
      overflow: document.documentElement.scrollWidth - window.innerWidth,
      zoomBtnBottom: zoomBtn?.bottom,
      navTop: nav?.top,
      clipped: zoomBtn && nav ? zoomBtn.bottom > nav.top : null,
      iconInline: svg && span ? Math.abs(svg.top - span.top) < 12 : null,
    };
  })()`);

  // 9. Tablet widths
  await cdp.setVP(1024, 768);
  await sleep(350);
  report.overflow1024 = await cdp.eval(`document.documentElement.scrollWidth - window.innerWidth`);
  await cdp.setVP(768, 1024);
  await sleep(350);
  report.overflow768 = await cdp.eval(`document.documentElement.scrollWidth - window.innerWidth`);

  report.consoleErrors = cdp.errors;
  report.failedRequests = cdp.failedNet;

  // 10. Fresh disconnected screen test against newly built dist/
  disSrv = await startDisconnectedServer();
  const cdp2 = new Cdp(await getWsEndpoint(port));
  await cdp2.open();
  await cdp2.send('Page.enable');
  await cdp2.send('Runtime.enable');
  await cdp2.setVP(1440, 900);
  await cdp2.send('Page.navigate', { url: disSrv.url });
  report.disconnectedShown = await cdp2.waitFor(`document.body.innerText.includes('FIRELINE Backend Disconnected')`, 10000);
  await sleep(300);
  await cdp2.shot('09_disconnected_1440x900.png');
  cdp2.close();
  cdp.close();

  fs.writeFileSync(path.join(outDir, 'verify_fixes_report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally {
  if (prodSrv) prodSrv.srv.close();
  if (disSrv) disSrv.srv.close();
  proc.kill();
  try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {}
}
