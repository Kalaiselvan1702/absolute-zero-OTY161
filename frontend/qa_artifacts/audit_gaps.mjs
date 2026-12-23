import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const targetUrl = 'http://127.0.0.1:5173';
const outDir = path.resolve('e:/Ooty Hacks 2026/absolute_zero_fireline_package/frontend/qa_artifacts/audit2');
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
  close() { this.ws.close(); }
}

const port = 9333;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fl-audit2-'));
const proc = spawn(findBrowser(), [
  '--headless=new', '--disable-gpu-sandbox', '--no-sandbox',
  `--remote-debugging-port=${port}`, `--user-data-dir=${tmp}`, 'about:blank',
], { stdio: 'ignore' });

const report = {};
try {
  const cdp = new Cdp(await getWsEndpoint(port));
  await cdp.open();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Network.enable');
  await cdp.setVP(1440, 900);
  await cdp.send('Page.navigate', { url: targetUrl });

  const loaded = await cdp.waitFor(`!!document.querySelector('nav') && !document.querySelector('[role="status"][aria-busy="true"]')`, 60000);
  report.bootLoaded = loaded;
  await sleep(600);

  // 1. Test Twin 3D canvas rendering & state parity
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === '3D')?.click()`);
  await sleep(900);
  await cdp.shot('01_twin_3d_1440x900.png');
  report.twin3dCanvas = await cdp.eval(`(() => {
    const c = document.querySelector('main canvas');
    return c ? { w: c.width, h: c.height, rect: c.getBoundingClientRect().toJSON() } : null;
  })()`);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === '2D')?.click()`);
  await sleep(400);

  // 2. Test ScenarioPickerModal keyboard accessibility (Tab focus trap + Escape focus return)
  await cdp.eval(`(() => { const b = Array.from(document.querySelectorAll('button')).find(x => x.innerText.trim() === 'Scenarios'); b.focus(); b.click(); })()`);
  await sleep(300);
  const dialogOpened = await cdp.eval(`!!document.querySelector('[role="dialog"]')`);
  const focusInsideStart = await cdp.eval(`!!document.querySelector('[role="dialog"]')?.contains(document.activeElement)`);
  // Simulate Shift+Tab from first/active element
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Tab', code: 'Tab', modifiers: 8, windowsVirtualKeyCode: 9 });
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Tab', code: 'Tab', modifiers: 8, windowsVirtualKeyCode: 9 });
  await sleep(100);
  const focusAfterShiftTab = await cdp.eval(`({ inDialog: !!document.querySelector('[role="dialog"]')?.contains(document.activeElement), tag: document.activeElement?.tagName, text: document.activeElement?.innerText?.slice(0,30) })`);
  // Close with Escape
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await sleep(200);
  const focusRestored = await cdp.eval(`document.activeElement?.innerText?.trim() || document.activeElement?.tagName`);
  report.modalA11y = { dialogOpened, focusInsideStart, focusAfterShiftTab, focusRestored };

  // 3. Plan lower-fold inspection
  await cdp.clickNav('Plan');
  await sleep(500);
  await cdp.eval(`(() => { const sc = Array.from(document.querySelectorAll('main div')).find(d => d.scrollHeight > d.clientHeight + 20); if (sc) sc.scrollTop = sc.scrollHeight; })()`);
  await sleep(400);
  await cdp.shot('02_plan_bottom_1440x900.png');
  report.planContainmentValues = await cdp.eval(`Array.from(document.querySelectorAll('table tbody tr')).map(tr => tr.innerText.replace(/\\s+/g,' ').slice(0, 120))`);

  // 4. Charts lower-fold inspection
  await cdp.clickNav('Charts');
  await sleep(500);
  await cdp.eval(`(() => { const sc = Array.from(document.querySelectorAll('main div')).find(d => d.scrollHeight > d.clientHeight + 20); if (sc) sc.scrollTop = sc.scrollHeight; })()`);
  await sleep(400);
  await cdp.shot('03_charts_bottom_1440x900.png');

  // 5. Intel 3D Iso + BLIND01 + expand Audit Hashes + Ops Analyst
  await cdp.clickNav('Intel');
  await cdp.waitFor(`document.body.innerText.includes('Burnable Coverage')`, 30000);
  await sleep(500);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('3D Iso'))?.click()`);
  await sleep(600);
  await cdp.shot('04_intel_3d_iso_1440x900.png');
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Provenance, Limitations'))?.click()`);
  await sleep(300);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('OPS ANALYST'))?.click()`);
  await sleep(300);
  report.opsAnalystText = await cdp.eval(`document.body.innerText.includes('ADAPTION') || document.body.innerText.includes('disabled') || document.body.innerText.includes('Read-Only')`);

  // 6. Test Mode B ("Inspect Real Terrain") from ScenarioPickerModal
  await cdp.clickNav('Twin');
  await sleep(300);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Scenarios')?.click()`);
  await sleep(300);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Inspect Real Terrain'))?.click()`);
  await cdp.waitFor(`document.body.innerText.includes('Simulation overlays are disabled')`, 15000);
  await sleep(500);
  await cdp.shot('05_mode_b_twin_1440x900.png');
  await cdp.clickNav('Charts');
  await sleep(400);
  await cdp.shot('06_mode_b_charts_1440x900.png');
  await cdp.clickNav('Data');
  await sleep(400);
  await cdp.shot('07_mode_b_data_1440x900.png');

  // Switch back to Mode A for responsive checks
  await cdp.clickNav('Twin');
  await sleep(300);
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Synthetic')?.click()`);
  await cdp.waitFor(`document.body.innerText.includes('Fire Status')`, 15000);
  await sleep(500);

  // 7. Tablet viewports (1024x768 & 768x1024)
  await cdp.setVP(1024, 768);
  await sleep(400);
  await cdp.shot('08_twin_1024x768.png');
  report.overflow1024 = await cdp.eval(`document.documentElement.scrollWidth - window.innerWidth`);

  await cdp.setVP(768, 1024);
  await sleep(400);
  await cdp.shot('09_twin_768x1024.png');
  report.overflow768 = await cdp.eval(`document.documentElement.scrollWidth - window.innerWidth`);

  // 8. Mobile 390x844 Twin map (check legend/zoom clipping!)
  await cdp.setVP(390, 844, true);
  await sleep(400);
  await cdp.shot('10_twin_mobile_390x844.png');
  report.mobileMapClip = await cdp.eval(`(() => {
    const zoomBtn = document.querySelector('button[aria-label="Zoom in"]')?.getBoundingClientRect();
    const nav = document.querySelector('nav')?.getBoundingClientRect();
    const footer = document.querySelector('footer')?.getBoundingClientRect();
    const mapSection = document.querySelector('section[aria-label="Geospatial wildfire digital twin map"]')?.getBoundingClientRect();
    return {
      overflow: document.documentElement.scrollWidth - window.innerWidth,
      zoomBtnBottom: zoomBtn?.bottom,
      navTop: nav?.top,
      footerTop: footer?.top,
      mapSectionBottom: mapSection?.bottom,
      clipped: zoomBtn && nav ? zoomBtn.bottom > nav.top : null,
    };
  })()`);

  // Also test mobile Mode C
  await cdp.eval(`Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Real + Est'))?.click()`);
  await cdp.waitFor(`document.body.innerText.includes('Estimated Fire Conditions')`, 15000);
  await sleep(500);
  await cdp.shot('11_twin_mode_c_mobile_390x844.png');
  report.mobileModeCClip = await cdp.eval(`(() => {
    const zoomBtn = document.querySelector('button[aria-label="Zoom in"]')?.getBoundingClientRect();
    const nav = document.querySelector('nav')?.getBoundingClientRect();
    const main = document.querySelector('main')?.getBoundingClientRect();
    return {
      zoomBtnBottom: zoomBtn?.bottom,
      navTop: nav?.top,
      mainBottom: main?.bottom,
      clipped: zoomBtn && nav ? zoomBtn.bottom > nav.top : null,
    };
  })()`);

  // Check Data accordions content (Mode C)
  await cdp.setVP(1440, 900);
  await cdp.clickNav('Data');
  await sleep(400);
  const accordionCount = await cdp.eval(`document.querySelectorAll('button[aria-controls^="audit-panel-"]').length`);
  report.dataAccordionCount = accordionCount;

  // Check live continuous Play button label & click on Twin
  await cdp.clickNav('Twin');
  await sleep(300);
  const stepBeforePlay = await cdp.eval(`document.querySelector('footer')?.innerText`);
  await cdp.eval(`document.querySelector('button[aria-label="Play simulation playback"]')?.click()`);
  await sleep(1600);
  await cdp.eval(`document.querySelector('button[aria-label="Pause simulation playback"]')?.click()`);
  const stepAfterPlay = await cdp.eval(`document.querySelector('footer')?.innerText`);
  report.playTest = {
    before: stepBeforePlay?.match(/Step \d+\/\d+/)?.[0],
    after: stepAfterPlay?.match(/Step \d+\/\d+/)?.[0],
  };

  report.consoleErrors = cdp.errors;
  report.failedRequests = cdp.failedNet;
  fs.writeFileSync(path.join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  cdp.close();
} finally {
  proc.kill();
  try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {}
}
