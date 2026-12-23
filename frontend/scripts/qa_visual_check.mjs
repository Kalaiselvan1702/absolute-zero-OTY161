import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');
const distDir = path.join(frontendRoot, 'dist');
const label = process.argv[2] || 'after';
const outDir = path.join(frontendRoot, 'qa_artifacts', label);
fs.mkdirSync(outDir, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
};

function startServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      let filePath = path.join(distDir, decodeURIComponent(reqUrl.pathname));
      if (filePath.endsWith(path.sep) || reqUrl.pathname === '/') {
        filePath = path.join(distDir, 'index.html');
      }
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        filePath = path.join(distDir, 'index.html');
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function findBrowser() {
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  return candidates.find((p) => fs.existsSync(p));
}

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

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
    this.consoleWarnings = [];
    this.externalRequests = [];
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
      } else if (msg.method) {
        if (msg.method === 'Runtime.exceptionThrown') {
          const ex = msg.params?.exceptionDetails;
          this.consoleErrors.push(`EXCEPTION: ${ex?.exception?.description || ex?.text}`);
        } else if (msg.method === 'Runtime.consoleAPICalled') {
          const text = (msg.params?.args || []).map((a) => a.value ?? a.description).join(' ');
          if (msg.params?.type === 'error') {
            this.consoleErrors.push(`CONSOLE_ERROR: ${text}`);
          } else if (msg.params?.type === 'warning') {
            this.consoleWarnings.push(`CONSOLE_WARN: ${text}`);
          }
        } else if (msg.method === 'Network.requestWillBeSent') {
          const url = msg.params?.request?.url || '';
          if (
            url &&
            !url.startsWith('http://127.0.0.1') &&
            !url.startsWith('data:') &&
            !url.startsWith('blob:')
          ) {
            this.externalRequests.push(url);
          }
        } else if (msg.method === 'Network.loadingFailed') {
          const reason = msg.params?.errorText;
          if (reason && reason !== 'net::ERR_ABORTED') {
            this.failedRequests.push(`${msg.params?.type}: ${reason}`);
          }
        }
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
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Eval failed: ${res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }

  async setViewport(width, height) {
    await this.send('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: width < 640,
    });
    await sleep(250);
  }

  async screenshot(name) {
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' });
    const fp = path.join(outDir, `${name}.png`);
    fs.writeFileSync(fp, Buffer.from(data, 'base64'));
    console.log(`saved ${name}.png`);
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // ignore
    }
  }
}

async function clickButtonByText(cdp, text) {
  const clicked = await cdp.eval(`(() => {
    const btns = Array.from(document.querySelectorAll('button'));
    const match = btns.find(b => !b.disabled && b.textContent && b.textContent.trim().includes(${JSON.stringify(text)}));
    if (match) { match.click(); return true; }
    return false;
  })()`);
  await sleep(450);
  return clicked;
}

async function selectOption(cdp, selector, value) {
  const changed = await cdp.eval(`(() => {
    const sel = document.querySelector(${JSON.stringify(selector)});
    if (!sel) return false;
    const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
    setter.call(sel, ${JSON.stringify(value)});
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    return true;
  })()`);
  await sleep(600);
  return changed;
}

async function run() {
  const browserPath = findBrowser();
  if (!browserPath) throw new Error('No Chromium-based browser found');

  const { server, port } = await startServer();
  const debugPort = 9222 + Math.floor(Math.random() * 500);
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-qa-'));

  const assertions = {};
  let cdp;
  const proc = spawn(
    browserPath,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${userDataDir}`,
      '--window-size=1440,900',
      'about:blank',
    ],
    { stdio: 'ignore' },
  );

  try {
    const wsUrl = await getWsEndpoint(debugPort);
    cdp = new CdpClient(wsUrl);
    await cdp.open();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Network.enable');

    await cdp.setViewport(1440, 900);
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/` });

    for (let i = 0; i < 40; i++) {
      const ready = await cdp.eval(`!!document.querySelector('canvas')`);
      if (ready) break;
      await sleep(250);
    }
    await sleep(600);

    // 1. Twin Mode A (1440x900)
    await cdp.screenshot('01_twin_modeA_1440x900');

    // Keyboard test: Space on focused Layers button MUST NOT toggle playback (and should bubble/not hijack)
    const spaceCheck = await cdp.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent?.trim() === 'Layers');
      if (!btn) return { ok: false, reason: 'no layers btn' };
      btn.focus();
      const ev = new KeyboardEvent('keydown', { key: ' ', code: 'Space', bubbles: true, cancelable: true });
      btn.dispatchEvent(ev);
      const playBtn = document.querySelector('button[aria-label*="playback"]');
      return { ok: !ev.defaultPrevented && playBtn?.getAttribute('aria-label')?.includes('Play'), defaultPrevented: ev.defaultPrevented, playLabel: playBtn?.getAttribute('aria-label') };
    })()`);
    assertions.spaceDoesNotHijackButtons = spaceCheck;

    // 2. Mode A Vulnerability Proxy layer (proves 0-100 scale fix!)
    await clickButtonByText(cdp, 'Layers');
    await clickButtonByText(cdp, 'Vulnerability Proxy');
    await sleep(300);
    // Test Escape closes Layers popover!
    await cdp.eval(`window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))`);
    await sleep(200);
    assertions.escapeClosesLayersDrawer = await cdp.eval(`!document.querySelector('#layer-control-drawer')`);
    // Sample distinct pixel hues on canvas to prove vulnerability is NOT clipped solid crimson
    assertions.modeAVulnerability = await cdp.eval(`(() => {
      const c = document.querySelector('canvas');
      const ctx = c.getContext('2d');
      const cols = new Set();
      for (let y = 80; y < c.height - 80; y += 24) {
        for (let x = 80; x < c.width - 80; x += 24) {
          const d = ctx.getImageData(x, y, 1, 1).data;
          cols.add(Math.round(d[0]/24) + ',' + Math.round(d[1]/24) + ',' + Math.round(d[2]/24));
        }
      }
      const legendText = document.body.innerText;
      return { distinctColorBuckets: cols.size, hasZeroToHundredLegend: legendText.includes('0 Low') && legendText.includes('100 High') };
    })()`);
    await cdp.screenshot('01b_twin_modeA_vuln_layer_1440x900');

    // Click cell to verify CellInspector shows XX.X / 100
    await cdp.eval(`(() => {
      const c = document.querySelector('canvas');
      const r = c.getBoundingClientRect();
      const opts = { bubbles: true, cancelable: true, pointerId: 1, clientX: r.left + r.width * 0.42, clientY: r.top + r.height * 0.42 };
      c.dispatchEvent(new PointerEvent('pointerdown', opts));
      c.dispatchEvent(new PointerEvent('pointerup', opts));
    })()`);
    await sleep(300);
    assertions.inspectorVulnScale = await cdp.eval(`(() => {
      const aside = document.querySelector('aside[aria-label="Selected grid cell inspector"]');
      return { visible: !!aside, hasOutOf100: aside?.textContent?.includes('/ 100') ?? false };
    })()`);
    await cdp.screenshot('02_twin_modeA_inspector_1440x900');

    // Reset base layer back to terrain
    await clickButtonByText(cdp, 'Layers');
    await clickButtonByText(cdp, 'Elevation + Hillshade');
    await clickButtonByText(cdp, 'Layers');

    // 3. Mode B (Real Ooty Context) — verify Wind N/A + speed buttons disabled + vuln disabled
    await clickButtonByText(cdp, 'Ooty Context');
    await sleep(600);
    assertions.modeBIntegrity = await cdp.eval(`(() => {
      const footer = document.querySelector('footer');
      const speedBtns = Array.from(footer?.querySelectorAll('div[aria-label="Playback speed"] button') || []);
      const allSpeedDisabled = speedBtns.length === 4 && speedBtns.every(b => b.disabled);
      const hasWindNA = document.body.innerText.includes('Wind: N/A') && document.body.innerText.includes('Wind N/A');
      const leaks65Wind = document.body.innerText.includes('6.5 m/s');
      const leaksSpaceHint = document.body.innerText.includes('Space play');
      return { allSpeedDisabled, hasWindNA, leaks65Wind, leaksSpaceHint };
    })()`);
    await cdp.screenshot('03_twin_modeB_1440x900');

    // Mode B Analytics — verify vuln button disabled + clean risk semantics prose
    await clickButtonByText(cdp, 'Charts');
    await sleep(400);
    assertions.modeBAnalyticsVulnDisabled = await cdp.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent?.includes('Open Vulnerability Proxy'));
      const leaksRawRisk = document.body.innerText.includes('ESTIMATED_SLOPE_FUEL_PROXY_NOT_CALIBRATED_PROBABILITY');
      return { exists: !!btn, disabled: btn?.disabled ?? false, leaksRawRisk };
    })()`);
    await cdp.screenshot('04_analytics_modeB_1440x900');

    // 4. Mode C (Real Ooty Demo) + uniform moisture legend + 3D picking/North/pan
    await clickButtonByText(cdp, 'Twin');
    await clickButtonByText(cdp, 'Ooty Demo');
    await sleep(700);
    await cdp.screenshot('05_twin_modeC_1440x900');

    await clickButtonByText(cdp, 'Layers');
    assertions.modeCLayersVulnDisabled = await cdp.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent?.includes('Vulnerability Proxy'));
      return { disabled: btn?.disabled ?? false };
    })()`);
    await clickButtonByText(cdp, 'Fuel Moisture %');
    await clickButtonByText(cdp, 'Layers');
    await sleep(250);
    assertions.modeCMoistureUniformLegend = await cdp.eval(`document.body.innerText.includes('uniform 11%')`);
    await cdp.screenshot('05b_twin_modeC_moisture_uniform_1440x900');

    // Back to Real Ooty DEM then switch to 3D
    await clickButtonByText(cdp, 'Layers');
    await clickButtonByText(cdp, 'Real Ooty DEM');
    await clickButtonByText(cdp, 'Layers');

    await clickButtonByText(cdp, '3D');
    await sleep(900);
    // Click near center of 3D canvas to verify cell picking syncs with CellInspector
    await cdp.eval(`(() => {
      const c = document.querySelector('canvas[data-3d-canvas="true"]');
      if (!c) return;
      const r = c.getBoundingClientRect();
      const opts = { bubbles: true, cancelable: true, clientX: r.left + r.width * 0.45, clientY: r.top + r.height * 0.55 };
      c.dispatchEvent(new MouseEvent('mousedown', opts));
      c.dispatchEvent(new MouseEvent('mouseup', opts));
    })()`);
    await sleep(300);
    assertions.threeDCellPicking = await cdp.eval(`!!document.querySelector('aside[aria-label="Selected grid cell inspector"]')`);
    await cdp.screenshot('06_twin_modeC_3D_1440x900');

    // Test North top-down view
    await clickButtonByText(cdp, 'North');
    await sleep(300);
    await cdp.screenshot('06b_twin_modeC_3D_north_1440x900');
    await clickButtonByText(cdp, '2D');
    await sleep(300);

    // 5. Mode A S04 Containment (top + scrolled charts) & Analytics (full weather + landcover labels)
    await clickButtonByText(cdp, 'Synthetic');
    await sleep(600);

    await clickButtonByText(cdp, 'Plan');
    await sleep(600);
    assertions.containmentPolish = await cdp.eval(`(() => {
      const text = document.body.innerText;
      return {
        fullScenarioTitle: text.includes('S04 Multi-Ignition'),
        noTruncatedMultiIgn: !/S04 Multi-Ign(?!ition)/.test(text),
        noRawNewIgnitedKey: !text.includes('(new_ignited_area_ha)'),
        noUnitParenPlural: !text.includes('unit(s)'),
        noRawRelationEnum: !text.includes('DETERMINISTIC_STRICTLY_BETTER'),
        noRawSearchMode: !text.includes('EXACT_ENUMERATION'),
        noRawCrnMode: !text.includes('DETERMINISTIC_PHYSICS_NO_RNG'),
        noRawInferenceNA: !text.includes('INFERENCE_NOT_APPLICABLE'),
      };
    })()`);
    await cdp.screenshot('07_containment_modeA_1440x900');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = 650; })()`);
    await sleep(300);
    await cdp.screenshot('07b_containment_charts_1440x900');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = m.scrollHeight; })()`);
    await sleep(300);
    await cdp.screenshot('07c_containment_bottom_1440x900');

    await clickButtonByText(cdp, 'Charts');
    await sleep(600);
    assertions.analyticsDetectsWindShiftInS04 = await cdp.eval(`document.body.innerText.includes('Regional forcing wind shift at Step 24')`);
    // Verify ReferenceLine labels do not overlap at S12, S13, S14
    const refCollision = {};
    for (const stepVal of [12, 13, 14]) {
      await cdp.eval(`(() => {
        const s = document.querySelector('#timeline-scrubber');
        if (!s) return;
        const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
        setter.call(s, String(${stepVal}));
        s.dispatchEvent(new Event('input', { bubbles: true }));
        s.dispatchEvent(new Event('change', { bubbles: true }));
      })()`);
      await sleep(200);
      refCollision['S' + stepVal] = await cdp.eval(`(() => {
        const texts = Array.from(document.querySelectorAll('svg text'));
        const nowEl = texts.find(t => t.textContent?.trim() === 'Now S${stepVal}');
        const dispEl = texts.find(t => t.textContent?.trim().startsWith('Dispatch S'));
        if (!nowEl || !dispEl) return { found: false };
        const a = nowEl.getBoundingClientRect();
        const b = dispEl.getBoundingClientRect();
        const overlaps = !(a.right < b.left || a.left > b.right || a.bottom < b.top || a.top > b.bottom);
        return { found: true, overlaps };
      })()`);
    }
    assertions.analyticsRefLabelsNoCollision = refCollision;
    // Also restore S14 for screenshot
    assertions.analyticsPolish = await cdp.eval(`(() => {
      const text = document.body.innerText;
      return {
        fullScenarioTitle: text.includes('S04 Multi-Ignition'),
        framesClarified: text.includes('73 frames (S0–S72, 10 min/step)'),
        noRawRiskConst: !text.includes('HEURISTIC_IGNITION_RISK_INDEX_NOT_CALIBRATED_PROBABILITY'),
      };
    })()`);
    await cdp.screenshot('08_analytics_modeA_1440x900');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = m.scrollHeight; })()`);
    await sleep(300);
    await cdp.screenshot('08b_analytics_weather_landcover_1440x900');

    // 6. Test S04 nearest_feasible (9-frame discrete early stop!) on Analytics
    await selectOption(cdp, '#run-select', 'nearest_feasible');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = 0; })()`);
    await sleep(400);
    assertions.s04Nearest9Frames = await cdp.eval(`(() => {
      const text = document.body.innerText;
      const tickTexts = Array.from(document.querySelectorAll('svg .recharts-xAxis text')).map(t => t.textContent?.trim());
      return {
        hasEarlyStopBanner: text.includes('Early stop:') && text.includes('independent of this run'),
        hasAll9Ticks: [0,1,2,3,4,5,6,7,8].every(i => tickTexts.includes('S' + i + ' (' + (i * 10) + 'm)')),
        tickCount: tickTexts.length,
        hasBarRects: document.querySelectorAll('svg .recharts-bar-rectangle').length > 0,
      };
    })()`);
    await cdp.screenshot('08d_analytics_S04_nearest_1440x900');

    // 6b. Test S01 nearest_feasible (4-frame discrete early stop!) on Analytics
    await selectOption(cdp, '#scenario-select', 'S01_SINGLE_IGNITION');
    await selectOption(cdp, '#run-select', 'nearest_feasible');
    await sleep(400);
    assertions.s01Nearest4Frames = await cdp.eval(`(() => {
      const text = document.body.innerText;
      const tickTexts = Array.from(document.querySelectorAll('svg .recharts-xAxis text')).map(t => t.textContent?.trim());
      return {
        hasEarlyStopBanner: text.includes('Early stop:') && text.includes('independent of this run'),
        hasAll4Ticks: [0,1,2,3].every(i => tickTexts.includes('S' + i + ' (' + (i * 10) + 'm)')),
        hasBarRects: document.querySelectorAll('svg .recharts-bar-rectangle').length > 0,
      };
    })()`);
    await cdp.screenshot('08e_analytics_S01_nearest_1440x900');

    // 6c. Test S03_DRY_FUEL (2-frame early burnout!) on Analytics & Twin alert
    await selectOption(cdp, '#scenario-select', 'S03_DRY_FUEL');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = 0; })()`);
    await sleep(500);
    assertions.s03EarlyStopBanner = await cdp.eval(`document.body.innerText.includes('Early stop:') && document.body.innerText.includes('independent of this run')`);
    await cdp.screenshot('08c_analytics_S03_1440x900');
    await clickButtonByText(cdp, 'Twin');
    await cdp.eval(`(() => {
      const s = document.querySelector('#timeline-scrubber');
      if (!s) return;
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
      setter.call(s, '1');
      s.dispatchEvent(new Event('input', { bubbles: true }));
      s.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await sleep(250);
    assertions.s03TwinAlertNoRawEnum = await cdp.eval(`!document.body.innerText.includes('EXTINGUISHED_NO_ACTIVE_FIRE') && document.body.innerText.includes('no active fire remaining')`);
    await clickButtonByText(cdp, 'Charts');

    // Restore S04 & check Provenance (top + bottom)
    await selectOption(cdp, '#scenario-select', 'S04_MULTI_IGNITION_CORRECTED_DEMO');
    await clickButtonByText(cdp, 'Data');
    await sleep(500);
    await cdp.screenshot('09_provenance_modeA_1440x900');
    await cdp.eval(`(() => { const m = document.querySelector('#main-workspace > div'); if (m) m.scrollTop = m.scrollHeight; })()`);
    await sleep(300);
    await cdp.screenshot('09b_provenance_bottom_1440x900');

    // 7. Responsive checks + Mobile Layers drawer overflow check
    await clickButtonByText(cdp, 'Twin');
    await sleep(400);
    await cdp.setViewport(1280, 800);
    await cdp.screenshot('10_twin_1280x800');

    await cdp.setViewport(1024, 768);
    await cdp.screenshot('11_twin_1024x768');

    await cdp.setViewport(390, 844);
    assertions.mobileCanvasSquare = await cdp.eval(`(() => {
      const c = document.querySelector('canvas');
      if (!c) return { ok: false };
      const r = c.getBoundingClientRect();
      return { ok: Math.abs(r.width - r.height) <= 1, width: Math.round(r.width), height: Math.round(r.height) };
    })()`);
    assertions.mobileZoomVisibleAboveChrome = await cdp.eval(`(() => {
      const zoomBtn = document.querySelector('button[aria-label="Reset map zoom and pan"]');
      const nav = document.querySelector('nav[aria-label="Primary workspace navigation"]');
      const footer = document.querySelector('footer');
      if (!zoomBtn || !nav || !footer) return { ok: false };
      const zr = zoomBtn.getBoundingClientRect();
      const nr = nav.getBoundingClientRect();
      const fr = footer.getBoundingClientRect();
      const chromeTop = Math.min(nr.top, fr.top);
      return { ok: zr.bottom <= chromeTop + 1, zoomBottom: Math.round(zr.bottom), chromeTop: Math.round(chromeTop) };
    })()`);
    await cdp.screenshot('12_twin_390x844');

    await clickButtonByText(cdp, 'Layers');
    await sleep(250);
    assertions.mobileLayersFitsViewport = await cdp.eval(`(() => {
      const d = document.querySelector('#layer-control-drawer');
      const nav = document.querySelector('nav[aria-label="Primary workspace navigation"]');
      const footer = document.querySelector('footer');
      if (!d || !nav || !footer) return { ok: false };
      const r = d.getBoundingClientRect();
      const chromeTop = Math.min(nav.getBoundingClientRect().top, footer.getBoundingClientRect().top);
      // Verify the drawer is NOT obscured at its bottom center by the legend strip
      const midX = r.left + r.width / 2;
      const testY = Math.min(r.bottom - 8, chromeTop - 8);
      const topEl = document.elementFromPoint(midX, testY);
      const notCoveredByLegend = !!(topEl && d.contains(topEl));
      return {
        ok: r.left >= 0 && r.right <= window.innerWidth + 1 && r.bottom <= chromeTop + 1 && notCoveredByLegend,
        left: Math.round(r.left),
        right: Math.round(r.right),
        bottom: Math.round(r.bottom),
        chromeTop: Math.round(chromeTop),
        vw: window.innerWidth,
        notCoveredByLegend,
      };
    })()`);
    await cdp.screenshot('12b_twin_mobile_layers_390x844');

    // Compact mobile viewport (iPhone SE height: 390x667)
    await cdp.setViewport(390, 667);
    assertions.mobile390x667LayersFitsViewport = await cdp.eval(`(() => {
      const d = document.querySelector('#layer-control-drawer');
      const nav = document.querySelector('nav[aria-label="Primary workspace navigation"]');
      const footer = document.querySelector('footer');
      if (!d || !nav || !footer) return { ok: false };
      const r = d.getBoundingClientRect();
      const chromeTop = Math.min(nav.getBoundingClientRect().top, footer.getBoundingClientRect().top);
      return {
        ok: r.left >= 0 && r.right <= window.innerWidth + 1 && r.bottom <= chromeTop + 1,
        bottom: Math.round(r.bottom),
        chromeTop: Math.round(chromeTop),
      };
    })()`);

    const report = {
      label,
      consoleErrors: cdp.consoleErrors,
      consoleWarnings: cdp.consoleWarnings,
      externalRequests: cdp.externalRequests,
      failedRequests: cdp.failedRequests,
      assertions,
    };
    fs.writeFileSync(path.join(outDir, 'qa_report.json'), JSON.stringify(report, null, 2));
    console.log('QA_REPORT:', JSON.stringify(report, null, 2));
  } finally {
    cdp?.close();
    proc.kill();
    server.close();
    await sleep(300);
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // best effort cleanup of temp dir
    }
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
