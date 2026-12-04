// Print web pages to PDF in headless Chromium, one page at a time, at least MIN_GAP_MS apart per host.
// Usage: NODE_PATH=$(npm root -g) node wordpress-print.mjs <jobs.json> <results.jsonl> <requests.tsv>
// jobs.json: [{"url": ..., "out": absolute path}]. Each result line: {"url", "out", "ok", "status", "error", "fetched_at"}.
import { createRequire } from 'node:module';
import fs from 'node:fs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const MIN_GAP_MS = 1600;
const LOAD_TIMEOUT_MS = 90000;
const IDLE_TIMEOUT_MS = 15000;
const USER_AGENT =
  'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36';

const [jobsPath, resultsPath, requestsLog] = process.argv.slice(2);
const jobs = JSON.parse(fs.readFileSync(jobsPath, 'utf8'));
const lastVisit = new Map();
const blockedHosts = new Set();

const utcNow = () => new Date().toISOString().replace(/\.\d+Z$/, 'Z');
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const escapeHtml = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function logRequest(url, status, bytes) {
  fs.appendFileSync(requestsLog, `${utcNow()}\t${url}\t${status}\t${bytes}\n`);
}

async function waitForHost(host) {
  const gap = Date.now() - (lastVisit.get(host) ?? 0);
  if (gap < MIN_GAP_MS) await sleep(MIN_GAP_MS - gap);
  lastVisit.set(host, Date.now());
}

async function looksLikeBotCheck(page) {
  const title = (await page.title()).toLowerCase();
  const html = (await page.content()).slice(0, 20000).toLowerCase();
  return title.includes('just a moment') || title.includes('attention required') || html.includes('cf-chl') || html.includes('captcha');
}

async function printOne(context, job) {
  const host = new URL(job.url).hostname;
  if (blockedHosts.has(host)) return { ok: false, error: `host ${host} blocked earlier in this run` };
  await waitForHost(host);
  const page = await context.newPage();
  page.on('requestfinished', async (request) => {
    const response = await request.response();
    const sizes = await request.sizes().catch(() => ({ responseBodySize: '' }));
    // Chromium reports a negative body size when it doesn't know it (e.g. served from cache).
    const bytes = sizes.responseBodySize >= 0 ? sizes.responseBodySize : '';
    logRequest(request.url(), response ? response.status() : '', bytes);
  });
  page.on('requestfailed', (request) => logRequest(request.url(), `failed:${request.failure()?.errorText ?? ''}`, 0));
  try {
    const response = await page.goto(job.url, { waitUntil: 'load', timeout: LOAD_TIMEOUT_MS });
    const status = response ? response.status() : null;
    if (status === 403 || status === 429 || (await looksLikeBotCheck(page))) {
      blockedHosts.add(host);
      return { ok: false, status, error: 'blocked (403/429 or bot check)' };
    }
    if (!response || !response.ok()) return { ok: false, status, error: `HTTP ${status}` };
    await page.evaluate(() => document.querySelectorAll('img[loading="lazy"]').forEach((img) => (img.loading = 'eager')));
    await page.waitForLoadState('networkidle', { timeout: IDLE_TIMEOUT_MS }).catch(() => {});
    const printedAt = utcNow();
    const header = `<div style="font-size:8px;width:100%;padding:0 12mm;font-family:sans-serif;">${escapeHtml(job.url)}</div>`;
    const footer = `<div style="font-size:8px;width:100%;padding:0 12mm;font-family:sans-serif;display:flex;justify-content:space-between;"><span>printed ${printedAt.slice(0, 10)} UTC</span><span><span class="pageNumber"></span>/<span class="totalPages"></span></span></div>`;
    const partial = `${job.out}.part`;
    await page.pdf({
      path: partial,
      format: 'Letter',
      printBackground: true,
      displayHeaderFooter: true,
      headerTemplate: header,
      footerTemplate: footer,
      margin: { top: '18mm', bottom: '18mm', left: '10mm', right: '10mm' },
    });
    fs.renameSync(partial, job.out);
    return { ok: true, status, fetched_at: printedAt };
  } catch (error) {
    return { ok: false, error: String(error).slice(0, 300) };
  } finally {
    await page.close();
  }
}

const browser = await chromium.launch();
const context = await browser.newContext({ userAgent: USER_AGENT });
for (const job of jobs) {
  const result = await printOne(context, job);
  fs.appendFileSync(resultsPath, JSON.stringify({ url: job.url, out: job.out, ...result }) + '\n');
  console.log(result.ok ? 'printed' : 'FAILED', job.url, result.error ?? '');
}
await browser.close();
