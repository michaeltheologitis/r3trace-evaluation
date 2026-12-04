// Print web pages to PDF for collector `school-district`.
// Usage: NODE_PATH=$(npm root -g) node school-district-print.mjs <jobs.json> <results.jsonl> <requests.tsv>
// Each job: {url, out}. Pages load one at a time, at least PAGE_GAP_MS apart; every browser request is
// logged to requests.tsv. Collapsed accordions and <details> are opened before printing.
import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const PAGE_GAP_MS = 3000;
const LOAD_TIMEOUT_MS = 90000;
const IDLE_TIMEOUT_MS = 20000;
const BLOCK_STATUSES = new Set([403, 429]);
const REFUSED_STATUSES = new Set([401, 403, 429]);
const BOT_CHECK = /captcha|cf-challenge|are you a robot|verify you are human/i;
const EXPAND_CSS = `
  .wp-block-getwid-accordion__content-wrapper, .wp-block-getwid-toggle__content-wrapper,
  .wp-block-getwid-accordion__content, .wp-block-getwid-toggle__content,
  .wp-block-getwid-tabs__tab-content-wrapper, .wp-block-getwid-tabs__tab-content {
    display: block !important; height: auto !important; visibility: visible !important; }
`;

const [jobsPath, resultsPath, requestsPath] = process.argv.slice(2);
const jobs = JSON.parse(fs.readFileSync(jobsPath, 'utf8'));
const utcNow = () => new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
const printedDate = utcNow().slice(0, 10);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const escapeHtml = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function logRequest(url, status, bytes) {
  fs.appendFileSync(requestsPath, `${utcNow()}\tGET\t${url}\t${status}\t${bytes}\tplaywright-chromium\n`);
}

async function pageFacts(page) {
  return page.evaluate(() => {
    const facts = { title: document.title, h1: document.querySelector('h1')?.innerText?.trim() ?? null };
    for (const script of document.querySelectorAll('script[type="application/ld+json"]')) {
      const published = script.textContent.match(/"datePublished":"([^"]+)"/);
      const modified = script.textContent.match(/"dateModified":"([^"]+)"/);
      if (published) facts.date_published = published[1];
      if (modified) facts.date_modified = modified[1];
    }
    return facts;
  });
}

async function printJob(context, job) {
  const page = await context.newPage();
  const refusedEmbeds = new Set();
  page.on('requestfinished', async (request) => {
    const response = await request.response();
    const sizes = await request.sizes().catch(() => ({ responseBodySize: -1 }));
    const status = response ? response.status() : 'none';
    const host = new URL(request.url()).host;
    if (host !== new URL(job.url).host && (REFUSED_STATUSES.has(status) || host.includes('challenges.cloudflare.com'))) {
      refusedEmbeds.add(`${host} ${status}`);
    }
    logRequest(request.url(), status, sizes.responseBodySize);
  });
  page.on('requestfailed', (request) => logRequest(request.url(), `failed:${request.failure()?.errorText}`, 0));
  const result = { url: job.url, out: job.out, fetched_at: utcNow() };
  result.refused_embeds = refusedEmbeds;
  try {
    const response = await page.goto(job.url, { waitUntil: 'load', timeout: LOAD_TIMEOUT_MS });
    result.status = response ? response.status() : null;
    result.final_url = page.url();
    if (BLOCK_STATUSES.has(result.status)) return { ...result, ok: false, blocked: true, error: `HTTP ${result.status}` };
    if (result.status !== 200) return { ...result, ok: false, error: `HTTP ${result.status}` };
    if (BOT_CHECK.test(await page.title()) || BOT_CHECK.test((await page.content()).slice(0, 20000))) {
      return { ...result, ok: false, blocked: true, error: 'bot check page' };
    }
    await page.evaluate(() => {
      document.querySelectorAll('img[loading="lazy"]').forEach((img) => { img.loading = 'eager'; });
      document.querySelectorAll('details').forEach((details) => { details.open = true; });
    });
    await page.addStyleTag({ content: EXPAND_CSS });
    await page.waitForLoadState('networkidle', { timeout: IDLE_TIMEOUT_MS }).catch(() => {});
    await page.evaluate(() => document.fonts.ready);
    Object.assign(result, await pageFacts(page));
    const partial = path.join(path.dirname(job.out), `.${path.basename(job.out)}.part`);
    fs.mkdirSync(path.dirname(job.out), { recursive: true });
    await page.pdf({
      path: partial,
      format: 'Letter',
      printBackground: true,
      displayHeaderFooter: true,
      margin: { top: '18mm', bottom: '18mm', left: '10mm', right: '10mm' },
      headerTemplate: `<div style="font-size:8px;width:100%;padding:0 10mm;font-family:sans-serif;">${escapeHtml(result.final_url)}</div>`,
      footerTemplate: `<div style="font-size:8px;width:100%;padding:0 10mm;font-family:sans-serif;display:flex;justify-content:space-between;"><span>printed ${printedDate} (UTC)</span><span><span class="pageNumber"></span>/<span class="totalPages"></span></span></div>`,
    });
    fs.renameSync(partial, job.out);
    result.ok = true;
    result.bytes = fs.statSync(job.out).size;
    return result;
  } catch (error) {
    return { ...result, ok: false, error: String(error).slice(0, 500) };
  } finally {
    await page.close();
  }
}

// Browser download (SharePoint links that only serve files to a browser). job.out has no extension: the
// file is saved byte-for-byte as <out>.<extension of the browser's suggested filename>.
async function downloadJob(context, job) {
  const page = await context.newPage();
  page.on('requestfinished', async (request) => {
    const response = await request.response();
    const sizes = await request.sizes().catch(() => ({ responseBodySize: -1 }));
    logRequest(request.url(), response ? response.status() : 'none', sizes.responseBodySize);
  });
  page.on('requestfailed', (request) => logRequest(request.url(), `failed:${request.failure()?.errorText}`, 0));
  const result = { url: job.url, out: job.out, fetched_at: utcNow(), refused_embeds: [] };
  try {
    const separator = job.url.includes('?') ? '&' : '?';
    const downloadEvent = page.waitForEvent('download', { timeout: LOAD_TIMEOUT_MS });
    const response = await page.goto(`${job.url}${separator}download=1`, { timeout: LOAD_TIMEOUT_MS }).catch(() => null);
    const contentType = response ? (response.headers()['content-type'] ?? '') : '';
    if (response && response.ok() && contentType && !contentType.startsWith('text/html')) {
      // The browser shows some files (images) inline instead of downloading them: keep the response body.
      downloadEvent.catch(() => {});
      result.final_url = response.url();
      result.content_type = contentType;
      result.suggested_filename = decodeURIComponent(path.basename(new URL(result.final_url).pathname));
      const target = `${job.out}${path.extname(result.suggested_filename).toLowerCase() || '.bin'}`;
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, await response.body());
      return { ...result, out: target, ok: true, bytes: fs.statSync(target).size, saved_from: 'inline response' };
    }
    const download = await downloadEvent;
    result.suggested_filename = download.suggestedFilename();
    result.final_url = download.url();
    const extension = path.extname(result.suggested_filename).toLowerCase() || '.bin';
    const target = `${job.out}${extension}`;
    fs.mkdirSync(path.dirname(target), { recursive: true });
    const partial = path.join(path.dirname(target), `.${path.basename(target)}.part`);
    await download.saveAs(partial);
    fs.renameSync(partial, target);
    logRequest(result.final_url, 'download', fs.statSync(target).size);
    return { ...result, out: target, ok: true, bytes: fs.statSync(target).size };
  } catch (error) {
    result.page_url = page.url();
    result.page_title = await page.title().catch(() => null);
    const login = /login\.microsoftonline|sign in/i.test(`${result.page_url} ${result.page_title}`);
    const botCheck = BOT_CHECK.test(`${result.page_title}`);
    return { ...result, ok: false, blocked: login || botCheck, error: String(error).slice(0, 300) };
  } finally {
    await page.close();
  }
}

const browser = await chromium.launch();
const USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, userAgent: USER_AGENT, acceptDownloads: true });
let lastStart = 0;
for (const job of jobs) {
  const wait = lastStart + PAGE_GAP_MS - Date.now();
  if (wait > 0) await sleep(wait);
  lastStart = Date.now();
  const result = job.mode === 'download' ? await downloadJob(context, job) : await printJob(context, job);
  result.refused_embeds = [...result.refused_embeds];
  fs.appendFileSync(resultsPath, JSON.stringify(result) + '\n');
  console.log(result.ok ? 'ok  ' : 'FAIL', result.status, result.bytes ?? '', job.out, result.error ?? '');
  if (result.blocked) {
    console.log('blocked: stopping');
    break;
  }
}
await browser.close();
