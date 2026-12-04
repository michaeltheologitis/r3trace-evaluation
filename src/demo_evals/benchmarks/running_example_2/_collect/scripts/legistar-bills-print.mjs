// Browser steps of the legistar-bills collector (see legistar-bills.py for the order).
//   versions: open each bill page, pick every version in its Version list, and save each version's Legislation Text link
//   print:    print each bill page to PDF, URL in the header, "printed <UTC date>" in the footer
// Run with: NODE_PATH=$(npm root -g) node legistar-bills-print.mjs versions|print
// Every browser request goes through one queue per host, at least GAP_MS apart, and is logged to requests.tsv.
import { createRequire } from "node:module";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const FULL = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const COLLECT = join(FULL, "_collect", "legistar-bills");
const PAGES_DIR = join(COLLECT, "pages");
const API_DIR = join(COLLECT, "api");
const REQUESTS_LOG = join(COLLECT, "requests.tsv");
const PRINTS = join(COLLECT, "prints.json");
const BILLS = ["CB 121240", "CB 121253", "CB 121116", "CB 121337", "CB 121320"];
const GAP_MS = 2000;
const LOAD_TIMEOUT_MS = 600000;
const IDLE_TIMEOUT_MS = 60000;
const BLOCK_STATUSES = new Set([403, 429]);
const MARGIN_MM = 10;
const MM_PER_INCH = 25.4;
const CSS_PX_PER_INCH = 96;
const LANDSCAPE_LETTER_WIDTH_INCHES = 11;
// Analytics and share widgets don't change what is printed, so the browser never sends these.
const SKIPPED_HOSTS = /(^|\.)(google-analytics\.com|googletagmanager\.com|addthis\.com|doubleclick\.net)$/;
const VERSION_SELECT = "#ctl00_ContentPlaceHolder1_lstVersion2";
const TEXT_LINK = "#ctl00_ContentPlaceHolder1_hypText";
const USER_AGENT =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";

const lastHit = new Map();
const queues = new Map();
let blocked = null;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const utcNow = () => new Date().toISOString().replace(/\.\d+Z$/, "Z");
const billKey = (bill) => bill.replace(" ", "-");
const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));
const writeJson = (path, data) => writeFileSync(path, JSON.stringify(data, null, 1) + "\n");
const sha256 = (buffer) => createHash("sha256").update(buffer).digest("hex");
const escapeHtml = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function logRequest(url, status, bytes) {
  if (!existsSync(REQUESTS_LOG)) appendFileSync(REQUESTS_LOG, "time_utc\turl\tstatus\tbytes\n");
  appendFileSync(REQUESTS_LOG, `${utcNow()}\t${url}\t${status}\t${bytes}\n`);
}

function loadLastHits() {
  if (!existsSync(REQUESTS_LOG)) return;
  for (const line of readFileSync(REQUESTS_LOG, "utf8").trim().split("\n").slice(1)) {
    const [stamp, url] = line.split("\t");
    lastHit.set(new URL(url).hostname, Date.parse(stamp) + 1000);
  }
}

async function politeRoute(route) {
  const url = route.request().url();
  if (!url.startsWith("http")) return route.continue();
  const host = new URL(url).hostname;
  if (blocked || SKIPPED_HOSTS.test(host)) return route.abort();
  const previous = queues.get(host) ?? Promise.resolve();
  let release;
  const mine = new Promise((resolve) => (release = resolve));
  queues.set(host, previous.then(() => mine));
  await previous;
  try {
    const wait = (lastHit.get(host) ?? 0) + GAP_MS - Date.now();
    if (wait > 0) await sleep(wait);
    let response;
    try {
      response = await route.fetch({ maxRedirects: 0, timeout: LOAD_TIMEOUT_MS });
    } catch (error) {
      lastHit.set(host, Date.now());
      logRequest(url, `ERR ${error.name}`, 0);
      return route.abort();
    }
    lastHit.set(host, Date.now());
    const body = await response.body();
    logRequest(url, response.status(), body.length);
    if (BLOCK_STATUSES.has(response.status())) blocked = `${url} returned ${response.status()}`;
    await route.fulfill({ response, body });
  } finally {
    release();
  }
}

async function openPage(browser) {
  const context = await browser.newContext({ userAgent: USER_AGENT });
  await context.route("**/*", politeRoute);
  return context.newPage();
}

async function settle(page) {
  await page.waitForLoadState("networkidle", { timeout: IDLE_TIMEOUT_MS }).catch(() => {});
  const text = (await page.content()).toLowerCase();
  if (text.includes("captcha") || text.includes("are you a robot")) blocked = `bot check on ${page.url()}`;
  if (blocked) throw new Error(`blocked: ${blocked}`);
}

async function goto(page, url) {
  const response = await page.goto(url, { waitUntil: "load", timeout: LOAD_TIMEOUT_MS });
  await settle(page);
  if (response.status() !== 200) throw new Error(`${url} returned ${response.status()}`);
}

function savedTextLink(bill, url) {
  const html = readFileSync(join(PAGES_DIR, `${billKey(bill)}.html`), "utf8");
  const href = html.match(/id="ctl00_ContentPlaceHolder1_hypText" href="([^"]+)"/)[1].replaceAll("&amp;", "&");
  return new URL(href, url).href;
}

async function readVersions(page, bill) {
  const key = billKey(bill);
  const url = readJson(join(PAGES_DIR, `${key}_url.json`)).url;
  const apiVersions = readJson(join(API_DIR, `${key}_versions.json`));
  if (apiVersions.length === 1) {
    // One version: the page has no Version list, and its saved HTML already holds the Legislation Text link.
    const versions = [{ version: apiVersions[0].Value, legislation_text: savedTextLink(bill, url), shown_by_default: true }];
    writeJson(join(PAGES_DIR, `${key}_version-links.json`), { page_url: url, read_at: utcNow(), versions });
    console.log(bill, `v${versions[0].version} ${versions[0].legislation_text}`);
    return;
  }
  await goto(page, url);
  const options = await page.$$eval(`${VERSION_SELECT} option`, (all) =>
    all.map((option) => ({ value: option.value, selected: option.selected })),
  );
  const textLink = () => page.$eval(TEXT_LINK, (link) => link.href);
  const current = options.find((option) => option.selected).value;
  const versions = [{ version: current, legislation_text: await textLink(), shown_by_default: true }];
  for (const { value } of options.filter((option) => !option.selected)) {
    await Promise.all([
      page.waitForNavigation({ waitUntil: "load", timeout: LOAD_TIMEOUT_MS }),
      page.selectOption(VERSION_SELECT, value),
    ]);
    await settle(page);
    const shown = await page.$eval(VERSION_SELECT, (select) => select.value);
    if (shown !== value) throw new Error(`${bill}: asked for version ${value}, page shows ${shown}`);
    versions.push({ version: value, legislation_text: await textLink(), shown_by_default: false });
  }
  versions.sort((a, b) => Number(a.version) - Number(b.version));
  writeJson(join(PAGES_DIR, `${key}_version-links.json`), { page_url: url, read_at: utcNow(), versions });
  console.log(bill, versions.map((v) => `v${v.version} ${v.legislation_text}`).join("\n  "));
}

function alreadyPrinted(prints, bill) {
  const entry = prints.find((print) => print.bill === bill);
  if (!entry || !existsSync(join(FULL, entry.file))) return false;
  const buffer = readFileSync(join(FULL, entry.file));
  return buffer.length === entry.bytes && sha256(buffer) === entry.sha256;
}

async function printPage(page, bill, prints) {
  const key = billKey(bill);
  const url = readJson(join(PAGES_DIR, `${key}_url.json`)).url;
  const matterId = readJson(join(API_DIR, `${key}_matters-filter.json`))[0].MatterId;
  await goto(page, url);
  const printedAt = utcNow();
  const date = printedAt.slice(0, 10);
  const file = `corpus/city-council/bills/${key}/${date}_legislation-detail-page.pdf`;
  mkdirSync(dirname(join(FULL, file)), { recursive: true });
  // Legistar's layout is wider than a page: scale it so the whole width, as laid out in the window, fits.
  const contentWidth = await page.evaluate(() => document.documentElement.scrollWidth);
  const printableWidth = (LANDSCAPE_LETTER_WIDTH_INCHES - (2 * MARGIN_MM) / MM_PER_INCH) * CSS_PX_PER_INCH;
  const scale = Math.min(1, printableWidth / contentWidth);
  const style = `font-size:8px;font-family:Arial,sans-serif;width:100%;margin:0 ${MARGIN_MM}mm;`;
  const buffer = await page.pdf({
    path: join(FULL, file),
    format: "Letter",
    landscape: true,
    scale,
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate: `<div style="${style}">${escapeHtml(url)}</div>`,
    footerTemplate: `<div style="${style}display:flex;justify-content:space-between;"><span>printed ${date} (UTC)</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`,
    margin: { top: "16mm", bottom: "16mm", left: `${MARGIN_MM}mm`, right: `${MARGIN_MM}mm` },
  });
  const entry = {
    file,
    title: `${bill}: Legistar legislation page (details, attachments, history)`,
    date,
    date_kind: "fetched",
    source_url: url,
    found_on: `https://seattle.legistar.com/gateway.aspx?M=L&ID=/matter.aspx?key=${matterId}`,
    kind: "bill page print",
    bill,
    bytes: buffer.length,
    sha256: sha256(buffer),
    fetched_at: printedAt,
  };
  writeJson(PRINTS, [...prints.filter((print) => print.bill !== bill), entry]);
  console.log(`printed ${file} (${buffer.length} bytes, content ${contentWidth}px wide, scale ${scale.toFixed(3)})`);
}

async function main() {
  const mode = process.argv[2];
  if (!["versions", "print"].includes(mode)) throw new Error("usage: legistar-bills-print.mjs versions|print");
  loadLastHits();
  const browser = await chromium.launch();
  try {
    const page = await openPage(browser);
    for (const bill of BILLS) {
      if (mode === "versions") {
        await readVersions(page, bill);
        continue;
      }
      const prints = existsSync(PRINTS) ? readJson(PRINTS) : [];
      if (!alreadyPrinted(prints, bill)) await printPage(page, bill, prints);
    }
  } finally {
    await browser.close();
  }
}

await main();
