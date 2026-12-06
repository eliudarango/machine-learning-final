// Prueba automática de corrección de los shaders en un Chromium sin interfaz.
//   npm i playwright && npx playwright install chromium
//   node tests/headless_check.mjs
// Con GPU real usa tu GPU; sin GPU usa SwiftShader (software), útil para comprobar
// la corrección numérica (NO para medir rendimiento).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.csv': 'text/csv', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  const f = path.join(root, decodeURIComponent(req.url.split('?')[0]).replace(/^\/$/, '/index.html'));
  if (!f.startsWith(root) || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': mime[path.extname(f)] || 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
}).listen(0);
const port = server.address().port;

const browser = await chromium.launch({
  headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader',
         '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--disable-vulkan-surface'],
});
const page = await browser.newPage();
page.on('console', (m) => { if (m.type() === 'error') console.log('[consola]', m.text()); });
await page.goto(`http://localhost:${port}/index.html`);
const result = await page.evaluate(async () => {
  const { WebGPULinReg } = await import('./src/webgpu_linreg.js');
  const { verifyAgainstCPU } = await import('./src/verify.js');
  const logs = [];
  const out = {};
  for (const cfg of [{ wg: 256, elems: 8 }, { wg: 64, elems: 4 }, { wg: 128, elems: 16 }]) {
    const lib = new WebGPULinReg(cfg);
    await lib.init();
    out[`wg${cfg.wg}_e${cfg.elems}`] = await verifyAgainstCPU(lib, { log: (s) => logs.push(`[wg=${cfg.wg} elems=${cfg.elems}] ${s}`) });
    lib.destroy();
  }
  return { logs, out };
});
console.log(result.logs.join('\n'));
const all = Object.values(result.out).flat();
const ok = all.every((r) => r.ok);
console.log(ok ? `\nTODAS LAS PRUEBAS PASARON (${all.length})` : '\nHAY FALLAS');
await browser.close(); server.close();
process.exit(ok ? 0 : 1);
