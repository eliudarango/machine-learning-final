// Prueba de humo de la interfaz: ejecuta verificación, benchmark pequeño, datasets reales,
// convergencia y ablación solo con el motor WGSL (sin TensorFlow.js, que requiere internet).
//   node tests/ui_smoke.mjs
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

const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan',
  '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--disable-vulkan-surface'] });
const page = await browser.newPage({ acceptDownloads: true });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.goto(`http://localhost:${port}/index.html`);
await page.waitForFunction(() => document.getElementById('sys').textContent.includes('WebGPU'));

await page.evaluate(() => {
  document.getElementById('e_tfwgpu').checked = false; document.getElementById('e_tfgl').checked = false;
  document.getElementById('ns').value = '1000,10000'; document.getElementById('ds').value = '2,10';
  document.getElementById('epochs').value = '20'; document.getElementById('reps').value = '2';
});
const waitDone = async (txt) => page.waitForFunction((t) => document.getElementById('log').textContent.includes(t), txt, { timeout: 300000 });

await page.click('#btnVerify'); await waitDone('Todas las pruebas de corrección pasaron');
console.log('verificación: OK');
await page.click('#btnRun'); await waitDone('Benchmark terminado');
console.log('benchmark sintético: OK');
await page.click('#btnReal'); await waitDone('Datasets reales terminados');
console.log('datasets reales: OK');
await page.click('#btnConv'); await waitDone('Convergencia terminada');
console.log('convergencia: OK');

const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#btnCsv')]);
const csv = fs.readFileSync(await dl.path(), 'utf8');
console.log('\nPrimeras líneas del CSV:\n' + csv.split('\n').slice(0, 4).join('\n'));
console.log(`filas de datos: ${csv.trim().split('\n').length - 1}`);
const log = await page.evaluate(() => document.getElementById('log').textContent);
console.log('\nÚltimas líneas del registro:\n' + log.trim().split('\n').slice(-8).join('\n'));
console.log(errors.length ? 'ERRORES DE PÁGINA: ' + errors.join(' | ') : '\nSin errores de página.');
await browser.close(); server.close();
process.exit(errors.length ? 1 : 0);
