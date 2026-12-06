// =============================================================================
// ui.js : interfaz mínima para ejecutar los experimentos
// =============================================================================
import { WebGPULinReg } from './webgpu_linreg.js';
import { TFJSEngine } from './tfjs_baseline.js';
import { verifyAgainstCPU } from './verify.js';
import { runBenchmark, runConvergence, toCSV, convergenceCSV, summarize } from './benchmark.js';
import { loadCSVDataset } from './real_data.js';

const $ = (id) => document.getElementById(id);
const logEl = $('log');
const log = (s) => { logEl.textContent += s + '\n'; logEl.scrollTop = logEl.scrollHeight; };
let rows = [], convRows = [], stop = false, hw = {};

const nums = (s) => s.split(',').map((x) => Number(x.trim())).filter((x) => x > 0);
const cfg = () => ({ ns: nums($('ns').value), ds: nums($('ds').value), epochs: +$('epochs').value, alpha: +$('alpha').value,
                     reps: +$('reps').value, seed: +$('seed').value, wg: +$('wg').value, elems: +$('elems').value });

async function sysInfo() {
  const ok = WebGPULinReg.supported();
  hw = { userAgent: navigator.userAgent, platform: navigator.platform, hardwareConcurrency: navigator.hardwareConcurrency,
         deviceMemoryGB: navigator.deviceMemory || null, webgpu: ok, date: new Date().toISOString() };
  if (ok) {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (a) {
      const i = a.info || (a.requestAdapterInfo ? await a.requestAdapterInfo() : {});
      hw.adapter = { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description };
      hw.limits = { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize,
                    maxComputeInvocationsPerWorkgroup: a.limits.maxComputeInvocationsPerWorkgroup,
                    maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize };
      hw.features = [...a.features];
    }
  }
  $('sys').innerHTML = ok
    ? `WebGPU disponible · GPU: <b>${hw.adapter?.vendor || '?'} ${hw.adapter?.architecture || ''} ${hw.adapter?.description || ''}</b> · núcleos lógicos CPU: ${hw.hardwareConcurrency} · ${hw.userAgent}`
    : '<span class="warn">WebGPU NO está disponible. Usa Chrome/Edge 113 o superior (en localhost o HTTPS).</span>';
}

async function makeEngines(withTF) {
  const { wg, elems } = cfg();
  const engines = [];
  if ($('e_wgsl').checked) { log('Inicializando WebGPU (WGSL)…'); const e = new WebGPULinReg({ wg, elems }); await e.init(); engines.push(e);
    log(`  init=${e.timings.init_ms.toFixed(1)} ms · compilación=${e.timings.compile_ms.toFixed(1)} ms · calentamiento=${e.timings.warmup_ms.toFixed(1)} ms`); }
  if (withTF) {
    for (const [id, be] of [['e_tfwgpu', 'webgpu'], ['e_tfgl', 'webgl']]) {
      if (!$(id).checked) continue;
      try { log(`Inicializando TensorFlow.js (${be})…`); const e = new TFJSEngine(be); await e.init(); engines.push(e);
        log(`  init=${e.timings.init_ms.toFixed(1)} ms · calentamiento=${e.timings.warmup_ms.toFixed(1)} ms · tfjs ${e.info.tfjs_version}`); }
      catch (err) { log(`  No se pudo iniciar TF.js (${be}): ${err.message}`); }
    }
  }
  return engines;
}

function busy(b) { for (const id of ['btnVerify', 'btnRun', 'btnReal', 'btnConv', 'btnAbl']) $(id).disabled = b; $('btnStop').disabled = !b; stop = false; }
function showSummary() {
  const s = summarize(rows);
  $('sum').innerHTML = '<table><tr><th>motor</th><th>dataset</th><th>n</th><th>d</th><th>ms/época</th><th>transfer ms</th><th>total ms</th><th>MSE</th><th>R²</th></tr>' +
    s.map((r) => `<tr><td>${r.engine}</td><td>${r.dataset}</td><td>${r.n}</td><td>${r.d}</td><td>${r.per_epoch_ms.toFixed(4)}</td><td>${r.h2d_ms.toFixed(2)}</td><td>${r.total_ms.toFixed(1)}</td><td>${r.mse.toExponential(5)}</td><td>${r.r2.toFixed(6)}</td></tr>`).join('') + '</table>';
  $('btnCsv').disabled = rows.length === 0;
}
function download(name, text, type = 'text/csv') {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
}

$('btnVerify').onclick = async () => { busy(true); try { const [e] = await makeEngines(false); const out = await verifyAgainstCPU(e, { log }); log(out.every((r) => r.ok) ? '✔ Todas las pruebas de corrección pasaron.' : '✖ Hay fallas.'); e.destroy(); } catch (err) { log('ERROR: ' + err.message); } busy(false); };

$('btnRun').onclick = async () => {
  busy(true); const c = cfg();
  try {
    const engines = await makeEngines(true);
    const configs = []; for (const d of c.ds) for (const n of c.ns) configs.push({ n, d });
    // Cada fila se guarda al terminar, así el CSV se puede descargar aunque algo se cuelgue.
    await runBenchmark({ engines, configs, reps: c.reps, epochs: c.epochs, alpha: c.alpha, seed: c.seed, onLog: log, shouldStop: () => stop,
      onRow: (row) => { rows.push(row); $('btnCsv').disabled = false; } });
    showSummary(); log('Benchmark terminado. Descarga el CSV.');
  } catch (err) { log('ERROR: ' + err.message); }
  busy(false);
};

$('btnReal').onclick = async () => {
  busy(true); const c = cfg();
  try {
    const engines = await makeEngines(true);
    const configs = [];
    for (const [file, name] of [['data/diabetes.csv', 'diabetes']]) {
      try { configs.push({ data: await loadCSVDataset(file, name) }); } catch (e) { log('  ' + e.message); }
    }
    const out = await runBenchmark({ engines, configs, reps: c.reps, epochs: Math.max(c.epochs, 2000), alpha: c.alpha, onLog: log, shouldStop: () => stop });
    rows.push(...out); showSummary(); log('Datasets reales terminados (2000 épocas).');
  } catch (err) { log('ERROR: ' + err.message); }
  busy(false);
};

$('btnConv').onclick = async () => {
  busy(true); const c = cfg();
  try {
    const engines = await makeEngines(true);
    convRows = await runConvergence({ engines, n: 100000, d: 10, epochs: c.epochs, alpha: c.alpha, seed: c.seed, onLog: log });
    $('btnConvCsv').disabled = false; log('Convergencia terminada.');
  } catch (err) { log('ERROR: ' + err.message); }
  busy(false);
};

// Ablación: efecto del tamaño de workgroup y de las filas por hilo (solo WGSL).
$('btnAbl').onclick = async () => {
  busy(true); const c = cfg();
  try {
    const { generateDataset } = await import('./prng.js');
    const data = generateDataset(1000000, 10, { seed: c.seed });
    for (const wg of [32, 64, 128, 256]) for (const elems of [2, 4, 8, 16]) {
      if (stop) break;
      const e = new WebGPULinReg({ wg, elems }); await e.init();
      const ts = []; for (let r = 0; r < c.reps; r++) ts.push((await e.fit(data, { epochs: c.epochs, alpha: c.alpha })).timings.per_epoch_ms);
      ts.sort((a, b) => a - b);
      const med = ts[ts.length >> 1];
      rows.push({ engine: `webgpu-wgsl-wg${wg}-e${elems}`, dataset: 'synthetic', n: data.n, d: data.d, rep: 0, epochs: c.epochs, alpha: c.alpha, per_epoch_ms: med, error: '' });
      log(`  wg=${wg} filas/hilo=${elems}: ${med.toFixed(4)} ms/época (mediana, n=1e6, d=10)`); e.destroy();
    }
    $('btnCsv').disabled = false;
  } catch (err) { log('ERROR: ' + err.message); }
  busy(false);
};

$('btnStop').onclick = () => { stop = true; log('Deteniendo…'); };
$('btnCsv').onclick = () => download('webgpu_results.csv', toCSV(rows));
$('btnConvCsv').onclick = () => download('webgpu_convergence.csv', convergenceCSV(convRows));
$('btnHw').onclick = () => download('hardware.json', JSON.stringify(hw, null, 2), 'application/json');

sysInfo();
window.__bench = { rows: () => rows, hw: () => hw };