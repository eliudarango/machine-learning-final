// =============================================================================
// benchmark.js : protocolo de experimentación
// =============================================================================
// Para cada configuración (n, d) se genera el conjunto de datos UNA vez y se
// entrena con cada motor `reps` veces con las mismas épocas y tasa de aprendizaje.
// Los motores se alternan para que no haya sesgos por calentamiento térmico.
// =============================================================================
import { generateDataset } from './prng.js';

export const CSV_COLUMNS = [
  'engine', 'dataset', 'n', 'd', 'rep', 'epochs', 'alpha',
  'init_ms', 'compile_ms', 'warmup_ms',
  'h2d_ms', 'first_epoch_ms', 'rest_epochs_ms', 'per_epoch_ms', 'train_total_ms', 'd2h_ms', 'total_ms',
  'mse', 'r2', 'error',
];

export function toCSV(rows) {
  const esc = (v) => (v === undefined || v === null || (typeof v === 'number' && !Number.isFinite(v))) ? '' : String(v).includes(',') ? `"${v}"` : String(v);
  return [CSV_COLUMNS.join(','), ...rows.map((r) => CSV_COLUMNS.map((c) => esc(r[c])).join(','))].join('\n');
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

async function runOne(engine, data, { epochs, alpha, rep }) {
  const base = {
    engine: engine.name, dataset: data.name, n: data.n, d: data.d, rep, epochs, alpha,
    init_ms: engine.timings.init_ms, compile_ms: engine.timings.compile_ms, warmup_ms: engine.timings.warmup_ms,
  };
  try {
    // Si un motor se queda colgado (p. ej. WebGL pierde el contexto), se registra el error y se sigue.
    const LIMITE_MS = 240000;
    let timer;
    const res = await Promise.race([
      engine.fit(data, { epochs, alpha }),
      new Promise((_, rej) => { timer = setTimeout(() => rej(new Error('Tiempo agotado (' + LIMITE_MS / 1000 + ' s): el motor no respondio')), LIMITE_MS); }),
    ]);
    clearTimeout(timer);
    return { ...base, ...res.timings, mse: res.mse, r2: res.r2, error: '' };
  } catch (e) {
    return { ...base, error: String(e.message || e).replace(/[\r\n,]+/g, ' ').slice(0, 160) };
  }
}

// engines: instancias ya inicializadas (init()). configs: [{n,d}] o datasets reales.
export async function runBenchmark({ engines, configs, reps = 5, epochs = 200, alpha = 0.1, seed = 42, onLog = () => {}, onRow = () => {}, shouldStop = () => false }) {
  const rows = [];
  for (const cfg of configs) {
    if (shouldStop()) break;
    let data = cfg.data;
    if (!data) {
      const t0 = performance.now();
      data = generateDataset(cfg.n, cfg.d, { seed });
      onLog(`Datos sintéticos n=${cfg.n} d=${cfg.d} generados en ${(performance.now() - t0).toFixed(0)} ms`);
    }
    for (let rep = 0; rep < reps && !shouldStop(); rep++) {
      for (const eng of engines) {
        const row = await runOne(eng, data, { epochs, alpha, rep });
        rows.push(row); onRow(row);
        onLog(row.error
          ? `  [${eng.name}] n=${data.n} d=${data.d} rep=${rep}: ERROR ${row.error}`
          : `  [${eng.name}] n=${data.n} d=${data.d} rep=${rep}: ${row.per_epoch_ms.toFixed(4)} ms/época, total ${row.total_ms.toFixed(1)} ms, MSE=${row.mse.toExponential(6)}`);
        await new Promise((r) => setTimeout(r, 0)); // cede el hilo para que la interfaz respire
      }
    }
    data = null;
  }
  return rows;
}

// Experimento de convergencia (MSE vs época) con los mismos datos en cada motor.
export async function runConvergence({ engines, n = 100000, d = 10, epochs = 200, alpha = 0.1, every = 1, seed = 42, onLog = () => {} }) {
  const data = generateDataset(n, d, { seed });
  const out = [];
  for (const eng of engines) {
    onLog(`Convergencia [${eng.name}] n=${n} d=${d}`);
    const curve = await eng.convergence(data, { epochs, alpha, every });
    for (const c of curve) out.push({ engine: eng.name, n, d, epoch: c.epoch, mse: c.mse });
  }
  return out;
}

export function convergenceCSV(rows) {
  return ['engine,n,d,epoch,mse', ...rows.map((r) => `${r.engine},${r.n},${r.d},${r.epoch},${r.mse}`)].join('\n');
}

// Resumen rápido (medianas) para mostrar en pantalla.
export function summarize(rows) {
  const key = (r) => `${r.engine}|${r.dataset}|${r.n}|${r.d}`;
  const groups = new Map();
  for (const r of rows) if (!r.error) { const k = key(r); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  return [...groups.values()].map((g) => ({
    engine: g[0].engine, dataset: g[0].dataset, n: g[0].n, d: g[0].d, reps: g.length,
    per_epoch_ms: median(g.map((r) => r.per_epoch_ms)),
    h2d_ms: median(g.map((r) => r.h2d_ms)),
    total_ms: median(g.map((r) => r.total_ms)),
    mse: median(g.map((r) => r.mse)), r2: median(g.map((r) => r.r2)),
  }));
}