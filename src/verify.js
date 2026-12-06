// =============================================================================
// verify.js : prueba de corrección contra una referencia en doble precisión (CPU)
// =============================================================================
import { generateDataset } from './prng.js';

// Descenso de gradiente en float64 en la CPU, con la misma fórmula que la GPU.
export function cpuReferenceGD(data, { epochs, alpha }) {
  const { n, p, xt, y } = data;
  const theta = new Float64Array(p);
  const r = new Float64Array(n);
  const grad = new Float64Array(p);
  for (let e = 0; e < epochs; e++) {
    for (let i = 0; i < n; i++) r[i] = -y[i];
    for (let k = 0; k < p; k++) {
      const off = k * n, t = theta[k];
      for (let i = 0; i < n; i++) r[i] += t * xt[off + i];
    }
    for (let k = 0; k < p; k++) {
      const off = k * n; let s = 0;
      for (let i = 0; i < n; i++) s += xt[off + i] * r[i];
      grad[k] = s;
    }
    for (let k = 0; k < p; k++) theta[k] -= (alpha / n) * grad[k];
  }
  let sse = 0;
  for (let i = 0; i < n; i++) r[i] = -y[i];
  for (let k = 0; k < p; k++) { const off = k * n, t = theta[k]; for (let i = 0; i < n; i++) r[i] += t * xt[off + i]; }
  for (let i = 0; i < n; i++) sse += r[i] * r[i];
  return { theta, mse: sse / n };
}

// Casos pensados para ejercitar los bordes: n no múltiplo del tamaño de bloque,
// n menor que un workgroup, d = 1, n que cruza varios chunks, etc.
export const VERIFY_CASES = [
  { n: 7, d: 1 }, { n: 300, d: 2 }, { n: 2048, d: 3 }, { n: 2049, d: 5 },
  { n: 5000, d: 10 }, { n: 20000, d: 30 }, { n: 4099, d: 100 },
];

export async function verifyAgainstCPU(lib, { epochs = 100, alpha = 0.1, cases = VERIFY_CASES, log = () => {} } = {}) {
  const out = [];
  for (const c of cases) {
    const data = generateDataset(c.n, c.d);
    const gpu = await lib.fit(data, { epochs, alpha });
    const ref = cpuReferenceGD(data, { epochs, alpha });
    let maxAbs = 0;
    for (let k = 0; k < data.p; k++) maxAbs = Math.max(maxAbs, Math.abs(gpu.theta[k] - ref.theta[k]));
    const mseRel = Math.abs(gpu.mse - ref.mse) / ref.mse;
    const ok = mseRel < 1e-4 && maxAbs < 1e-3;
    const row = { n: c.n, d: c.d, mse_gpu: gpu.mse, mse_cpu64: ref.mse, mse_rel_diff: mseRel, theta_max_abs_diff: maxAbs, ok };
    out.push(row);
    log(`n=${c.n} d=${c.d}  MSE gpu=${gpu.mse.toExponential(6)} cpu64=${ref.mse.toExponential(6)}  ` +
        `dif.rel=${mseRel.toExponential(2)}  max|dtheta|=${maxAbs.toExponential(2)}  ${ok ? 'OK' : 'FALLA'}`);
  }
  return out;
}
