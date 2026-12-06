// =============================================================================
// real_data.js : carga de conjuntos de datos reales (CSV) para el benchmark
// =============================================================================
// Formato: primera fila = encabezados; la ÚLTIMA columna es la variable objetivo.
// Las características se estandarizan (media 0, desviación 1) para que el descenso
// de gradiente converja con la misma tasa de aprendizaje que en los datos sintéticos.
// =============================================================================
export async function loadCSVDataset(url, name) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`No se pudo leer ${url} (${resp.status}). ¿Ejecutaste python/export_real_datasets.py?`);
  const lines = (await resp.text()).trim().split(/\r?\n/);
  const header = lines.shift().split(',');
  const n = lines.length, d = header.length - 1, p = d + 1;
  const raw = lines.map((l) => l.split(',').map(Number));

  const xt = new Float32Array(p * n);
  xt.fill(1, 0, n);
  for (let j = 0; j < d; j++) {
    let mean = 0; for (let i = 0; i < n; i++) mean += raw[i][j]; mean /= n;
    let v = 0; for (let i = 0; i < n; i++) { const t = raw[i][j] - mean; v += t * t; }
    const sd = Math.sqrt(v / n) || 1;
    for (let i = 0; i < n; i++) xt[(j + 1) * n + i] = Math.fround((raw[i][j] - mean) / sd);
  }
  const y = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) { y[i] = Math.fround(raw[i][d]); sum += y[i]; }
  const ybar = sum / n; let sst = 0;
  for (let i = 0; i < n; i++) { const t = y[i] - ybar; sst += t * t; }
  return { name, n, d, p, xt, y, ybar, sst, features: header.slice(0, d), target: header[d] };
}
