// =============================================================================
// prng.js : datos sintéticos reproducibles (idénticos en JavaScript y en Python)
// =============================================================================
// Se usa un generador "basado en contador": el valor k-ésimo de cada flujo se
// obtiene aplicando un hash de 32 bits al índice k. Así cualquier elemento de la
// matriz X se puede calcular de forma independiente (sin estado), y la misma
// fórmula se implementa en python/prng.py. De esta forma las tres plataformas
// (WebGPU, TensorFlow.js y TensorFlow/Python) entrenan con exactamente los mismos
// datos sin tener que mover archivos de cientos de megabytes.
//
// Modelo verdadero:  y = theta0 + sum_j theta_j * x_j + sigma * epsilon
//   x_j ~ N(0,1), theta0 = 1.5, theta_j ~ N(0,1), epsilon ~ N(0,1), sigma = 0.5
// =============================================================================

// Hash de 32 bits (lowbias32, Chris Wellons). Entrada y salida: uint32.
export function hash32(x) {
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x;
}

// Clave de cada flujo (X, theta, ruido) a partir de la semilla.
export function streamKey(seed, stream) {
  const v = (Math.imul(seed >>> 0, 0x01000193) + Math.imul(stream >>> 0, 0x85ebca6b)) >>> 0;
  return hash32(v);
}

// Uniforme en (0,1) para el índice k del flujo con clave `key`.
function uniform(k, key) {
  const h = hash32(((k >>> 0) + key) >>> 0);
  const h2 = hash32((h ^ key) >>> 0);
  return (h2 + 0.5) / 4294967296;
}

// Normal estándar (Box-Muller) para el índice k.
export function gauss(k, key) {
  const u1 = uniform((2 * k) >>> 0, key);
  const u2 = uniform((2 * k + 1) >>> 0, key);
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// -----------------------------------------------------------------------------
// Genera un conjunto de datos de n filas y d características.
// Devuelve X en formato "por características" (feature-major): xt tiene p = d + 1
// filas de longitud n; la fila 0 es la columna de unos (intercepto). Este diseño
// permite lecturas coalescidas tanto en el kernel del residuo como en el del
// gradiente (ver shaders.js).
// -----------------------------------------------------------------------------
export function generateDataset(n, d, { seed = 42, sigma = 0.5, intercept = 1.5 } = {}) {
  const p = d + 1;
  const keyX = streamKey(seed, 1);
  const keyT = streamKey(seed, 2);
  const keyE = streamKey(seed, 3);

  const thetaTrue = new Float64Array(p);
  thetaTrue[0] = intercept;
  for (let j = 0; j < d; j++) thetaTrue[j + 1] = gauss(j, keyT);

  const xt = new Float32Array(p * n);
  xt.fill(1, 0, n);                       // columna de unos
  const yacc = new Float64Array(n).fill(intercept);

  for (let j = 0; j < d; j++) {
    const off = (j + 1) * n;
    const tj = thetaTrue[j + 1];
    for (let i = 0; i < n; i++) {
      const v = Math.fround(gauss(i * d + j, keyX));
      xt[off + i] = v;
      yacc[i] += tj * v;
    }
  }

  const y = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = Math.fround(yacc[i] + sigma * gauss(i, keyE));
    y[i] = v;
    sum += v;
  }
  const ybar = sum / n;
  let sst = 0;
  for (let i = 0; i < n; i++) { const t = y[i] - ybar; sst += t * t; }

  return { name: 'synthetic', n, d, p, xt, y, ybar, sst, thetaTrue };
}
