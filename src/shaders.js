// =============================================================================
// shaders.js : Compute Shaders en WGSL para la regresión lineal vectorizada
// =============================================================================
// Descenso de gradiente por lotes completos (batch):
//
//        theta := theta - (alpha / n) * X^T (X theta - y)
//
// con X de tamaño n x p (p = d + 1, la primera columna es de unos = intercepto).
//
// Disposición de memoria: X se guarda "por características" (feature-major),
// es decir xt[k * n + i] = X[i][k]. Con esta disposición, hilos consecutivos
// (índices i consecutivos) leen direcciones consecutivas tanto en el kernel del
// residuo como en el del gradiente (accesos coalescidos).
//
// Cada época ejecuta tres kernels dentro de un mismo compute pass:
//   1) residual : r[i] = sum_k theta[k] * X[i][k] - y[i]     (un hilo por fila)
//   2) gradient : partial[j][c] = sum_{i en chunk c} X[i][j] * r[i]
//                 (un workgroup por (chunk c, característica j); reducción
//                  paralela en memoria compartida)
//   3) update   : theta[j] -= (alpha/n) * sum_c partial[j][c]  (un hilo por j)
// Un cuarto kernel (loss) calcula la suma parcial de r^2 para el MSE.
// =============================================================================

export const UPDATE_WG = 64; // tamaño de workgroup del kernel de actualización

export function makeShaderSource({ wg = 256, elems = 8, maxp = 1024 } = {}) {
  if ((wg & (wg - 1)) !== 0) throw new Error('wg debe ser potencia de 2');
  return /* wgsl */ `
struct Params {
  n: u32,             // número de filas (instancias)
  p: u32,             // número de parámetros = características + 1
  chunks: u32,        // número de bloques de filas = ceil(n / (WG * ELEMS))
  alpha_over_n: f32,  // tasa de aprendizaje / n
};

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> xt: array<f32>;                 // p * n
@group(0) @binding(2) var<storage, read> y: array<f32>;                  // n
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;        // p
@group(0) @binding(4) var<storage, read_write> r: array<f32>;            // n (residuos)
@group(0) @binding(5) var<storage, read_write> partial: array<f32>;      // p * chunks
@group(0) @binding(6) var<storage, read_write> lossp: array<f32>;        // chunks

const WG: u32 = ${wg}u;       // hilos por workgroup
const ELEMS: u32 = ${elems}u; // filas que procesa cada hilo en el kernel de reducción

var<workgroup> th: array<f32, ${maxp}>;   // copia de theta en memoria compartida
var<workgroup> sdata: array<f32, ${wg}>;  // área de trabajo de la reducción

// ---------------------------------------------------------------- 1) residuo
@compute @workgroup_size(${wg})
fn residual(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
  // El workgroup copia theta a memoria compartida una sola vez.
  for (var k: u32 = lid.x; k < prm.p; k += WG) {
    th[k] = theta[k];
  }
  workgroupBarrier();

  let i = gid.x;
  if (i < prm.n) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < prm.p; k++) {
      acc += th[k] * xt[k * prm.n + i];
    }
    r[i] = acc - y[i];
  }
}

// ----------------------------------------------- 2) gradiente (reducción)
@compute @workgroup_size(${wg})
fn gradient(@builtin(workgroup_id) wid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
  let j = wid.y;                       // característica
  let base = wid.x * WG * ELEMS;       // primera fila de este bloque
  let off = j * prm.n;

  var acc: f32 = 0.0;
  for (var e: u32 = 0u; e < ELEMS; e++) {
    let i = base + e * WG + lid.x;     // lecturas consecutivas entre hilos
    if (i < prm.n) {
      acc += xt[off + i] * r[i];
    }
  }
  sdata[lid.x] = acc;
  workgroupBarrier();

  // Reducción en árbol dentro del workgroup.
  for (var s: u32 = WG / 2u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      sdata[lid.x] += sdata[lid.x + s];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    partial[j * prm.chunks + wid.x] = sdata[0];
  }
}

// --------------------------------------------------------- 3) actualización
@compute @workgroup_size(${UPDATE_WG})
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= prm.p) { return; }
  var s: f32 = 0.0;
  for (var c: u32 = 0u; c < prm.chunks; c++) {
    s += partial[j * prm.chunks + c];
  }
  theta[j] = theta[j] - prm.alpha_over_n * s;
}

// ------------------------------------------------ 4) pérdida (suma de r^2)
@compute @workgroup_size(${wg})
fn loss(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let base = wid.x * WG * ELEMS;
  var acc: f32 = 0.0;
  for (var e: u32 = 0u; e < ELEMS; e++) {
    let i = base + e * WG + lid.x;
    if (i < prm.n) {
      let v = r[i];
      acc += v * v;
    }
  }
  sdata[lid.x] = acc;
  workgroupBarrier();
  for (var s: u32 = WG / 2u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      sdata[lid.x] += sdata[lid.x + s];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    lossp[wid.x] = sdata[0];
  }
}
`;
}
