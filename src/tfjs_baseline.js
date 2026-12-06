// =============================================================================
// tfjs_baseline.js : Baseline 1 = TensorFlow.js (backend WebGPU o WebGL)
// =============================================================================
// Implementa EXACTAMENTE el mismo descenso de gradiente con operaciones de
// tensores de TensorFlow.js, usando la misma disposición de datos (p x n):
//     r     = theta (1 x p) · Xt (p x n) - y (1 x n)
//     grad  = r (1 x n) · Xt^T (n x p)
//     theta = theta - (alpha / n) * grad
// =============================================================================
const TFJS_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const TFJS_WEBGPU_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js';

const now = () => performance.now();

function loadScript(src) {
  return new Promise((resolve, reject) => {
    if ([...document.scripts].some((s) => s.src === src)) return resolve();
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error('No se pudo cargar ' + src));
    document.head.appendChild(s);
  });
}

export async function loadTF() {
  if (!window.tf) await loadScript(TFJS_URL);
  if (!window.tf.backend_webgpu_loaded) {
    await loadScript(TFJS_WEBGPU_URL);
    window.tf.backend_webgpu_loaded = true;
  }
  return window.tf;
}

export class TFJSEngine {
  constructor(backend = 'webgpu') { this.backend = backend; this.timings = {}; }
  get name() { return 'tfjs-' + this.backend; }

  async init() {
    const tf = await loadTF();
    this.tf = tf;
    let t0 = now();
    const ok = await tf.setBackend(this.backend);
    await tf.ready();
    if (!ok || tf.getBackend() !== this.backend) throw new Error(`Backend ${this.backend} no disponible`);
    this.timings.init_ms = now() - t0;
    this.timings.compile_ms = NaN; // TF.js compila sus programas bajo demanda (ver first_epoch_ms)
    t0 = now();
    await this.fit({ n: 4096, p: 3, xt: new Float32Array(3 * 4096).fill(1), y: new Float32Array(4096) }, { epochs: 2, alpha: 0.01 });
    this.timings.warmup_ms = now() - t0;
    this.info = { tfjs_version: tf.version.tfjs, backend: tf.getBackend() };
    return this;
  }

  async fit(data, { epochs = 200, alpha = 0.1 } = {}) {
    const tf = this.tf;
    const { n, p } = data;
    const T = {};
    let X, Y, th;
    try {
      // ---- transferencia: creación de tensores + primer uso (fuerza la subida a la GPU)
      let t0 = now();
      X = tf.tensor2d(data.xt, [p, n]);
      Y = tf.tensor2d(data.y, [1, n]);
      th = tf.zeros([1, p]);
      const probe = tf.matMul(th, X);
      await probe.data(); probe.dispose();
      T.h2d_ms = now() - t0;

      const scale = alpha / n;
      const step = (t) => tf.tidy(() => {
        const r = tf.matMul(t, X).sub(Y);                 // 1 x n
        const g = tf.matMul(r, X, false, true);           // 1 x p
        return t.sub(g.mul(scale));
      });

      // ---- primera época
      t0 = now();
      let nt = step(th); th.dispose(); th = nt;
      await th.data();
      T.first_epoch_ms = now() - t0;

      // ---- épocas restantes
      t0 = now();
      for (let e = 1; e < epochs; e++) { nt = step(th); th.dispose(); th = nt; }
      await th.data();
      T.rest_epochs_ms = now() - t0;
      T.per_epoch_ms = epochs > 1 ? T.rest_epochs_ms / (epochs - 1) : T.first_epoch_ms;
      T.train_total_ms = T.first_epoch_ms + T.rest_epochs_ms;

      // ---- evaluación final y lectura
      t0 = now();
      const mseT = tf.tidy(() => tf.matMul(th, X).sub(Y).square().mean());
      const [mseArr, thetaArr] = await Promise.all([mseT.data(), th.data()]);
      mseT.dispose();
      T.d2h_ms = now() - t0;
      T.total_ms = T.h2d_ms + T.train_total_ms + T.d2h_ms;

      const mse = mseArr[0];
      const r2 = data.sst ? 1 - (mse * n) / data.sst : NaN;
      return { theta: Float32Array.from(thetaArr), mse, r2, timings: T };
    } finally {
      if (X) X.dispose(); if (Y) Y.dispose(); if (th) th.dispose();
    }
  }

  async convergence(data, { epochs = 200, alpha = 0.1, every = 1 } = {}) {
    const tf = this.tf; const { n, p } = data; const curve = [];
    const X = tf.tensor2d(data.xt, [p, n]); const Y = tf.tensor2d(data.y, [1, n]);
    let th = tf.zeros([1, p]); const scale = alpha / n;
    const mseOf = async (t) => { const m = tf.tidy(() => tf.matMul(t, X).sub(Y).square().mean()); const v = (await m.data())[0]; m.dispose(); return v; };
    curve.push({ epoch: 0, mse: await mseOf(th) });
    for (let e = 1; e <= epochs; e++) {
      const nt = tf.tidy(() => { const r = tf.matMul(th, X).sub(Y); return th.sub(tf.matMul(r, X, false, true).mul(scale)); });
      th.dispose(); th = nt;
      if (e % every === 0) curve.push({ epoch: e, mse: await mseOf(th) });
    }
    X.dispose(); Y.dispose(); th.dispose();
    return curve;
  }

  destroy() {}
}
