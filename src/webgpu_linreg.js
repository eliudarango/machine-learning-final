// =============================================================================
// webgpu_linreg.js : biblioteca de regresión lineal vectorizada en WebGPU
// =============================================================================
// No depende de ninguna biblioteca de aprendizaje automático. Solo usa la API
// WebGPU del navegador (navigator.gpu). Se encarga de:
//   - inicializar el dispositivo y compilar los shaders (init / compile),
//   - transferir los tensores CPU -> GPU con Storage Buffers y Uniform Buffers,
//   - controlar el bucle de entrenamiento,
//   - leer de vuelta theta y el MSE (GPU -> CPU).
// =============================================================================
import { makeShaderSource, UPDATE_WG } from './shaders.js';

const now = () => performance.now();
const ceilDiv = (a, b) => Math.floor((a + b - 1) / b);

export class WebGPULinReg {
  // wg: hilos por workgroup (potencia de 2); elems: filas por hilo en la reducción.
  constructor({ wg = 256, elems = 8, maxp = 1024 } = {}) {
    this.wg = wg; this.elems = elems; this.maxp = maxp;
    this.device = null; this.info = {};
    this.timings = { init_ms: NaN, compile_ms: NaN, warmup_ms: NaN };
  }

  get name() { return 'webgpu-wgsl'; }

  static supported() { return typeof navigator !== 'undefined' && !!navigator.gpu; }

  // ---------------------------------------------------------------- setup
  async init() {
    if (!WebGPULinReg.supported()) throw new Error('WebGPU no está disponible en este navegador');
    let t0 = now();
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No se encontró un adaptador WebGPU');
    // Se piden los límites máximos del adaptador para poder manejar matrices grandes.
    const requiredLimits = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    };
    this.device = await adapter.requestDevice({ requiredLimits });
    this.device.lost.then((i) => { if (i.reason !== 'destroyed') console.error('Dispositivo WebGPU perdido:', i.message); });
    this.limits = this.device.limits;
    const ai = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    this.info = { vendor: ai.vendor || '', architecture: ai.architecture || '',
                  device: ai.device || '', description: ai.description || '' };
    this.timings.init_ms = now() - t0;

    // --- compilación de shaders y creación de pipelines
    t0 = now();
    const dev = this.device;
    const module = dev.createShaderModule({ code: makeShaderSource({ wg: this.wg, elems: this.elems, maxp: this.maxp }) });
    const msgs = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (msgs.length) throw new Error('Error WGSL: ' + msgs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | '));

    const S = GPUShaderStage.COMPUTE;
    this.bgl = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: S, buffer: { type: 'uniform' } },
      { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: S, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: S, buffer: { type: 'storage' } },
      { binding: 4, visibility: S, buffer: { type: 'storage' } },
      { binding: 5, visibility: S, buffer: { type: 'storage' } },
      { binding: 6, visibility: S, buffer: { type: 'storage' } },
    ] });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    const mk = (entryPoint) => dev.createComputePipelineAsync({ layout, compute: { module, entryPoint } });
    [this.pRes, this.pGrad, this.pUpd, this.pLoss] = await Promise.all(
      ['residual', 'gradient', 'update', 'loss'].map(mk));
    this.timings.compile_ms = now() - t0;

    // --- calentamiento: una ejecución pequeña para inicializar el driver
    t0 = now();
    const w = { n: 4096, p: 3, xt: new Float32Array(3 * 4096).fill(1), y: new Float32Array(4096) };
    await this.fit(w, { epochs: 2, alpha: 0.01 });
    this.timings.warmup_ms = now() - t0;
    return this;
  }

  // ------------------------------------------------------------ utilidades
  _upload(buf, data) {
    // Subida por bloques de 64 MiB (evita errores con arreglos muy grandes).
    const CH = 16 * 1024 * 1024; // elementos f32 por bloque
    for (let o = 0; o < data.length; o += CH) {
      this.device.queue.writeBuffer(buf, o * 4, data.subarray(o, Math.min(o + CH, data.length)));
    }
  }

  _encodeEpochs(enc, count) {
    const { n, p, chunks } = this.cur;
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bg);
    for (let e = 0; e < count; e++) {
      pass.setPipeline(this.pRes);  pass.dispatchWorkgroups(ceilDiv(n, this.wg));
      pass.setPipeline(this.pGrad); pass.dispatchWorkgroups(chunks, p);
      pass.setPipeline(this.pUpd);  pass.dispatchWorkgroups(ceilDiv(p, UPDATE_WG));
    }
    pass.end();
  }

  _allocate(data, alpha) {
    const dev = this.device;
    const { n, p } = data;
    if (p > this.maxp) throw new Error(`p=${p} excede maxp=${this.maxp}`);
    const bytesX = p * n * 4;
    if (bytesX > this.limits.maxStorageBufferBindingSize || bytesX > this.limits.maxBufferSize) {
      const e = new Error(`LIMIT: X ocupa ${(bytesX / 2 ** 20).toFixed(0)} MiB y excede el límite del dispositivo`);
      e.code = 'LIMIT'; throw e;
    }
    if (p * n >= 2 ** 32) throw new Error('LIMIT: p*n no cabe en u32');
    const chunks = ceilDiv(n, this.wg * this.elems);
    const U = GPUBufferUsage;
    const mk = (size, usage) => dev.createBuffer({ size: Math.max(16, size), usage });
    this.buf = {
      uni: mk(16, U.UNIFORM | U.COPY_DST),
      xt: mk(bytesX, U.STORAGE | U.COPY_DST),
      y: mk(n * 4, U.STORAGE | U.COPY_DST),
      theta: mk(p * 4, U.STORAGE | U.COPY_SRC | U.COPY_DST),
      r: mk(n * 4, U.STORAGE),
      partial: mk(p * chunks * 4, U.STORAGE),
      lossp: mk(chunks * 4, U.STORAGE | U.COPY_SRC),
      stTheta: mk(p * 4, U.MAP_READ | U.COPY_DST),
      stLoss: mk(chunks * 4, U.MAP_READ | U.COPY_DST),
    };
    const ab = new ArrayBuffer(16); const dv = new DataView(ab);
    dv.setUint32(0, n, true); dv.setUint32(4, p, true); dv.setUint32(8, chunks, true);
    dv.setFloat32(12, alpha / n, true);
    dev.queue.writeBuffer(this.buf.uni, 0, ab);
    this.bg = dev.createBindGroup({ layout: this.bgl, entries: [
      this.buf.uni, this.buf.xt, this.buf.y, this.buf.theta, this.buf.r, this.buf.partial, this.buf.lossp,
    ].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    this.cur = { n, p, chunks };
  }

  _free() {
    if (this.buf) for (const b of Object.values(this.buf)) b.destroy();
    this.buf = null; this.bg = null;
  }

  // Evalúa MSE y theta con los parámetros actuales (residuo + pérdida + lectura).
  async _evaluate() {
    const { n, p, chunks } = this.cur;
    const dev = this.device;
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bg);
    pass.setPipeline(this.pRes);  pass.dispatchWorkgroups(ceilDiv(n, this.wg));
    pass.setPipeline(this.pLoss); pass.dispatchWorkgroups(chunks);
    pass.end();
    enc.copyBufferToBuffer(this.buf.theta, 0, this.buf.stTheta, 0, p * 4);
    enc.copyBufferToBuffer(this.buf.lossp, 0, this.buf.stLoss, 0, chunks * 4);
    dev.queue.submit([enc.finish()]);
    await Promise.all([this.buf.stTheta.mapAsync(GPUMapMode.READ), this.buf.stLoss.mapAsync(GPUMapMode.READ)]);
    const theta = new Float32Array(this.buf.stTheta.getMappedRange().slice(0));
    const lp = new Float32Array(this.buf.stLoss.getMappedRange().slice(0));
    this.buf.stTheta.unmap(); this.buf.stLoss.unmap();
    let s = 0; for (let c = 0; c < chunks; c++) s += lp[c];   // suma final en doble precisión
    return { theta, mse: s / n };
  }

  // ------------------------------------------------------------------ fit
  // data = { n, p, xt (Float32Array p*n, feature-major, fila 0 = unos), y, sst }
  // Devuelve { theta, mse, r2, timings }. Todos los tiempos son de pared (ms) y se
  // sincronizan con queue.onSubmittedWorkDone().
  async fit(data, { epochs = 200, alpha = 0.1 } = {}) {
    const dev = this.device;
    const T = {};
    try {
      // ---- transferencia CPU -> GPU (reserva de buffers + escritura)
      let t0 = now();
      this._allocate(data, alpha);
      this._upload(this.buf.xt, data.xt);
      this._upload(this.buf.y, data.y);
      await dev.queue.onSubmittedWorkDone();
      T.h2d_ms = now() - t0;

      // ---- primera época (incluye puesta en marcha del pipeline para este tamaño)
      t0 = now();
      let enc = dev.createCommandEncoder();
      this._encodeEpochs(enc, 1);
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
      T.first_epoch_ms = now() - t0;

      // ---- épocas restantes (régimen estacionario), en lotes de 100 por envío
      t0 = now();
      let left = epochs - 1;
      while (left > 0) {
        const c = Math.min(100, left);
        enc = dev.createCommandEncoder();
        this._encodeEpochs(enc, c);
        dev.queue.submit([enc.finish()]);
        left -= c;
      }
      await dev.queue.onSubmittedWorkDone();
      T.rest_epochs_ms = now() - t0;
      T.per_epoch_ms = epochs > 1 ? T.rest_epochs_ms / (epochs - 1) : T.first_epoch_ms;
      T.train_total_ms = T.first_epoch_ms + T.rest_epochs_ms;

      // ---- evaluación final + transferencia GPU -> CPU
      t0 = now();
      const { theta, mse } = await this._evaluate();
      T.d2h_ms = now() - t0;
      T.total_ms = T.h2d_ms + T.train_total_ms + T.d2h_ms;

      const r2 = data.sst ? 1 - (mse * data.n) / data.sst : NaN;
      return { theta, mse, r2, timings: T };
    } finally {
      this._free();
    }
  }

  // Curva de convergencia: MSE cada `every` épocas (no se usa para medir tiempo).
  async convergence(data, { epochs = 200, alpha = 0.1, every = 1 } = {}) {
    const dev = this.device;
    const curve = [];
    try {
      this._allocate(data, alpha);
      this._upload(this.buf.xt, data.xt);
      this._upload(this.buf.y, data.y);
      await dev.queue.onSubmittedWorkDone();
      curve.push({ epoch: 0, mse: (await this._evaluate()).mse });
      for (let e = every; e <= epochs; e += every) {
        const enc = dev.createCommandEncoder();
        this._encodeEpochs(enc, every);
        dev.queue.submit([enc.finish()]);
        curve.push({ epoch: e, mse: (await this._evaluate()).mse });
      }
      return curve;
    } finally {
      this._free();
    }
  }

  destroy() { this._free(); if (this.device) this.device.destroy(); this.device = null; }
}
