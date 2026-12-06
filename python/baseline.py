"""
baseline.py : Baseline 2 = TensorFlow (CPU/GPU) y NumPy en Python, en la MISMA máquina
=====================================================================================
Ejecuta el mismo descenso de gradiente por lotes completos que la versión WebGPU:

        theta := theta - (alpha / n) * X^T (X theta - y)

con los mismos datos (python/prng.py reproduce src/prng.js), las mismas épocas y el
mismo alpha. Mide las mismas métricas que el navegador y escribe un CSV con las mismas
columnas (results/python_results.csv). Además calcula la solución exacta en float64
(ecuaciones normales) como referencia de precisión numérica.

Uso típico (cuadrícula completa):
    python python/baseline.py
Prueba rápida:
    python python/baseline.py --ns 1000,10000 --ds 2,10 --reps 2
Motores: numpy (float32 en CPU), tf-cpu, tf-gpu (si TensorFlow ve una GPU).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prng import generate_dataset  # noqa: E402

COLUMNS = ["engine", "dataset", "n", "d", "rep", "epochs", "alpha",
           "init_ms", "compile_ms", "warmup_ms",
           "h2d_ms", "first_epoch_ms", "rest_epochs_ms", "per_epoch_ms", "train_total_ms",
           "d2h_ms", "total_ms", "mse", "r2", "error"]

now = lambda: time.perf_counter() * 1000.0  # ms


# ----------------------------------------------------------------------------
# Referencia exacta en float64 (ecuaciones normales, acumuladas por bloques)
# ----------------------------------------------------------------------------
def closed_form(X1, y, sst):
    n, p = X1.shape
    xtx = np.zeros((p, p)); xty = np.zeros(p)
    B = 100_000
    for s in range(0, n, B):
        xb = X1[s:s + B].astype(np.float64); yb = y[s:s + B].astype(np.float64)
        xtx += xb.T @ xb; xty += xb.T @ yb
    theta = np.linalg.solve(xtx, xty)
    sse = 0.0
    for s in range(0, n, B):
        r = X1[s:s + B].astype(np.float64) @ theta - y[s:s + B].astype(np.float64)
        sse += float(r @ r)
    mse = sse / n
    return mse, 1.0 - sse / sst


# ----------------------------------------------------------------------------
# Motores
# ----------------------------------------------------------------------------
class NumpyEngine:
    name = "python-numpy-f32"

    def __init__(self):
        self.timings = {"init_ms": 0.0, "compile_ms": np.nan, "warmup_ms": 0.0}

    def fit(self, X1, y, sst, epochs, alpha):
        n, p = X1.shape
        T = {}
        t0 = now(); X = np.ascontiguousarray(X1); yy = y.copy(); theta = np.zeros(p, np.float32)
        T["h2d_ms"] = now() - t0                      # copia en memoria (no hay "GPU")
        scale = np.float32(alpha / n)

        def step(th):
            r = X @ th - yy
            return th - scale * (X.T @ r)

        t0 = now(); theta = step(theta); T["first_epoch_ms"] = now() - t0
        t0 = now()
        for _ in range(1, epochs):
            theta = step(theta)
        T["rest_epochs_ms"] = now() - t0
        T["per_epoch_ms"] = T["rest_epochs_ms"] / (epochs - 1) if epochs > 1 else T["first_epoch_ms"]
        T["train_total_ms"] = T["first_epoch_ms"] + T["rest_epochs_ms"]
        t0 = now(); r = X @ theta - yy; mse = float(np.mean(r * r)); T["d2h_ms"] = now() - t0
        T["total_ms"] = T["h2d_ms"] + T["train_total_ms"] + T["d2h_ms"]
        return mse, 1.0 - mse * n / sst, T


class TFEngine:
    def __init__(self, device):
        import tensorflow as tf
        self.tf = tf
        self.device = device                         # "cpu" o "gpu"
        self.name = f"python-tf-{device}"
        self.dev_str = "/CPU:0" if device == "cpu" else "/GPU:0"
        t0 = now()
        # TensorFlow inicializa dispositivos en la primera operación.
        with tf.device(self.dev_str):
            _ = tf.matmul(tf.ones((2, 2)), tf.ones((2, 2))).numpy()
        self.timings = {"init_ms": now() - t0, "compile_ms": np.nan, "warmup_ms": 0.0}

        @tf.function
        def step(X, y, theta, scale):
            r = tf.matmul(X, theta) - y
            return theta - scale * tf.matmul(X, r, transpose_a=True)
        self.step = step
        t0 = now()
        self.fit(np.ones((4096, 3), np.float32), np.zeros(4096, np.float32), 1.0, 2, 0.01)
        self.timings["warmup_ms"] = now() - t0

    def fit(self, X1, y, sst, epochs, alpha):
        tf = self.tf
        n, p = X1.shape
        T = {}
        with tf.device(self.dev_str):
            t0 = now()
            X = tf.constant(X1); yy = tf.constant(y.reshape(n, 1)); theta = tf.zeros((p, 1))
            _ = tf.reduce_sum(X[:1, :1]).numpy()      # fuerza la transferencia y espera
            T["h2d_ms"] = now() - t0
            scale = tf.constant(alpha / n, dtype=tf.float32)

            t0 = now(); theta = self.step(X, yy, theta, scale); _ = theta.numpy()
            T["first_epoch_ms"] = now() - t0
            t0 = now()
            for _ in range(1, epochs):
                theta = self.step(X, yy, theta, scale)
            _ = theta.numpy()
            T["rest_epochs_ms"] = now() - t0
            T["per_epoch_ms"] = T["rest_epochs_ms"] / (epochs - 1) if epochs > 1 else T["first_epoch_ms"]
            T["train_total_ms"] = T["first_epoch_ms"] + T["rest_epochs_ms"]
            t0 = now()
            mse = float(tf.reduce_mean(tf.square(tf.matmul(X, theta) - yy)).numpy())
            _ = theta.numpy()
            T["d2h_ms"] = now() - t0
        T["total_ms"] = T["h2d_ms"] + T["train_total_ms"] + T["d2h_ms"]
        return mse, 1.0 - mse * n / sst, T


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="1000,10000,100000,1000000")
    ap.add_argument("--ds", default="2,10,50,100")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--engines", default="numpy,tf-cpu,tf-gpu", help="numpy,tf-cpu,tf-gpu")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "python_results.csv"))
    a = ap.parse_args()
    ns = [int(x) for x in a.ns.split(",")]; ds = [int(x) for x in a.ds.split(",")]

    engines = []
    for e in a.engines.split(","):
        e = e.strip()
        try:
            if e == "numpy":
                engines.append(NumpyEngine())
            elif e in ("tf-cpu", "tf-gpu"):
                import tensorflow as tf
                if e == "tf-gpu" and not tf.config.list_physical_devices("GPU"):
                    print("  (tf-gpu omitido: TensorFlow no ve ninguna GPU)"); continue
                engines.append(TFEngine("cpu" if e == "tf-cpu" else "gpu"))
        except Exception as ex:                       # noqa: BLE001
            print(f"  No se pudo iniciar {e}: {ex}")
    print("Motores:", [e.name for e in engines])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    for d in ds:
        for n in ns:
            t0 = time.time()
            X1, y, info = generate_dataset(n, d, seed=a.seed)
            print(f"\nDatos n={n} d={d} generados en {time.time() - t0:.1f} s")
            mse_cf, r2_cf = closed_form(X1, y, info["sst"])
            rows.append(dict(engine="closed-form-f64", dataset="synthetic", n=n, d=d, rep=0, epochs=0, alpha=0,
                             mse=mse_cf, r2=r2_cf, error=""))
            print(f"  [closed-form-f64] MSE={mse_cf:.7e}  R2={r2_cf:.7f}")
            for rep in range(a.reps):
                for eng in engines:
                    base = dict(engine=eng.name, dataset="synthetic", n=n, d=d, rep=rep, epochs=a.epochs, alpha=a.alpha, **eng.timings)
                    try:
                        mse, r2, T = eng.fit(X1, y, info["sst"], a.epochs, a.alpha)
                        base.update(T, mse=mse, r2=r2, error="")
                        print(f"  [{eng.name}] rep={rep}: {T['per_epoch_ms']:.4f} ms/época, total {T['total_ms']:.1f} ms, MSE={mse:.7e}")
                    except Exception as ex:           # noqa: BLE001
                        base["error"] = str(ex).replace("\n", " ").replace(",", " ")[:160]
                        print(f"  [{eng.name}] rep={rep}: ERROR {base['error']}")
                    rows.append(base)
            del X1, y
            with open(a.out, "w", newline="") as f:    # se guarda tras cada configuración
                w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader()
                for r in rows:
                    w.writerow({k: ("" if (isinstance(r.get(k), float) and not np.isfinite(r.get(k))) else r.get(k, "")) for k in COLUMNS})
    print(f"\nListo. Resultados en {a.out}")


if __name__ == "__main__":
    main()
