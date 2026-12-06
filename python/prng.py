"""
prng.py : datos sintéticos idénticos a los de src/prng.js
=========================================================
Generador basado en contador (hash de 32 bits sobre el índice), implementado con
NumPy vectorizado. Produce exactamente el mismo conjunto de datos que la versión
de JavaScript, para que WebGPU, TensorFlow.js y TensorFlow/Python entrenen con los
mismos datos sin intercambiar archivos.

Modelo:  y = theta0 + sum_j theta_j x_j + sigma * eps,  x_j, theta_j, eps ~ N(0,1)
"""
import numpy as np

M32 = np.uint32(0xFFFFFFFF)


def hash32(x):
    """lowbias32 vectorizado. Entrada/salida: arreglo uint32 (la multiplicación se envuelve mod 2^32)."""
    x = np.asarray(x, dtype=np.uint32)
    x = x ^ (x >> np.uint32(16))
    x = x * np.uint32(0x7FEB352D)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x846CA68B)
    x = x ^ (x >> np.uint32(16))
    return x


def stream_key(seed, stream):
    v = (int(seed) * 0x01000193 + int(stream) * 0x85EBCA6B) & 0xFFFFFFFF
    return int(hash32(np.array([v], dtype=np.uint32))[0])


def _uniform(k, key):
    key = np.uint32(key)
    h = hash32(k.astype(np.uint32) + key)          # suma módulo 2^32
    h2 = hash32(h ^ key)
    return (h2.astype(np.float64) + 0.5) / 4294967296.0


def gauss(k, key):
    """Normal estándar (Box-Muller) para los índices k (arreglo entero)."""
    k = np.asarray(k, dtype=np.uint64)
    u1 = _uniform((2 * k) & 0xFFFFFFFF, key)
    u2 = _uniform((2 * k + 1) & 0xFFFFFFFF, key)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def generate_dataset(n, d, seed=42, sigma=0.5, intercept=1.5):
    """
    Devuelve (X1, y, info):
      X1: (n, d+1) float32, primera columna de unos (intercepto)
      y : (n,) float32
      info: dict con sst (float64), ybar y theta_true
    """
    p = d + 1
    key_x, key_t, key_e = stream_key(seed, 1), stream_key(seed, 2), stream_key(seed, 3)

    theta_true = np.empty(p, dtype=np.float64)
    theta_true[0] = intercept
    theta_true[1:] = gauss(np.arange(d), key_t)

    X1 = np.empty((n, p), dtype=np.float32)
    X1[:, 0] = 1.0
    yacc = np.full(n, intercept, dtype=np.float64)
    idx = np.arange(n, dtype=np.uint64) * np.uint64(d)
    for j in range(d):                              # mismo orden de suma que en JavaScript
        col = gauss(idx + np.uint64(j), key_x).astype(np.float32)
        X1[:, j + 1] = col
        yacc += theta_true[j + 1] * col.astype(np.float64)

    eps = gauss(np.arange(n), key_e)
    y = (yacc + sigma * eps).astype(np.float32)
    y64 = y.astype(np.float64)
    ybar = y64.mean()
    sst = float(((y64 - ybar) ** 2).sum())
    return X1, y, {"sst": sst, "ybar": float(ybar), "theta_true": theta_true}
