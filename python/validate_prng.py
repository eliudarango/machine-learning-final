"""
validate_prng.py : comprueba que Python y JavaScript generan los MISMOS datos.
Uso:  node tests/dump_dataset.mjs 1000 5 /tmp/js_ds.bin     (genera con JavaScript)
      python python/validate_prng.py 1000 5 /tmp/js_ds.bin   (compara con Python)
"""
import sys
import numpy as np
from prng import generate_dataset

n, d, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
p = d + 1
raw = np.fromfile(path, dtype=np.float32)
xt_js = raw[: p * n].reshape(p, n)          # feature-major
y_js = raw[p * n: p * n + n]

X1, y, info = generate_dataset(n, d)
xt_py = X1.T
mism_x = int((xt_js != xt_py).sum())
mism_y = int((y_js != y).sum())
print(f"n={n} d={d}")
print(f"  X: elementos distintos = {mism_x} de {p * n}; max |dif| = {np.abs(xt_js - xt_py).max():.3e}")
print(f"  y: elementos distintos = {mism_y} de {n};     max |dif| = {np.abs(y_js - y).max():.3e}")
