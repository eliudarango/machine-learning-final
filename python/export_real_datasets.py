"""
export_real_datasets.py : exporta datasets reales de referencia a CSV para el navegador
=======================================================================================
 - Diabetes (scikit-learn, incluido en la biblioteca): 442 pacientes, 10 variables.
La última columna es la variable objetivo. Ejecuta:  python python/export_real_datasets.py
"""
import os
import numpy as np
from sklearn.datasets import load_diabetes

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT, exist_ok=True)


def save(name, bunch):
    X, y = bunch.data, bunch.target
    header = ",".join(list(bunch.feature_names) + ["target"])
    np.savetxt(os.path.join(OUT, name), np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%.10g")
    print(f"{name}: {X.shape[0]} filas x {X.shape[1]} variables")


# scaled=False: valores originales (el navegador estandariza las variables)
save("diabetes.csv", load_diabetes(scaled=False))
