# Regresión lineal vectorizada en WebGPU (WGSL) y evaluación frente a TensorFlow

Montiel Arango Sergio Eliud

Implementación del descenso de gradiente por lotes completos para regresión lineal,

```
theta := theta - (alpha / n) * X^T (X theta - y)
```

con *compute shaders* escritos en WGSL, ejecutados en el navegador a través de WebGPU, y un
protocolo de benchmark que lo compara contra **TensorFlow.js** (backends WebGPU y WebGL) y contra
**TensorFlow/NumPy en Python** en la misma máquina. La biblioteca de WebGPU **no usa ninguna
biblioteca de aprendizaje automático** (solo la API `navigator.gpu`).

## Estructura

```
index.html                  interfaz del benchmark (se abre desde un servidor local)
src/
  shaders.js                kernels WGSL: residual, gradient (reducción), update, loss
  webgpu_linreg.js          biblioteca: dispositivo, buffers, bucle de entrenamiento, tiempos
  tfjs_baseline.js          Baseline 1: TensorFlow.js (backend webgpu / webgl)
  benchmark.js              protocolo de experimentación, CSV, convergencia
  prng.js                   datos sintéticos reproducibles (hash de contador)
  real_data.js              carga de datasets reales (CSV) y estandarización
  verify.js                 prueba de corrección contra una referencia CPU en float64
  ui.js                     interfaz
python/
  prng.py                   mismo generador de datos que prng.js (verificado bit a bit)
  baseline.py               Baseline 2: TensorFlow CPU/GPU y NumPy + solución exacta en float64
  export_real_datasets.py   exporta Diabetes a data/*.csv
  hardware_info.py          documenta el hardware/software para el artículo
  analyze_results.py        medianas, aceleración, punto de quiebre, figuras y tablas Typst
  validate_prng.py          compara los datos de Python con los de JavaScript
tests/
  headless_check.mjs        corrección de los shaders en Chromium sin interfaz
  ui_smoke.mjs              prueba de humo de toda la interfaz
  dump_dataset.mjs          apoyo para validate_prng.py
data/                       datasets reales (CSV)
results/                    CSV de resultados, figuras y tablas
paper/                      artículo LNCS (Typst + PDF)
```

## Cómo reproducir los experimentos

**Requisitos.** Chrome o Edge 113 o superior con WebGPU (Windows, macOS, ChromeOS; en Linux puede
requerir `chrome://flags/#enable-unsafe-webgpu`). Python 3.10 o superior.

```bash
git clone <https://github.com/eliudarango/machine-learning-final.git>
pip install -r requirements.txt
```

**1. Documentar la máquina.**

```bash
python python/hardware_info.py          # guarda results/hardware_python.json
```

En el navegador, el botón *Descargar hardware.json* guarda la GPU, los límites de WebGPU y el
navegador.

**2. Datasets reales.**

```bash
python python/export_real_datasets.py   # crea data/diabetes.csv
```

**3. Experimentos en el navegador.**

```bash
python -m http.server 8000
```

Abre `http://localhost:8000` en Chrome/Edge (WebGPU exige `localhost` o HTTPS). Cierra otras
pestañas, conecta el equipo a la corriente y desactiva el ahorro de energía. Ejecuta en este orden:
*1. Verificar corrección*, *2. Benchmark sintético*, *3. Datasets reales*, *4. Convergencia* y
*5. Ablación de workgroup*. Descarga `webgpu_results.csv` y `webgpu_convergence.csv` y guárdalos en
`results/`. TensorFlow.js se carga desde un CDN, por lo que este paso necesita internet.

**4. Baseline de Python (en la MISMA máquina física).**

```bash
python python/baseline.py               # crea results/python_results.csv
```

Usa `--engines numpy,tf-cpu,tf-gpu`. Nota: TensorFlow nativo en Windows ya no usa GPU desde la
versión 2.11; para `tf-gpu` usa Linux o WSL2 con CUDA. Si ejecutas en otra máquina (por ejemplo
Google Colab), debe declararse como tal en el artículo, porque deja de ser una comparación en
igualdad de hardware.

**5. Análisis.**

```bash
python python/analyze_results.py        # tablas, aceleración, break-even, figuras, tables.typ
```

## Diseño del algoritmo

* **Disposición de memoria.** `X` se guarda por características (`xt[k*n + i] = X[i][k]`, con la
  columna de unos como `k = 0`). Hilos consecutivos leen direcciones consecutivas en los dos
  kernels grandes (accesos coalescidos).
* **Kernel `residual`.** Un hilo por fila calcula `r[i] = X[i,:]·theta - y[i]`. El workgroup copia
  `theta` a memoria compartida una sola vez.
* **Kernel `gradient`.** Un workgroup por pareja (bloque de filas, característica). Cada hilo
  acumula `elems` filas, y el workgroup hace una reducción en árbol en memoria compartida.
  Escribe una suma parcial por bloque.
* **Kernel `update`.** Un hilo por parámetro suma los parciales y actualiza `theta`.
* **Kernel `loss`.** Reducción de `r^2` para el MSE (solo se ejecuta al evaluar).
* **Buffers.** *Uniform buffer* con `(n, p, chunks, alpha/n)`; *storage buffers* para `X`, `y`,
  `theta`, residuos y sumas parciales. Los límites del dispositivo se piden al adaptador para
  poder manejar matrices grandes.

## Metodología y justicia de la comparación

* Los tres motores usan los **mismos datos** (verificado: 0 elementos distintos entre
  JavaScript y Python), las **mismas épocas**, el **mismo alpha**, inicialización `theta = 0` y
  precisión `fp32`.
* Se mide por separado: arranque del dispositivo (`init_ms`), compilación de shaders
  (`compile_ms`), calentamiento (`warmup_ms`), transferencia CPU→GPU (`h2d_ms`), primera época
  (`first_epoch_ms`, incluye la compilación bajo demanda de TF.js), régimen estacionario
  (`per_epoch_ms` = promedio de las épocas 2 a E), lectura GPU→CPU con evaluación final
  (`d2h_ms`) y el total de extremo a extremo (`total_ms` = h2d + entrenamiento + d2h).
* Todos los tiempos son de pared y se sincronizan con la GPU (`onSubmittedWorkDone`, `data()`,
  `.numpy()`). Se reportan **medianas** de varias repeticiones.
* **Punto de quiebre:** el menor `n` en que `S = T_ref / T_webgpu` supera 1, interpolado en escala
  logarítmica, calculado por separado con el tiempo por época y con el tiempo de extremo a extremo.
* **Precisión numérica:** MSE y R² después de épocas fijas, comparados entre motores y contra la
  solución exacta en `float64` (ecuaciones normales).

## Qué se verificó (y qué no)

* Los shaders se probaron en un Chromium con WebGPU por software (SwiftShader) contra una
  referencia en `float64` en 7 tamaños (incluidos `n` que no es múltiplo del bloque) y 3
  combinaciones de workgroup: diferencia relativa del MSE menor a `1.4e-7`.
* `src/prng.js` y `python/prng.py` producen datos idénticos en `n × d` = 1 000×5, 50 000×20 y 200 000×100.
* La prueba de humo de la interfaz (`tests/ui_smoke.mjs`) pasa con el motor WGSL.
* **No** se midió rendimiento en una GPU real, y el baseline de TensorFlow.js y el de TensorFlow en
  Python se escribieron pero no se ejecutaron en el entorno de desarrollo (sin internet ni
  TensorFlow). Todos los tiempos del artículo deben provenir de tu máquina.

## Limitaciones conocidas

* `X` debe caber en un solo *storage buffer*; el tamaño máximo depende del dispositivo
  (`maxStorageBufferBindingSize`). Las configuraciones que no caben se registran como error.
* El número de parámetros está limitado a `maxp = 1024`.
* En el navegador, el temporizador tiene una resolución limitada; por eso el tiempo por época se
  obtiene promediando muchas épocas.
