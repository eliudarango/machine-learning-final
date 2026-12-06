"""
hardware_info.py : documenta el entorno de hardware y software (sección 4 del artículo)
Uso:  python python/hardware_info.py   -> imprime y guarda results/hardware_python.json
"""
import json, os, platform, subprocess, sys

info = {"python": sys.version.split()[0], "os": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count_logical": os.cpu_count()}
try:
    import psutil
    info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    info["cpu_count_physical"] = psutil.cpu_count(logical=False)
except Exception:  # noqa: BLE001
    pass
for mod in ("numpy", "tensorflow", "torch", "pandas", "matplotlib"):
    try:
        info[mod] = __import__(mod).__version__
    except Exception:  # noqa: BLE001
        pass
try:
    import tensorflow as tf
    info["tf_gpus"] = [str(d) for d in tf.config.list_physical_devices("GPU")]
except Exception:  # noqa: BLE001
    pass
try:
    info["nvidia_smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:  # noqa: BLE001
    pass
print(json.dumps(info, indent=2, ensure_ascii=False))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "hardware_python.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(info, open(out, "w"), indent=2, ensure_ascii=False)
