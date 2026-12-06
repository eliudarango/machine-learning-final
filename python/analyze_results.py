"""
analyze_results.py : tablas, gráficas, aceleración y punto de quiebre (break-even)
===================================================================================
Lee los CSV de results/ (webgpu_results.csv descargado del navegador y
python_results.csv de baseline.py), toma la MEDIANA de las repeticiones y produce:

  - results/summary_*.csv        tablas por motor, n y d
  - results/speedup_*.csv        aceleración S = T_ref / T_webgpu
  - results/breakeven.csv        tamaño crítico n* a partir del cual WebGPU supera a cada referencia
  - results/numerical_precision.csv  MSE/R2 de cada motor frente a la solución exacta en float64
  - results/figures/*.png        gráficas para el artículo
  - results/tables.typ           tablas en formato Typst para pegar en el artículo

Uso:  python python/analyze_results.py [--results-dir results]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROPOSAL = "webgpu-wgsl"
NUM = ["init_ms", "compile_ms", "warmup_ms", "h2d_ms", "first_epoch_ms", "rest_epochs_ms", "per_epoch_ms",
       "train_total_ms", "d2h_ms", "total_ms", "mse", "r2"]
LABEL = {"webgpu-wgsl": "WebGPU (WGSL)", "tfjs-webgpu": "TF.js (WebGPU)", "tfjs-webgl": "TF.js (WebGL)",
         "python-tf-cpu": "TensorFlow CPU", "python-tf-gpu": "TensorFlow GPU", "python-numpy-f32": "NumPy f32 CPU",
         "closed-form-f64": "Exacta f64"}
COLORS = {"webgpu-wgsl": "#d62728", "tfjs-webgpu": "#1f77b4", "tfjs-webgl": "#17becf",
          "python-tf-cpu": "#2ca02c", "python-tf-gpu": "#9467bd", "python-numpy-f32": "#7f7f7f"}


def load(rdir):
    frames = []
    for f in sorted(glob.glob(os.path.join(rdir, "*_results.csv"))):
        df = pd.read_csv(f); df["source"] = os.path.basename(f); frames.append(df)
    if not frames:
        raise SystemExit(f"No hay archivos *_results.csv en {rdir}")
    df = pd.concat(frames, ignore_index=True)
    for c in NUM + ["n", "d", "rep", "epochs", "alpha"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    df["error"] = df["error"].fillna("")
    return df


def median_table(df):
    ok = df[(df["error"] == "")]
    g = ok.groupby(["engine", "dataset", "n", "d"], as_index=False)[[c for c in NUM if c in ok]].median()
    g["reps"] = ok.groupby(["engine", "dataset", "n", "d"]).size().values
    return g


def pivot(med, value, dataset="synthetic"):
    s = med[med["dataset"] == dataset]
    return s.pivot_table(index=["d", "n"], columns="engine", values=value)


def breakeven(ns, S):
    """Primer n en que S cruza 1 (interpolación lineal en log n y log S). Devuelve (valor, texto)."""
    ns = np.asarray(ns, float); S = np.asarray(S, float)
    m = np.isfinite(S) & (S > 0); ns, S = ns[m], S[m]
    if len(ns) == 0: return np.nan, "sin datos"
    if S[0] > 1: return float(ns[0]), f"<= {int(ns[0])}"
    for k in range(1, len(ns)):
        if S[k] > 1 >= S[k - 1]:
            x0, x1 = np.log10(ns[k - 1]), np.log10(ns[k]); y0, y1 = np.log(S[k - 1]), np.log(S[k])
            x = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
            return float(10 ** x), f"{10 ** x:,.0f}"
    return np.inf, f"> {int(ns[-1])}"


def savefig(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig); print("  figura:", path)


RENAME = {"ref": "Reference", "d": "d", "n": "n", "breakeven_n": "Break-even n", "max_speedup": "Max S",
          "max_rel_diff_mse_between_engines": "Max rel. MSE diff.", "max_abs_diff_r2_between_engines": "Max R2 diff."}


def esc(t):
    """Escapa caracteres especiales de Typst en texto plano."""
    return str(t).replace("\\", "\\\\").replace("_", "\\_").replace("#", "\\#").replace("*", "\\*").replace("$", "\\$").replace("<", "\\<").replace(">", "\\>").replace("@", "\\@")


def to_typst(df, caption, decimals=3, label=None):
    df = df.rename(columns=RENAME)
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v): return "–"
            return f"{v:.{decimals}g}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:.{decimals}f}"
        return esc(v)
    cells = ", ".join(f"[{fmt(v)}]" for row in df.itertuples(index=False) for v in row)
    head = ", ".join(f"[*{esc(c)}*]" for c in cols)
    return (f"#figure(\n  table(columns: {len(cols)}, align: center, stroke: 0.4pt,\n    {head},\n    {cells}\n  ),\n"
            f"  caption: [{caption}],\n) {('<' + label + '>') if label else ''}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    a = ap.parse_args()
    R = os.path.abspath(a.results_dir); FIG = os.path.join(R, "figures"); os.makedirs(FIG, exist_ok=True)

    df = load(R)
    errs = df[df["error"] != ""]
    if len(errs):
        print("Configuraciones con error (se excluyen del análisis):")
        print(errs.groupby(["engine", "n", "d"])["error"].first().to_string())
    ablation = df[df["engine"].str.startswith("webgpu-wgsl-wg")]
    df = df[~df["engine"].str.startswith("webgpu-wgsl-wg")]
    med = median_table(df)
    engines = [e for e in LABEL if e in med["engine"].unique() and e != "closed-form-f64"]
    refs = [e for e in engines if e != PROPOSAL]
    print("Motores:", engines)
    typ = []

    # ---------------------------------------------------- tablas de rendimiento
    for val, nm in [("per_epoch_ms", "per_epoch"), ("total_ms", "total"), ("h2d_ms", "transfer_h2d"),
                    ("first_epoch_ms", "first_epoch")]:
        pv = pivot(med, val)[engines].reset_index(); pv.to_csv(os.path.join(R, f"summary_{nm}.csv"), index=False)
    pe = pivot(med, "per_epoch_ms")[engines].reset_index()
    typ.append(to_typst(pe.rename(columns=LABEL), "Median time per epoch (ms) by number of instances $n$ and features $d$.", 3, "tab-epoch"))
    tt = pivot(med, "total_ms")[engines].reset_index()
    typ.append(to_typst(tt.rename(columns=LABEL), "Median end-to-end time (ms): transfer + training + read-back.", 3, "tab-total"))

    # ------------------------------------------------ aceleración y break-even
    be_rows, sp_rows = [], []
    for ref in refs:
        for base, col in [("per_epoch", "per_epoch_ms"), ("end_to_end", "total_ms")]:
            pv = pivot(med, col)
            if PROPOSAL not in pv or ref not in pv: continue
            S = (pv[ref] / pv[PROPOSAL]).dropna()
            for (d, n), s in S.items():
                sp_rows.append({"ref": ref, "basis": base, "d": d, "n": n, "speedup": s})
            for d in sorted(set(i[0] for i in S.index)):
                sub = S.xs(d, level="d").sort_index()
                val, txt = breakeven(sub.index.values, sub.values)
                be_rows.append({"ref": ref, "basis": base, "d": d, "breakeven_n": txt, "max_speedup": sub.max()})
    sp = pd.DataFrame(sp_rows); be = pd.DataFrame(be_rows)
    sp.to_csv(os.path.join(R, "speedup_all.csv"), index=False); be.to_csv(os.path.join(R, "breakeven.csv"), index=False)
    if len(be):
        print("\nPUNTO DE QUIEBRE (n* donde S = T_ref / T_webgpu supera 1):\n", be.to_string(index=False))
        bw = be.copy(); bw["ref"] = bw["ref"].map(LABEL)
        typ.append(to_typst(bw[bw.basis == "end_to_end"].drop(columns="basis"), "Break-even size $n^*$ (end-to-end time) and maximum speedup per reference.", 3, "tab-breakeven"))
        typ.append(to_typst(bw[bw.basis == "per_epoch"].drop(columns="basis"), "Break-even size $n^*$ (time per epoch, excluding transfer) and maximum speedup per reference.", 3, "tab-breakeven-epoch"))

    # ------------------------------------------------------------- figuras
    ds = sorted(med[med.dataset == "synthetic"]["d"].unique())
    for val, ylabel, fname in [("per_epoch_ms", "Time per epoch (ms)", "fig_per_epoch.png"),
                               ("total_ms", "End-to-end time (ms)", "fig_total.png"),
                               ("h2d_ms", "CPU→GPU transfer time (ms)", "fig_transfer.png")]:
        if not ds: break
        cols = min(2, len(ds)); rows = int(np.ceil(len(ds) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False)
        pv = pivot(med, val)
        for ax, d in zip(axs.ravel(), ds):
            for e in engines:
                if e in pv:
                    s = pv[e].xs(d, level="d").dropna().sort_index()
                    ax.plot(s.index, s.values, "o-", color=COLORS.get(e), label=LABEL[e], lw=1.6, ms=4)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"d = {int(d)}"); ax.set_xlabel("n (instances)"); ax.set_ylabel(ylabel); ax.grid(alpha=.3, which="both")
        axs.ravel()[0].legend(fontsize=7)
        savefig(fig, os.path.join(FIG, fname))

    if len(sp):
        for basis, fname, ttl in [("per_epoch", "fig_speedup_epoch.png", "Speedup per epoch"), ("end_to_end", "fig_speedup_total.png", "End-to-end speedup")]:
            s = sp[sp.basis == basis]
            if s.empty: continue
            cols = min(2, len(ds)); rows = int(np.ceil(len(ds) / cols))
            fig, axs = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False)
            for ax, d in zip(axs.ravel(), ds):
                for ref in refs:
                    t = s[(s.ref == ref) & (s.d == d)].sort_values("n")
                    if len(t): ax.plot(t.n, t.speedup, "o-", color=COLORS.get(ref), label=f"vs {LABEL[ref]}", lw=1.6, ms=4)
                ax.axhline(1, color="k", ls="--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_title(f"d = {int(d)}"); ax.set_xlabel("n (instances)"); ax.set_ylabel(f"S = T_ref / T_WebGPU"); ax.grid(alpha=.3, which="both")
            axs.ravel()[0].legend(fontsize=7); fig.suptitle(ttl)
            savefig(fig, os.path.join(FIG, fname))

    # --------------------------------------------------- precisión numérica
    ok = df[(df.error == "") & (df.dataset == "synthetic")]
    exact = ok[ok.engine == "closed-form-f64"].groupby(["n", "d"])[["mse", "r2"]].first()
    prec = []
    for (n, d), g in ok[ok.engine != "closed-form-f64"].groupby(["n", "d"]):
        m = g.groupby("engine")[["mse", "r2"]].median()
        row = {"n": int(n), "d": int(d)}
        for e in engines:
            if e in m.index: row[f"mse_{e}"] = m.loc[e, "mse"]
        ms = m["mse"].values
        row["max_rel_diff_mse_between_engines"] = float((ms.max() - ms.min()) / ms.min()) if len(ms) > 1 else np.nan
        row["max_abs_diff_r2_between_engines"] = float(m["r2"].max() - m["r2"].min()) if len(m) > 1 else np.nan
        if (n, d) in exact.index:
            row["mse_exact_f64"] = exact.loc[(n, d), "mse"]
            row["max_rel_gap_to_exact"] = float(np.max(np.abs(ms - exact.loc[(n, d), "mse"])) / exact.loc[(n, d), "mse"])
        prec.append(row)
    prec = pd.DataFrame(prec)
    if len(prec):
        prec.to_csv(os.path.join(R, "numerical_precision.csv"), index=False)
        print("\nPRECISIÓN NUMÉRICA (después de las épocas fijas):")
        print(prec[["n", "d", "max_rel_diff_mse_between_engines", "max_abs_diff_r2_between_engines"] +
                   (["max_rel_gap_to_exact"] if "max_rel_gap_to_exact" in prec else [])].to_string(index=False))
        small = prec[["n", "d", "max_rel_diff_mse_between_engines", "max_abs_diff_r2_between_engines"]].copy()
        typ.append(to_typst(small, "Numerical agreement between implementations after the fixed number of epochs.", 3, "tab-precision"))

    # ------------------------------------------------------ datasets reales
    real = med[med.dataset != "synthetic"]
    if len(real):
        rp = real.pivot_table(index=["dataset", "n", "d"], columns="engine", values="total_ms")[[e for e in engines if e in real.engine.unique()]].reset_index()
        rp.to_csv(os.path.join(R, "summary_real_datasets.csv"), index=False)
        rm = real.pivot_table(index=["dataset"], columns="engine", values="mse")
        rm.to_csv(os.path.join(R, "real_datasets_mse.csv"))
        typ.append(to_typst(rp.rename(columns=LABEL), "End-to-end time (ms) on real benchmark datasets (2000 epochs).", 3, "tab-real"))

    # ------------------------------------------------------------- ablación
    if len(ablation):
        ab = ablation.copy()
        ab["wg"] = ab.engine.str.extract(r"wg(\d+)").astype(int); ab["elems"] = ab.engine.str.extract(r"e(\d+)$").astype(int)
        piv = ab.pivot_table(index="wg", columns="elems", values="per_epoch_ms")
        piv.to_csv(os.path.join(R, "ablation_workgroup.csv"))
        fig, ax = plt.subplots(figsize=(4.8, 3.4)); im = ax.imshow(piv.values, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns); ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        ax.set_xlabel("rows per thread"); ax.set_ylabel("workgroup size")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, label="ms / epoch"); savefig(fig, os.path.join(FIG, "fig_ablation.png"))
        typ.append(to_typst(piv.reset_index().rename(columns={"wg": "WG size"}), "Ablation: time per epoch (ms), $n = 10^6$, $d = 10$.", 3, "tab-ablation"))

    # ---------------------------------------------------------- convergencia
    cf = os.path.join(R, "webgpu_convergence.csv")
    if os.path.exists(cf):
        cv = pd.read_csv(cf)
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for e, g in cv.groupby("engine"):
            ax.plot(g.epoch, g.mse, "-", color=COLORS.get(e), label=LABEL.get(e, e), lw=1.6)
        ex = exact.reset_index()
        hit = ex[(ex.n == cv.n.iloc[0]) & (ex.d == cv.d.iloc[0])]
        if len(hit): ax.axhline(hit.mse.iloc[0], color="k", ls="--", lw=1, label="Exact solution (f64)")
        ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
        savefig(fig, os.path.join(FIG, "fig_convergence.png"))

    with open(os.path.join(R, "tables.typ"), "w") as f:
        f.write("\n".join(typ))
    print("\nTablas Typst en", os.path.join(R, "tables.typ"))


if __name__ == "__main__":
    main()
