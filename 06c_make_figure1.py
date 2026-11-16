#!/usr/bin/env python
"""Gambar 1 naskah artikel 2: hasil internal (TBX11K test) dalam satu gambar tiga panel.

File BARU; kode lain tidak diubah. Angka, cara hitung, warna dan penanda SAMA dengan gambar asal:
  (a) Baseline TB sensitivity dan (b) Baseline Macro F1 = figR2_baseline_vs_ratio (06b_make_figures_ratio.py)
  (c) Gain in TB sensitivity over baseline          = figR1_gain_vs_ratio_tb_recall (06b, gain_panel)
Rata-rata dan CI 95% (t): panel (a)-(b) atas 5 seed per model; panel (c) atas 10 pasangan model x seed.
Yang dirapikan: huruf panel (a)-(c), nama model ResNet-50 / DenseNet-201, label sumbu x di setiap panel,
legenda strategi di kanan panel (c).

Contoh (Anaconda Prompt, folder proyek; setelah 04b pernah dijalankan; tanpa GPU, beberapa detik):
  python 06c_make_figure1.py --config config_ratio.yaml
Keluaran: <work_dir>/figures/fig1_internal.png (300 dpi) dan .pdf
"""
import argparse
import importlib

import numpy as np
import pandas as pd

from src import plotting as P
from src.ratio_utils import annotate, compute_gain, mean_ci, ratio_numeric, ratio_order
from src.utils import get_dirs, load_config

F06 = importlib.import_module("06b_make_figures_ratio")   # LABELS, xlabels, gain_panel (tidak diubah)
XLAB = "Imbalance ratio (majority : TB), log scale"
MODEL_NAMES = {"resnet50": "ResNet-50", "densenet201": "DenseNet-201"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    A = cfg["analysis"]
    ref, design = A["reference_strategy"], cfg["imbalance"]["design"]
    rnum = ratio_numeric(D["splits"], design)
    runs = annotate(pd.read_csv(D["tables"] / "all_runs.csv"), cfg, rnum)
    runs = runs[runs["model"].isin(cfg["experiment"]["models"]) & runs["strategy"].isin(cfg["experiment"]["strategies"])]
    ratios = [r for r in ratio_order(runs["ratio"].unique()) if r in rnum]
    models = [m for m in cfg["experiment"]["models"] if m in set(runs["model"])]
    x = [np.log2(rnum[r] / rnum["orig"]) for r in ratios]

    fig, axes = P.plt.subplots(1, 3, figsize=(11.5, 3.25), gridspec_kw={"width_ratios": [1, 1, 1]})

    # (a), (b): baseline absolut per model (sama dengan figR2)
    b = runs[runs["strategy"] == ref]
    for ax, m, letter in zip(axes[:2], ["tb_recall", "macro_f1"], "ab"):
        for j, mdl in enumerate(models):
            v = [mean_ci(b[(b["model"] == mdl) & (b["ratio"] == r)][m])[:3] for r in ratios]
            mu, lo, hi = map(np.array, zip(*v))
            ax.errorbar(np.array(x) + (j - 0.5) * 0.05, mu, yerr=np.vstack([mu - lo, hi - mu]), marker=P.MARKERS[j],
                        color=["#333333", "#888888"][j % 2], ms=5, lw=1.4, capsize=2,
                        label=MODEL_NAMES.get(mdl, mdl))
        ax.set_xticks(x, F06.xlabels(ratios, rnum))
        ax.set_title(f"({letter}) Baseline {F06.LABELS.get(m, m)}", loc="left")
        ax.set_xlabel(XLAB)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)

    # (c): gain TB sensitivity terhadap baseline, gabungan model (sama dengan figR1_gain_vs_ratio_tb_recall)
    gain = compute_gain(runs, ["tb_recall"], ref)
    strategies = [s for s in cfg["experiment"]["strategies"] if s != ref and s in set(gain["strategy"])]
    F06.gain_panel(axes[2], gain, "tb_recall", strategies, ratios, rnum)
    axes[2].set_title(f"(c) Gain in {F06.LABELS['tb_recall']} over baseline", loc="left")
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)

    fig.tight_layout()
    path = D["figures"] / "fig1_internal"
    P.save(fig, path)
    print(f"Gambar 1: {path}.png / .pdf")


if __name__ == "__main__":
    main()
