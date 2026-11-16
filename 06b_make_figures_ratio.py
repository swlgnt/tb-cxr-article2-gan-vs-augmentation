#!/usr/bin/env python
"""Langkah R10 (desain rasio): gambar untuk paper (<work_dir>/figures/, PNG 300 dpi + PDF).
Gaya & warna SAMA dengan 06_make_figures.py (src/plotting.py): klasik biru, GAN merah, pembanding loss abu-abu.

  figR1_gain_vs_ratio_<metrik>          GAMBAR UTAMA: gain terhadap baseline vs rasio (gabungan model),
                                        rata-rata ± CI 95% atas pasangan model × seed; garis nol = baseline
  figR1b_gain_vs_ratio_<metrik>_models  sama, panel per model
  figR2_baseline_vs_ratio               performa ABSOLUT baseline per rasio (bukti ceiling effect hilang)
  figR3_<metrik>_vs_dose_r<rasio>       grafik dosis artikel 1, per rasio (fungsi yang sama)

Contoh:  python 06b_make_figures_ratio.py --config config_ratio.yaml   (setelah 04b)
"""
import argparse

import numpy as np
import pandas as pd

from src import plotting as P
from src.ratio_utils import annotate, compute_gain, mean_ci, ratio_numeric, ratio_order
from src.utils import get_dirs, get_logger, load_config, loss_baselines

plt = P.plt
LABELS = {"macro_f1": "Macro F1", "tb_recall": "TB sensitivity", "tb_f1": "TB F1", "tb_auc": "TB AUC",
          "balanced_accuracy": "Balanced accuracy", "macro_auc": "Macro AUC", "tb_specificity": "TB specificity",
          "mcc": "MCC"}
# warna mengikuti entitas (metode), garis/penanda membedakan dosis -> identitas tidak hanya lewat warna
STYLE = {
    "weighted_ce":    dict(color="#555555", ls="--", marker="v", mfc="white", label="Weighted CE"),
    "focal":          dict(color="#555555", ls=":",  marker="^", mfc="white", label="Focal loss"),
    "classic_gap50":  dict(color="#1f77b4", ls="--", marker="s", mfc="white", label="Classical 50%"),
    "classic_gap100": dict(color="#1f77b4", ls="-",  marker="s", mfc=None,    label="Classical 100%"),
    "gan_gap50":      dict(color="#d62728", ls="--", marker="o", mfc="white", label="GAN 50%"),
    "gan_gap100":     dict(color="#d62728", ls="-",  marker="o", mfc=None,    label="GAN 100%"),
}


def xlabels(ratios, rnum):
    return [f"orig\n({rnum[r]:.0f}:1)" if r == "orig" else f"{r}:1" for r in ratios]


def gain_panel(ax, g, metric, strategies, ratios, rnum):
    x = {r: np.log2(rnum[r] / rnum["orig"]) for r in ratios}
    n = len(strategies)
    for j, s in enumerate(strategies):
        st = STYLE.get(s, dict(color="#333333", ls="-", marker="o", mfc=None, label=s))
        off = (j - (n - 1) / 2) * 0.045  # geser kecil agar CI tidak bertumpuk
        pts = [(x[r] + off, *mean_ci(g[(g["strategy"] == s) & (g["ratio"] == r)][f"gain_{metric}"])[:3]) for r in ratios]
        xs, mu, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(xs, mu, yerr=np.vstack([mu - lo, hi - mu]), color=st["color"], ls=st["ls"], marker=st["marker"],
                    mfc=st["mfc"] or st["color"], mec=st["color"], ms=5, lw=1.5, capsize=2, label=st["label"])
    ax.axhline(0, color="#999999", lw=0.9, zorder=0)
    ax.set_xticks([x[r] for r in ratios], xlabels(ratios, rnum))
    ax.set_xlabel("Imbalance ratio (majority : TB), log scale")
    ax.grid(axis="y", alpha=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    log = get_logger("figr", str(D["logs"] / "06b_figures_ratio.log"))
    F, A = D["figures"], cfg["analysis"]
    ref, design = A["reference_strategy"], cfg["imbalance"]["design"]
    rnum = ratio_numeric(D["splits"], design)
    runs = annotate(pd.read_csv(D["tables"] / "all_runs.csv"), cfg, rnum)
    runs = runs[runs["model"].isin(cfg["experiment"]["models"]) & runs["strategy"].isin(cfg["experiment"]["strategies"])]
    ratios = [r for r in ratio_order(runs["ratio"].unique()) if r in rnum]
    models = [m for m in cfg["experiment"]["models"] if m in set(runs["model"])]
    metrics = [m for m in A["key_metrics"] if m in runs]
    prim = A.get("primary_metrics", ["tb_recall", "macro_f1"])
    gain = compute_gain(runs, metrics, ref)
    strategies = [s for s in cfg["experiment"]["strategies"] if s != ref and s in set(gain["strategy"])]

    for m in metrics:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        gain_panel(ax, gain, m, strategies, ratios, rnum)
        ax.set_ylabel(f"Gain in {LABELS.get(m, m)}\nover baseline")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        P.save(fig, F / f"figR1_gain_vs_ratio_{m}")
        fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 3.3), sharey=True, squeeze=False)
        for k, mdl in enumerate(models):
            gain_panel(axes[0, k], gain[gain["model"] == mdl], m, strategies, ratios, rnum)
            axes[0, k].set_title(mdl)
        axes[0, 0].set_ylabel(f"Gain in {LABELS.get(m, m)}")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), bbox_to_anchor=(0.5, -0.04), frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        P.save(fig, F / f"figR1b_gain_vs_ratio_{m}_models")

    # baseline absolut per rasio: satu panel per metrik primer (skala sendiri, tanpa sumbu ganda)
    b = runs[runs["strategy"] == ref]
    fig, axes = plt.subplots(1, len(prim), figsize=(3.6 * len(prim), 3.1), squeeze=False)
    x = [np.log2(rnum[r] / rnum["orig"]) for r in ratios]
    for k, m in enumerate(prim):
        ax = axes[0, k]
        for j, mdl in enumerate(models):
            v = [mean_ci(b[(b["model"] == mdl) & (b["ratio"] == r)][m])[:3] for r in ratios]
            mu, lo, hi = map(np.array, zip(*v))
            ax.errorbar(np.array(x) + (j - 0.5) * 0.05, mu, yerr=np.vstack([mu - lo, hi - mu]), marker=P.MARKERS[j],
                        color=["#333333", "#888888"][j % 2], ms=5, lw=1.4, capsize=2, label=mdl)
        ax.set_xticks(x, xlabels(ratios, rnum))
        ax.set_title(f"Baseline {LABELS.get(m, m)}")
        ax.set_xlabel("Imbalance ratio (majority : TB), log scale")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    P.save(fig, F / "figR2_baseline_vs_ratio")

    lb = loss_baselines(cfg, list(runs["strategy"].unique()))
    for r in ratios:
        rd = runs[runs["ratio"] == r].copy()
        rd["dose"] = rd["dose_pct"] / 100
        lruns = rd[rd["strategy"].isin(lb)] if lb else None
        for m in prim:
            P.dose_response(rd, m, models, LABELS.get(m, m), F / f"figR3_{m}_vs_dose_r{r}", loss_runs=lruns)
    log.info(f"Gambar desain rasio tersimpan di {F} (figR1 = gambar utama).")


if __name__ == "__main__":
    main()
