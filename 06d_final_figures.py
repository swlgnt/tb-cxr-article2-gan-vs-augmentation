#!/usr/bin/env python
"""Gambar final naskah artikel 2: Gambar 2 dan Gambar 5 versi rapi untuk jurnal.

File BARU; kode lain tidak diubah. Angka dan cara hitung SAMA dengan gambar asal:
  Gambar 2 = figE2_baseline_internal_vs_external (07b_external_ratio.py, bagian 7)
  Gambar 5 = figD1_intensity (08b_domain_shift.py, bagian A; ciri dari 08_leakage_diagnostics.py)

Yang dirapikan:
  1. Gambar 2: batas CI 95% dipotong ke rentang [0, 1] (metrik tidak bisa > 1); panel diberi huruf (a)–(d)
     dan label sumbu x.
  2. Gambar 5: legenda "RSUD Haji" diganti "Hospital" (nama RS tidak tampil di gambar; aman untuk review buta);
     ketiga panel diberi judul dan huruf (a)–(c).

Contoh (Anaconda Prompt, folder proyek; setelah 07b dan 08b pernah dijalankan):
  python 06d_final_figures.py --config config_ratio.yaml --csv data/RSUD_Haji/data.csv
  python 06d_final_figures.py --config config_ratio.yaml --only fig2      (cepat, tanpa membaca citra)
Gambar 5 membaca ulang semua citra (tanpa GPU, ±5–15 menit), seperti 08b.
Keluaran: <work_dir>/figures/fig2_baseline_internal_vs_external.png/.pdf dan fig5_intensity.png/.pdf
"""
import argparse
import importlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src import plotting as P
from src.ratio_utils import annotate, mean_ci, ratio_numeric, ratio_order
from src.utils import get_dirs, get_logger, load_config

F06 = importlib.import_module("06b_make_figures_ratio")   # xlabels, LABELS (tidak diubah)
XLAB = "Imbalance ratio (majority : TB), log scale"
SHORT = {"Normal": "Normal", "Abnormal_nonTB": "Non-TB", "Abnormal_TB": "TB"}


def fig2(cfg, D, name):
    """Baseline internal vs eksternal per rasio: rata-rata dan CI 95% (t) atas 10 model, CI dipotong ke [0, 1]."""
    ref, design = cfg["analysis"]["reference_strategy"], cfg["imbalance"]["design"]
    rnum = ratio_numeric(D["splits"], design)
    per = pd.read_csv(D["external"] / name / "ext_per_run.csv")
    per["ratio"] = per["ratio"].astype(str)
    main_ext = per[(per["subset"] == "all") & (per["rule"] == "default")]
    internal = annotate(pd.read_csv(D["tables"] / "all_runs.csv"), cfg, rnum)
    internal = internal[internal["run_id"].isin(per["run_id"])]
    ratios = [r for r in ratio_order(main_ext["ratio"].unique()) if r in rnum]
    x = {r: np.log2(rnum[r] / rnum["orig"]) for r in ratios}
    bi = internal[internal["strategy"] == ref]
    be = main_ext[main_ext["strategy"] == ref]

    fig, axes = P.plt.subplots(1, 4, figsize=(13, 3.5), squeeze=False)
    clipped = []
    for ax, m, letter in zip(axes[0], ["tb_recall", "tb_specificity", "tb_auc", "macro_f1"], "abcd"):
        for g, st in ((bi, dict(color="#111111", ls="-", marker="o", label="Internal test (TBX11K)")),
                      (be, dict(color="#111111", ls="--", marker="s", mfc="white", label="External test (hospital)"))):
            v = [mean_ci(g[g["ratio"].astype(str) == r][m])[:3] for r in ratios]
            mu, lo, hi = map(np.array, zip(*v))
            if (hi > 1).any() or (lo < 0).any():
                clipped.append(f"{F06.LABELS.get(m, m)} ({st['label']})")
            lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
            ax.errorbar([x[r] for r in ratios], mu, yerr=np.vstack([mu - lo, hi - mu]), ms=5, lw=1.4, capsize=2, **st)
        ax.set_xticks([x[r] for r in ratios], F06.xlabels(ratios, rnum))
        ax.set_title(f"({letter}) {F06.LABELS.get(m, m)}", loc="left")
        ax.set_xlabel(XLAB, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = D["figures"] / "fig2_baseline_internal_vs_external"
    P.save(fig, path)
    print(f"Gambar 2: {path}.png / .pdf")
    if clipped:
        print("  CI dipotong ke [0, 1] pada: " + "; ".join(clipped))


def fig5(cfg, D, csv, name, subgroup_col, workers):
    """Profil intensitas per kelas, TBX11K vs RS: sama dengan figD1 (08b), label dan judul dirapikan."""
    S08b = importlib.import_module("08b_domain_shift")     # simple_stats (tidak diubah)
    E7 = importlib.import_module("07b_external_ratio")     # load_external (tidak diubah)
    from src.tbx11k import cache_resized, restore_cache
    log = get_logger("figfinal", str(D["logs"] / "06d_final_figures.log"))
    names = cfg["data"]["class_names"]
    restore_cache(cfg, D, log)
    tr, te = (pd.read_csv(D["splits"] / f) for f in ("train_full.csv", "test.csv"))
    pcol = "path_cached" if "path_cached" in tr else "path"
    ext = E7.load_external(Path(csv), names, subgroup_col)
    miss = ext[~ext["path"].map(lambda p: Path(p).exists())]
    if len(miss):
        raise SystemExit(f"{len(miss)} citra RS tidak ditemukan, contoh: {miss['path'].head(3).tolist()}")
    ecol = "path"
    if cfg["data"].get("cache_size") and cfg["train"].get("use_cache", True):
        ext = cache_resized(ext, D["external"] / name / "cache", cfg["data"]["cache_size"])
        ecol = "path_cached"
    print(f"Membaca ciri citra: TBX11K latih {len(tr)}, test {len(te)}; RS {len(ext)} ...")
    _, Str, _ = S08b.simple_stats(tr, pcol, workers)
    _, _, Hte = S08b.simple_stats(te, pcol, workers)
    _, Sex, Hex = S08b.simple_stats(ext, ecol, workers)

    fig, axes = P.plt.subplots(1, 3, figsize=(13, 3.7))
    cols = {"Normal": "#555555", "Abnormal_nonTB": "#1f77b4", "Abnormal_TB": "#d62728"}
    for src, d, ls in (("TBX11K", Str.assign(label=tr["label"].values), "-"),
                       ("Hospital", Sex.assign(label=ext["label"].values), "--")):
        for i, c in enumerate(names):
            for ax, col in ((axes[0], "mean"), (axes[1], "border_mean")):
                v = d.loc[d["label"] == i, col]
                h, e = np.histogram(v, bins=40, range=(0, 1), density=True)
                ax.plot((e[:-1] + e[1:]) / 2, h, color=cols[c], ls=ls, lw=1.4, label=f"{src}: {SHORT[c]}")
    centers = (np.arange(32) + 0.5) / 32
    for H, y, ls in ((Hte, te["label"].values, "-"), (Hex, ext["label"].values, "--")):
        for i, c in enumerate(names):
            axes[2].plot(centers, H[y == i].mean(0), color=cols[c], ls=ls, lw=1.4)
    for ax, title, xl, yl in (
            (axes[0], "(a) Mean image intensity", "Mean image intensity", "Density"),
            (axes[1], "(b) Intensity of the image border", "Mean intensity of outer 10% border", "Density"),
            (axes[2], "(c) Average pixel histogram", "Pixel intensity", "Mean histogram density")):
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = D["figures"] / "fig5_intensity"
    P.save(fig, path)
    print(f"Gambar 5: {path}.png / .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--csv", help="CSV data RS (sama dengan 07b/08b); wajib untuk Gambar 5")
    ap.add_argument("--name", default="rsud_haji")
    ap.add_argument("--subgroup-col", default="projection")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["all", "fig2", "fig5"], default="all")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    if args.only in ("all", "fig2"):
        fig2(cfg, D, args.name)
    if args.only in ("all", "fig5"):
        if not args.csv:
            raise SystemExit("Gambar 5 butuh --csv (contoh: --csv data/RSUD_Haji/data.csv)")
        fig5(cfg, D, args.csv, args.name, args.subgroup_col, args.workers)


if __name__ == "__main__":
    main()
