#!/usr/bin/env python
"""Langkah R8 (desain rasio): rekap hasil. Menjalankan 04_aggregate_results.py (kode artikel 1, tidak
diubah) lalu MENAMBAH tabel khusus desain rasio.

Dari 04_aggregate_results.py (di <work_dir>/results/tables/):
  all_runs.csv, summary_wide.csv, table_<metrik>.csv/.tex (kolom = rasio), per_class_summary.csv,
  efficiency.csv, ensemble_metrics.csv (+ file ensemble per kondisi), results.xlsx
  [!] table_dose_<metrik> dan table_loss_baselines_<metrik> dari 04 HANYA berisi rasio orig (04 dirancang
      untuk satu rasio). Untuk desain rasio pakai tabel per rasio di bawah.

Tambahan dari skrip ini:
  grid_status.csv                      kelengkapan run (rasio × strategi × model): seed selesai / diharapkan
  table_baseline_by_ratio.csv          performa baseline per rasio (bukti ceiling effect hilang)
  gain_long.csv                        Δ tiap run = metrik strategi − baseline (rasio, model, seed sama)
  table_gain_<metrik>.csv/.tex         Δ rata-rata [CI 95%] per strategi × rasio (gabungan model & per model)
  table_dose_<metrik>__r<rasio>.csv    tabel dosis (0/50/100%) per rasio
  table_loss_<metrik>__r<rasio>.csv    baseline vs weighted_ce/focal vs dosis 100% per rasio
  results_ratio.xlsx                   semua tabel tambahan dalam satu workbook

Contoh:  python 04b_aggregate_ratio.py --config config_ratio.yaml
"""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.ratio_utils import annotate, compute_gain, mean_ci, ratio_numeric, ratio_order
from src.utils import get_dirs, get_logger, load_config, loss_baselines

HERE = Path(__file__).resolve().parent
_v1 = importlib.import_module("04_aggregate_results")  # fungsi tabel artikel 1 (tidak diubah)


def ratio_labels(rnum: dict) -> dict:
    return {r: (f"orig ({v:.1f}:1)" if r == "orig" else f"{r}:1") for r, v in rnum.items()}


def grid_status(df, cfg, ratios) -> pd.DataFrame:
    ex = cfg["experiment"]
    rows = []
    for r in ratios:
        for s in ex["strategies"]:
            for m in ex["models"]:
                done = df[(df["ratio"] == r) & (df["strategy"] == s) & (df["model"] == m)]["seed"].nunique()
                rows.append({"ratio": r, "strategy": s, "model": m, "seeds_done": done, "seeds_expected": len(ex["seeds"])})
    g = pd.DataFrame(rows)
    g["complete"] = g["seeds_done"] >= g["seeds_expected"]
    return g


def fmt_ci(m, lo, hi, d=3):
    if not np.isfinite(m):
        return "—"
    s = f"{m:+.{d}f}"
    return s if not np.isfinite(lo) else f"{s} [{lo:+.{d}f}, {hi:+.{d}f}]"


def gain_table(g: pd.DataFrame, metric: str, cfg, ratios, rl) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    strats = [s for s in cfg["experiment"]["strategies"] if s in set(g["strategy"])]
    for model, gm in [("All models", g)] + list(g.groupby("model", sort=False)):
        for s in strats:
            for r in ratios:
                v = gm[(gm["strategy"] == s) & (gm["ratio"] == r)][f"gain_{metric}"]
                m, lo, hi, n = mean_ci(v)
                rows.append({"model": model, "strategy": s, "ratio": r, "mean_gain": m, "ci95_lo": lo, "ci95_hi": hi,
                             "n_pairs": n, "cell": fmt_ci(m, lo, hi)})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=["model", "strategy"], columns="ratio", values="cell", aggfunc="first", sort=False)
    wide = wide[[r for r in ratios if r in wide.columns]]
    wide.columns = [rl.get(c, c) for c in wide.columns]
    return long, wide


def gain_latex(wide: pd.DataFrame, metric: str) -> str:
    sub = wide.loc["All models"] if "All models" in wide.index.get_level_values(0) else wide
    lines = [r"\begin{table}[htbp]", r"\centering",
             rf"\caption{{Gain in test {metric.replace('_', ' ')} over the baseline (same ratio, model and seed): "
             r"mean [95\% CI] over model $\times$ seed pairs.}}", rf"\label{{tab:gain_{metric}}}",
             r"\begin{tabular}{l" + "c" * sub.shape[1] + "}", r"\toprule",
             "Strategy & " + " & ".join(sub.columns) + r" \\", r"\midrule"]
    for s, row in sub.iterrows():
        lines.append(s.replace("_", r"\_") + " & " + " & ".join(str(c).replace("—", "--") for c in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--skip-v1", action="store_true", help="lewati 04_aggregate_results.py (sudah dijalankan)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    log = get_logger("aggr", str(D["logs"] / "04b_aggregate_ratio.log"))
    T = D["tables"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]

    if not args.skip_v1:
        log.info("Menjalankan 04_aggregate_results.py (kode artikel 1) ...")
        r = subprocess.run([sys.executable, str(HERE / "04_aggregate_results.py"), "--config", str(Path(args.config).resolve()),
                            "--digits", str(args.digits)], cwd=str(HERE))
        if r.returncode != 0:
            raise SystemExit("04_aggregate_results.py gagal (lihat pesan di atas).")

    rnum = ratio_numeric(D["splits"], design)
    rl = ratio_labels(rnum)
    df = annotate(pd.read_csv(T / "all_runs.csv"), cfg, rnum)
    df = df[df["model"].isin(cfg["experiment"]["models"]) & df["strategy"].isin(cfg["experiment"]["strategies"])]
    ratios = [r for r in ratio_order(df["ratio"].unique()) if r in rnum]
    metrics = cfg["analysis"]["key_metrics"]
    sheets = {}

    gs = grid_status(df, cfg, ratios)
    gs.to_csv(T / "grid_status.csv", index=False)
    inc = gs[~gs["complete"]]
    log.info(f"Kelengkapan grid: {int(gs['complete'].sum())}/{len(gs)} sel lengkap "
             f"({int(gs['seeds_done'].sum())}/{int(gs['seeds_expected'].sum())} run).")
    if len(inc):
        log.warning("Sel BELUM lengkap (analisis memakai pasangan yang ada saja):\n" + inc.to_string(index=False))
    sheets["grid_status"] = gs

    # ---- baseline per rasio
    b = df[df["strategy"] == ref]
    rows = []
    for model, g in [("All models", b)] + list(b.groupby("model", sort=False)):
        for r in ratios:
            gg = g[g["ratio"] == r]
            row = {"model": model, "ratio": rl.get(r, r), "n_runs": len(gg)}
            for m in metrics:
                row[m] = f"{gg[m].mean():.{args.digits}f} ± {gg[m].std(ddof=1):.{args.digits}f}" if len(gg) > 1 else np.nan
            rows.append(row)
    bt = pd.DataFrame(rows)
    bt.to_csv(T / "table_baseline_by_ratio.csv", index=False)
    sheets["baseline_by_ratio"] = bt

    # ---- gain terhadap baseline
    gain = compute_gain(df, metrics, ref)
    keep = ["ratio", "ratio_num", "log2r", "strategy", "method", "dose_pct", "model", "seed"]
    gain[keep + [c for c in gain.columns if c.startswith(("gain_", "base_"))] + metrics].to_csv(T / "gain_long.csv", index=False)
    for m in metrics:
        long, wide = gain_table(gain, m, cfg, ratios, rl)
        long.to_csv(T / f"gain_summary_{m}.csv", index=False)
        wide.to_csv(T / f"table_gain_{m}.csv")
        (T / f"table_gain_{m}.tex").write_text(gain_latex(wide, m), encoding="utf-8")
        sheets[f"gain_{m}"] = wide.reset_index()

    # ---- tabel dosis & pembanding loss per rasio (fungsi artikel 1, diterapkan per rasio)
    losses = loss_baselines(cfg, list(df["strategy"].unique()))
    for r in ratios:
        dr = df[df["ratio"] == r]
        for m in metrics:
            long, wide = _v1.dose_tables(dr, m, args.digits)
            if not wide.empty:
                wide.to_csv(T / f"table_dose_{m}__r{r}.csv")
                long.assign(ratio=r).to_csv(T / f"dose_long_{m}__r{r}.csv", index=False)
                if m in cfg["analysis"].get("primary_metrics", []):
                    sheets[f"dose_{m}_r{r}"] = wide.reset_index()
            if losses:
                long, wide = _v1.loss_tables(dr, cfg, m, args.digits, losses)
                if not wide.empty:
                    wide.rename(columns=lambda c: _v1.loss_header(c, cfg)).to_csv(T / f"table_loss_{m}__r{r}.csv")
                    if m in cfg["analysis"].get("primary_metrics", []):
                        sheets[f"loss_{m}_r{r}"] = wide.rename(columns=lambda c: _v1.loss_header(c, cfg)).reset_index()

    with pd.ExcelWriter(T / "results_ratio.xlsx", engine="openpyxl") as xw:
        for name, s in sheets.items():
            s.to_excel(xw, sheet_name=name[:31], index=False)
    prim = cfg["analysis"].get("primary_metrics", ["macro_f1"])
    log.info("Baseline per rasio:\n" + bt[bt["model"] == "All models"][["ratio"] + prim].to_string(index=False))
    for m in prim:
        w = pd.read_csv(T / f"table_gain_{m}.csv", index_col=[0, 1])
        log.info(f"Gain {m} terhadap baseline (gabungan model, mean [CI95]):\n" + w.loc["All models"].to_string())
    log.info(f"Tabel desain rasio: {T} (results_ratio.xlsx). CATATAN: table_dose_<m>.csv & table_loss_baselines_<m>.csv "
             "tanpa akhiran __r<rasio> berasal dari 04 dan hanya berisi rasio orig.")


if __name__ == "__main__":
    main()
