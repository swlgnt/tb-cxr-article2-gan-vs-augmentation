#!/usr/bin/env python
"""Langkah R11 (desain rasio) - ANALISIS EKSPLORATIF: penyesuaian keputusan SETELAH pelatihan.

STATUS: EKSPLORATIF. Analisis ini TIDAK ada di rancangan awal; ditambahkan (27 Okt 2026) setelah hasil
sementara menunjukkan bahwa saat rasio diperparah, TB recall baseline turun (0,976 -> 0,838) sementara
TB AUC hampir tetap (0,995): yang rusak ambang keputusan, bukan kemampuan membedakan. Metode dan aturan
di bawah DITETAPKAN sebelum hasil analisis ini dilihat. Hasilnya dilaporkan terpisah dari uji kunci H1/H2.

Tanpa melatih ulang: memakai val_predictions.csv & test_predictions.csv yang sudah tersimpan di tiap run.
Tiga aturan keputusan, diterapkan pada SETIAP run (semua strategi, semua rasio):
  default      : argmax probabilitas (sama dengan metrik utama; dipakai sebagai cek konsistensi)
  prior_shift  : koreksi prior ke kelas seimbang, p'_c ∝ p_c / π_c, π_c = proporsi kelas c di data latih
                 run itu (termasuk salinan klasik / citra GAN). Tanpa data validasi.
  val_threshold: prediksi TB bila P(TB) >= t, selain itu argmax kelas lain; t dipilih pada VALIDASI
                 (memaksimalkan macro-F1 validasi, kriteria yang sama dengan pemilihan epoch; grid 0,005-0,995,
                 bila seri dipilih median t terbaik). Test set tidak dipakai untuk memilih t.
Metrik yang dilaporkan: yang bergantung pada keputusan (TB recall, TB precision, TB specificity, TB F1,
macro-F1, balanced accuracy, MCC). AUC tidak berubah oleh ambang, jadi tidak dihitung ulang.

  spec_0.99 / spec_0.995 (ditambahkan 27 Okt, juga sebelum hasilnya dilihat): titik operasi BERSAMA untuk
                 semua strategi. t dipilih pada VALIDASI sebagai ambang terkecil yang membuat spesifisitas TB
                 validasi >= target (positif palsu <= (1 − target) × jumlah non-TB validasi); lalu sensitivitas TB
                 diukur di test. Spesifisitas test yang tercapai ikut dilaporkan.

Perbandingan (Wilcoxon berpasangan model × seed, per rasio, Holm per rasio × metrik × keluarga):
  E1  baseline + aturan X  vs  baseline default          (apakah penyesuaian ambang memulihkan sensitivitas?)
  E2  baseline + aturan X  vs  strategi lain (default)   (apakah cukup mengatur ambang, tanpa strategi pelatihan?)
  E3  tiap strategi vs baseline pada spesifisitas tetap  (pembandingan ADIL: titik operasi sama; target utama 0,99)

Contoh:  python 11_threshold_analysis.py --config config_ratio.yaml   (setelah 04b_aggregate_ratio.py)
Keluaran: <work_dir>/results/threshold/  threshold_report.txt, threshold_per_run.csv, threshold_summary.csv,
          threshold_E1_vs_default.csv, threshold_E2_vs_strategies.csv, threshold_E3_sens_at_spec.csv,
          fig_threshold_vs_ratio.png/.pdf, fig_sens_at_spec_vs_ratio.png/.pdf
"""
import argparse
import importlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

from src import plotting as P
from src.ratio_utils import annotate, mean_ci, ratio_numeric, ratio_order
from src.stat_tests import paired_wilcoxon
from src.utils import get_dirs, get_logger, load_config, load_json

SPEC_TARGETS = (0.99, 0.995)  # target utama E3 = 0.99
METHODS = ["default", "prior_shift", "val_threshold"] + [f"spec_{t}" for t in SPEC_TARGETS]
E1_METHODS = ["default", "prior_shift", "val_threshold"]
GRID = np.round(np.arange(0.005, 0.9951, 0.005), 3)
METRICS = ["tb_recall", "tb_precision", "tb_specificity", "tb_f1", "macro_f1", "balanced_accuracy", "mcc"]
PRETTY = {"default": "argmax (default)", "prior_shift": "prior correction", "val_threshold": "threshold tuned on val"}


def pred_metrics(y, pred, k, tb) -> dict:
    labels = list(range(k))
    cm = confusion_matrix(y, pred, labels=labels)
    tp = cm[tb, tb]
    fn, fp = cm[tb].sum() - tp, cm[:, tb].sum() - tp
    tn = cm.sum() - tp - fn - fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tb_recall": rec, "tb_precision": prec, "tb_specificity": tn / (tn + fp) if tn + fp else 0.0,
            "tb_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred)}


def tb_threshold_pred(prob, t, tb):
    other = prob.copy()
    other[:, tb] = -1
    return np.where(prob[:, tb] >= t, tb, other.argmax(1))


def spec_threshold(prob_val, y_val, tb, target) -> float:
    """Ambang terkecil dengan spesifisitas TB validasi >= target (TB bila P(TB) >= t)."""
    s = np.sort(prob_val[y_val != tb, tb])[::-1]
    k = int(np.floor((1 - target) * len(s) + 1e-9))  # positif palsu yang diizinkan
    return 0.0 if k >= len(s) else float(np.nextafter(s[k], np.inf))


def choose_threshold(prob_val, y_val, k, tb) -> float:
    labels = list(range(k))
    scores = np.array([f1_score(y_val, tb_threshold_pred(prob_val, t, tb), labels=labels, average="macro",
                                zero_division=0) for t in GRID])
    best = GRID[np.isclose(scores, scores.max())]
    return float(np.median(best))


def run_rows(run_dir: Path, names, tb):
    k = len(names)
    pc = [f"prob_{c}" for c in names]
    te = pd.read_csv(run_dir / "test_predictions.csv")
    va = pd.read_csv(run_dir / "val_predictions.csv")
    meta = load_json(run_dir / "metrics.json")["meta"]
    pt, yt = te[pc].values, te["label"].values.astype(int)
    pv, yv = va[pc].values, va["label"].values.astype(int)
    out = {}
    out["default"] = (pt.argmax(1), np.nan)
    n = np.asarray(meta.get("n_train_per_class") or [np.nan] * k, float)
    if np.isfinite(n).all() and (n > 0).all():
        adj = pt / (n / n.sum())
        out["prior_shift"] = (adj.argmax(1), np.nan)
    t = choose_threshold(pv, yv, k, tb)
    out["val_threshold"] = (tb_threshold_pred(pt, t, tb), t)
    for target in SPEC_TARGETS:
        ts = spec_threshold(pv, yv, tb, target)
        out[f"spec_{target}"] = (tb_threshold_pred(pt, ts, tb), ts)
    return {m: {**pred_metrics(yt, p, k, tb), "threshold": thr} for m, (p, thr) in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    log = get_logger("thr", str(D["logs"] / "11_threshold_analysis.log"))
    warnings.filterwarnings("ignore")
    out = D["work"] / "results" / "threshold"
    out.mkdir(parents=True, exist_ok=True)
    A, design = cfg["analysis"], cfg["imbalance"]["design"]
    ref = A["reference_strategy"]
    names = cfg["data"]["class_names"]
    tb = names.index(cfg["data"]["minority_class"])
    rnum = ratio_numeric(D["splits"], design)
    runs = annotate(pd.read_csv(D["tables"] / "all_runs.csv"), cfg, rnum)
    runs = runs[runs["model"].isin(cfg["experiment"]["models"]) & runs["strategy"].isin(cfg["experiment"]["strategies"])]
    ratios = [r for r in ratio_order(runs["ratio"].unique()) if r in rnum]

    rows, skipped = [], []
    for _, r in runs.iterrows():
        rd = Path(r["run_dir"])
        if not ((rd / "val_predictions.csv").exists() and (rd / "test_predictions.csv").exists()):
            skipped.append(rd.name)
            continue
        for m, v in run_rows(rd, names, tb).items():
            rows.append({"ratio": r["ratio"], "strategy": r["strategy"], "model": r["model"], "seed": r["seed"],
                         "method": m, **v})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"Tidak ada run dengan val_predictions.csv & test_predictions.csv ({len(skipped)} run dilewati). "
                         "Periksa kolom run_dir di all_runs.csv (jalankan 04b_aggregate_ratio.py di PC ini).")
    df.to_csv(out / "threshold_per_run.csv", index=False)

    rep = ["ANALISIS AMBANG KEPUTUSAN SETELAH PELATIHAN - EKSPLORATIF (tidak ada di rancangan awal; lihat docstring)",
           f"Run dianalisis: {df[['ratio', 'strategy', 'model', 'seed']].drop_duplicates().shape[0]}"
           + (f" | dilewati (file prediksi tidak ada): {len(skipped)}" if skipped else "")]
    # cek konsistensi: default harus sama dengan metrik utama
    chk = df[df["method"] == "default"].merge(runs[["ratio", "strategy", "model", "seed", "tb_recall", "macro_f1"]],
                                              on=["ratio", "strategy", "model", "seed"], suffixes=("", "_main"))
    dev = max((chk["tb_recall"] - chk["tb_recall_main"]).abs().max(), (chk["macro_f1"] - chk["macro_f1_main"]).abs().max())
    rep.append(f"Cek konsistensi 'default' vs metrik utama: selisih maks {dev:.2e} "
               + ("(OK)" if dev < 1e-6 else "[!] TIDAK SAMA - periksa file prediksi"))
    n_ps = df[df["method"] == "prior_shift"].shape[0]
    if n_ps == 0:
        rep.append("[!] prior_shift dilewati: meta.n_train_per_class tidak ada di metrics.json.")

    # ringkasan
    summ = []
    for (r, s, m), g in df.groupby(["ratio", "strategy", "method"]):
        row = {"ratio": r, "strategy": s, "method": m, "n": len(g)}
        for k in METRICS:
            mu, lo, hi, _ = mean_ci(g[k])
            row.update({f"{k}_mean": mu, f"{k}_ci95_lo": lo, f"{k}_ci95_hi": hi})
        row["threshold_median"] = g["threshold"].median()
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(out / "threshold_summary.csv", index=False)

    base = df[df["strategy"] == ref]
    rep.append("\n" + "=" * 78 + "\nBASELINE: metrik test per aturan keputusan (rata-rata [CI 95%], gabungan model)\n" + "=" * 78)
    for k in ("tb_recall", "tb_precision", "macro_f1"):
        t = base.groupby(["method", "ratio"])[k].apply(lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*mean_ci(v)[:3]))
        rep.append(f"\n{k}:\n" + t.unstack().reindex(index=[m for m in E1_METHODS if m in set(base["method"])],
                                                       columns=ratios).to_string())
    thr = base[base["method"] == "val_threshold"].groupby("ratio")["threshold"].describe()[["min", "50%", "max"]]
    rep.append("\nAmbang TB terpilih pada validasi (baseline): \n" + thr.reindex(ratios).to_string())

    # E1: baseline + aturan vs baseline default
    e1 = []
    b2 = base[base["method"].isin(E1_METHODS)].assign(strategy=lambda d: d["method"])
    for r in ratios:
        for k in METRICS:
            w = paired_wilcoxon(b2[b2["ratio"] == r], ["model", "seed"], "strategy", k, "default")
            if len(w):
                e1.append(w.assign(ratio=r))
    if e1:
        E1 = pd.concat(e1, ignore_index=True)
        E1.to_csv(out / "threshold_E1_vs_default.csv", index=False)
        rep.append("\n" + "=" * 78 + "\nE1: baseline + aturan vs baseline argmax (Wilcoxon, pasangan model × seed; "
                   "Holm per rasio × metrik)\n" + "=" * 78)
        for k in ("tb_recall", "tb_precision", "macro_f1"):
            rep.append(f"\n[{k}]\n" + E1[E1["metric"] == k][["ratio", "treatment", "n_pairs", "mean_diff", "p_value",
                                                              "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # E2: baseline + aturan vs strategi pelatihan (default)
    e2 = []
    for meth in ("prior_shift", "val_threshold"):
        for r in ratios:
            bb = base[(base["method"] == meth) & (base["ratio"] == r)].assign(strategy=f"baseline+{meth}")
            st = df[(df["method"] == "default") & (df["ratio"] == r) & (df["strategy"] != ref)]
            if bb.empty or st.empty:
                continue
            for k in METRICS:
                w = paired_wilcoxon(pd.concat([bb, st]), ["model", "seed"], "strategy", k, f"baseline+{meth}")
                if len(w):
                    e2.append(w.assign(ratio=r))
    if e2:
        E2 = pd.concat(e2, ignore_index=True)
        E2.to_csv(out / "threshold_E2_vs_strategies.csv", index=False)
        rep.append("\n" + "=" * 78 + "\nE2: strategi pelatihan (argmax) vs baseline + aturan (mean_diff > 0 = strategi lebih "
                   "baik; Holm per rasio × metrik × aturan)\n" + "=" * 78)
        k = "tb_recall"
        rep.append(f"\n[{k}]\n" + E2[E2["metric"] == k][["ratio", "reference", "treatment", "n_pairs", "mean_diff",
                                                          "p_value", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    # E3: sensitivitas pada spesifisitas tetap (titik operasi sama untuk semua strategi)
    e3, strat_order = [], [x for x in cfg["experiment"]["strategies"] if x in set(df["strategy"])]
    rep.append("\n" + "=" * 78 + "\nE3: SENSITIVITAS TB PADA SPESIFISITAS TETAP (ambang dipilih di validasi; target utama 0,99)\n" + "=" * 78)
    for target in SPEC_TARGETS:
        m = f"spec_{target}"
        dm = df[df["method"] == m]
        if dm.empty:
            continue
        tab = dm.groupby(["strategy", "ratio"]).apply(
            lambda g: "{:.3f} [{:.3f}, {:.3f}] (sp {:.4f})".format(*mean_ci(g["tb_recall"])[:3], g["tb_specificity"].mean()))
        rep.append(f"\n[target spesifisitas {target}] TB sensitivity [CI 95%] (spesifisitas test tercapai):\n"
                   + tab.unstack().reindex(index=strat_order, columns=ratios).to_string())
        for r in ratios:
            for k in ("tb_recall", "tb_specificity", "tb_precision"):
                w = paired_wilcoxon(dm[dm["ratio"] == r], ["model", "seed"], "strategy", k, ref)
                if len(w):
                    e3.append(w.assign(ratio=r, target_specificity=target))
    if e3:
        E3 = pd.concat(e3, ignore_index=True)
        E3.to_csv(out / "threshold_E3_sens_at_spec.csv", index=False)
        for target in SPEC_TARGETS:
            sub = E3[(E3["metric"] == "tb_recall") & (E3["target_specificity"] == target)]
            rep.append(f"\nE3 [spesifisitas {target}] strategi vs baseline, TB sensitivity (mean_diff > 0 = strategi lebih "
                       "baik; Holm per rasio):\n" + sub[["ratio", "treatment", "n_pairs", "mean_diff", "p_value", "p_holm"]]
                       .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    rep.append("Tafsir E3: karena semua strategi dibandingkan pada spesifisitas yang sama, selisih sensitivitas di sini\n"
               "mencerminkan beda DISKRIMINASI di wilayah spesifisitas tinggi, bukan sekadar pergeseran ambang.\n"
               "Ambang dari 760 citra non-TB validasi: spesifisitas 0,99 = <= 7 positif palsu, 0,995 = <= 3.")
    rep.append("\nCatatan tafsir: penyesuaian ambang menaikkan TB recall dengan menukar presisi/spesifisitas; selalu "
               "laporkan keduanya. Ambang dipilih dari 63 citra TB validasi, sehingga bisa tidak stabil.")

    # gambar: baseline per aturan + strategi pelatihan (argmax) vs rasio
    fig, axes = P.plt.subplots(1, 3, figsize=(11.5, 3.3), squeeze=False)
    x = {r: np.log2(rnum[r] / rnum["orig"]) for r in ratios}
    lines = [(ref, m, dict(color="#111111", ls=ls, marker=mk, label=f"Baseline, {PRETTY[m]}"))
             for m, ls, mk in (("default", "-", "o"), ("prior_shift", "--", "D"), ("val_threshold", ":", "s"))]
    lines += [("weighted_ce", "default", dict(color="#555555", ls="--", marker="v", label="Weighted CE (argmax)")),
              ("classic_gap100", "default", dict(color="#1f77b4", ls="-", marker="s", label="Classical 100% (argmax)")),
              ("gan_gap100", "default", dict(color="#d62728", ls="-", marker="o", label="GAN 100% (argmax)"))]
    for j, k in enumerate(("tb_recall", "tb_precision", "macro_f1")):
        ax = axes[0, j]
        for i, (s, m, st) in enumerate(lines):
            g = df[(df["strategy"] == s) & (df["method"] == m)]
            rr = [r for r in ratios if (g["ratio"] == r).any()]
            if not rr:
                continue
            v = [mean_ci(g[g["ratio"] == r][k])[:3] for r in rr]
            mu, lo, hi = map(np.array, zip(*v))
            xs = np.array([x[r] for r in rr]) + (i - 2.5) * 0.03
            ax.errorbar(xs, mu, yerr=np.vstack([mu - lo, hi - mu]), ms=4, lw=1.3, capsize=2, mfc="white", **st)
        ax.set_xticks([x[r] for r in ratios], [f"orig\n({rnum[r]:.0f}:1)" if r == "orig" else f"{r}:1" for r in ratios])
        ax.set_title({"tb_recall": "TB sensitivity", "tb_precision": "TB precision", "macro_f1": "Macro F1"}[k])
        ax.set_xlabel("Imbalance ratio (log scale)")
        ax.grid(axis="y", alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    P.save(fig, out / "fig_threshold_vs_ratio")

    # gambar 2: sensitivitas TB pada spesifisitas 0,99 vs rasio, semua strategi
    st6 = importlib.import_module("06b_make_figures_ratio").STYLE
    dm = df[df["method"] == f"spec_{SPEC_TARGETS[0]}"]
    if len(dm):
        fig, ax = P.plt.subplots(figsize=(5.4, 3.4))
        sty = {ref: dict(color="#111111", ls="-", marker="o", mfc=None, label="Baseline"), **st6}
        for i, s_ in enumerate(strat_order):
            g = dm[dm["strategy"] == s_]
            rr = [r for r in ratios if (g["ratio"] == r).any()]
            if not rr:
                continue
            v = [mean_ci(g[g["ratio"] == r]["tb_recall"])[:3] for r in rr]
            mu, lo, hi = map(np.array, zip(*v))
            st = sty.get(s_, dict(color="#333333", ls="-", marker="o", mfc=None, label=s_))
            ax.errorbar(np.array([x[r] for r in rr]) + (i - 3) * 0.035, mu, yerr=np.vstack([mu - lo, hi - mu]),
                        color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"] or st["color"],
                        mec=st["color"], ms=5, lw=1.4, capsize=2, label=st["label"])
        ax.set_xticks([x[r] for r in ratios], [f"orig\n({rnum[r]:.0f}:1)" if r == "orig" else f"{r}:1" for r in ratios])
        ax.set_xlabel("Imbalance ratio (majority : TB), log scale")
        ax.set_ylabel(f"TB sensitivity at\nspecificity {SPEC_TARGETS[0]} (val-chosen)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        P.save(fig, out / "fig_sens_at_spec_vs_ratio")

    txt = "\n".join(rep)
    (out / "threshold_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'threshold_report.txt'}")


if __name__ == "__main__":
    main()
