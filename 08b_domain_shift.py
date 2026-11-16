#!/usr/bin/env python
"""Langkah R14 (desain rasio, artikel 2): MEKANISME DOMAIN SHIFT TBX11K -> RSUD Haji.

File baru; kode lain tidak diubah. Ciri sederhana diambil dengan fungsi yang SAMA dengan uji shortcut artikel 1
(08_leakage_diagnostics.py: _features, tanpa perubahan). Tidak melatih CNN; hanya membaca prediksi yang sudah ada.

Pertanyaan: mengapa model TBX11K runtuh di RSUD Haji, dan mengapa augmentasi membantu?
  A. Distribusi intensitas per sumber × kelas (rata-rata, fraksi piksel hitam/putih, kecerahan tepi) + gambar.
  B. Uji transfer shortcut: model sederhana (logistik / gradient boosting, dipilih dengan akurasi validasi
     TBX11K) dilatih pada ciri intensitas global, citra 32x32, dan tepi citra saja dari data latih TBX11K,
     lalu diuji pada test TBX11K dan pada RSUD Haji (semua & PA). Akurasi tinggi di TBX11K tetapi
     ±tebakan (atau lebih buruk) di RS = shortcut TBX11K tidak berlaku di RS.
  C. Pemisahan domain: seberapa mudah citra TBX11K dibedakan dari citra RS dari ciri intensitas saja
     (validasi silang 5 lipatan, AUC).
  D. Matriks kebingungan 3 kelas CNN (gabungan 10 run per sel) pada test TBX11K dan RSUD Haji, untuk
     baseline dan (bila ada) classic_aug, classic_gap100, gan_gap100, gan_gap100_aug; per rasio.

Contoh (Anaconda Prompt, folder proyek; tidak butuh GPU, ±5–15 menit):
  python 08b_domain_shift.py --config config_ratio.yaml --csv data/RSUD_Haji/data.csv
Keluaran: <work_dir>/results/domain_shift/  domain_shift_report.txt, intensity_summary.csv,
  shortcut_transfer.csv, confusion_long.csv, figD1_intensity.png/.pdf, figD2_confusion_baseline.png/.pdf,
  figD3_confusion_strategies.png/.pdf
"""
import argparse
import importlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import plotting as P
from src.ratio_utils import ratio_numeric, ratio_order
from src.utils import get_dirs, get_logger, load_config, make_run_id, ratio_tag

D08 = importlib.import_module("08_leakage_diagnostics")   # _features, extract (tidak diubah)
E7 = importlib.import_module("07b_external_ratio")        # load_external
F06 = importlib.import_module("06b_make_figures_ratio")   # xlabels

FMT = {"float_format": lambda x: f"{x:.3f}"}
SHORT = {"Normal": "Normal", "Abnormal_nonTB": "Non-TB", "Abnormal_TB": "TB"}
CM_STRATS = ["baseline", "classic_aug", "classic_gap100", "gan_gap100", "gan_gap100_aug"]
FEATS = [("statistik intensitas global", "low"), ("citra 32x32", "t32"), ("tepi citra saja", "border")]


def simple_stats(df, pcol, workers):
    """Ringkasan intensitas per citra (skala 0–1) dari ciri 08: mean, std, fraksi hitam/putih, tepi."""
    F = D08.extract(df, pcol, {}, workers)
    low, bord = F["low"], F["border"]
    # urutan ciri 'low' di 08: mean, std, 9 persentil, 32 bin histogram, frac<0.04, frac>0.96, gx, gy
    out = pd.DataFrame({"mean": low[:, 0], "std": low[:, 1], "p50": low[:, 6], "frac_black": low[:, 43],
                        "frac_white": low[:, 44], "border_mean": bord[:, 256]})
    return F, out, low[:, 11:43]


def fit_select(Xtr, ytr, Xva, yva):
    cands = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
             "gboost": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}
    best = None
    for k, m in cands.items():
        m.fit(np.nan_to_num(Xtr), ytr)
        va = accuracy_score(yva, m.predict(np.nan_to_num(Xva)))
        if best is None or va > best[1]:
            best = (k, va, m)
    return best


def evaluate(m, X, y, tb, k):
    pred = m.predict(np.nan_to_num(X))
    rec = recall_score(y, pred, labels=list(range(k)), average=None, zero_division=0)
    return {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, labels=list(range(k)), average="macro"),
            "tb_recall": rec[tb], **{f"recall_{i}": rec[i] for i in range(k)},
            "cm": confusion_matrix(y, pred, labels=list(range(k)))}


def pooled_cm(files, k, ids=None):
    cm = np.zeros((k, k), int)
    for f in files:
        p = pd.read_csv(f)
        if ids is not None:
            p = p[p["image_id"].isin(ids)]
        prob = p[[c for c in p.columns if c.startswith("prob_")]].values
        cm += confusion_matrix(p["label"].astype(int), prob.argmax(1), labels=list(range(k)))
    return cm


def draw_cm(ax, cm, names, title):
    n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(n, vmin=0, vmax=1, cmap="Greys")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{n[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if n[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(names)), [SHORT.get(c, c) for c in names], fontsize=8)
    ax.set_yticks(range(len(names)), [SHORT.get(c, c) for c in names], fontsize=8)
    ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", default="rsud_haji")
    ap.add_argument("--subgroup-col", default="projection")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    out = D["work"] / "results" / "domain_shift"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("dshift", str(D["logs"] / "08b_domain_shift.log"))
    names = cfg["data"]["class_names"]
    k, tb = len(names), names.index(cfg["data"]["minority_class"])
    design = cfg["imbalance"]["design"]
    ex = cfg["experiment"]

    # ---------- data
    from src.tbx11k import cache_resized, restore_cache
    restore_cache(cfg, D, log)
    tr, va, te = (pd.read_csv(D["splits"] / f) for f in ("train_full.csv", "val.csv", "test.csv"))
    pcol = "path_cached" if "path_cached" in tr else "path"
    ext = E7.load_external(Path(args.csv), names, args.subgroup_col)
    miss = ext[~ext["path"].map(lambda p: Path(p).exists())]
    if len(miss):
        raise SystemExit(f"{len(miss)} citra RS tidak ditemukan, contoh: {miss['path'].head(3).tolist()}")
    ecol = "path"
    if cfg["data"].get("cache_size") and cfg["train"].get("use_cache", True):
        ext = cache_resized(ext, D["external"] / args.name / "cache", cfg["data"]["cache_size"])  # cache yang sama dg 07b
        ecol = "path_cached"
    log.info(f"Ekstraksi ciri: TBX11K latih {len(tr)}, val {len(va)}, test {len(te)}; RS {len(ext)} ...")
    Ftr, Str, _ = simple_stats(tr, pcol, args.workers)
    Fva, _, _ = simple_stats(va, pcol, args.workers)
    Fte, Ste, Hte = simple_stats(te, pcol, args.workers)
    Fex, Sex, Hex = simple_stats(ext, ecol, args.workers)
    rep = ["MEKANISME DOMAIN SHIFT TBX11K -> RSUD Haji (artikel 2, analisis pendukung)",
           f"TBX11K: latih {len(tr)}, val {len(va)}, test {len(te)} | RS: {len(ext)} citra",
           "Ciri = fungsi _features dari 08_leakage_diagnostics.py (sama dengan uji shortcut artikel 1).", ""]

    # ---------- A. ringkasan intensitas
    S = pd.concat([Str.assign(source="TBX11K", label=tr["label"].values),
                   Sex.assign(source="RSUD Haji", label=ext["label"].values)], ignore_index=True)
    S["cls"] = S["label"].map(dict(enumerate(names)))
    summ = S.groupby(["source", "cls"]).agg(
        n=("mean", "size"), **{f"{c}_{q}": (c, (lambda v, q=q: np.percentile(v, q)))
                               for c in ("mean", "frac_black", "frac_white", "border_mean") for q in (25, 50, 75)})
    summ = summ.reindex(pd.MultiIndex.from_product([["TBX11K", "RSUD Haji"], names]))
    summ.to_csv(out / "intensity_summary.csv")
    tab = pd.DataFrame({c: [f"{summ.loc[i, f'{c}_50']:.3f} [{summ.loc[i, f'{c}_25']:.3f}–{summ.loc[i, f'{c}_75']:.3f}]"
                            for i in summ.index] for c in ("mean", "frac_black", "frac_white", "border_mean")},
                       index=[f"{a} | {SHORT[b]}" for a, b in summ.index])
    tab.insert(0, "n", summ["n"].astype(int).values)
    rep += ["=" * 78, "A. INTENSITAS (median [IQR], skala 0–1; hitam < 0,04, putih > 0,96; tepi = pita 10%)", "=" * 78,
            tab.to_string(), ""]

    fig, axes = P.plt.subplots(1, 3, figsize=(13, 3.6))
    cols = {"Normal": "#555555", "Abnormal_nonTB": "#1f77b4", "Abnormal_TB": "#d62728"}
    for src, d, ls in (("TBX11K", Str.assign(label=tr["label"].values), "-"),
                       ("RSUD Haji", Sex.assign(label=ext["label"].values), "--")):
        for i, c in enumerate(names):
            for ax, col, rng in ((axes[0], "mean", (0, 1)), (axes[1], "border_mean", (0, 1))):
                v = d.loc[d["label"] == i, col]
                h, e = np.histogram(v, bins=40, range=rng, density=True)
                ax.plot((e[:-1] + e[1:]) / 2, h, color=cols[c], ls=ls, lw=1.4, label=f"{src}: {SHORT[c]}")
    for ax, t in ((axes[0], "Mean image intensity"), (axes[1], "Mean intensity of image border (10%)")):
        ax.set_xlabel(t); ax.set_ylabel("Density"); ax.grid(alpha=0.3)
    centers = (np.arange(32) + 0.5) / 32
    for src, H, y, ls in (("TBX11K", Hte, te["label"].values, "-"), ("RSUD Haji", Hex, ext["label"].values, "--")):
        for i, c in enumerate(names):
            axes[2].plot(centers, H[y == i].mean(0), color=cols[c], ls=ls, lw=1.4)
    axes[2].set_xlabel("Pixel intensity"); axes[2].set_ylabel("Mean histogram density"); axes[2].grid(alpha=0.3)
    axes[2].set_title("Average pixel histogram (TBX11K test vs hospital)", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    P.save(fig, out / "figD1_intensity")

    # ---------- B. transfer shortcut
    ytr, yva, yte, yex = tr["label"].values, va["label"].values, te["label"].values, ext["label"].values
    subs = E7.subsets(ext, args.subgroup_col)
    rows = []
    rep += ["=" * 78, "B. TRANSFER SHORTCUT: model sederhana dilatih di TBX11K, diuji di TBX11K & RS", "=" * 78,
            f"Tebakan kelas terbanyak: TBX11K test {pd.Series(yte).value_counts(normalize=True).max():.3f}, "
            f"RS {pd.Series(yex).value_counts(normalize=True).max():.3f}; macro-F1 acak 3 kelas ≈ 0,33"]
    for label, key in FEATS:
        mname, vacc, m = fit_select(Ftr[key], ytr, Fva[key], yva)
        sets = [("TBX11K test", Fte[key], yte)] + [(f"RS {s}", Fex[key][ix], yex[ix]) for s, ix in subs.items()]
        for sname, X, y in sets:
            r = evaluate(m, X, y, tb, k)
            cm = r.pop("cm")
            rows.append({"features": label, "model": mname, "val_acc": vacc, "test_set": sname, "n": len(y), **r})
            if sname in ("TBX11K test", "RS all"):
                rep.append(f"\n[{label} | {mname}] {sname}: akurasi {r['acc']:.3f}, macro-F1 {r['macro_f1']:.3f}, "
                           f"TB recall {r['tb_recall']:.3f}\n  matriks kebingungan (baris = label, kolom = prediksi; "
                           f"{', '.join(SHORT[c] for c in names)}):\n" + "\n".join("    " + " ".join(f"{v:6d}" for v in row) for row in cm))
    ST = pd.DataFrame(rows)
    ST.to_csv(out / "shortcut_transfer.csv", index=False)
    rep.append("\nRingkas:\n" + ST.pivot_table(index="features", columns="test_set", values="acc", sort=False).to_string(**FMT))

    # ---------- C. pemisahan domain
    Xd = np.vstack([Fte["low"], Fex["low"]])
    yd = np.r_[np.zeros(len(te)), np.ones(len(ext))]
    pd_ = cross_val_predict(HistGradientBoostingClassifier(max_iter=300, random_state=0), np.nan_to_num(Xd), yd,
                            cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    auc_dom = roc_auc_score(yd, pd_)
    rep += ["", "=" * 78, "C. PEMISAHAN DOMAIN (TBX11K test vs RS, ciri intensitas global, CV 5 lipatan)", "=" * 78,
            f"AUC = {auc_dom:.3f}  (0,5 = tidak bisa dibedakan; 1,0 = terpisah sempurna)"]

    # ---------- D. matriks kebingungan CNN
    rnum = ratio_numeric(D["splits"], design)
    ratios = [r for r in ratio_order([ratio_tag(x) for x in cfg["imbalance"]["ratios"]]) if r in rnum]
    pred_dir = D["external"] / args.name / "runs"
    cm_rows, CMS = [], {}
    for s in CM_STRATS:
        for r in ratios:
            rids = [make_run_id(design, r, s, m, sd) for m in ex["models"] for sd in ex["seeds"]]
            fi = [D["runs"] / x / "test_predictions.csv" for x in rids if (D["runs"] / x / "test_predictions.csv").exists()]
            fe = [pred_dir / x / "predictions.csv" for x in rids if (pred_dir / x / "predictions.csv").exists()]
            for ds, files in (("internal", fi), ("external", fe)):
                if not files:
                    continue
                cm = pooled_cm(files, k)
                CMS[(s, r, ds)] = cm
                n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                for i in range(k):
                    for j in range(k):
                        cm_rows.append({"strategy": s, "ratio": r, "dataset": ds, "n_runs": len(files), "true": names[i],
                                        "pred": names[j], "count": int(cm[i, j]), "row_frac": n[i, j]})
    CML = pd.DataFrame(cm_rows)
    if len(CML):
        CML.to_csv(out / "confusion_long.csv", index=False)
        rep += ["", "=" * 78, "D. MATRIKS KEBINGUNGAN CNN (gabungan run; proporsi per baris label)", "=" * 78]
        key = CML[CML["dataset"] == "external"].copy()
        key["sel"] = key["true"].map(SHORT) + "→" + key["pred"].map(SHORT)
        pick = ["Normal→Normal", "Normal→Non-TB", "Non-TB→Non-TB", "Non-TB→Normal", "TB→TB", "TB→Normal", "TB→Non-TB"]
        t = key[key["sel"].isin(pick)].pivot_table(index=["strategy", "ratio"], columns="sel", values="row_frac", sort=False)
        rep.append("RSUD Haji:\n" + t.reindex(columns=pick).to_string(**FMT))
        ki = CML[CML["dataset"] == "internal"].copy()
        ki["sel"] = ki["true"].map(SHORT) + "→" + ki["pred"].map(SHORT)
        t = ki[ki["sel"].isin(pick)].pivot_table(index=["strategy", "ratio"], columns="sel", values="row_frac", sort=False)
        rep.append("\nTest TBX11K:\n" + t.reindex(columns=pick).to_string(**FMT))

        # gambar baseline: internal (atas) vs eksternal (bawah) per rasio
        fig, axes = P.plt.subplots(2, len(ratios), figsize=(3 * len(ratios), 6.2), squeeze=False)
        lab = dict(zip(ratios, F06.xlabels(ratios, rnum)))
        for j, r in enumerate(ratios):
            for i, ds in enumerate(("internal", "external")):
                ax = axes[i, j]
                if ("baseline", r, ds) in CMS:
                    draw_cm(ax, CMS[("baseline", r, ds)], names,
                            f"{'TBX11K test' if ds == 'internal' else 'Hospital'} – {lab[r].replace(chr(10), ' ')}")
                else:
                    ax.axis("off")
        fig.supxlabel("Predicted class"); fig.supylabel("True class")
        fig.tight_layout()
        P.save(fig, out / "figD2_confusion_baseline")
        # gambar strategi (eksternal) pada rasio orig & 50
        sts = [s for s in CM_STRATS if any((s, r, "external") in CMS for r in ratios)]
        rr = [r for r in (ratios[0], ratios[-1])]
        fig, axes = P.plt.subplots(len(rr), len(sts), figsize=(2.9 * len(sts), 3.1 * len(rr)), squeeze=False)
        nice = {"baseline": "Baseline", "classic_aug": "Augmentation only", "classic_gap100": "Classical 100%",
                "gan_gap100": "GAN 100%", "gan_gap100_aug": "GAN 100% + aug."}
        for i, r in enumerate(rr):
            for j, s in enumerate(sts):
                ax = axes[i, j]
                if (s, r, "external") in CMS:
                    draw_cm(ax, CMS[(s, r, "external")], names, f"{nice[s]} – {lab[r].replace(chr(10), ' ')}")
                else:
                    ax.axis("off")
        fig.supxlabel("Predicted class (hospital)"); fig.supylabel("True class")
        fig.tight_layout()
        P.save(fig, out / "figD3_confusion_strategies")

    txt = "\n".join(rep)
    (out / "domain_shift_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'domain_shift_report.txt'}")


if __name__ == "__main__":
    main()
