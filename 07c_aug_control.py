#!/usr/bin/env python
"""Langkah R13 (desain rasio, artikel 2): KONTROL AUGMENTASI - apakah GAN menambah sesuatu di atas augmentasi?

File baru; kode lain tidak diubah. Memakai config_ratio_aug.yaml (strategi classic_aug & gan_gap100_aug).

STATUS: ANALISIS TAMBAHAN, ditetapkan 11 Nov 2026 SETELAH hasil validasi eksternal terlihat (klasik unggul jauh
atas GAN di RSUD Haji) dan SEBELUM 80 run baru dilatih. Dilaporkan terpisah dari uji yang ditetapkan sebelumnya.

Strategi yang dibandingkan (semua run dipasangkan pada rasio × model × seed yang sama):
  baseline        tanpa augmentasi, tanpa penyeimbangan
  classic_aug     augmentasi on-the-fly semua citra, tanpa penyeimbangan                    (BARU)
  classic_gap100  salinan TB asli teraugmentasi sebesar 100% gap (augmentasi hanya pada salinan)
  gan_gap100      citra TB GAN sebesar 100% gap, tanpa augmentasi
  gan_gap100_aug  citra TB GAN sebesar 100% gap + augmentasi on-the-fly semua citra           (BARU)

Kontras (Δ = a − b):
  K1 (UTAMA)  gan_gap100_aug − classic_aug    nilai tambah GAN bila augmentasi standar sudah dipakai
  K2          gan_gap100_aug − gan_gap100     apakah augmentasi memperbaiki strategi GAN
  K3          classic_aug − baseline          efek augmentasi saja
  K4          classic_gap100 − classic_aug    salinan klasik (penyeimbangan) vs augmentasi saja; DESKRIPTIF
              (skema augmentasi keduanya berbeda: hanya salinan vs semua citra)
Data: test internal TBX11K, eksternal RSUD Haji (semua citra; PA saja sebagai analisis sensitivitas).
Metrik primer TB recall & macro-F1 (argmax); sekunder TB AUC, spesifisitas TB @ sensitivitas 0,90, spesifisitas TB.
Per kontras × data: rata-rata Δ per rasio [CI 95%, t] + Wilcoxon (pasangan model × seed), Holm di antara
4 rasio × 2 metrik primer; regresi Δ ~ log2(rasio) + model (HC3) -> Δ di rasio orig & kemiringan, Holm di antara
2 metrik primer.

Contoh (Anaconda Prompt, setelah 80 run baru selesai):
  python 07c_aug_control.py --config config_ratio_aug.yaml --csv data/RSUD_Haji/data.csv --check
  python 07c_aug_control.py --config config_ratio_aug.yaml --csv data/RSUD_Haji/data.csv
Prediksi eksternal disimpan di folder yang sama dengan 07b (<work_dir>/results/external/<name>/runs/), jadi run
lama tidak diprediksi ulang. Keluaran: <work_dir>/results/aug_control/  aug_control_report.txt,
aug_control_per_run.csv, aug_control_by_ratio.csv, aug_control_slopes.csv, figA1_aug_control.png/.pdf
"""
import argparse
import importlib
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from src import plotting as P
from src.ratio_utils import mean_ci, ratio_numeric, ratio_order
from src.stat_tests import holm
from src.utils import get_dirs, get_logger, load_config, make_run_id, ratio_tag, save_json

E7 = importlib.import_module("07b_external_ratio")
T11 = importlib.import_module("11_threshold_analysis")
F06 = importlib.import_module("06b_make_figures_ratio")

STRATS = ["baseline", "classic_aug", "classic_gap100", "gan_gap100", "gan_gap100_aug"]
CONTRASTS = [("K1", "gan_gap100_aug", "classic_aug", "UTAMA: nilai tambah GAN di atas augmentasi standar"),
             ("K2", "gan_gap100_aug", "gan_gap100", "apakah augmentasi memperbaiki GAN"),
             ("K3", "classic_aug", "baseline", "efek augmentasi saja"),
             ("K4", "classic_gap100", "classic_aug", "salinan klasik vs augmentasi saja (deskriptif)")]
PRIM = ["tb_recall", "macro_f1"]
SEC = ["tb_auc", E7.KEY_S2, "tb_specificity"]
FMT = {"float_format": lambda x: f"{x:.4f}"}
STYLE = {"baseline":       dict(color="#111111", ls="-",  marker="o", mfc="white", label="Baseline (no augmentation)"),
         "classic_aug":    dict(color="#1f77b4", ls=":",  marker="D", mfc="white", label="Augmentation only"),
         "classic_gap100": dict(color="#1f77b4", ls="-",  marker="s", mfc=None,    label="Classical 100%"),
         "gan_gap100":     dict(color="#d62728", ls="-",  marker="o", mfc=None,    label="GAN 100%"),
         "gan_gap100_aug": dict(color="#d62728", ls="--", marker="^", mfc="white", label="GAN 100% + augmentation")}
LABELS = {"tb_recall": "TB sensitivity", "macro_f1": "Macro F1", "tb_auc": "TB AUC"}


def metrics_from_probs(prob, y, tb, k):
    m = T11.pred_metrics(y, prob.argmax(1), k, tb)
    m["tb_auc"] = E7.tb_auc(y, prob, tb)
    m[E7.KEY_S2] = E7.spec_at_sens(prob, y, tb)
    return m


def contrast_tables(per: pd.DataFrame, rnum: dict, dataset: str):
    d = per[per["dataset"] == dataset]
    ratios = [r for r in ratio_order(d["ratio"].unique()) if r in rnum]
    rows, slopes = [], []
    for kid, a, b, desc in CONTRASTS:
        for m in PRIM + SEC:
            w = d.pivot_table(index=["ratio", "model", "seed"], columns="strategy", values=m, aggfunc="mean")
            if a not in w or b not in w:
                continue
            diff = (w[a] - w[b]).dropna().rename("y").reset_index()
            if diff.empty:
                continue
            for r in ratios:
                v = diff[diff["ratio"] == r]["y"]
                mu, lo, hi, n = mean_ci(v)
                p = stats.wilcoxon(v).pvalue if n >= 2 and (v != 0).any() else np.nan
                rows.append({"dataset": dataset, "contrast": kid, "a": a, "b": b, "metric": m, "ratio": r, "n_pairs": n,
                             "mean_diff": mu, "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p})
            diff["log2r"] = np.log2(diff["ratio"].map(rnum) / rnum["orig"])
            if diff["log2r"].nunique() >= 2:
                fit = smf.ols("y ~ log2r + C(model, Sum)", data=diff).fit(cov_type="HC3")
                ci = fit.conf_int()
                slopes.append({"dataset": dataset, "contrast": kid, "a": a, "b": b, "metric": m, "n": len(diff),
                               "diff_at_orig": fit.params["Intercept"], "orig_lo": ci.loc["Intercept", 0],
                               "orig_hi": ci.loc["Intercept", 1], "p_orig": fit.pvalues["Intercept"],
                               "slope_per_doubling": fit.params["log2r"], "slope_lo": ci.loc["log2r", 0],
                               "slope_hi": ci.loc["log2r", 1], "p_slope": fit.pvalues["log2r"]})
    R, S = pd.DataFrame(rows), pd.DataFrame(slopes)
    if len(R):
        R["p_holm"] = np.nan
        for _, g in R[R["metric"].isin(PRIM)].groupby("contrast"):
            ok = g["p_wilcoxon"].notna()
            R.loc[g.index[ok], "p_holm"] = holm(g.loc[ok, "p_wilcoxon"].values)
    if len(S):
        S["p_slope_holm"] = np.nan
        for _, g in S[S["metric"].isin(PRIM)].groupby("contrast"):
            S.loc[g.index, "p_slope_holm"] = holm(g["p_slope"].values)
    return R, S, ratios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio_aug.yaml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", default="rsud_haji", help="nama folder eksternal yang sama dengan 07b")
    ap.add_argument("--subgroup-col", default="projection")
    ap.add_argument("--sensitivity-subset", default="PA")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-predict", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--verify-n", type=int, default=128)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config(args.config)
    for s in STRATS:
        if s not in cfg["strategies"]:
            raise SystemExit(f"Strategi '{s}' tidak ada di {args.config}. Pakai config_ratio_aug.yaml.")
    cfg_dir = Path(args.config).resolve().parent
    D = get_dirs(cfg)
    out = D["work"] / "results" / "aug_control"
    out.mkdir(parents=True, exist_ok=True)
    ext_dir = D["external"] / args.name
    pred_dir = ext_dir / "runs"
    log = get_logger("augc", str(D["logs"] / "07c_aug_control.log"))
    names = cfg["data"]["class_names"]
    k, tb = len(names), names.index(cfg["data"]["minority_class"])
    design = cfg["imbalance"]["design"]
    ex = cfg["experiment"]
    workers = cfg["train"].get("num_workers", 0) if args.workers is None else args.workers

    ext = E7.load_external(Path(args.csv), names, args.subgroup_col)
    runs = []
    for r in [ratio_tag(x) for x in cfg["imbalance"]["ratios"]]:
        for s in STRATS:
            for m in ex["models"]:
                for sd in ex["seeds"]:
                    rid = make_run_id(design, r, s, m, sd)
                    rd = D["runs"] / rid
                    ck, where = E7.find_checkpoint(rd, rid, D, cfg, cfg_dir)
                    runs.append({"run_id": rid, "ratio": r, "strategy": s, "model": m, "seed": sd, "run_dir": str(rd),
                                 "trained": (rd / "metrics.json").exists(), "checkpoint": str(ck) if ck else "",
                                 "has_test_pred": (rd / "test_predictions.csv").exists(),
                                 "has_ext_pred": (pred_dir / rid / "predictions.csv").exists()})
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "aug_control_status.csv", index=False)
    stat = runs.groupby(["ratio", "strategy"]).apply(
        lambda g: f"{int(g['trained'].sum())}/{int((g['checkpoint'] != '').sum())}/{int(g['has_ext_pred'].sum())}"
    ).unstack().reindex(columns=STRATS)
    head = ["KONTROL AUGMENTASI - artikel 2 (analisis tambahan; rencana: lihat docstring, ditetapkan 11 Nov 2026)",
            f"Data eksternal: {args.csv} | {len(ext)} citra",
            "Status run per rasio × strategi: dilatih / checkpoint / prediksi RS (dari 10):\n"
            + stat.reindex(index=ratio_order(stat.index)).to_string()]
    print("\n".join(head))
    if args.check:
        log.info(f"Pemeriksaan selesai: {out / 'aug_control_status.csv'}")
        return

    # ---------- prediksi eksternal untuk run yang belum punya
    todo = runs[(runs["checkpoint"] != "") & ~runs["has_ext_pred"]]
    if len(todo) and not args.no_predict:
        import torch
        miss = ext[~ext["path"].map(lambda p: Path(p).exists())]
        if len(miss):
            raise SystemExit(f"{len(miss)} citra eksternal tidak ditemukan, contoh: {miss['path'].head(3).tolist()}")
        device = E7.pick_device(args.device)
        size = cfg["data"].get("cache_size")
        path_col = "path"
        if size and cfg["train"].get("use_cache", True):
            from src.tbx11k import cache_resized
            ext = cache_resized(ext, ext_dir / "cache", size)
            path_col = "path_cached"
        if args.verify_n > 0:
            vb = todo[todo["strategy"].isin(["classic_aug", "gan_gap100_aug"])]
            if len(vb):
                v = E7.verify_internal(vb.iloc[0], cfg, D, device, args.batch_size, workers, args.verify_n, log)
                save_json(v, out / "pipeline_check.json")
                if v.get("status") == "BERBEDA":
                    raise SystemExit(f"[!] Prediksi ulang test internal BERBEDA: {v}. Hentikan dan periksa.")
        t0 = time.time()
        for j, (_, r) in enumerate(todo.iterrows(), 1):
            model, c = E7.load_model(Path(r["checkpoint"]), names, device)
            p, y = E7.predict_df(model, c, ext, path_col, cfg, device, args.batch_size, workers)
            f = pred_dir / r["run_id"] / "predictions.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            pf = pd.DataFrame({"image_id": ext["image_id"], "label": y, **{f"prob_{n}": p[:, i] for i, n in enumerate(names)}})
            pf["pred"] = p.argmax(1)
            pf.to_csv(f, index=False)
            log.info(f"[{j}/{len(todo)}] {r['run_id']} | {time.time() - t0:.0f} dtk")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------- metrik per run: internal (test TBX11K) & eksternal
    sub_lab = f"{args.subgroup_col}={args.sensitivity_subset.upper()}"
    subs = E7.subsets(ext, args.subgroup_col)
    rows = []
    for _, r in runs.iterrows():
        key = {kk: r[kk] for kk in ("run_id", "ratio", "strategy", "model", "seed")}
        tp = Path(r["run_dir"]) / "test_predictions.csv"
        if tp.exists():
            t = pd.read_csv(tp)
            rows.append({**key, "dataset": "internal",
                         **metrics_from_probs(t[[f"prob_{n}" for n in names]].values, t["label"].values.astype(int), tb, k)})
        ef = pred_dir / r["run_id"] / "predictions.csv"
        if ef.exists():
            pf = pd.read_csv(ef).set_index("image_id").reindex(ext["image_id"])
            prob, y = pf[[f"prob_{n}" for n in names]].values, ext["label"].values
            for lab, sname in (("external", "all"), ("external_PA", sub_lab)):
                if sname in subs:
                    ix = subs[sname]
                    rows.append({**key, "dataset": lab, **metrics_from_probs(prob[ix], y[ix], tb, k)})
    per = pd.DataFrame(rows)
    if per.empty:
        raise SystemExit("Belum ada hasil. Latih run baru dulu (03_run_experiments.py).")
    per.to_csv(out / "aug_control_per_run.csv", index=False)
    rnum = ratio_numeric(D["splits"], design)

    rep = head[:]
    allR, allS = [], []
    for ds, title in (("internal", "TEST INTERNAL (TBX11K)"), ("external", "EKSTERNAL RSUD Haji - semua citra (UTAMA)"),
                      ("external_PA", f"EKSTERNAL RSUD Haji - {sub_lab} (sensitivitas)")):
        if ds not in set(per["dataset"]):
            continue
        R, S, ratios = contrast_tables(per, rnum, ds)
        allR.append(R); allS.append(S)
        rep.append("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        d = per[per["dataset"] == ds]
        for m in PRIM + ["tb_auc"]:
            t = d.groupby(["strategy", "ratio"])[m].apply(lambda v: "{:.3f} [{:.3f}, {:.3f}] n={}".format(*mean_ci(v)))
            rep.append(f"\n{m} per strategi (rata-rata [CI 95%]):\n"
                       + t.unstack().reindex(index=STRATS, columns=ratios).to_string())
        for kid, a, b, desc in CONTRASTS:
            rr = R[(R["contrast"] == kid) & R["metric"].isin(PRIM + ["tb_auc"])] if len(R) else R
            ss = S[(S["contrast"] == kid) & S["metric"].isin(PRIM + ["tb_auc"])] if len(S) else S
            if rr is None or rr.empty:
                continue
            rep.append(f"\n{kid} ({desc}): Δ = {a} − {b}")
            cell = rr.assign(v=[f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (f" p_holm={ph:.3f}" if pd.notna(ph) else "")
                                for mu, lo, hi, ph in zip(rr["mean_diff"], rr["ci95_lo"], rr["ci95_hi"], rr["p_holm"])])
            rep.append(cell.pivot(index="metric", columns="ratio", values="v").reindex(columns=ratios).to_string())
            if len(ss):
                rep.append("regresi Δ ~ log2(rasio) + model (HC3):\n" + ss[["metric", "diff_at_orig", "orig_lo", "orig_hi",
                           "slope_per_doubling", "slope_lo", "slope_hi", "p_slope", "p_slope_holm"]].to_string(index=False, **FMT))
    if allR:
        pd.concat(allR, ignore_index=True).to_csv(out / "aug_control_by_ratio.csv", index=False)
    if allS:
        pd.concat(allS, ignore_index=True).to_csv(out / "aug_control_slopes.csv", index=False)
    n_new = runs[runs["strategy"].isin(["classic_aug", "gan_gap100_aug"])]
    if not n_new["trained"].all():
        rep.append(f"\n[!] Run baru belum lengkap: {int(n_new['trained'].sum())}/{len(n_new)} selesai. Hasil di atas sementara.")

    # ---------- gambar: nilai absolut per strategi vs rasio (internal | eksternal)
    dsets = [x for x in ("internal", "external") if x in set(per["dataset"])]
    mets = ["tb_recall", "tb_auc", "macro_f1"]
    fig, axes = P.plt.subplots(len(dsets), 3, figsize=(12, 3.3 * len(dsets)), squeeze=False)
    for i, ds in enumerate(dsets):
        d = per[per["dataset"] == ds]
        ratios = [r for r in ratio_order(d["ratio"].unique()) if r in rnum]
        x = {r: np.log2(rnum[r] / rnum["orig"]) for r in ratios}
        for j, m in enumerate(mets):
            ax = axes[i, j]
            for q, s in enumerate(STRATS):
                g = d[d["strategy"] == s]
                rr = [r for r in ratios if (g["ratio"] == r).any()]
                if not rr:
                    continue
                mu, lo, hi = map(np.array, zip(*[mean_ci(g[g["ratio"] == r][m])[:3] for r in rr]))
                st = STYLE[s]
                ax.errorbar(np.array([x[r] for r in rr]) + (q - 2) * 0.04, mu, yerr=np.vstack([mu - lo, hi - mu]),
                            color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"] or st["color"],
                            mec=st["color"], ms=5, lw=1.4, capsize=2, label=st["label"])
            ax.set_xticks([x[r] for r in ratios], F06.xlabels(ratios, rnum))
            ax.set_title(("Internal (TBX11K): " if ds == "internal" else "External (hospital): ") + LABELS[m])
            ax.grid(axis="y", alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    P.save(fig, out / "figA1_aug_control")

    txt = "\n".join(rep)
    (out / "aug_control_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'aug_control_report.txt'}")


if __name__ == "__main__":
    main()
