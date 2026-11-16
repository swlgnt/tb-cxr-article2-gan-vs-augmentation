#!/usr/bin/env python
"""Langkah R12 (desain rasio, artikel 2): VALIDASI EKSTERNAL pada data rumah sakit (RSUD Haji).

File baru; tidak mengubah 07_evaluate_external.py maupun kode lain. Model TIDAK dilatih ulang.

RENCANA ANALISIS (ditetapkan 11 Nov 2026, SEBELUM hasil eksternal dilihat)
  Model      : semua run artikel 2 (rasio orig/10/20/50 × 7 strategi × 2 model × 5 seed = 280), dibekukan.
               Checkpoint run rasio orig yang diimpor tanpa best.pt dicari di folder artikel 1 (work/).
  Pra-proses : identik dengan data latih/test TBX11K (cache sisi terpendek = data.cache_size, lalu resize ke
               ukuran input model). Kecocokan dicek ulang pada sebagian citra test internal (lihat --verify-n).
  Keputusan  : UTAMA = argmax (sama dengan analisis internal). Tidak ada yang dipilih/diatur memakai data
               eksternal: ambang & koreksi prior berasal dari data latih/validasi TBX11K.
  Metrik     : primer TB recall & macro-F1 (Holm di antara keduanya, sama dengan 05b); juga TB specificity,
               TB precision, TB AUC (one-vs-rest), balanced accuracy, MCC.
  Pertanyaan : E-H1/E-H2 = H1/H2 artikel 2 diulang pada data eksternal (fungsi model_m1/model_m2 dari
               05b_statistical_tests_ratio.py, tanpa perubahan): gain Δ = strategi − baseline pada (rasio, model,
               seed) yang sama; M1 Δ ~ metode × dosis × log2(rasio); M2 Δ ~ strategi × log2(rasio); efek tetap
               blok untuk pembandingan antar strategi; ART ANOVA; Wilcoxon per rasio + Holm.
               + kesesuaian pola internal vs eksternal (Spearman antar 24 sel rasio × strategi pada gain rata-rata).
  Subkelompok: proyeksi (kolom --subgroup-col, bawaan 'projection'); PA = analisis sensitivitas yang ditetapkan
               (foto PA paling mirip TBX11K). AP dilaporkan deskriptif.
  Sekunder   : (S1) transfer ambang: aturan prior_shift & spec_0.99 (ambang dari validasi TBX11K) diterapkan apa
               adanya -> spesifisitas TB eksternal yang tercapai vs target; (S2) diskriminasi tanpa ambang:
               TB AUC dan SPESIFISITAS TB PADA SENSITIVITAS 0,90 (titik ROC; ambang memakai label eksternal ->
               HANYA ukuran diskriminasi, bukan aturan pakai). 0,90 mengikuti target minimum WHO untuk tes triase
               TB (sensitivitas >= 90%, spesifisitas >= 70%); proporsi run/ensemble yang memenuhi kedua target
               dilaporkan; (S3) ensemble per rasio × strategi (rata-rata probabilitas 10 run), CI bootstrap per
               citra, DeLong TB AUC strategi vs baseline + Holm.
  Catatan    : tidak ada ID pasien -> CI bootstrap per citra (1 citra = 1 pemeriksaan).

Urutan pakai (Anaconda Prompt, folder proyek, setelah tahap 3 / 04b_aggregate_ratio.py):
  python 07b_external_ratio.py --config config_ratio.yaml --csv data/RSUD_Haji/data.csv --name rsud_haji --check
  python 07b_external_ratio.py --config config_ratio.yaml --csv data/RSUD_Haji/data.csv --name rsud_haji
  python 07b_external_ratio.py ... --no-predict      # hanya analisis ulang dari prediksi yang sudah tersimpan
Prediksi tersimpan per run; bila terhenti, jalankan ulang perintah yang sama (run yang selesai dilewati).

CSV eksternal: kolom 'path' (relatif terhadap folder CSV atau absolut) dan 'label' (0..k-1 sesuai
data.class_names) atau 'label_source' (nama kelas). Kolom opsional: projection (AP/PA).
Keluaran: <work_dir>/results/external/<name>/  external_report.txt, ext_per_run.csv, ext_gain.csv,
          ext_m1_*.csv, ext_m2_*.csv, ext_art_anova.csv, ext_wilcoxon.csv, ext_internal_vs_external.csv,
          ext_threshold_transfer.csv, ext_ensemble.csv, ext_ensemble_delong.csv, checkpoint_status.csv,
          runs/<run_id>/predictions.csv, figures/figE*.png/.pdf
"""
import argparse
import importlib
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from src import plotting as P
from src.ratio_utils import annotate, art_anova, compute_gain, mean_ci, ratio_numeric, ratio_order
from src.stat_tests import delong_test, holm, paired_wilcoxon
from src.utils import get_dirs, get_logger, load_config, load_json, save_json

S05 = importlib.import_module("05b_statistical_tests_ratio")   # model_m1, model_m2 (tidak diubah)
T11 = importlib.import_module("11_threshold_analysis")         # pred_metrics, spec_threshold, tb_threshold_pred
F06 = importlib.import_module("06b_make_figures_ratio")        # STYLE, gain_panel, xlabels, LABELS

FMT = {"float_format": lambda x: f"{x:.4f}"}
METRICS = ["tb_recall", "macro_f1", "tb_specificity", "tb_precision", "tb_auc", "balanced_accuracy", "mcc"]
RULES = ["default", "prior_shift", "spec_0.99"]
TPP_SENS, TPP_SPEC = 0.90, 0.70  # S2: target minimum WHO untuk tes triase TB
KEY_S2 = f"spec_at_sens_{TPP_SENS}"
BOOT_METRICS = ["tb_recall", "tb_specificity", "tb_auc", "macro_f1", KEY_S2]


# ----------------------------------------------------------------------------- data eksternal
def load_external(csv: Path, names: list[str], subgroup_col: str) -> pd.DataFrame:
    ext = pd.read_csv(csv, encoding="utf-8-sig")
    if "path" not in ext:
        raise SystemExit(f"CSV {csv} tidak punya kolom 'path'.")
    if "label_source" in ext:
        bad = set(ext["label_source"]) - set(names)
        if bad:
            raise SystemExit(f"label_source tidak dikenal: {sorted(bad)} (harus salah satu dari {names}).")
        ls = ext["label_source"].map({c: i for i, c in enumerate(names)})
        if "label" in ext and (ext["label"].astype(int) != ls).any():
            raise SystemExit("Kolom 'label' dan 'label_source' tidak konsisten. Periksa CSV.")
        ext["label"] = ls
    if "label" not in ext:
        raise SystemExit("CSV butuh kolom 'label' (0..k-1) atau 'label_source' (nama kelas).")
    ext["label"] = ext["label"].astype(int)
    if not ext["label"].between(0, len(names) - 1).all():
        raise SystemExit(f"Nilai label di luar 0..{len(names) - 1}.")
    base = csv.parent
    ext["path"] = [str(p if Path(p).is_absolute() else (base / p).resolve()) for p in ext["path"]]
    ext["image_id"] = [Path(p).stem for p in ext["path"]]
    if ext["image_id"].duplicated().any():  # nama file sama di folder kelas berbeda -> sertakan nama folder
        ext["image_id"] = [f"{Path(p).parent.name}__{Path(p).stem}" for p in ext["path"]]
    if ext["image_id"].duplicated().any():
        raise SystemExit(f"Path citra ganda di CSV: {ext.loc[ext['image_id'].duplicated(), 'path'].head().tolist()}")
    if subgroup_col and subgroup_col in ext:
        ext[subgroup_col] = ext[subgroup_col].astype(str).str.strip().str.upper()
    return ext.reset_index(drop=True)


# ----------------------------------------------------------------------------- checkpoint
def find_checkpoint(run_dir: Path, run_id: str, D: dict, cfg: dict, cfg_dir: Path):
    """best.pt di folder run; bila run orig diimpor tanpa bobot -> folder artikel 1 (meta / ratio_study)."""
    cands = [run_dir / "best.pt"]
    mf = run_dir / "metrics.json"
    meta = load_json(mf)["meta"] if mf.exists() else {}
    sid = meta.get("imported_from_run_id")
    if sid:
        if meta.get("imported_from_dir"):
            cands.append(Path(meta["imported_from_dir"]) / "best.pt")
        src = cfg.get("ratio_study", {}).get("source_work_dir")
        if src:
            s = Path(src)
            s = s if s.is_absolute() else (cfg_dir / s)
            cands.append(s / "results" / "runs" / sid / "best.pt")
    for c in cands:
        if c.exists():
            return c, ("run" if c == cands[0] else "artikel1")
    return None, "TIDAK ADA"


def list_runs(cfg: dict, D: dict, cfg_dir: Path) -> pd.DataFrame:
    allf = D["tables"] / "all_runs.csv"
    if not allf.exists():
        raise SystemExit("all_runs.csv belum ada. Jalankan dulu tahap 3 (04b_aggregate_ratio.py).")
    runs = pd.read_csv(allf)
    ex = cfg["experiment"]
    runs = runs[runs["model"].isin(ex["models"]) & runs["strategy"].isin(ex["strategies"])
                & (runs["design"] == cfg["imbalance"]["design"])].copy()
    rows = []
    for _, r in runs.iterrows():
        rd = Path(str(r["run_dir"]))
        if not (rd / "metrics.json").exists():
            rd = D["runs"] / r["run_id"]  # all_runs.csv dibuat di PC lain -> pakai folder runs PC ini
        ck, where = find_checkpoint(rd, r["run_id"], D, cfg, cfg_dir)
        rows.append({"run_id": r["run_id"], "ratio": str(r["ratio"]), "strategy": r["strategy"], "model": r["model"],
                     "seed": int(r["seed"]), "run_dir": str(rd), "checkpoint": str(ck) if ck else "",
                     "checkpoint_from": where, "has_val_pred": (rd / "val_predictions.csv").exists()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- prediksi
def pick_device(arg: str):
    import torch
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ck: Path, names, device):
    import torch
    from src.models import build_model
    c = torch.load(ck, map_location="cpu", weights_only=False)
    if list(c.get("class_names", names)) != list(names):
        raise SystemExit(f"class_names di {ck} = {c.get('class_names')} berbeda dengan config {names}.")
    model, _ = build_model(c["timm_name"], len(names), pretrained=False)
    model.load_state_dict(c["model"])
    return model.to(device).eval(), c


def amp_of(cfg, device):
    """AMP sama dengan evaluasi saat pelatihan (hanya CUDA), agar prediksi sebanding dengan test internal."""
    import torch
    t = cfg["train"]
    if not t.get("amp") or device.type != "cuda":
        return None
    return torch.bfloat16 if t.get("amp_dtype") == "bf16" else torch.float16


def predict_df(model, c, df, path_col, cfg, device, bs, workers):
    from torch.utils.data import DataLoader
    from src.dataset import CXRDataset, build_transforms
    from src.trainer import predict
    tf = build_transforms(c["img_size"], False, False, cfg["augmentation"], c["mean"], c["std"],
                          cfg["data"].get("clahe"), cfg["data"])
    dl = DataLoader(CXRDataset(df, tf, path_col), batch_size=bs, num_workers=workers, shuffle=False)
    p, y, i, _ = predict(model, dl, device, amp_of(cfg, device))
    order = np.argsort(i)
    return p[order], y[order]


def verify_internal(run: pd.Series, cfg, D, device, bs, workers, n, log) -> dict:
    """Prediksi ulang n citra test internal dengan pipeline ini; bandingkan dengan test_predictions.csv tersimpan.
    Menangkap salah checkpoint / pra-proses berbeda sebelum 280 run dijalankan."""
    names = cfg["data"]["class_names"]
    tp = Path(run["run_dir"]) / "test_predictions.csv"
    if not tp.exists() or not run["checkpoint"]:
        return {"status": "dilewati (test_predictions.csv atau checkpoint tidak ada)"}
    t = pd.read_csv(tp).head(n).copy()
    idx_f = D["data"] / "index.csv"
    t["path_use"] = t["path"]
    if idx_f.exists():
        idx = pd.read_csv(idx_f)
        if "path_cached" in idx:
            m = dict(zip(idx["image_id"], idx["path_cached"]))
            t["path_use"] = [m.get(i, p) for i, p in zip(t["image_id"], t["path"])]
    t = t[t["path_use"].map(lambda p: Path(p).exists())]
    if t.empty:
        return {"status": "dilewati (citra test internal tidak ditemukan di PC ini)"}
    model, c = load_model(Path(run["checkpoint"]), names, device)
    p, _ = predict_df(model, c, t.reset_index(drop=True), "path_use", cfg, device, bs, workers)
    old = t[[f"prob_{k}" for k in names]].values
    dmax = float(np.abs(p - old).max())
    agree = float((p.argmax(1) == old.argmax(1)).mean())
    ok = dmax < 0.02 and agree >= 0.99  # toleransi kecil: AMP fp16 / perbedaan versi pustaka
    res = {"run_id": run["run_id"], "n": int(len(t)), "max_abs_diff_prob": dmax, "argmax_agreement": agree,
           "status": "OK" if ok else "BERBEDA"}
    log.info(f"Verifikasi pipeline pada test internal: {res}")
    return res


# ----------------------------------------------------------------------------- metrik
def tb_auc(y, prob, tb):
    yb = (y == tb).astype(int)
    return float(roc_auc_score(yb, prob[:, tb])) if 0 < yb.sum() < len(yb) else np.nan


def spec_at_sens(prob, y, tb, target=TPP_SENS) -> float:
    """Spesifisitas TB (TB vs bukan TB) pada ambang terbesar yang masih memberi sensitivitas TB >= target."""
    pos, neg = np.sort(prob[y == tb, tb])[::-1], prob[y != tb, tb]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    t = pos[int(np.ceil(target * len(pos))) - 1]
    return float((neg < t).mean())


def run_metrics(prob, y, names, tb, val, n_train) -> list[dict]:
    """Metrik per aturan keputusan. val = (prob_val, y_val) TBX11K atau None."""
    k = len(names)
    out = []
    preds = {"default": (prob.argmax(1), np.nan)}
    if n_train is not None:
        n = np.asarray(n_train, float)
        if np.isfinite(n).all() and (n > 0).all():
            preds["prior_shift"] = ((prob / (n / n.sum())).argmax(1), np.nan)
    if val is not None:
        t = T11.spec_threshold(val[0], val[1], tb, 0.99)
        preds["spec_0.99"] = (T11.tb_threshold_pred(prob, t, tb), t)
    auc = tb_auc(y, prob, tb)
    s2 = spec_at_sens(prob, y, tb)
    for rule, (pred, thr) in preds.items():
        m = T11.pred_metrics(y, pred, k, tb)
        out.append({"rule": rule, **m, "tb_auc": auc, KEY_S2: s2, "threshold": thr})
    return out


def subsets(ext: pd.DataFrame, col: str) -> dict:
    s = {"all": np.arange(len(ext))}
    if col and col in ext:
        for v in sorted(ext[col].dropna().unique()):
            s[f"{col}={v}"] = np.nonzero((ext[col] == v).values)[0]
    return s


# ----------------------------------------------------------------------------- analisis gain (H1/H2)
def analyze_gain(df: pd.DataFrame, cfg: dict, rnum: dict, label: str, metrics: list[str], prim: list[str]):
    """df: satu baris per run (ratio, strategy, model, seed, metrik). Mengulang 05b (M1, M2, ART, Wilcoxon)."""
    A = cfg["analysis"]
    ref = A["reference_strategy"]
    d = annotate(df, cfg, rnum)
    ratios = [r for r in ratio_order(d["ratio"].unique()) if r in rnum]
    gain = compute_gain(d, metrics, ref)
    treat = [s for s in cfg["experiment"]["strategies"] if s != ref and s in set(gain["strategy"])]
    rep, out = [f"\n--- {label} ---  (run: {len(d)}, pasangan gain: {len(gain)})"], {"gain": gain.assign(analysis=label)}
    for m in prim:
        t = gain.groupby(["strategy", "ratio"])[f"gain_{m}"].apply(
            lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*mean_ci(v)[:3]))
        rep.append(f"Gain {m} (rata-rata [CI 95%]):\n" + t.unstack().reindex(index=treat, columns=ratios).to_string())
    t1, s1, r2, p2, o2 = [], [], [], [], []
    for m in metrics:
        o = S05.model_m1(gain, m)
        if o is not None and len(o[0]):
            t1.append(o[0]); s1.append(o[1])
        o = S05.model_m2(gain, m, treat)
        if o is not None:
            r2.append(o[0]); p2.append(o[1]); o2.append(o[2])
    if t1:
        T1, S1 = pd.concat(t1, ignore_index=True), pd.concat(s1, ignore_index=True)
        h1 = (T1["term"] == "method × log2r (H1)") & T1["metric"].isin(prim)
        T1.loc[h1, "p_holm_primary"] = holm(T1.loc[h1, "p_value"].values)
        out["m1_tests"], out["m1_slopes"] = T1.assign(analysis=label), S1.assign(analysis=label)
        rep.append("E-H1 (M1, method × log2r; estimate = kemiringan GAN − klasik):\n"
                   + T1[h1][["metric", "estimate", "ci95_lo", "ci95_hi", "p_value", "p_holm_primary"]]
                   .to_string(index=False, **FMT))
    else:
        rep.append("E-H1: tidak bisa diuji (butuh klasik & GAN 50/100% di >= 2 rasio).")
    if o2:
        O2 = pd.DataFrame(o2)
        pm = O2["metric"].isin(prim)
        O2.loc[pm, "p_holm_primary"] = holm(O2.loc[pm, "p_value"].values)
        R2, P2 = pd.concat(r2, ignore_index=True), pd.concat(p2, ignore_index=True)
        out["m2_omnibus"], out["m2_slopes"], out["m2_pairs"] = (O2.assign(analysis=label), R2.assign(analysis=label),
                                                                P2.assign(analysis=label))
        rep.append("E-H2 (M2, kemiringan semua strategi sama):\n"
                   + O2[pm][["metric", "statistic", "df", "p_value", "p_holm_primary", "lack_of_fit_p"]]
                   .to_string(index=False, **FMT))
        for m in prim:
            sl = R2[(R2["metric"] == m) & (R2["quantity"] == "slope_per_doubling")]
            rep.append(f"[{m}] kemiringan gain per kelipatan dua rasio:\n"
                       + sl[["strategy", "estimate", "ci95_lo", "ci95_hi", "p_value"]].to_string(index=False, **FMT))
    # ART
    art = []
    for m in prim:
        g = gain.copy()
        g["y"] = g[f"gain_{m}"]
        d1 = g[g["method"].isin(["classic", "gan"]) & g["dose_pct"].isin([50, 100])].copy()
        if len(d1):
            full = d1.groupby("ratio")["strategy"].nunique()
            d1 = d1[d1["ratio"].isin(full[full == d1["strategy"].nunique()].index)]
        if len(d1) and d1["ratio"].nunique() >= 2:
            d1["dose"] = d1["dose_pct"].astype(int)
            a = art_anova(d1, "y", ["method", "dose", "ratio", "model"],
                          [("method",), ("dose",), ("ratio",), ("method", "ratio")])
            art.append(a.assign(metric=m, model_family="M1"))
        d2 = g[g["strategy"].isin(treat)]
        allr = d2.groupby("strategy")["ratio"].nunique()
        d2 = d2[d2["strategy"].isin(allr[allr == d2["ratio"].nunique()].index)]
        if d2["ratio"].nunique() >= 2 and d2["strategy"].nunique() >= 2:
            a = art_anova(d2, "y", ["strategy", "ratio", "model"], [("strategy",), ("ratio",), ("strategy", "ratio")])
            art.append(a.assign(metric=m, model_family="M2"))
    if art:
        ART = pd.concat(art, ignore_index=True)
        out["art"] = ART.assign(analysis=label)
        rep.append("ART ANOVA (ketahanan):\n" + ART[["metric", "model_family", "effect", "F", "p_value"]]
                   .to_string(index=False, **FMT))
    # Wilcoxon per rasio
    wr = []
    for r in ratios:
        for m in prim:
            w = paired_wilcoxon(d[d["ratio"] == r], ["model", "seed"], "strategy", m, ref)
            if len(w):
                wr.append(w.assign(ratio=r))
    if wr:
        W = pd.concat(wr, ignore_index=True)
        out["wilcoxon"] = W.assign(analysis=label)
        sig = W[W["p_holm"] < 0.05]
        rep.append("Wilcoxon strategi vs baseline per rasio (Holm per rasio × metrik): "
                   + (f"{len(sig)} signifikan:\n" + sig[["ratio", "metric", "treatment", "mean_diff", "p_holm"]]
                      .to_string(index=False, **FMT) if len(sig) else "tidak ada yang signifikan."))
    return rep, out


# ----------------------------------------------------------------------------- utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--csv", required=True, help="CSV data eksternal (mis. data/RSUD_Haji/data.csv)")
    ap.add_argument("--name", default="rsud_haji")
    ap.add_argument("--subgroup-col", default="projection")
    ap.add_argument("--sensitivity-subset", default="PA", help="nilai subgroup-col untuk analisis sensitivitas")
    ap.add_argument("--check", action="store_true", help="hanya periksa data & checkpoint, tanpa prediksi")
    ap.add_argument("--no-predict", action="store_true", help="lewati prediksi; analisis dari prediksi tersimpan")
    ap.add_argument("--overwrite", action="store_true", help="prediksi ulang run yang sudah punya prediksi")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--verify-n", type=int, default=128, help="jumlah citra test internal untuk cek pipeline (0 = lewati)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config(args.config)
    cfg_dir = Path(args.config).resolve().parent
    D = get_dirs(cfg)
    out = D["external"] / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("extr", str(D["logs"] / f"07b_external_{args.name}.log"))
    names = cfg["data"]["class_names"]
    tb = names.index(cfg["data"]["minority_class"])
    A = cfg["analysis"]
    prim = A.get("primary_metrics", ["macro_f1", "tb_recall"])
    workers = cfg["train"].get("num_workers", 0) if args.workers is None else args.workers

    # ---------- 0. data & checkpoint
    ext = load_external(Path(args.csv), names, args.subgroup_col)
    miss = ext[~ext["path"].map(lambda p: Path(p).exists())]
    rep = ["VALIDASI EKSTERNAL - DESAIN RASIO (artikel 2)   rencana analisis: lihat docstring (ditetapkan 11 Nov 2026)",
           f"Data: {args.csv} | {len(ext)} citra | per kelas: "
           + ", ".join(f"{c} {int((ext['label'] == i).sum())}" for i, c in enumerate(names))]
    if args.subgroup_col in ext:
        rep.append(f"{args.subgroup_col} per kelas:\n"
                   + pd.crosstab(ext["label"].map(dict(enumerate(names))), ext[args.subgroup_col])
                   .reindex(names).to_string())
    if len(miss):
        rep.append(f"[!] {len(miss)} citra TIDAK DITEMUKAN, contoh: {miss['path'].head(3).tolist()}")
    runs = list_runs(cfg, D, cfg_dir)
    runs.to_csv(out / "checkpoint_status.csv", index=False)
    stat = runs.assign(ok=runs["checkpoint"] != "").groupby(["ratio", "strategy"])["ok"].agg(
        lambda v: f"{int(v.sum())}/{len(v)}").unstack()
    rep.append(f"Run artikel 2: {len(runs)} | checkpoint ditemukan: {int((runs['checkpoint'] != '').sum())} "
               f"(dari folder run {int((runs['checkpoint_from'] == 'run').sum())}, dari artikel 1 "
               f"{int((runs['checkpoint_from'] == 'artikel1').sum())}) | val_predictions ada: {int(runs['has_val_pred'].sum())}")
    rep.append("Checkpoint per rasio × strategi (ditemukan/total):\n"
               + stat.reindex(index=ratio_order(stat.index),
                              columns=[x for x in cfg["experiment"]["strategies"] if x in stat.columns]).to_string())
    print("\n".join(rep))
    if args.check:
        if len(miss):
            log.warning("Ada citra yang tidak ditemukan: perbaiki path di CSV sebelum menjalankan prediksi.")
        log.info(f"Pemeriksaan selesai. Daftar lengkap: {out / 'checkpoint_status.csv'}")
        return
    if len(miss) and not args.no_predict:
        raise SystemExit(f"{len(miss)} citra tidak ditemukan. Jalankan --check dan perbaiki CSV/folder citra.")

    # ---------- 1. prediksi
    pred_dir = out / "runs"
    if not args.no_predict:
        import torch
        device = pick_device(args.device)
        log.info(f"Perangkat: {device}")
        size = cfg["data"].get("cache_size")
        path_col = "path"
        if size and cfg["train"].get("use_cache", True):
            from src.tbx11k import cache_resized
            log.info(f"Cache citra eksternal (sisi terpendek {size} px, sama dengan data latih) ...")
            ext = cache_resized(ext, out / "cache", size)
            path_col = "path_cached"
        if args.verify_n > 0:
            vb = runs[(runs["strategy"] == A["reference_strategy"]) & (runs["checkpoint"] != "")]
            vres = verify_internal(vb.iloc[0], cfg, D, device, args.batch_size, workers, args.verify_n, log) if len(vb) \
                else {"status": "dilewati (tidak ada checkpoint baseline)"}
            save_json(vres, out / "pipeline_check.json")
            if vres.get("status") == "BERBEDA":
                raise SystemExit(f"[!] Prediksi ulang test internal BERBEDA dari yang tersimpan: {vres}. "
                                 "Pra-proses/checkpoint tidak cocok; hentikan dan periksa sebelum melanjutkan.")
        todo = runs[runs["checkpoint"] != ""]
        t0 = time.time()
        for j, (_, r) in enumerate(todo.iterrows(), 1):
            f = pred_dir / r["run_id"] / "predictions.csv"
            if f.exists() and not args.overwrite:
                continue
            model, c = load_model(Path(r["checkpoint"]), names, device)
            p, y = predict_df(model, c, ext, path_col, cfg, device, args.batch_size, workers)
            f.parent.mkdir(parents=True, exist_ok=True)
            pf = pd.DataFrame({"image_id": ext["image_id"], "label": y, **{f"prob_{k}": p[:, i] for i, k in enumerate(names)}})
            pf["pred"] = p.argmax(1)
            pf.to_csv(f, index=False)
            log.info(f"[{j}/{len(todo)}] {r['run_id']}: TB recall={float((pf['pred'][y == tb] == tb).mean()):.3f} "
                     f"| {time.time() - t0:.0f} dtk")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------- 2. metrik per run
    subs = subsets(ext, args.subgroup_col)
    rows = []
    for _, r in runs.iterrows():
        f = pred_dir / r["run_id"] / "predictions.csv"
        if not f.exists():
            continue
        pf = pd.read_csv(f).set_index("image_id").reindex(ext["image_id"])
        prob, y = pf[[f"prob_{k}" for k in names]].values, ext["label"].values
        rd = Path(r["run_dir"])
        val = None
        if (rd / "val_predictions.csv").exists():
            v = pd.read_csv(rd / "val_predictions.csv")
            val = (v[[f"prob_{k}" for k in names]].values, v["label"].values.astype(int))
        mf = rd / "metrics.json"
        n_train = load_json(mf)["meta"].get("n_train_per_class") if mf.exists() else None
        for sname, ix in subs.items():
            for m in run_metrics(prob[ix], y[ix], names, tb, val, n_train):
                rows.append({"run_id": r["run_id"], "ratio": r["ratio"], "strategy": r["strategy"], "model": r["model"],
                             "seed": r["seed"], "subset": sname, "n": len(ix), **m})
    per = pd.DataFrame(rows)
    if per.empty:
        raise SystemExit("Belum ada prediksi eksternal. Jalankan tanpa --no-predict.")
    per.to_csv(out / "ext_per_run.csv", index=False)
    n_pred = per["run_id"].nunique()
    rep.append(f"\nRun dengan prediksi eksternal: {n_pred}/{len(runs)}")
    if n_pred < len(runs):
        rep.append("[!] Analisis memakai run yang tersedia saja; H1/H2 sah hanya bila grid lengkap.")

    design = cfg["imbalance"]["design"]
    rnum = ratio_numeric(D["splits"], design)
    ref = A["reference_strategy"]

    def sec(t):
        rep.append("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

    # ---------- 3. internal vs eksternal (deskriptif) + kesesuaian pola
    sec("A. PERFORMA INTERNAL (test TBX11K) vs EKSTERNAL, aturan argmax, semua citra (rata-rata [CI 95%] atas 10 run)")
    internal = annotate(pd.read_csv(D["tables"] / "all_runs.csv"), cfg, rnum)
    internal = internal[internal["run_id"].isin(runs["run_id"])]
    main_ext = per[(per["subset"] == "all") & (per["rule"] == "default")]
    ratios = [r for r in ratio_order(main_ext["ratio"].unique()) if r in rnum]
    strat_order = [s for s in cfg["experiment"]["strategies"] if s in set(main_ext["strategy"])]
    cmp_rows = []
    for (r, s), g in main_ext.groupby(["ratio", "strategy"]):
        gi = internal[(internal["ratio"].astype(str) == r) & (internal["strategy"] == s)]
        row = {"ratio": r, "strategy": s, "n_runs": len(g)}
        for m in ["tb_recall", "tb_specificity", "tb_auc", "macro_f1"]:
            row[f"int_{m}"] = gi[m].mean() if m in gi else np.nan
            mu, lo, hi, _ = mean_ci(g[m])
            row.update({f"ext_{m}": mu, f"ext_{m}_lo": lo, f"ext_{m}_hi": hi})
        cmp_rows.append(row)
    CMP = pd.DataFrame(cmp_rows)
    CMP.to_csv(out / "ext_internal_vs_external.csv", index=False)
    b = CMP[CMP["strategy"] == ref].set_index("ratio").reindex(ratios)
    show = pd.DataFrame({m: [f"{b.loc[r, f'int_{m}']:.3f} -> {b.loc[r, f'ext_{m}']:.3f} "
                             f"[{b.loc[r, f'ext_{m}_lo']:.3f}, {b.loc[r, f'ext_{m}_hi']:.3f}]" for r in ratios]
                         for m in ["tb_recall", "tb_specificity", "tb_auc", "macro_f1"]}, index=ratios)
    rep.append("BASELINE, internal -> eksternal [CI 95% eksternal]:\n" + show.to_string())
    for m in prim:
        t = CMP.pivot(index="strategy", columns="ratio", values=f"ext_{m}").reindex(index=strat_order, columns=ratios)
        rep.append(f"\nEksternal {m} per strategi:\n" + t.to_string(float_format=lambda x: f"{x:.3f}"))
    # kesesuaian pola gain
    gi = compute_gain(internal.assign(ratio=internal["ratio"].astype(str)), prim, ref)
    ge = compute_gain(annotate(main_ext.copy(), cfg, rnum), prim, ref)
    conc = []
    for m in prim:
        a = gi.groupby(["ratio", "strategy"])[f"gain_{m}"].mean()
        e = ge.groupby(["ratio", "strategy"])[f"gain_{m}"].mean()
        j = pd.concat([a.rename("int"), e.rename("ext")], axis=1).dropna()
        if len(j) >= 3:
            rho, p = stats.spearmanr(j["int"], j["ext"])
            conc.append({"metric": m, "n_cells": len(j), "spearman_rho": rho, "p_value": p})
    if conc:
        rep.append("\nKesesuaian pola gain internal vs eksternal (Spearman antar sel rasio × strategi):\n"
                   + pd.DataFrame(conc).to_string(index=False, **FMT))

    # ---------- 4. analisis utama & sensitivitas
    sec("B. ANALISIS UTAMA EKSTERNAL - E-H1/E-H2 (argmax, semua citra; metode sama dengan 05b)")
    parts = {}
    metrics = METRICS
    r_, o_ = analyze_gain(main_ext.drop(columns=["subset", "rule"]), cfg, rnum, "utama: semua citra, argmax", metrics, prim)
    rep += r_
    parts["main"] = o_
    sub_lab = f"{args.subgroup_col}={args.sensitivity_subset.upper()}"
    if sub_lab in subs:
        sec(f"C. ANALISIS SENSITIVITAS - hanya {sub_lab} (ditetapkan sebelumnya)")
        d = per[(per["subset"] == sub_lab) & (per["rule"] == "default")].drop(columns=["subset", "rule"])
        r_, o_ = analyze_gain(d, cfg, rnum, f"sensitivitas: {sub_lab}, argmax", metrics, prim)
        rep += r_
        parts["sens"] = o_
    sec(f"D. SEKUNDER S2 - diskriminasi: spesifisitas TB pada sensitivitas {TPP_SENS} (target WHO tes triase: "
        f"sensitivitas >= {TPP_SENS:.0%}, spesifisitas >= {TPP_SPEC:.0%}; ambang dari label eksternal -> ukuran "
        "diskriminasi, BUKAN aturan pakai)")
    d = main_ext.drop(columns=["subset", "rule"]).copy()
    t = d.groupby(["strategy", "ratio"])[KEY_S2].apply(
        lambda v: "{:.3f} [{:.3f}, {:.3f}] ({:.0%} run >= {:.2f})".format(*mean_ci(v)[:3], (v >= TPP_SPEC).mean(), TPP_SPEC))
    rep.append(f"{KEY_S2} per run (rata-rata [CI 95%], proporsi run yang memenuhi target WHO):\n"
               + t.unstack().reindex(index=strat_order, columns=ratios).to_string())
    r_, o_ = analyze_gain(d, cfg, rnum, f"S2: {KEY_S2} & TB AUC", [KEY_S2, "tb_auc"], [KEY_S2, "tb_auc"])
    rep += r_
    parts["s2"] = o_
    for k_, name_ in (("gain", "ext_gain"), ("m1_tests", "ext_m1_tests"), ("m1_slopes", "ext_m1_slopes"),
                      ("m2_omnibus", "ext_m2_omnibus"), ("m2_slopes", "ext_m2_slopes"), ("m2_pairs", "ext_m2_pairs"),
                      ("art", "ext_art_anova"), ("wilcoxon", "ext_wilcoxon")):
        fr = [p[k_] for p in parts.values() if k_ in p]
        if fr:
            pd.concat(fr, ignore_index=True).to_csv(out / f"{name_}.csv", index=False)

    # ---------- 5. transfer ambang
    sec("E. SEKUNDER S1 - transfer aturan keputusan dari TBX11K (baseline; semua citra)")
    tt = per[(per["subset"] == "all") & (per["strategy"] == ref)]
    rows = []
    for (r, rule), g in tt.groupby(["ratio", "rule"]):
        row = {"ratio": r, "rule": rule, "n_runs": len(g)}
        for m in ["tb_recall", "tb_specificity", "tb_precision", "macro_f1"]:
            mu, lo, hi, _ = mean_ci(g[m])
            row.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
    TT = pd.DataFrame(rows)
    TT.to_csv(out / "ext_threshold_transfer.csv", index=False)
    for m in ["tb_recall", "tb_specificity"]:
        t = TT.pivot(index="rule", columns="ratio", values=m).reindex(index=[x for x in RULES if x in set(TT["rule"])],
                                                                     columns=ratios)
        rep.append(f"\n{m} baseline per aturan:\n" + t.to_string(float_format=lambda x: f"{x:.3f}"))
    rep.append("spec_0.99 = ambang yang memberi spesifisitas TB 0,99 di validasi TBX11K; spesifisitas eksternal yang\n"
               "tercapai menunjukkan apakah titik operasi itu bertahan di rumah sakit lain.")

    # ---------- 6. ensemble
    sec("F. SEKUNDER S3 - ensemble per rasio × strategi (rata-rata probabilitas run; CI bootstrap per citra)")
    rng = np.random.default_rng(2026)
    y = ext["label"].values
    ens, probs = [], {}
    for (r, s), g in runs.groupby(["ratio", "strategy"]):
        fs = [pred_dir / x / "predictions.csv" for x in g["run_id"] if (pred_dir / x / "predictions.csv").exists()]
        if not fs:
            continue
        p = np.mean([pd.read_csv(f).set_index("image_id").reindex(ext["image_id"])[[f"prob_{k}" for k in names]].values
                     for f in fs], axis=0)
        probs[(r, s)] = p
        m = T11.pred_metrics(y, p.argmax(1), len(names), tb)
        m["tb_auc"] = tb_auc(y, p, tb)
        m[KEY_S2] = spec_at_sens(p, y, tb)
        row = {"ratio": r, "strategy": s, "n_runs": len(fs), **{k: m[k] for k in BOOT_METRICS}}
        boot = {k: [] for k in BOOT_METRICS}
        for _ in range(args.n_boot):
            ix = rng.integers(0, len(y), len(y))
            mb = T11.pred_metrics(y[ix], p[ix].argmax(1), len(names), tb)
            mb["tb_auc"] = tb_auc(y[ix], p[ix], tb)
            mb[KEY_S2] = spec_at_sens(p[ix], y[ix], tb)
            for k in BOOT_METRICS:
                boot[k].append(mb[k])
        for k in BOOT_METRICS:
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(boot[k], [2.5, 97.5])
        ens.append(row)
    ENS = pd.DataFrame(ens)
    if len(ENS):
        ENS.to_csv(out / "ext_ensemble.csv", index=False)
        for k in ("tb_recall", KEY_S2):
            t = ENS.assign(v=[f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in zip(ENS[k], ENS[f"{k}_lo"], ENS[f"{k}_hi"])])
            rep.append(f"{k} ensemble [CI 95% bootstrap]:\n" + t.pivot(index="strategy", columns="ratio", values="v")
                       .reindex(index=strat_order, columns=ratios).to_string())
        dl = []
        yb = (y == tb).astype(int)
        for r in ratios:
            if (r, ref) not in probs:
                continue
            for s in strat_order:
                if s == ref or (r, s) not in probs:
                    continue
                d_ = delong_test(yb, probs[(r, s)][:, tb], probs[(r, ref)][:, tb])
                dl.append({"ratio": r, "strategy": s, **d_})
        if dl:
            DL = pd.DataFrame(dl)
            DL["p_holm"] = np.concatenate([holm(g["p_value"].values) for _, g in DL.groupby("ratio", sort=False)])
            DL.to_csv(out / "ext_ensemble_delong.csv", index=False)
            sig = DL[DL["p_holm"] < 0.05]
            rep.append("DeLong TB AUC ensemble strategi vs baseline (Holm per rasio): "
                       + (f"{len(sig)} signifikan:\n" + sig.to_string(index=False, **FMT) if len(sig) else "tidak ada yang signifikan."))

    # ---------- 7. gambar
    fig_dir = out / "figures"
    gi_all = compute_gain(internal.assign(ratio=internal["ratio"].astype(str)), ["tb_recall", "macro_f1"], ref)
    ge_all = parts["main"]["gain"]
    treat = [s for s in strat_order if s != ref]
    for m in ["tb_recall", "macro_f1"]:
        fig, axes = P.plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False, squeeze=False)
        for ax, g, ttl in ((axes[0, 0], gi_all, "Internal test (TBX11K)"), (axes[0, 1], ge_all, "External test (hospital)")):
            F06.gain_panel(ax, g, m, treat, ratios, rnum)
            ax.set_title(ttl)
            ax.set_ylabel(f"Gain in {F06.LABELS.get(m, m)}\n(strategy − baseline)")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.08), frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        P.save(fig, fig_dir / f"figE1_gain_internal_vs_external_{m}")
    fig, axes = P.plt.subplots(1, 4, figsize=(13, 3.2), squeeze=False)
    x = {r: np.log2(rnum[r] / rnum["orig"]) for r in ratios}
    bi = internal[internal["strategy"] == ref]
    be = main_ext[main_ext["strategy"] == ref]
    for ax, m in zip(axes[0], ["tb_recall", "tb_specificity", "tb_auc", "macro_f1"]):
        for g, st in ((bi, dict(color="#111111", ls="-", marker="o", label="Internal (TBX11K)")),
                      (be, dict(color="#111111", ls="--", marker="s", mfc="white", label="External (hospital)"))):
            v = [mean_ci(g[g["ratio"].astype(str) == r][m])[:3] for r in ratios]
            mu, lo, hi = map(np.array, zip(*v))
            ax.errorbar([x[r] for r in ratios], mu, yerr=np.vstack([mu - lo, hi - mu]), ms=5, lw=1.4, capsize=2, **st)
        ax.set_xticks([x[r] for r in ratios], F06.xlabels(ratios, rnum))
        ax.set_title(F06.LABELS.get(m, m))
        ax.grid(axis="y", alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    P.save(fig, fig_dir / "figE2_baseline_internal_vs_external")

    txt = "\n".join(rep)
    (out / "external_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'external_report.txt'}")


if __name__ == "__main__":
    main()
