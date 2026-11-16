#!/usr/bin/env python
"""Langkah R2: apakah citra TB sintetis GAN benar-benar membawa ciri TB? (pengganti penilaian radiolog)

Tiga pemeriksaan objektif. Ambang keputusan ada di config (synthetic_checks) dan DITETAPKAN SEBELUM
hasil dilihat.

  (a) baseline : model baseline yang SUDAH dilatih (data asli saja, tidak pernah melihat citra sintetis)
                 memprediksi citra sintetis. Pembanding: citra validasi asli per kelas. Bila citra
                 sintetis kebanyakan diprediksi Normal/nonTB, citra itu tidak memuat ciri yang dikenali
                 sebagai TB. Hanya inferensi (tanpa pelatihan).
  (b) tstr     : "train on synthetic, test on real". Seluruh TB asli di data latih diganti citra TB
                 sintetis dalam jumlah sama; Normal & nonTB tetap asli. Diuji pada test set asli dan
                 dibandingkan dengan run baseline (model & seed sama). Dikenal sebagai Classification
                 Accuracy Score (Ravuri & Vinyals, 2019).
  (c) sidikjari: model sederhana (seperti 08_leakage_diagnostics.py) membedakan TB ASLI vs TB SINTETIS
                 dari histogram, thumbnail, dan tepi citra (validasi silang 5 lipatan). Akurasi tinggi
                 berarti citra sintetis punya "sidik jari" teknis yang bisa menjadi shortcut
                 "sintetis = TB" saat pelatihan.

Aturan keputusan (disepakati sebelum hasil):
  (a) dan (b) BAIK   -> GAN layak dipakai pada desain rasio
  (a) dan (b) BURUK  -> GAN tetap dilaporkan; penambahan citra sintetis setara label noise
  lainnya            -> tidak konklusif, perlu didiskusikan
  (c) KUAT           -> dilaporkan sebagai keterbatasan / risiko shortcut

Contoh:
  python 09_synthetic_checks.py --config config_ratio.yaml --ratio orig            # generator gan_rorig
  python 09_synthetic_checks.py --config config_ratio.yaml --ratio 10              # generator gan_r10
  python 09_synthetic_checks.py --config config_ratio.yaml --ratio orig --checks a,c   # tanpa pelatihan

Juri uji (a): default model baseline rasio ORIG (--judge-ratio orig) untuk SEMUA generator, sehingga semua
generator dinilai oleh juri yang sama, dan juri itu sendiri sah (mengenali TB asli). Juri hanya menilai,
tidak ikut melatih apa pun, jadi tidak ada kebocoran ke pipeline rasio kecil. Uji (b) dan (c) tetap
memakai data rasio yang diperiksa (--ratio).
Keluaran: <work_dir>/diagnostics/synthetic_checks/<generator>/
  synthetic_checks_report.txt/.json, a_per_run.csv, a_per_image.csv, fig_a_most_least_tb.png,
  b_tstr.csv, b_runs/, c_fingerprint.csv
"""
import argparse
import copy
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.dataset import load_synthetic  # noqa: E402
from src.tbx11k import restore_cache  # noqa: E402
from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id, ratio_tag, save_json  # noqa: E402

ALL_CHECKS = ["a", "b", "c"]
DEFAULTS = {"n_synthetic": 500, "sample_seed": 2026, "a_good_frac_tb": 0.70, "a_bad_frac_tb": 0.50,
            "tstr_model": "resnet50", "tstr_seeds": [42, 43, 44], "b_good_rel_recall": 0.80,
            "b_bad_rel_recall": 0.50, "c_strong_acc": 0.90, "a_min_real_tb_recall": 0.80}


def grade(value, good, bad):
    if value is None or not np.isfinite(value):
        return "TIDAK DIHITUNG"
    return "BAIK" if value >= good else ("BURUK" if value < bad else "MERAGUKAN")


# ----------------------------------------------------------------------------- (a)
def check_a(cfg, D, judge_ratio, syn, out, log, sc):
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import CXRDataset, build_transforms
    from src.models import build_model
    from src.trainer import predict

    names = cfg["data"]["class_names"]
    tb = names.index(cfg["data"]["minority_class"])
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    ckpts = sorted(D["runs"].glob(f"{design}__r{judge_ratio}__{ref}__*__s*/best.pt"))
    if not ckpts:
        log.warning(f"(a) Tidak ada best.pt untuk run '{ref}' rasio {judge_ratio}. Lewati. (10_setup_ratio_study.py "
                    "menyalin best.pt baseline; untuk rasio baru, best.pt dibuat oleh 03_run_experiments.py.)")
        return None
    val = pd.read_csv(D["splits"] / "val.csv")
    vcol = "path_cached" if "path_cached" in val else "path"
    groups = {"synthetic_TB": syn.assign(p=syn["path"], label=tb)[["image_id", "p", "label"]]}
    for c, n in enumerate(names):
        g = val[val["label"] == c]
        groups[f"real_val_{n}"] = g.assign(p=g[vcol])[["image_id", "p", "label"]]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.float16 if (dev.type == "cuda" and cfg["train"].get("amp", True)) else None
    nw = int(cfg["train"].get("num_workers", 4))
    rows, per_img = [], []
    for ck in ckpts:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model, _ = build_model(c["timm_name"], len(names), pretrained=False, drop_rate=0.0)
        model.load_state_dict(c["model"])
        model.to(dev)
        tf = build_transforms(c["img_size"], False, False, cfg["augmentation"], c["mean"], c["std"],
                              cfg["data"].get("clahe"), cfg["data"])
        meta = c.get("meta", {})
        for gname, gdf in groups.items():
            ds = CXRDataset(gdf, tf, "p")
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=nw)
            prob, _, idx, _ = predict(model, dl, dev, amp)
            pred = prob.argmax(1)
            r = {"run": ck.parent.name, "model": meta.get("model"), "seed": meta.get("seed"), "group": gname,
                 "n": len(gdf), "mean_prob_tb": float(prob[:, tb].mean())}
            r.update({f"frac_pred_{n}": float((pred == j).mean()) for j, n in enumerate(names)})
            rows.append(r)
            if gname == "synthetic_TB":
                per_img.append(pd.DataFrame({"image_id": gdf["image_id"].values[idx], "path": gdf["p"].values[idx],
                                             "run": ck.parent.name, "prob_tb": prob[:, tb],
                                             "pred_tb": (pred == tb).astype(int)}))
        log.info(f"(a) {ck.parent.name}: citra sintetis diprediksi TB "
                 f"{[x for x in rows if x['run'] == ck.parent.name and x['group'] == 'synthetic_TB'][0][f'frac_pred_{names[tb]}']:.3f}")
        del model
    tbn = names[tb]
    pr = pd.DataFrame(rows)
    # syarat sah per model: harus mengenali TB validasi ASLI (bila tidak, prediksinya pada citra sintetis tak bermakna)
    real_rec = pr[pr["group"] == f"real_val_{tbn}"].set_index("run")[f"frac_pred_{tbn}"]
    valid = set(real_rec[real_rec >= sc["a_min_real_tb_recall"]].index)
    pr["valid_run"] = pr["run"].isin(valid)
    pr.to_csv(out / "a_per_run.csv", index=False)
    if not valid:
        log.warning(f"(a) Tidak ada model baseline yang mengenali >= {sc['a_min_real_tb_recall']:.2f} TB validasi asli.")
        return {"n_runs": len(ckpts), "n_runs_valid": 0, "n_synthetic": len(syn), "status": "TIDAK VALID",
                "real_val_tb_frac_pred_tb": float(real_rec.mean())}
    if len(valid) < len(ckpts):
        log.warning(f"(a) {len(ckpts) - len(valid)} model dikeluarkan (TB validasi asli dikenali < "
                    f"{sc['a_min_real_tb_recall']:.2f}): {sorted(set(real_rec.index) - valid)}")
    pr = pr[pr["valid_run"]]
    per_img = [d[d["run"].isin(valid)] for d in per_img]
    pi = (pd.concat(per_img).groupby(["image_id", "path"], as_index=False)
          .agg(mean_prob_tb=("prob_tb", "mean"), frac_runs_pred_tb=("pred_tb", "mean"))
          .sort_values("mean_prob_tb", ascending=False))
    pi.to_csv(out / "a_per_image.csv", index=False)

    k = min(8, len(pi))
    fig, axes = plt.subplots(2, k, figsize=(1.7 * k, 3.9), squeeze=False)
    for rr, (sub, title) in enumerate(((pi.head(k), "paling mirip TB"), (pi.tail(k)[::-1], "paling TIDAK mirip TB"))):
        for j, (_, row) in enumerate(sub.iterrows()):
            with Image.open(row["path"]) as im:
                axes[rr, j].imshow(im.convert("L"), cmap="gray")
            axes[rr, j].set_title(f"P(TB) {row['mean_prob_tb']:.2f}", fontsize=7)
            axes[rr, j].axis("off")
        axes[rr, 0].text(-0.08, 0.5, title, transform=axes[rr, 0].transAxes, rotation=90, ha="right", va="center", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_a_most_least_tb.png", dpi=200); plt.close(fig)

    s = pr.groupby("group")[[f"frac_pred_{n}" for n in names] + ["mean_prob_tb"]].mean()
    res = {"n_runs": len(ckpts), "n_runs_valid": len(valid), "n_synthetic": len(syn),
           "synthetic_frac_pred": {n: float(s.loc["synthetic_TB", f"frac_pred_{n}"]) for n in names},
           "synthetic_mean_prob_tb": float(s.loc["synthetic_TB", "mean_prob_tb"]),
           "real_val_tb_frac_pred_tb": float(s.loc[f"real_val_{tbn}", f"frac_pred_{tbn}"]),
           "real_val_frac_pred_tb_by_class": {n: float(s.loc[f"real_val_{n}", f"frac_pred_{tbn}"]) for n in names},
           "frac_images_pred_tb_by_majority_of_runs": float((pi["frac_runs_pred_tb"] > 0.5).mean())}
    res["status"] = grade(res["synthetic_frac_pred"][tbn], sc["a_good_frac_tb"], sc["a_bad_frac_tb"])
    return res


# ----------------------------------------------------------------------------- (b)
def check_b(cfg, D, ratio, syn_all, out, log, sc):
    from src.trainer import run_one

    names = cfg["data"]["class_names"]
    tbn = cfg["data"]["minority_class"]
    tb = names.index(tbn)
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    va, te = pd.read_csv(D["splits"] / "val.csv"), pd.read_csv(D["splits"] / "test.csv")
    n_tb = int((tr["label"] == tb).sum())
    pool = syn_all.sort_values("image_id").reset_index(drop=True)
    if n_tb > len(pool):
        raise SystemExit(f"(b) Butuh {n_tb} citra sintetis, tersedia {len(pool)}.")
    pick = pool.iloc[np.random.default_rng(int(sc["sample_seed"]) + 1).permutation(len(pool))[:n_tb]]
    syn_rows = pd.DataFrame({"image_id": pick["image_id"].values, "path": pick["path"].values,
                             "path_cached": pick["path"].values, "label": tb, "cls": tbn})
    train = pd.concat([tr[tr["label"] != tb], syn_rows], ignore_index=True)
    log.info(f"(b) Data latih TSTR: {train['cls'].value_counts().to_dict()} (TB = sintetis semua)")

    c = copy.deepcopy(cfg)
    c["strategies"]["tstr_synthetic_tb"] = {"augment": False, "balance": "none", "loss": "ce"}
    c["train"]["keep_checkpoint"] = False
    model = sc["tstr_model"]
    rows = []
    for seed in sc["tstr_seeds"]:
        res = run_one(c, "tstr", ratio, "tstr_synthetic_tb", model, int(seed), train, va, te, out / "b_runs", log)
        m = load_json(out / "b_runs" / res["run_id"] / "metrics.json")["test"]
        rf = D["runs"] / make_run_id(design, ratio, ref, model, int(seed)) / "metrics.json"
        r0 = load_json(rf)["test"] if rf.exists() else {}
        if not r0:
            log.warning(f"(b) Run pembanding tidak ada: {rf.parent.name}")
        rows.append({"model": model, "seed": int(seed),
                     **{f"tstr_{k}": m.get(k) for k in ("tb_recall", "tb_precision", "tb_auc", "macro_f1")},
                     **{f"real_{k}": r0.get(k, np.nan) for k in ("tb_recall", "tb_precision", "tb_auc", "macro_f1")}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "b_tstr.csv", index=False)
    real_mean = df["real_tb_recall"].mean()
    rel = float(df["tstr_tb_recall"].mean() / real_mean) if (df["real_tb_recall"].notna().all() and real_mean > 0) \
        else float("nan")
    res = {"model": model, "seeds": list(map(int, sc["tstr_seeds"])), "n_synthetic_tb_train": n_tb,
           "tstr_tb_recall_mean": float(df["tstr_tb_recall"].mean()),
           "real_tb_recall_mean": float(df["real_tb_recall"].mean()),
           "tstr_tb_auc_mean": float(df["tstr_tb_auc"].mean()), "real_tb_auc_mean": float(df["real_tb_auc"].mean()),
           "relative_tb_recall": rel}
    res["status"] = grade(rel, sc["b_good_rel_recall"], sc["b_bad_rel_recall"])
    return res


# ----------------------------------------------------------------------------- (c)
def check_c(cfg, D, ratio, syn, out, log, sc):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    diag = importlib.import_module("08_leakage_diagnostics")  # pakai ekstraksi ciri yang SAMA dengan langkah 8
    tbn = cfg["data"]["minority_class"]
    design = cfg["imbalance"]["design"]
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    real = tr[tr["cls"] == tbn]
    pcol = "path_cached" if "path_cached" in real else "path"
    n = min(len(real), len(syn))
    rng = np.random.default_rng(int(sc["sample_seed"]) + 2)
    real = real.iloc[rng.permutation(len(real))[:n]]
    synp = syn.iloc[rng.permutation(len(syn))[:n]]
    prep = {k: cfg["data"].get(k) for k in ("border_crop", "intensity_norm")}
    feats = [diag._features(p, prep) for p in list(real[pcol]) + list(synp["path"])]
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for label, key in (("statistik intensitas global", "low"), ("citra 16x16", "t16"), ("citra 32x32", "t32"),
                       ("tepi citra saja (tengah ditutup)", "border")):
        X = np.nan_to_num(np.stack([f[key] for f in feats]))
        for mname, m in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                         ("gboost", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0))):
            p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
            rows.append({"features": label, "model": mname, "n_per_group": n, "cv_acc": accuracy_score(y, p > 0.5),
                         "cv_auc": roc_auc_score(y, p)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "c_fingerprint.csv", index=False)
    best = df.loc[df.groupby("features")["cv_acc"].idxmax()].sort_values("cv_acc", ascending=False)
    for _, r in best.iterrows():
        log.info(f"(c) {r['features']:<34} akurasi {r['cv_acc']:.3f} | AUC {r['cv_auc']:.3f} ({r['model']})")
    mx = float(best["cv_acc"].max())
    return {"n_per_group": n, "max_cv_acc": mx, "per_features": best.to_dict("records"),
            "status": "KUAT" if mx >= sc["c_strong_acc"] else ("SEDANG" if mx >= 0.5 + 0.5 * (sc["c_strong_acc"] - 0.5)
                                                                else "LEMAH")}


# ----------------------------------------------------------------------------- laporan
def report(R, sc, args, names, tbn):
    L = [f"PEMERIKSAAN CITRA SINTETIS  generator={R['generator']}  rasio={R['ratio']}  (config: {args.config})", ""]
    a, b, c = R.get("a"), R.get("b"), R.get("c")
    L += ["=" * 78, f"(a) Model baseline rasio {(a or {}).get('judge_ratio', '-')} (data asli) memprediksi citra sintetis  "
          f"[BAIK >= {sc['a_good_frac_tb']:.2f}, "
          f"BURUK < {sc['a_bad_frac_tb']:.2f}]", "=" * 78]
    if a and a["status"] == "TIDAK VALID":
        L.append(f"  [!] Tidak ada model baseline yang mengenali >= {sc['a_min_real_tb_recall']:.2f} citra TB validasi ASLI "
                 f"(rata-rata {a['real_val_tb_frac_pred_tb']:.3f}); uji (a) tidak bisa ditafsirkan. -> TIDAK VALID")
    elif a:
        L.append(f"  {a['n_runs_valid']} dari {a['n_runs']} model baseline sah (mengenali >= "
                 f"{sc['a_min_real_tb_recall']:.2f} TB validasi asli); {a['n_synthetic']} citra sintetis")
        L.append("  Citra sintetis diprediksi sebagai: " + ", ".join(f"{n} {v:.3f}" for n, v in a["synthetic_frac_pred"].items()))
        L.append(f"  Pembanding: citra TB validasi ASLI diprediksi TB {a['real_val_tb_frac_pred_tb']:.3f}")
        L.append(f"  Rata-rata P(TB) citra sintetis: {a['synthetic_mean_prob_tb']:.3f}  -> {a['status']}")
        L.append("  Visual: fig_a_most_least_tb.png (8 paling & 8 paling tidak mirip TB menurut model)")
    else:
        L.append("  (tidak dijalankan)")
    L += ["", "=" * 78, f"(b) Train on synthetic, test on real  [BAIK >= {sc['b_good_rel_recall']:.2f}, "
          f"BURUK < {sc['b_bad_rel_recall']:.2f} x TB recall baseline]", "=" * 78]
    if b:
        L.append(f"  {b['model']}, seed {b['seeds']}, {b['n_synthetic_tb_train']} citra TB sintetis menggantikan TB asli")
        L.append(f"  TB recall uji: sintetis {b['tstr_tb_recall_mean']:.3f} vs asli {b['real_tb_recall_mean']:.3f} "
                 f"(relatif {b['relative_tb_recall']:.2f}) | TB AUC {b['tstr_tb_auc_mean']:.3f} vs {b['real_tb_auc_mean']:.3f}"
                 f"  -> {b['status']}")
    else:
        L.append("  (tidak dijalankan)")
    L += ["", "=" * 78, f"(c) Sidik jari TB asli vs TB sintetis (5-fold CV)  [KUAT >= {sc['c_strong_acc']:.2f}; "
          "tebakan = 0.50]", "=" * 78]
    if c:
        for r in c["per_features"]:
            L.append(f"  {r['features']:<34} akurasi {r['cv_acc']:.3f} | AUC {r['cv_auc']:.3f} ({r['model']})")
        L.append(f"  -> {c['status']}")
    else:
        L.append("  (tidak dijalankan)")

    L += ["", "=" * 78, "KEPUTUSAN (aturan disepakati sebelum hasil)", "=" * 78]
    sa, sb = (a or {}).get("status"), (b or {}).get("status")
    if sa == "BAIK" and sb == "BAIK":
        dec = "LAYAK: citra sintetis memuat ciri yang dikenali sebagai TB. GAN dasar dipakai pada desain rasio."
    elif sa == "BURUK" and sb == "BURUK":
        dec = ("TIDAK LAYAK: citra sintetis tidak memuat ciri TB yang dapat dikenali; menambahkannya sebagai 'TB' "
               "setara label noise. GAN tetap dilaporkan apa adanya; pada desain rasio cukup dosis 100%.")
    elif sa not in ("BAIK", "BURUK", "MERAGUKAN") or sb not in ("BAIK", "BURUK", "MERAGUKAN"):
        dec = (f"BELUM LENGKAP: keputusan butuh hasil (a) DAN (b) yang valid (sekarang: a={sa or '-'}, "
               f"b={sb or '-'}).")
    else:
        dec = "TIDAK KONKLUSIF: (a) dan (b) tidak sejalan / di zona meragukan. Perlu didiskusikan sebelum run GAN."
    L.append("  " + dec)
    if c and c["status"] == "KUAT":
        L.append("  [!] Sidik jari KUAT: citra sintetis dapat dibedakan dari citra asli lewat ciri teknis. Model bisa "
                 "belajar 'sintetis = TB'. Tulis sebagai keterbatasan; ini juga melemahkan tafsiran (b).")
    L.append("  Catatan: (a) memakai model yang bisa saja mengandalkan shortcut (lihat 08_leakage_diagnostics.py),")
    L.append("  sehingga (a) adalah indikator, bukan bukti klinis. Tidak menggantikan penilaian radiolog.")
    R["decision"] = dec
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--ratio", default="orig", help="rasio yang diperiksa (orig, 10, 20, 50)")
    ap.add_argument("--generator", default=None, help="default: gan_r<rasio>")
    ap.add_argument("--checks", default=",".join(ALL_CHECKS))
    ap.add_argument("--judge-ratio", default="orig", help="rasio model baseline yang menjadi juri uji (a)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    ratio = ratio_tag(args.ratio)
    gen = args.generator or f"gan_r{ratio}"
    sc = {**DEFAULTS, **(cfg.get("synthetic_checks") or {})}
    out = D["work"] / "diagnostics" / "synthetic_checks" / gen
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("syncheck", str(D["logs"] / f"09_synthetic_checks_{gen}.log"))
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]

    syn_csv = D["work"] / "synthetic" / gen / "synthetic.csv"
    if not syn_csv.exists():
        raise SystemExit(f"Tidak ditemukan: {syn_csv}\nJalankan dulu 10_setup_ratio_study.py (rasio orig) atau "
                         "02b/02c untuk generator rasio ini.")
    if not (D["splits"] / f"train_{cfg['imbalance']['design']}_r{ratio}.csv").exists():
        raise SystemExit(f"Subset rasio {ratio} belum ada. Jalankan 10_setup_ratio_study.py dulu.")
    restore_cache(cfg, D, log)
    syn_all = load_synthetic(str(syn_csv), names)
    syn_all = syn_all[syn_all["cls"] == tbn].sort_values("image_id").reset_index(drop=True)
    n = min(int(sc["n_synthetic"]), len(syn_all))
    syn = syn_all.iloc[np.sort(np.random.default_rng(int(sc["sample_seed"])).choice(len(syn_all), n, replace=False))]
    log.info(f"Generator {gen}: {len(syn_all)} citra sintetis; sampel {n} untuk (a)/(c)")

    R = {"generator": gen, "ratio": ratio, "config": args.config, "thresholds": sc}
    if "a" in checks:
        R["a"] = check_a(cfg, D, ratio_tag(args.judge_ratio), syn, out, log, sc)
        if R["a"]:
            R["a"]["judge_ratio"] = ratio_tag(args.judge_ratio)
    if "c" in checks:
        R["c"] = check_c(cfg, D, ratio, syn, out, log, sc)
    if "b" in checks:
        R["b"] = check_b(cfg, D, ratio, syn_all, out, log, sc)
    txt = report(R, sc, args, names, tbn)
    save_json(R, out / "synthetic_checks_report.json")
    (out / "synthetic_checks_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'synthetic_checks_report.txt'}")


if __name__ == "__main__":
    main()
