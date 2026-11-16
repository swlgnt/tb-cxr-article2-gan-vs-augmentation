#!/usr/bin/env python
"""Langkah R9 (desain rasio): uji statistik sesuai rancangan yang disepakati SEBELUM hasil ada.

Respons utama: GAIN  Δ = metrik strategi − metrik baseline pada (rasio, model, seed) yang sama.
Rasio sebagai log2(rasio sebenarnya / rasio orig): 0 = orig (±6:1), 1 = dua kali lebih timpang, dst.
Metrik primer (config analysis.primary_metrics): TB recall & macro-F1; koreksi Holm di antara keduanya.

1. ANALISIS UTAMA - regresi linear pada gain, galat baku HC3
   M1 (desain dosis, klasik/GAN × 50/100%):  Δ ~ metode × dosis × log2(rasio)
        uji kunci H1 = interaksi metode × log2(rasio): apakah keunggulan GAN atas klasik berubah saat rasio
        diperparah. + kemiringan (gain per kelipatan dua rasio) tiap metode × dosis.
   M2 (semua strategi: weighted_ce, focal, klasik, GAN):  Δ ~ strategi × log2(rasio)
        uji kunci H2 = apakah kemiringan semua strategi sama. + kemiringan per strategi & selisih berpasangan.
   Pembandingan ANTAR strategi (H1, H2, selisih kemiringan) memakai EFEK TETAP BLOK (rasio × model × seed):
   satu run baseline dipakai bersama oleh semua strategi dalam satu blok, sehingga gain dalam blok saling
   berkorelasi. Efek tetap blok menghapus komponen bersama itu (setara analisis berpasangan). Simulasi
   Monte Carlo (n = 300): galat tipe I 0,02–0,05 pada α = 0,05; tanpa efek blok HC3 sangat konservatif
   (±0,00), dan SE cluster-robust terlalu liberal (0,27–0,31) dengan hanya 40 blok.
   Kemiringan & gain absolut tiap strategi diestimasi dari model tanpa efek blok (+ efek model), SE HC3.
2. KETAHANAN - ART ANOVA (Aligned Rank Transform, Wobbrock dkk. 2011), rasio sebagai kategori
3. LANJUTAN (kesinambungan artikel 1) - per rasio: Wilcoxon tiap strategi vs baseline (gabungan model,
   pasangan model × seed; Holm per rasio × metrik), GAN vs klasik pada dosis sama; DeLong & McNemar ensemble.

JANGAN memakai 05_statistical_tests.py untuk folder desain rasio: analisis dosisnya menggabungkan semua
rasio dalam satu pasangan (model × seed), sehingga hasilnya menyesatkan untuk desain ini.

Contoh:  python 05b_statistical_tests_ratio.py --config config_ratio.yaml   (setelah 04b_aggregate_ratio.py)
Keluaran: <work_dir>/results/stats/ratio_*.csv + stats_ratio_report.txt
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.ratio_utils import annotate, art_anova, compute_gain, mean_ci, ratio_numeric, ratio_order
from src.stat_tests import delong_test, holm, mcnemar_test, paired_wilcoxon
from src.utils import get_dirs, get_logger, load_config

FMT = {"float_format": lambda x: f"{x:.4f}"}


def _vec(res, weights: dict) -> np.ndarray:
    idx = list(res.params.index)
    L = np.zeros(len(idx))
    for name, w in weights.items():
        L[idx.index(name)] = w
    return L


def contrast(res, weights: dict) -> dict:
    """Kombinasi linear parameter (nama -> bobot): estimasi, CI 95%, p (t-test, SE dari hasil fit)."""
    t = res.t_test(_vec(res, weights))
    lo, hi = np.asarray(t.conf_int()).ravel()
    return {"estimate": float(np.asarray(t.effect).ravel()[0]), "ci95_lo": float(lo), "ci95_hi": float(hi),
            "p_value": float(np.asarray(t.pvalue).ravel()[0])}


def wald(res, rows: list[dict]) -> tuple[float, float, int]:
    R = np.vstack([_vec(res, w) for w in rows])
    w = res.wald_test(R, scalar=True)
    return float(np.squeeze(w.statistic)), float(np.squeeze(w.pvalue)), len(rows)


def with_block(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["block"] = d["ratio"].astype(str) + "|" + d["model"].astype(str) + "|" + d["seed"].astype(str)
    return d


def slope_name(var, level):
    return f"C({var})[{level}]:log2r"


def keep_estimable(d: pd.DataFrame, col: str, min_ratios: int = 2) -> tuple[pd.DataFrame, list]:
    """Kemiringan hanya bisa diestimasi bila level punya data di >= min_ratios rasio (mis. GAN rasio 10/20/50
    belum dijalankan -> GAN hanya ada di orig -> dikeluarkan dari model kemiringan)."""
    n = d.groupby(col)["log2r"].nunique()
    drop = sorted(n[n < min_ratios].index)
    return d[~d[col].isin(drop)].copy(), drop


# ----------------------------------------------------------------------------- M1
def model_m1(gain, metric):
    d = gain[gain["method"].isin(["classic", "gan"]) & gain["dose_pct"].isin([50, 100])].copy()
    if d.empty or d["log2r"].nunique() < 2:
        return None
    d["y"] = d[f"gain_{metric}"]
    d["cell"] = d["method"] + "_" + d["dose_pct"].astype(int).astype(str)
    d, dropped = keep_estimable(d, "cell")
    if d.empty:
        return None
    d = with_block(d)
    cells = sorted(d["cell"].unique())
    # (a) estimasi absolut: gain di orig & kemiringan per sel (efek model, tanpa efek blok)
    est = smf.ols("y ~ 0 + C(cell) + C(cell):log2r + C(model, Sum)", data=d).fit(cov_type="HC3")
    rows = []
    for c in cells:
        for what, name in (("gain_at_orig", f"C(cell)[{c}]"), ("slope_per_doubling", slope_name("cell", c))):
            rows.append({"metric": metric, "quantity": what, "cell": c, **contrast(est, {name: 1})})
    # (b) pembandingan antar sel: efek tetap blok
    fe = smf.ols("y ~ C(block) + C(cell) + C(cell):log2r", data=d).fit(cov_type="HC3")
    s = {c: slope_name("cell", c) for c in cells}
    tests = []
    if all(c in cells for c in ("gan_50", "gan_100", "classic_50", "classic_100")):
        H = {"method × log2r (H1)": {s["gan_50"]: .5, s["gan_100"]: .5, s["classic_50"]: -.5, s["classic_100"]: -.5},
             "dose × log2r": {s["classic_100"]: .5, s["gan_100"]: .5, s["classic_50"]: -.5, s["gan_50"]: -.5},
             "method × dose × log2r": {s["gan_100"]: 1, s["gan_50"]: -1, s["classic_100"]: -1, s["classic_50"]: 1}}
        for term, w in H.items():
            r = contrast(fe, w)
            tests.append({"metric": metric, "term": term, **r})
        for a, b, lab in (("gan_50", "classic_50", "GAN − klasik @50%"), ("gan_100", "classic_100", "GAN − klasik @100%"),
                          ("classic_100", "classic_50", "klasik 100% − 50%"), ("gan_100", "gan_50", "GAN 100% − 50%")):
            rows.append({"metric": metric, "quantity": "slope_difference", "cell": lab,
                         **contrast(fe, {s[a]: 1, s[b]: -1})})
    return pd.DataFrame(tests), pd.DataFrame(rows), {"n": int(len(d)), "r2": float(est.rsquared), "dropped": dropped}


# ----------------------------------------------------------------------------- M2
def model_m2(gain, metric, strategies):
    d = gain[gain["strategy"].isin(strategies)].copy()
    if d.empty or d["log2r"].nunique() < 2:
        return None
    d["y"] = d[f"gain_{metric}"]
    d, dropped = keep_estimable(d, "strategy")
    if d["strategy"].nunique() < 2:
        return None
    d = with_block(d)
    strats = [s for s in strategies if s in set(d["strategy"])]
    est = smf.ols("y ~ 0 + C(strategy) + C(strategy):log2r + C(model, Sum)", data=d).fit(cov_type="HC3")
    rows = []
    for s in strats:
        for what, name in (("gain_at_orig", f"C(strategy)[{s}]"), ("slope_per_doubling", slope_name("strategy", s))):
            rows.append({"metric": metric, "quantity": what, "strategy": s, **contrast(est, {name: 1})})
    fe = smf.ols("y ~ C(block) + C(strategy) + C(strategy):log2r", data=d).fit(cov_type="HC3")
    sl = {s: slope_name("strategy", s) for s in strats}
    pair = []
    for i, a in enumerate(strats):
        for b in strats[i + 1:]:
            pair.append({"metric": metric, "a": a, "b": b, **contrast(fe, {sl[a]: 1, sl[b]: -1})})
    pair = pd.DataFrame(pair)
    if len(pair):
        pair["p_holm"] = holm(pair["p_value"].values)
    stat, p, k = wald(fe, [{sl[strats[0]]: 1, sl[x]: -1} for x in strats[1:]])
    omni = {"metric": metric, "test": "kemiringan semua strategi sama (H2)", "statistic": stat, "df": k,
            "p_value": p, "n": int(len(d)), "r2": float(est.rsquared), "excluded": ",".join(dropped) or "-"}
    # uji kelinearan (diagnostik): garis lurus pada log2 rasio vs rata-rata tiap sel strategi × rasio (OLS biasa)
    from statsmodels.stats.anova import anova_lm
    lin = smf.ols("y ~ C(strategy) + C(strategy):log2r + C(model, Sum)", data=d).fit()
    cat = smf.ols("y ~ C(strategy) * C(ratio) + C(model, Sum)", data=d).fit()
    a = anova_lm(lin, cat)
    omni.update({"lack_of_fit_F": float(a["F"].iloc[1]), "lack_of_fit_df": int(round(a["df_diff"].iloc[1])),
                 "lack_of_fit_p": float(a["Pr(>F)"].iloc[1])})
    return pd.DataFrame(rows), pair, omni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    log = get_logger("statr", str(D["logs"] / "05b_stats_ratio.log"))
    warnings.filterwarnings("ignore")
    S, A = D["stats"], cfg["analysis"]
    alpha, ref = A["alpha"], A["reference_strategy"]
    design = cfg["imbalance"]["design"]
    names = cfg["data"]["class_names"]
    tb_idx = names.index(cfg["data"]["minority_class"])
    key, prim = A["key_metrics"], A.get("primary_metrics", ["tb_recall", "macro_f1"])

    allf = D["tables"] / "all_runs.csv"
    if not allf.exists():
        raise SystemExit("all_runs.csv belum ada. Jalankan dulu: python 04b_aggregate_ratio.py --config ...")
    rnum = ratio_numeric(D["splits"], design)
    df = annotate(pd.read_csv(allf), cfg, rnum)
    df = df[df["model"].isin(cfg["experiment"]["models"]) & df["strategy"].isin(cfg["experiment"]["strategies"])]
    ratios = [r for r in ratio_order(df["ratio"].unique()) if r in rnum]
    gain = compute_gain(df, key, ref)
    treat = [s for s in cfg["experiment"]["strategies"] if s != ref and s in set(gain["strategy"])]
    rep = []

    def section(t):
        rep.append("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

    # ---------------- 0. status
    section("STATUS DATA")
    rep.append(f"Run: {len(df)} | rasio: " + ", ".join(f"{r} (={rnum[r]:.2f}:1, log2r={np.log2(rnum[r] / rnum['orig']):.2f})"
                                                        for r in ratios))
    cnt = df.groupby(["ratio", "strategy"]).size().unstack().reindex(index=ratios)
    rep.append("Jumlah run per rasio × strategi (lengkap = model × seed = "
               f"{len(cfg['experiment']['models']) * len(cfg['experiment']['seeds'])}):\n" + cnt.to_string())
    rep.append(f"Pasangan gain (strategi vs baseline, rasio/model/seed sama): {len(gain)}")
    if len(ratios) < 2:
        rep.append("Butuh >= 2 rasio untuk analisis utama.")

    # ---------------- deskriptif
    section("DESKRIPTIF: baseline per rasio & gain rata-rata [CI 95%] (gabungan model)")
    b = df[df["strategy"] == ref]
    desc = []
    for r in ratios:
        row = {"ratio": r}
        for m in prim:
            v = b[b["ratio"] == r][m]
            row[f"baseline_{m}"] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else "—"
        desc.append(row)
    rep.append(pd.DataFrame(desc).to_string(index=False))
    for m in prim:
        t = gain.groupby(["strategy", "ratio"])[f"gain_{m}"].apply(lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*mean_ci(v)[:3]))
        rep.append(f"\nGain {m}:\n" + t.unstack().reindex(index=treat, columns=ratios).to_string())

    # ---------------- 1. analisis utama
    section("1. ANALISIS UTAMA - M1: Δ ~ metode × dosis × log2(rasio)   (SE HC3)")
    t_all, s_all, info1 = [], [], {}
    for m in key:
        out = model_m1(gain, m)
        if out is None:
            continue
        t, s, inf = out
        t_all.append(t); s_all.append(s); info1[m] = inf
    if t_all:
        T1, S1 = pd.concat(t_all, ignore_index=True), pd.concat(s_all, ignore_index=True)
        if "term" not in T1:
            T1 = pd.DataFrame(columns=["metric", "term", "estimate", "ci95_lo", "ci95_hi", "p_value"])
        h1 = (T1["term"] == "method × log2r (H1)") & T1["metric"].isin(prim)
        if h1.any():
            T1.loc[h1, "p_holm_primary"] = holm(T1.loc[h1, "p_value"].values)
        T1.to_csv(S / "ratio_m1_tests.csv", index=False)
        S1.to_csv(S / "ratio_m1_slopes.csv", index=False)
        for m in prim:
            if m not in info1:
                continue
            rep.append(f"\n[{m}]  n = {info1[m]['n']}, R² = {info1[m]['r2']:.3f}"
                       + (f"  | DIKELUARKAN (data < 2 rasio): {', '.join(info1[m]['dropped'])}" if info1[m]["dropped"] else ""))
            rep.append("Uji interaksi (selisih kemiringan; efek tetap blok):\n"
                       + T1[T1["metric"] == m].drop(columns="metric").to_string(index=False, **FMT))
            sm = S1[S1["metric"] == m][["quantity", "cell", "estimate", "ci95_lo", "ci95_hi", "p_value"]]
            rep.append(sm.to_string(index=False, **FMT))
        if not (T1["term"] == "method × log2r (H1)").any():
            rep.append("\n[!] H1 BELUM bisa diuji: butuh klasik DAN GAN (50% & 100%) di >= 2 rasio.")
        rep.append("\nUji kunci H1 = 'method × log2r (H1)': estimate = (kemiringan GAN − kemiringan klasik), rata-rata dua\n"
                   "dosis; > 0 berarti keunggulan GAN atas klasik MEMBESAR saat rasio diperparah. p_holm_primary: Holm\n"
                   "di antara metrik primer. slope_per_doubling = perubahan gain per kelipatan dua rasio (orig 6:1 -> 50:1\n"
                   "= ±3,06 kelipatan). gain_at_orig = gain di rasio orig menurut garis lurus; bila kurva melengkung (uji\n"
                   "kelinearan di M2), nilai sebenarnya ada di tabel gain per rasio (DESKRIPTIF).")
    else:
        rep.append("DILEWATI: belum ada data metode × dosis pada >= 2 rasio.")

    section("1. ANALISIS UTAMA - M2: Δ ~ strategi × log2(rasio)   (SE HC3)")
    r_all, p_all, o_all = [], [], []
    for m in key:
        out = model_m2(gain, m, treat)
        if out is None:
            continue
        r_all.append(out[0]); p_all.append(out[1]); o_all.append(out[2])
    if o_all:
        R2, P2, O2 = pd.concat(r_all, ignore_index=True), pd.concat(p_all, ignore_index=True), pd.DataFrame(o_all)
        pm = O2["metric"].isin(prim)
        O2.loc[pm, "p_holm_primary"] = holm(O2.loc[pm, "p_value"].values)
        R2.to_csv(S / "ratio_m2_slopes.csv", index=False)
        P2.to_csv(S / "ratio_m2_slope_pairs.csv", index=False)
        O2.to_csv(S / "ratio_m2_omnibus.csv", index=False)
        rep.append("Uji kunci H2 (omnibus, efek tetap blok):\n" + O2[O2["metric"].isin(prim)].to_string(index=False, **FMT))
        rep.append("lack_of_fit_*: uji kelinearan DIAGNOSTIK (garis lurus pada log2 rasio vs rata-rata tiap rasio; OLS biasa,\n"
                   "p cenderung terlalu kecil). p kecil = gain tidak naik linear (mis. datar lalu melonjak): kemiringan & H1/H2\n"
                   "tetap sah sebagai laju RATA-RATA, tetapi bentuk kurva dilaporkan dari tabel gain per rasio, gambar, dan ART.")
        for m in prim:
            sl = R2[(R2["metric"] == m) & (R2["quantity"] == "slope_per_doubling")]
            if len(sl):
                rep.append(f"\n[{m}] kemiringan gain per kelipatan dua rasio:\n"
                           + sl[["strategy", "estimate", "ci95_lo", "ci95_hi", "p_value"]]
                           .sort_values("estimate", ascending=False).to_string(index=False, **FMT))
                pp = P2[P2["metric"] == m].sort_values("p_value")
                rep.append(f"[{m}] selisih kemiringan berpasangan a − b (efek tetap blok; Holm dalam metrik), 5 teratas;\n"
                           "lengkap: ratio_m2_slope_pairs.csv\n" + pp.head(5)[["a", "b", "estimate", "ci95_lo", "ci95_hi",
                                                                             "p_value", "p_holm"]].to_string(index=False, **FMT))

    # ---------------- 2. ketahanan: ART
    section("2. KETAHANAN - ART ANOVA (rasio sebagai kategori)")
    art = []
    for m in key:
        g = gain.copy()
        g["y"] = g[f"gain_{m}"]
        d1 = g[g["method"].isin(["classic", "gan"]) & g["dose_pct"].isin([50, 100])].copy()
        full = d1.groupby("ratio")["strategy"].nunique()  # ART butuh faktorial lengkap: hanya rasio dengan 4 sel
        d1 = d1[d1["ratio"].isin(full[full == d1["strategy"].nunique()].index)] if len(d1) else d1
        if len(d1) and d1["ratio"].nunique() >= 2:
            d1["dose"] = d1["dose_pct"].astype(int)
            eff = [("method",), ("dose",), ("ratio",), ("method", "ratio"), ("dose", "ratio"), ("method", "dose"),
                   ("method", "dose", "ratio")]
            a = art_anova(d1, "y", ["method", "dose", "ratio", "model"], eff)
            a.insert(0, "model_family", "M1"); a.insert(0, "metric", m)
            art.append(a)
        d2 = g[g["strategy"].isin(treat)]
        allr = d2.groupby("strategy")["ratio"].nunique()  # hanya strategi yang ada di semua rasio
        d2 = d2[d2["strategy"].isin(allr[allr == d2["ratio"].nunique()].index)]
        if d2["ratio"].nunique() >= 2 and d2["strategy"].nunique() >= 2:
            a = art_anova(d2, "y", ["strategy", "ratio", "model"], [("strategy",), ("ratio",), ("strategy", "ratio")])
            a.insert(0, "model_family", "M2"); a.insert(0, "metric", m)
            art.append(a)
    if art:
        ART = pd.concat(art, ignore_index=True)
        ART.to_csv(S / "ratio_art_anova.csv", index=False)
        rep.append(ART[ART["metric"].isin(prim)].to_string(index=False, **FMT))
        rep.append("Konsisten dengan analisis utama bila efek 'method × ratio' (M1) dan 'strategy × ratio' (M2) "
                   "searah dengan H1/H2.\nART hanya memakai faktorial lengkap (rasio/strategi dengan data tidak lengkap "
                   "dikeluarkan).")

    # ---------------- 3. lanjutan per rasio
    section("3. LANJUTAN - Wilcoxon per rasio (gabungan model, pasangan model × seed; Holm per rasio × metrik)")
    wr, wg = [], []
    for r in ratios:
        dr = df[df["ratio"] == r]
        for m in key:
            w = paired_wilcoxon(dr, ["model", "seed"], "strategy", m, ref)
            if len(w):
                wr.append(w.assign(ratio=r))
            gc = dr[dr["method"].isin(["gan", "classic"])].copy()
            gc["dose_pct"] = gc["dose_pct"].astype(int)
            w = paired_wilcoxon(gc, ["model", "seed"], "method", m, "classic", ["dose_pct"])
            if len(w):
                wg.append(w.assign(ratio=r))
    if wr:
        W = pd.concat(wr, ignore_index=True)
        W.to_csv(S / "ratio_wilcoxon_vs_baseline.csv", index=False)
        cols = ["ratio", "treatment", "n_pairs", "mean_diff", "p_value", "p_holm", "rank_biserial"]
        for m in prim:
            rep.append(f"\n[{m}] strategi vs baseline:\n" + W[W["metric"] == m][cols].to_string(index=False, **FMT))
    if wg:
        G = pd.concat(wg, ignore_index=True)
        G.to_csv(S / "ratio_wilcoxon_gan_vs_classic.csv", index=False)
        for m in prim:
            rep.append(f"\n[{m}] GAN vs klasik pada dosis sama (mean_diff > 0 = GAN lebih baik):\n"
                       + G[G["metric"] == m][["ratio", "dose_pct", "n_pairs", "mean_diff", "p_value", "p_holm",
                                              "rank_biserial"]].to_string(index=False, **FMT))

    section("3. LANJUTAN - DeLong (AUC TB) & McNemar pada ensemble antar-seed, per rasio (Holm per rasio)")
    pcols = [f"prob_{c}" for c in names]
    ens = {}
    for f in D["ensembles"].glob(f"{design}__*.csv"):
        _, r, s, mdl = f.stem.split("__")
        ens[(r, s, mdl)] = pd.read_csv(f).set_index("image_id").sort_index()
    rows = []
    for r in ratios:
        for mdl in cfg["experiment"]["models"]:
            for s in treat:
                if (r, s, mdl) not in ens or (r, ref, mdl) not in ens:
                    continue
                ea, eb = ens[(r, s, mdl)], ens[(r, ref, mdl)]
                idx = ea.index.intersection(eb.index)
                y = ea.loc[idx, "label"].values
                pa, pb = ea.loc[idx, pcols].values, eb.loc[idx, pcols].values
                dl = delong_test((y == tb_idx).astype(int), pa[:, tb_idx], pb[:, tb_idx])
                tbm = y == tb_idx
                mc = mcnemar_test(y[tbm], pa[tbm].argmax(1), pb[tbm].argmax(1))
                rows.append({"ratio": r, "model": mdl, "strategy": s, "tb_auc": dl["auc_a"], "tb_auc_base": dl["auc_b"],
                             "delong_p": dl["p_value"], "tb_sens": float((pa[tbm].argmax(1) == tb_idx).mean()),
                             "tb_sens_base": float((pb[tbm].argmax(1) == tb_idx).mean()),
                             "mcnemar_tb_b": mc["b"], "mcnemar_tb_c": mc["c"], "mcnemar_tb_p": mc["p_value"]})
    if rows:
        E = pd.DataFrame(rows)
        for p in ("delong_p", "mcnemar_tb_p"):
            E[p + "_holm"] = E.groupby("ratio")[p].transform(lambda v: holm(v.values))
        E.to_csv(S / "ratio_delong_mcnemar_vs_baseline.csv", index=False)
        sig = E.groupby("ratio")[["delong_p_holm", "mcnemar_tb_p_holm"]].apply(lambda g: (g < alpha).sum())
        rep.append("Jumlah perbandingan signifikan (Holm) per rasio:\n" + sig.reindex(ratios).to_string())
        rep.append("Rincian: ratio_delong_mcnemar_vs_baseline.csv")
    else:
        rep.append("DILEWATI: file ensemble belum ada (jalankan 04b_aggregate_ratio.py).")

    txt = "\n".join(rep)
    (S / "stats_ratio_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {S / 'stats_ratio_report.txt'}")


if __name__ == "__main__":
    main()
