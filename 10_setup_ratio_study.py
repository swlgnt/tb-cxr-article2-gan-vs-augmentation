#!/usr/bin/env python
"""Langkah R1 (desain rasio): siapkan folder kerja baru dari hasil artikel 1 TANPA mengubahnya.

Yang dilakukan (semua dari work/ -> work_ratio/, sumber hanya DIBACA):
  1. Salin indeks data (data/index.csv, dll.). Cache citra tidak disalin; path cache lama tetap dipakai.
  2. Buat split + subset rasio dengan 02_make_splits.py (kode artikel 1, tidak diubah).
  3. VERIFIKASI: train/val/test identik dengan artikel 1, dan subset rasio 'orig' identik dengan
     data latih artikel 1. Bila berbeda, proses dihentikan (hasil lama tidak boleh dipakai ulang).
  4. Impor run rasio orig artikel 1 (model × strategi × seed di config_ratio.yaml): folder run
     DISALIN dengan nama desain baru (fix_minority__rorig__... -> fix_majority__rorig__...). Pada
     rasio orig kedua desain memakai data latih yang sama persis, jadi run tidak perlu diulang.
     Field meta.design & meta.run_id disesuaikan; asal-usul dicatat di meta.imported_from_run_id.
  5. Impor generator GAN artikel 1 sebagai gan_rorig (+ citra sintetisnya), dengan verifikasi bahwa
     generator itu dilatih tepat dari citra TB subset orig.

Contoh:
  python 10_setup_ratio_study.py --config config_ratio.yaml
  python 10_setup_ratio_study.py --config config_ratio.yaml --checkpoints all   # salin semua best.pt
Aman diulang: langkah yang sudah selesai dilewati.
Keluaran: work_ratio/setup_report.json, work_ratio/logs/10_setup_ratio_study.log
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id, ratio_tag, save_json

HERE = Path(__file__).resolve().parent


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def id_label_set(csv: Path) -> set:
    d = pd.read_csv(csv, usecols=["image_id", "label"])
    return set(zip(d["image_id"].astype(str), d["label"].astype(int)))


def step_copy_index(src: Path, D: dict, log, force: bool) -> dict:
    """Salin file di src/data (bukan subfolder cache)."""
    s_data = src / "data"
    if not (s_data / "index.csv").exists():
        raise SystemExit(f"Tidak ditemukan: {s_data / 'index.csv'}\nPeriksa ratio_study.source_work_dir di config.")
    copied, same = [], []
    for f in sorted(p for p in s_data.iterdir() if p.is_file()):
        dst = D["data"] / f.name
        if dst.exists():
            if md5(dst) == md5(f):
                same.append(f.name)
                continue
            if not force:
                raise SystemExit(f"{dst} sudah ada dan BERBEDA dari sumber. Pakai --force untuk menimpa.")
        shutil.copy2(f, dst)
        copied.append(f.name)
    log.info(f"[1] Indeks data: disalin {copied or '-'}; sudah sama {same or '-'}")
    return {"copied": copied, "already_identical": same}


def step_make_splits(cfg_path: Path, D: dict, log) -> None:
    if (D["splits"] / "base_split.csv").exists() and all(
            (D["splits"] / f"train_{CFG['imbalance']['design']}_r{ratio_tag(r)}.csv").exists()
            for r in CFG["imbalance"]["ratios"]):
        log.info("[2] Split & subset rasio sudah ada - dilewati.")
        return
    log.info("[2] Membuat split & subset rasio dengan 02_make_splits.py ...")
    r = subprocess.run([sys.executable, str(HERE / "02_make_splits.py"), "--config", str(cfg_path)], cwd=str(HERE))
    if r.returncode != 0:
        raise SystemExit("02_make_splits.py gagal (lihat pesan di atas).")


def step_verify(src: Path, D: dict, src_design: str, log) -> dict:
    res = {}
    for f in ("train_full.csv", "val.csv", "test.csv"):
        a, b = id_label_set(src / "splits" / f), id_label_set(D["splits"] / f)
        res[f] = {"n_source": len(a), "n_new": len(b), "identical": a == b}
        if a != b:
            raise SystemExit(f"[3] GAGAL: {f} berbeda dari artikel 1 ({len(a ^ b)} baris). Run lama TIDAK boleh "
                             "dipakai ulang. Pastikan index.csv dan split.seed sama dengan artikel 1.")
    design = CFG["imbalance"]["design"]
    a = id_label_set(src / "splits" / f"train_{src_design}_rorig.csv")
    b = id_label_set(D["splits"] / f"train_{design}_rorig.csv")
    res["train_orig_subset"] = {"n_source": len(a), "n_new": len(b), "identical": a == b}
    if a != b:
        raise SystemExit("[3] GAGAL: data latih rasio orig berbeda dari artikel 1.")
    ss = pd.read_csv(D["splits"] / "subsets_summary.csv")
    log.info("[3] Verifikasi LULUS: train/val/test dan data latih rasio orig identik dengan artikel 1.\n"
             + ss[ss["design"] == design].to_string(index=False))
    res["subsets_summary"] = ss[ss["design"] == design].to_dict("records")
    return res


def _copy_run(src_dir: Path, dst_dir: Path, keep_pt: bool) -> None:
    ignore = None if keep_pt else shutil.ignore_patterns("*.pt")
    shutil.copytree(src_dir, dst_dir, ignore=ignore)


def step_import_runs(src: Path, D: dict, src_design: str, ckpt_mode: str, force: bool, log) -> dict:
    design = CFG["imbalance"]["design"]
    ex = CFG["experiment"]
    src_runs = src / "results" / "runs"
    imported, skipped, missing = [], [], []
    for strat in ex["strategies"]:
        for model in ex["models"]:
            for seed in ex["seeds"]:
                sid = make_run_id(src_design, "orig", strat, model, seed)
                did = make_run_id(design, "orig", strat, model, seed)
                s_dir, d_dir = src_runs / sid, D["runs"] / did
                if not (s_dir / "metrics.json").exists():
                    missing.append(sid)
                    continue
                if (d_dir / "metrics.json").exists() and not force:
                    skipped.append(did)
                    continue
                if d_dir.exists():
                    shutil.rmtree(d_dir)
                keep_pt = ckpt_mode == "all" or (ckpt_mode == "baseline" and strat == CFG["analysis"]["reference_strategy"])
                _copy_run(s_dir, d_dir, keep_pt)
                m = load_json(d_dir / "metrics.json")
                m["meta"].update({"run_id": did, "design": design, "imported_from_run_id": sid,
                                  "imported_from_dir": str(s_dir)})
                save_json(m, d_dir / "metrics.json")
                imported.append(did)
    log.info(f"[4] Run rasio orig: diimpor {len(imported)}, sudah ada {len(skipped)}, tidak ditemukan {len(missing)}")
    if missing:
        log.warning("Run artikel 1 yang tidak ditemukan (akan dijalankan oleh 03_run_experiments.py):\n  "
                    + "\n  ".join(missing))
    return {"imported": len(imported), "already_present": len(skipped), "missing_in_source": missing,
            "checkpoints_copied": ckpt_mode}


def step_import_gan(src: Path, D: dict, src_gen: str, log) -> dict:
    dst_name = "gan_rorig"
    out = {}
    for kind in ("gan", "synthetic"):
        s, d = src / kind / src_gen, D["work"] / kind / dst_name
        if not s.exists():
            log.warning(f"[5] Tidak ditemukan {s}; strategi GAN rasio orig belum bisa dipakai.")
            out[kind] = "missing"
            continue
        if d.exists():
            out[kind] = "already_present"
            continue
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("last.pt") if kind == "gan" else None)
        out[kind] = "copied"
    gd_file = D["work"] / "gan" / dst_name / "gan_data.json"
    if gd_file.exists():
        tb_cls = CFG["data"]["minority_class"]
        tr = pd.read_csv(D["splits"] / f"train_{CFG['imbalance']['design']}_rorig.csv")
        tb_ids = set(tr.loc[tr["cls"] == tb_cls, "image_id"].astype(str))
        g_ids = set(map(str, load_json(gd_file)["train_image_ids"]))
        out["generator_trained_on_orig_tb_set"] = g_ids == tb_ids
        if g_ids != tb_ids:
            raise SystemExit("[5] GAGAL: generator artikel 1 tidak dilatih dari himpunan TB rasio orig yang sama.")
        syn = D["work"] / "synthetic" / dst_name / "synthetic.csv"
        if syn.exists():
            out["n_synthetic"] = int(len(pd.read_csv(syn)))
        log.info(f"[5] Generator artikel 1 -> {dst_name}: {out}")
    return out


CFG: dict = {}


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--checkpoints", choices=["none", "baseline", "all"], default="baseline",
                    help="best.pt yang ikut disalin: baseline (dipakai 09_synthetic_checks.py), semua, atau tidak ada")
    ap.add_argument("--force", action="store_true", help="timpa indeks/run yang sudah ada di folder tujuan")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    CFG = load_config(cfg_path)
    rs = CFG.get("ratio_study", {})
    src = Path(rs.get("source_work_dir", "./work"))
    src = (src if src.is_absolute() else cfg_path.parent / src).resolve()
    D = get_dirs(CFG)
    log = get_logger("setup", str(D["logs"] / "10_setup_ratio_study.log"))
    if src == D["work"].resolve():
        raise SystemExit("Folder sumber dan tujuan sama. paths.work_dir harus berbeda dari ratio_study.source_work_dir.")
    log.info(f"Sumber (hanya dibaca): {src}\nTujuan: {D['work']}")
    src_design = rs.get("source_design", "fix_minority")

    rep = {"source_work_dir": str(src), "work_dir": str(D["work"]), "design": CFG["imbalance"]["design"],
           "ratios": [ratio_tag(r) for r in CFG["imbalance"]["ratios"]]}
    rep["index"] = step_copy_index(src, D, log, args.force)
    step_make_splits(cfg_path, D, log)
    rep["verification"] = step_verify(src, D, src_design, log)
    rep["runs"] = step_import_runs(src, D, src_design, args.checkpoints, args.force, log)
    rep["gan"] = step_import_gan(src, D, rs.get("source_generator", "gan"), log)
    save_json(rep, D["work"] / "setup_report.json")

    cfgn = Path(args.config).name
    log.info("=" * 70 + "\nSELESAI. Langkah berikutnya (lihat PANDUAN_DESAIN_RASIO.md):\n"
             f"  python 03_run_experiments.py --config {cfgn} --dry-run\n"
             f"  python 03_run_experiments.py --config {cfgn} --ratios 10,20,50 "
             "--strategies baseline,weighted_ce,focal,classic_gap50,classic_gap100\n"
             f"  python 09_synthetic_checks.py --config {cfgn} --ratio orig")


if __name__ == "__main__":
    main()
