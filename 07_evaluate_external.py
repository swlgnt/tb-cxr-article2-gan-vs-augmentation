#!/usr/bin/env python
"""Langkah 7 (untuk artikel berikutnya): evaluasi model terlatih pada dataset eksternal,
mis. RSUD Haji Jawa Timur. TIDAK ada pelatihan ulang.

CSV eksternal: kolom 'path' dan 'label' (int sesuai class_names) ATAU 'cls' (nama kelas).
Contoh:
  python 07_evaluate_external.py --csv data/rsud_haji.csv --name rsud_haji
  python 07_evaluate_external.py --csv data/rsud_haji.csv --name rsud_haji --filter "*__rorig__*__s42"
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import CXRDataset, build_transforms
from src.metrics import bootstrap_ci, compute_metrics, flatten_metrics
from src.models import build_model
from src.tbx11k import cache_resized
from src.trainer import predict, predictions_frame
from src.utils import get_dirs, get_logger, load_config, parse_run_id, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--filter", default="*", help="glob nama folder run")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    log = get_logger("ext", str(D["logs"] / f"07_external_{args.name}.log"))
    names, kp = cfg["data"]["class_names"], cfg["data"]["short_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ext = pd.read_csv(args.csv)
    if "label" not in ext:
        ext["label"] = ext["cls"].map({c: i for i, c in enumerate(names)})
    base = Path(args.csv).parent
    ext["path"] = [str(p if Path(p).is_absolute() else base / p) for p in ext["path"]]
    if "image_id" not in ext:
        ext["image_id"] = [Path(p).stem for p in ext["path"]]
    log.info(f"Data eksternal: {len(ext)} citra, per kelas {ext['label'].value_counts().sort_index().tolist()}")

    out_root = D["external"] / args.name
    # pra-pemrosesan identik dengan data latih (resize cache yang sama) agar hasil tidak bias
    path_col = "path"
    if cfg["data"].get("cache_size") and cfg["train"].get("use_cache", True):
        ext = cache_resized(ext, out_root / "cache", cfg["data"]["cache_size"])
        path_col = "path_cached"
    rows = []
    for ck in sorted(D["runs"].glob(f"{args.filter}/best.pt")):
        run_id = ck.parent.name
        c = torch.load(ck, map_location=device, weights_only=False)
        model, _ = build_model(c["timm_name"], len(names), pretrained=False)
        model.load_state_dict(c["model"])
        model.to(device)
        tf = build_transforms(c["img_size"], False, False, cfg["augmentation"], c["mean"], c["std"],
                              cfg["data"].get("clahe"), cfg["data"])
        dl = DataLoader(CXRDataset(ext, tf, path_col), batch_size=args.batch_size, num_workers=cfg["train"]["num_workers"])
        p, y, i, _ = predict(model, dl, device)
        m = compute_metrics(y, p, names, kp)
        ci = bootstrap_ci(y, p, names, cfg["evaluation"]["bootstrap_metrics"], cfg["evaluation"]["n_bootstrap"],
                          key_prefixes=kp)
        od = out_root / run_id
        od.mkdir(parents=True, exist_ok=True)
        predictions_frame(ext, p, y, i, names).to_csv(od / "predictions.csv", index=False)
        save_json({"run_id": run_id, "external": args.name, "metrics": m, "ci95": ci}, od / "metrics.json")
        rows.append({**parse_run_id(run_id), "run_id": run_id, **flatten_metrics(m)})
        log.info(f"{run_id}: mF1={m['macro_f1']:.4f} TBrec={m.get('tb_recall', np.nan):.4f} AUC={m['macro_auc']:.4f}")
        del model
    if rows:
        pd.DataFrame(rows).to_csv(out_root / "external_all_runs.csv", index=False)
        log.info(f"Ringkasan: {out_root / 'external_all_runs.csv'}")
    else:
        log.warning("Tidak ada best.pt yang cocok dengan filter.")


if __name__ == "__main__":
    main()
