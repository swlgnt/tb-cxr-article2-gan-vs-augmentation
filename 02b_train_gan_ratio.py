#!/usr/bin/env python
"""Langkah R4 (desain rasio): latih GAN dasar (DCGAN) PER RASIO, hanya dari citra TB subset rasio itu.

Arsitektur, loss, DiffAugment, dan semua hiperparameter SAMA dengan 02b_train_gan.py (bagian `gan` di
config). Yang berbeda hanya cara memilih checkpoint "terbaik", karena data TB per rasio kecil
(266 / 133 / 53 citra):

  1. Penjaga memorisasi. Pada setiap evaluasi dihitung fraksi citra sintetis yang lebih dekat ke citra
     latih daripada persentil-5 jarak citra TB VALIDASI asli ke citra latih (ukuran yang sama dengan
     `frac_fake_closer_than_real_p5` di quality_report.json). Checkpoint hanya boleh terpilih bila
     fraksi ini <= gan_ratio.max_frac_closer_p5. Tanpa penjaga ini, generator yang menghafal 53 citra
     justru mendapat FID terendah dan akan terpilih.
  2. Metrik pemilihan: gan_ratio.select_metric (default KID). KID tidak bias untuk sampel kecil
     (Binkowski dkk., 2018); FID dengan hanya 53 citra acuan sangat bias. FID tetap dicatat.

Generator rasio orig (artikel 1) TIDAK dilatih ulang; 10_setup_ratio_study.py menyalinnya sebagai gan_rorig.

Contoh:
  python 02b_train_gan_ratio.py --config config_ratio.yaml --ratio 10
  python 02b_train_gan_ratio.py --config config_ratio.yaml --ratio 50 --restart
Lalu:
  python 02c_generate_synthetic.py --config config_ratio.yaml --name gan_r10
Keluaran: <work_dir>/gan/gan_r<rasio>/ (format sama dengan 02b: best_G.pt, gan_data.json, fid_log.csv, ...)
Aman diulang: bila terputus, jalankan perintah yang sama untuk melanjutkan.
"""
import argparse
import importlib
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from src.gan import EMA, Discriminator, Generator, diff_augment, gen_batch_size, init_dcgan_weights  # noqa: E402
from src.gan_eval import (fid_from_features, inception_features, kid_from_features, load_uint8,  # noqa: E402
                          nearest_neighbors, to_uint8)
from src.tbx11k import restore_cache  # noqa: E402
from src.utils import get_dirs, get_logger, git_info, keep_awake, load_config, ratio_tag, save_json, set_seed  # noqa: E402

GAN_DEFAULTS = {"select_metric": "kid", "max_frac_closer_p5": 0.10}

_v1 = importlib.import_module("02b_train_gan")  # fungsi yang SAMA dengan artikel 1 (tidak diubah)
tb_training_set, plot_logs = _v1.tb_training_set, _v1.plot_logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ratio.yaml")
    ap.add_argument("--ratio", required=True, help="rasio subset (10, 20, 50)")
    ap.add_argument("--restart", action="store_true", help="mulai dari awal (hapus progres sebelumnya)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    g = cfg["gan"]
    gr = {**GAN_DEFAULTS, **(cfg.get("gan_ratio") or {})}
    sel = gr["select_metric"].lower()
    assert sel in ("kid", "fid"), "gan_ratio.select_metric harus 'kid' atau 'fid'"
    ratio = ratio_tag(args.ratio)
    name = f"{g['name']}_r{ratio}"
    out = D["work"] / "gan" / name
    (out / "samples").mkdir(parents=True, exist_ok=True)
    log = get_logger("ganr", str(D["logs"] / f"02b_gan_ratio_{name}.log"))
    if args.restart:
        for f in ("last.pt", "best_G.pt", "losses.csv", "fid_log.csv", "done.json"):
            (out / f).unlink(missing_ok=True)
    if (out / "done.json").exists():
        log.info(f"GAN '{name}' sudah selesai dilatih (pakai --restart untuk mengulang).")
        return

    restore_cache(cfg, D, log)
    set_seed(g["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tb = tb_training_set(D, cfg, ratio, log)  # memverifikasi: tidak ada citra val/test
    pcol = "path_cached" if "path_cached" in tb else "path"
    S = g["img_size"]
    real_u8 = load_uint8(tb[pcol], S)
    real = (real_u8.float() / 127.5 - 1).to(dev)
    n_real = len(real)
    val_all = pd.read_csv(D["splits"] / "val.csv")
    val_tb = val_all[val_all["cls"] == cfg["data"]["minority_class"]]
    vcol = pcol if pcol in val_tb else "path"
    log.info(f"Rasio {ratio}: citra TB latih untuk GAN = {n_real} | TB validasi (acuan memorisasi) = {len(val_tb)} "
             f"| {S}x{S} | device {dev} | pemilihan: {sel.upper()} dengan frac_closer_p5 <= {gr['max_frac_closer_p5']}")
    save_json({"n_train_tb": n_real, "train_image_ids": tb["image_id"].tolist(), "n_val_tb": len(val_tb),
               "ratio": ratio, "gan_cfg": g, "gan_ratio_cfg": gr}, out / "gan_data.json")

    G = Generator(g["z_dim"], S, g["base_channels"], g.get("max_channels", 512), g.get("upsample", "nearest")).to(dev)
    Dn = Discriminator(S, g["base_channels"], g.get("max_channels", 512)).to(dev)
    G.apply(init_dcgan_weights)
    Dn.apply(init_dcgan_weights)
    opt_g = torch.optim.Adam(G.parameters(), lr=g["lr_g"], betas=tuple(g["betas"]))
    opt_d = torch.optim.Adam(Dn.parameters(), lr=g["lr_d"], betas=tuple(g["betas"]))
    ema = EMA(G, g["ema_decay"])
    gbs = gen_batch_size(S, g.get("gen_batch_size"))
    n_grid = 64 if S <= 256 else 16
    z_fixed = torch.randn(n_grid, g["z_dim"], generator=torch.Generator().manual_seed(0)).to(dev)
    start, best_score = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"]); Dn.load_state_dict(ck["D"]); ema.shadow.load_state_dict(ck["EMA"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        start, best_score = ck["step"], ck["best_score"]
        log.info(f"[RESUME] dari step {start} ({sel.upper()} terbaik yang lolos penjaga: {best_score:.4f})")

    feats_real = inception_features(real_u8, dev)
    feats_val = inception_features(load_uint8(val_tb[vcol], S), dev)
    d_val, _ = nearest_neighbors(feats_val, feats_real)
    thr5 = float(np.percentile(d_val, 5))  # acuan kedekatan alami citra asli (val) ke citra latih
    log.info(f"Ambang memorisasi (p5 jarak TB val -> TB latih): {thr5:.3f}")
    losses = pd.read_csv(out / "losses.csv") if (out / "losses.csv").exists() else pd.DataFrame()
    fids = pd.read_csv(out / "fid_log.csv") if (out / "fid_log.csv").exists() else pd.DataFrame()
    bs, pol, smooth = g["batch_size"], g.get("diffaugment", ""), g.get("real_label", 1.0)
    params = {"G_params_M": sum(p.numel() for p in G.parameters()) / 1e6,
              "D_params_M": sum(p.numel() for p in Dn.parameters()) / 1e6}
    rows, t0 = [], time.time()

    def evaluate(step):
        nonlocal best_score, fids
        ema.shadow.eval()
        fake = []
        with torch.no_grad():
            for i in range(0, g["n_eval_samples"], gbs):
                z = torch.randn(min(gbs, g["n_eval_samples"] - i), g["z_dim"], device=dev)
                fake.append(to_uint8(ema.shadow(z)).cpu())
        f_fake = inception_features(torch.cat(fake), dev)
        fid = fid_from_features(f_fake, feats_real)
        kid, kid_sd = kid_from_features(f_fake, feats_real)
        d_fake, _ = nearest_neighbors(f_fake, feats_real)
        frac = float((d_fake < thr5).mean())
        ok = frac <= gr["max_frac_closer_p5"]
        score = kid if sel == "kid" else fid
        is_best = ok and score < best_score
        if is_best:
            best_score = score
            torch.save({"G_ema": ema.shadow.state_dict(), "step": step, "fid": fid, "kid": kid,
                        "frac_closer_p5": frac, "gan_cfg": g, "name": name, "n_train_tb": n_real}, out / "best_G.pt")
        fids = pd.concat([fids, pd.DataFrame([{"step": step, "fid": fid, "kid": kid, "kid_std": kid_sd,
                                               "frac_closer_p5": frac, "passes_guard": ok, "best": is_best}])],
                         ignore_index=True)
        fids.to_csv(out / "fid_log.csv", index=False)
        log.info(f"  [EVAL] step {step} | FID {fid:.2f} | KID {kid:.4f} | lebih dekat dari p5: {100 * frac:.1f}% "
                 f"{'' if ok else '(GAGAL penjaga memorisasi) '}| {'TERBAIK' if is_best else ''}")

    with keep_awake():
        for step in range(start + 1, g["steps"] + 1):
            G.train(); Dn.train()
            xr = real[torch.randint(0, n_real, (bs,), device=dev)]
            z = torch.randn(bs, g["z_dim"], device=dev)
            xf = G(z)
            lr_ = Dn(diff_augment(xr, pol))
            lf_ = Dn(diff_augment(xf.detach(), pol))
            d_loss = (F.binary_cross_entropy_with_logits(lr_, torch.full_like(lr_, smooth))
                      + F.binary_cross_entropy_with_logits(lf_, torch.zeros_like(lf_)))
            opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
            lg = Dn(diff_augment(xf, pol))
            g_loss = F.binary_cross_entropy_with_logits(lg, torch.ones_like(lg))
            opt_g.zero_grad(set_to_none=True); g_loss.backward(); opt_g.step()
            ema.update(G)

            if step % 25 == 0:
                rows.append({"step": step, "d_loss": d_loss.item(), "g_loss": g_loss.item(),
                             "d_real": torch.sigmoid(lr_).mean().item(), "d_fake": torch.sigmoid(lf_).mean().item()})
            if step % g["log_every"] == 0:
                spd = (step - start) / (time.time() - t0)
                eta = (g["steps"] - step) / max(spd, 1e-9) / 60
                log.info(f"step {step}/{g['steps']} | D {d_loss.item():.3f} G {g_loss.item():.3f} | "
                         f"D(real) {torch.sigmoid(lr_).mean().item():.2f} D(fake) {torch.sigmoid(lf_).mean().item():.2f} | "
                         f"{spd:.1f} step/dtk | sisa ~{eta:.0f} menit")
            if step % g["sample_every"] == 0 or step == g["steps"]:
                with torch.no_grad():
                    ema.shadow.eval()
                    grid = torch.cat([ema.shadow(z_fixed[i:i + gbs]) for i in range(0, n_grid, gbs)])
                    save_image(grid * 0.5 + 0.5, out / "samples" / f"step_{step:06d}.png", nrow=int(n_grid ** 0.5))
            if step % g["eval_every"] == 0 or step == g["steps"]:
                evaluate(step)
            if step % g["ckpt_every"] == 0 or step == g["steps"]:
                losses = pd.concat([losses, pd.DataFrame(rows)], ignore_index=True); rows = []
                losses.to_csv(out / "losses.csv", index=False)
                torch.save({"G": G.state_dict(), "D": Dn.state_dict(), "EMA": ema.shadow.state_dict(),
                            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "step": step,
                            "best_score": best_score}, out / "last.pt")
                plot_logs(out, losses, fids)

    passed = fids[fids["passes_guard"].astype(bool)]
    summary = {"name": name, "ratio": ratio, "n_train_tb": n_real, "select_metric": sel,
               "max_frac_closer_p5": gr["max_frac_closer_p5"], "memorization_threshold_p5": thr5,
               "n_evals": len(fids), "n_evals_passing_guard": len(passed), "steps": g["steps"],
               "train_minutes": round((time.time() - t0) / 60, 1), **params, **git_info()}
    if len(passed):
        b = passed.loc[passed[sel].idxmin()]
        summary.update({"best_step": int(b["step"]), "best_fid": float(b["fid"]), "best_kid": float(b["kid"]),
                        "best_frac_closer_p5": float(b["frac_closer_p5"]), "guard_failed": False})
        msg = (f"SELESAI. Generator terpilih: step {int(b['step'])}, KID {b['kid']:.4f}, FID {b['fid']:.2f}, "
               f"lebih dekat dari p5: {100 * b['frac_closer_p5']:.1f}%.")
    else:
        summary["guard_failed"] = True
        msg = ("[!] TIDAK ADA checkpoint yang lolos penjaga memorisasi; best_G.pt TIDAK dibuat. Generator ini "
               "menghafal citra latih. Laporkan sebagai temuan; strategi GAN rasio ini tidak dijalankan.")
    save_json(summary, out / "done.json")
    (out / "last.pt").unlink(missing_ok=True)
    nxt = "" if summary["guard_failed"] else (f" Lalu: python 02c_generate_synthetic.py --config {args.config} "
                                              f"--name {name}")
    (log.warning if summary["guard_failed"] else log.info)(msg + f" Periksa visual: {out / 'samples'}." + nxt)


if __name__ == "__main__":
    main()
