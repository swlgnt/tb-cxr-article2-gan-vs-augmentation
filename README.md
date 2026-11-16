# Limited Added Value of GAN Synthesis Beyond Standard Augmentation for Tuberculosis Detection Under Increasing Class Imbalance

Code, data splits and per-run results for the study of the same title
(Swalaganata, Astuti, Hendradi & Kasaba; manuscript in preparation).

The study trains ResNet-50 and DenseNet-201 classifiers for three-class chest radiograph classification
(normal, non-TB abnormality, TB) on TBX11K at four majority-to-TB ratios (6:1, 10:1, 20:1, 50:1) and
compares rebalancing strategies: weighted cross-entropy, focal loss, augmented copies of real TB images,
and DCGAN-synthesised TB images (50% and 100% of the class gap), plus an augmentation-only control.
Models were tested on the TBX11K test split and, without retraining, on an external hospital dataset.
Models at the original ratio come from the companion study (`tb-cxr-article1-imbalance-ceiling`).

## Contents

| Folder / file | What it holds |
|---|---|
| `*.py`, `src/` | Full pipeline (data indexing, splits, GAN training, classifier training, analysis, figures) |
| `config_ratio.yaml`, `config_ratio_aug.yaml` | Settings of the main grid (280 models) and the augmentation control (80 models); `config.yaml` is the base they inherit |
| `splits/` | TBX11K image IDs with class, split and near-duplicate group; nested TB subsets per ratio |
| `results/internal/` | `all_runs.csv`: one row per model with all internal test metrics; summary tables |
| `results/stats/` | Pre-specified regression tests (H1, H2), ART ANOVA, Wilcoxon, DeLong/McNemar |
| `results/gan/` | GAN training logs and synthetic image quality (FID, KID, SSIM, memorisation) per ratio |
| `results/synthetic_checks/` | Checks (a)-(c) of synthetic images |
| `results/threshold/` | Exploratory decision-threshold analysis |
| `results/external/` | External validation: metrics per model (`ext_per_run.csv`) and all summary tests |
| `results/aug_control/` | Augmentation control (contrasts K1-K4) |
| `results/domain_shift/` | Intensity profiles, shortcut transfer, domain separability, pooled confusion matrices |
| `figures/` | Figures as produced by the scripts |

Code comments and console messages are partly in Indonesian.

## Data

TBX11K is publicly available from its authors (Liu et al., CVPR 2020) and is not redistributed here;
`splits/` lists the image IDs used. The external hospital dataset cannot be shared under the ethics
approval of the study; per-image predictions on that dataset are therefore not included.
Trained model weights are not included because of their size and are available from the corresponding
author upon reasonable request.

## Reproducing

1. Python 3.12, PyTorch 2.14 with CUDA, then `pip install -r requirements.txt`
   (versions used: timm 1.0.30, torch-fidelity 0.4.0, statsmodels 0.15.0, SciPy 1.18.1, scikit-learn 1.9.1).
2. Place TBX11K under `data/TBX11K` (see `paths` in `config.yaml`).
3. Data and splits: `01_prepare_data.py`, `02_make_splits.py`, `10_setup_ratio_study.py`.
4. GANs per ratio: `02b_train_gan_ratio.py`, `02c_generate_synthetic.py`, `09_synthetic_checks.py`.
5. Classifiers: `03_run_experiments.py --config config_ratio.yaml` (and `config_ratio_aug.yaml`).
6. Analysis: `04b_aggregate_ratio.py`, `05b_statistical_tests_ratio.py`, `11_threshold_analysis.py`,
   `07b_external_ratio.py`, `07c_aug_control.py`, `08b_domain_shift.py`, figures `06b`/`06c`/`06d`.

The external validation scripts expect a CSV with `path` and `label` columns for the external images.

## Citation

See `CITATION.cff`. Please also cite TBX11K (Liu et al., 2020) when using the splits.

## License

Code: MIT (see `LICENSE`). Tables in `results/`: CC BY 4.0.

## Contact

Suryani Dyah Astuti (corresponding author), Universitas Airlangga, suryanidyah@fst.unair.ac.id
