# CrohnIPI lesion detection with ResNet-34 (minor-project paper code)

Code of the paper *Attention-Guided Multi-Task ResNet-34 for Crohn's Disease Lesion Detection in Wireless Capsule Endoscopy* (Hil Kalathiya, Sahaj Saliya; guide: Bablu Kumar Singh; PDEU). It is separate from the CrohnSight app in the rest of this repository.

These are copies of the experiment code in `paper_resnet34`, the folder where the experiments were run. The code is unchanged. Training ran only on our own PC.

## Folders
| Folder | Contents |
|---|---|
| `code/` | All scripts, kept in **one flat folder**. They locate `runs/`, `cache/` and `weights/` next to themselves, so keep them together when you run them. |
| `paper_figures/` | `make_figs_paper.py`: draws Fig. 1–5 of the IEEE paper from the saved out-of-fold predictions. Set `PAPER_RUNS_DIR`, `CROHNIPI_DIR` and `REPORT_FIGS_DIR` (see the file header); the predictions and the image panels are not in this repository. |
| `results/` | The final metric tables, plus each run's `config.json` (all settings) and `summary.json` (per-fold metrics). |

## What each script does
| File | Role |
|---|---|
| `train.py` | Everything for one configuration: data loading from the official CrohnIPI folds, capsule-aware augmentation, the ResNet-34 model with optional attention pooling and lesion-type head, training (AdamW, cosine schedule, fp16, optional EMA), and 8-view rotational test-time augmentation (TTA). It saves out-of-fold probabilities for every fold. Usage is in the file header. |
| `pretrain_kc.py` | Optional stage 1: intermediate pre-training on Kvasir-Capsule (the `--init kc` runs). |
| `analyze.py` | Pools out-of-fold predictions, computes metrics and bootstrap 95% CIs, and runs the McNemar test against the baseline. |
| `extra_stats.py` | Paired comparisons, means over seeds, and two-seed ensembles. |
| `push_stats.py` | Results of the Kvasir-Capsule / EMA runs and the three-seed ensemble. |
| `heatmaps.py` | Attention maps of the full model on held-out frames (inference only). |
| `run_all.bat` | Runs the 5 progressive configurations (r0–r4), then `analyze.py`. |
| `run_extra.bat` | Runs the control runs (x1–x4: 30 epochs, second seed, 320 px). |
| `run_push*.bat` | Run the Kvasir-Capsule pre-training and the p0–p3 runs. `run_push3.bat` and `run_push4.bat` resume after the interruptions recorded in their comments. |

## How each headline number is produced
| Number in the paper | Run(s) | Command, then where to read it |
|---|---|---|
| 95.52% (baseline, single view) | `r0_baseline` | `python train.py r0_baseline --aug flip`, then `python analyze.py`: row "r0_baseline" |
| 96.18% (baseline + TTA) | `r0_baseline` | `analyze.py`: row "r0_baseline … + 8-view TTA" |
| 96.56% (full model + TTA, seed 0) | `r3_aug_mtl_attn` | `python train.py r3_aug_mtl_attn --aug capsule --mtl 1 --attn 1`, then `analyze.py` |
| 96.38% ± 0.17 (full model, mean of 2 seeds) | `r3_aug_mtl_attn` + `x3_aug_mtl_attn_seed1` | `run_extra.bat`, then `python extra_stats.py`: "Seed means (TTA)", "full 224" |
| 96.58% (ensemble of 3 seeds) | `p1`, `p2`, `p3` | `run_push.bat`, then `python push_stats.py`: "acc=96.58" |
| p = 0.0095 (TTA, McNemar 25/48) | `r0_baseline` | `analyze.py`: "b=25, c=48" |

The saved outputs of these commands are in `results/`: `results.txt`, `results_all.txt` and `results_push.txt`.

## Environment
See `requirements.txt` for the package versions. Each five-fold configuration trains in about one hour on a 4 GB GPU.

## Not included, on purpose
- **CrohnIPI images:** the dataset is not ours to redistribute. Request it from its authors, then set `CROHNIPI_DIR` to the folder that holds `CrohnIPI_description.csv` and `imgs/`.
- **Weights and checkpoints** (`weights/*.pth`, `runs/*/fold*.pt`; about 5 GB in total): the ImageNet ResNet-34 weights are the standard torchvision file `resnet34-43635321.pth`.
- **Image caches** (`cache/*.npy`, 3.4 GB): `train.py` rebuilds them on first use.
- **Out-of-fold prediction arrays** (`runs/*/oof_*.npy`, `oof_export.zip`) and the raw training logs (`logs_*.txt`): they are kept on the training PC. The logs print local folder paths.
- **`train_old.py`:** an earlier version that the paper does not use.
- **MIMIC code and data:** a separate project, not part of this work.
