# Uncertainty Quantification of Non-Invasive Fetal ECG Extraction Using Attention-Augmented Temporal Convolutional GAN

Code and results for the paper *"Uncertainty Quantification of Non-Invasive Fetal ECG Extraction Using Attention-Augmented Temporal Convolutional GAN"*.

AA-TCGAN is a TCGAN generator with Squeeze-and-Excitation (SE) modules in the encoder and Channel-Wise (CW) attention in the decoder. A dual-head output predicts the fetal ECG with sample-wise aleatoric uncertainty (heteroscedastic Gaussian NLL), and Monte Carlo dropout (T = 50) estimates epistemic uncertainty. All results use **leave-one-subject-out (LOSO)** validation on the PhysioNet Abdominal and Direct Fetal ECG Database (ADFECGDB), so every number comes from a patient the model never saw in training.

## Repository contents

```
notebooks/
  01_LOSO_TCGAN_vs_SECW_and_uncertainty.ipynb      main LOSO run: TCGAN vs SE+CW, probabilistic 1-ch / 4-ch models
  02_LOSO_ablation_SE_CW.ipynb                     LOSO ablation of the attention modules
  03_LOSO_per_patient_calibration_and_noise.ipynb  per-patient calibration, sigma-scaling, per-patient noise stress test
results/
  01_.../ 02_.../ 03_.../                          tables (CSV), figures (PNG) and printed logs taken from the executed notebooks
```

The notebooks are saved **with their outputs**, so every table and figure can be read on GitHub without running anything. The `results/` folders contain the same tables and figures as separate files; file names start with the notebook cell they come from (e.g. `cell09_..._table1.csv`). `printed_output.txt` holds the training logs and other printed output of each notebook.

## Where each result in the paper comes from

| Paper | Source file(s) |
|---|---|
| **Table I** – ablation (TCGAN, +SE, +CW, +SE+CW) | `results/02_LOSO_ablation_SE_CW/cell10_8_table_1_ablation_mean_std_across_the_5_held_out_patients_table1.csv`; confidence intervals and tests: `cell11_..._table1-3.csv` |
| **Table II** – QSNR / MSE per patient, 1-ch vs 4-ch | `results/01_LOSO_TCGAN_vs_SECW_and_uncertainty/cell09_8_qsnr_mse_..._table1.csv` (rows "SE+CW uncertainty") |
| SE+CW vs TCGAN statistics (+0.63 dB, 5/5 patients) | `results/01_.../cell09_8_qsnr_mse_..._table2.csv` |
| **Table III** – epistemic / aleatoric / total variance per patient | `results/01_.../cell12_c_2_uncertainty_decomposition_..._table1.csv` (single-channel), `cell20_d_2_..._table1.csv` (four-channel) |
| **Table IV** – per-patient calibration before/after σ-scaling | `results/03_LOSO_per_patient_calibration_and_noise/cell02_2_per_patient_calibration_metrics_table1.csv` |
| Pooled calibration (ECE 0.047/0.118 → 0.023, coverage 0.85/0.77 → 0.88) | `results/01_.../cell16_c_6_calibration_..._table1.csv` (single), `cell24_d_6_..._table1.csv` (four), summary `cell27_9_summary_save_zip_table1.csv` |
| **Fig. 3** – noise stress test per patient (shared log scale) | `results/03_.../fig3_noise_stress_per_patient_sharedlog.png` (notebook 03, sections 11 and 11b) |
| **Fig. 4** – predicted fECG with 95 % band, patient r07 | `results/03_.../cell10_9_example_windows_..._fig1.png` (single-channel) and `_fig2.png` (four-channel), r07 rows |

Figs. 1 and 2 (architecture diagrams) are not produced by the notebooks.

## Data

ADFECGDB (PhysioNet): five 5-minute recordings (r01, r04, r07, r08, r10) with four abdominal channels and a direct scalp fetal ECG, sampled at 1 kHz. Notebooks 01 and 02 download the EDF files automatically from the copy in the TCGAN repository (`github.com/zhwt-xidian/TCGAN`, folder `Dataset/ADFECGDB`). Please cite the original database and PhysioNet when using the data.

## Protocol (shared by all notebooks)

- **Leave-one-subject-out:** 5 folds; the held-out recording is never used for training, validation or normalisation. Each notebook runs a leakage audit that checks this.
- **Preprocessing:** 2–100 Hz band-pass, 50 Hz notch (Q = 25), resampling to 200 Hz, 200-sample windows with 50 % overlap, Hamming window. Abdominal input z-scored per recording; reference fECG normalised with statistics of the four training recordings only.
- **Training:** 50 epochs, Adam (generator 1e-3, discriminator 5e-5), batch size 8, dropout 0.2, loss 0.3·adversarial + 0.7·reconstruction (L1 for the deterministic models, Gaussian NLL for the probabilistic models). **One training run per fold, seed 0**; the ± values in the tables are spread across the five held-out patients, not across seeds.
- **Validation windows:** the last 10 % (in time) of each training recording, separated by a one-window gap. They are used only to fit the σ-scaling factor.
- **Metrics:** QSNR and MSE on per-window min–max normalised signals; calibration by 95 % interval coverage, interval ECE and ENCE.

## How to run

The notebooks were run on Kaggle (Python 3, NVIDIA T4 GPU). Paths point to `/kaggle/working/`; change `ROOT_DIR` / `OUT` in the settings cell to run elsewhere.

1. **`01_LOSO_TCGAN_vs_SECW_and_uncertainty.ipynb`** (≈ 6 h on a T4). Trains TCGAN, SE+CW (deterministic) and the probabilistic SE+CW model with 1- and 4-channel input in each fold, and runs the uncertainty, noise and calibration analyses. Saves the per-fold results (`fold_*.npz`) to `LOSO_results/` and zips them as `LOSO_results.zip`.
2. **`02_LOSO_ablation_SE_CW.ipynb`** (≈ 5 h). Trains the remaining ablation variants. The TCGAN and SE+CW fold results of notebook 01 are embedded in the notebook, so it runs on its own.
3. **`03_LOSO_per_patient_calibration_and_noise.ipynb`** (CPU, a few minutes, no training). Needs the `fold_SECW_unc_*.npz` files from notebook 01: on Kaggle, add notebook 01's output as input (or upload `LOSO_results.zip`); the notebook finds the files automatically.

Notes:
- In notebook 02, the variant labelled **"AA-TCGAN (SE+CW+AG)"** is an earlier design with an additional attention gate. It was evaluated during development and is **not** part of the final architecture. In the paper, AA-TCGAN refers to TCGAN + SE + CW.
- In notebook 03, sections 11 and 11b (per-patient noise stress test, Fig. 3) were run in a later session than sections 1–10, so they are stored without outputs. Their figure is saved in `results/03_.../fig3_noise_stress_per_patient_sharedlog.png`.

## Requirements

See `requirements.txt`. Main packages: PyTorch, NumPy, SciPy, pandas, matplotlib, pyEDFlib, scikit-image.

## Citation

If you use this code, please cite the paper (citation details to be added after publication).
