# Prediction of Student Academic Performance Using Diffusion Models

This repository evaluates TabRep-Flow ([Si et al., arXiv:2504.04798](https://arxiv.org/abs/2504.04798)) for minority-class oversampling on mixed-type OECD PISA 2022 student survey data from Argentina (N = 12,111), compared against SMOTE-NC and CTGAN across Random Forest, XGBoost, and TabPFNv3.

The target is OECD PISA Level 2 mathematics proficiency (`PV1MATH >= 420.07`), which splits the cohort into 66.90% below Level 2 (8,102 students) and 33.10% at or above Level 2 (4,009 students).

## Setup & Usage

### Local (Conda)

```bash
git clone https://github.com/NicoCarrion02/diffusion-based-academic-prediction.git
cd diffusion-based-academic-prediction
conda env create -f environment.yml
conda activate pisa-diffusion

python run.py --step all
```

### Docker (GPU)

```bash
cp .env.example .env # optional: set TABPFN_TOKEN or HF_TOKEN for TabPFNv3
docker compose up --build
```

### Running Individual Steps

Each step caches its outputs automatically unless `--force` is passed:

```bash
python run.py --step download   # fetch OECD PISA 2022 SAS zip (--force-download to re-fetch)
python run.py --step convert    # convert SAS7BDAT to data/interim/pisa2022.parquet
python run.py --step metadata   # parse FORMAT.SAS variable dictionary
python run.py --step prepare    # filter ARG, drop leakage columns, 80/20 stratified split
python run.py --step select     # top-100 feature selection (MI + ExtraTrees + domain anchors)
python run.py --step diffusion  # fit TabRep-Flow on Class 1 (1:1 balance) + fidelity audit
python run.py --step benchmark  # 5x3 nested CV, 12-model holdout benchmark, stats, and SHAP
```

To run a single model manually (outputs are written under `outputs/{tables,figures}/manual/`):

```bash
python run.py --step benchmark --mode manual --model xgboost --regime both
python run.py --step benchmark --no-tune --force
```

To include TabPFNv3, register at [ux.priorlabs.ai](https://ux.priorlabs.ai) and set `TABPFN_TOKEN` (or `HF_TOKEN`) in `.env` (locally cached weights also work offline). If TabPFNv3 is unavailable in `--mode auto`, the pipeline skips it and runs Random Forest and XGBoost.

Running the full pipeline from scratch requires ~4.2 GB of disk space for the OECD archive and a CUDA GPU with at least 6 GB of VRAM (CPU fallback works but is slower). A full forced run takes ~3.5 hours on a 6 GB GPU; subsequent runs reuse `data/processed/cv_cache/` and the SHAP cache.

## Pipeline

1. Raw OECD SAS files are streamed into Parquet and paired with `FORMAT.SAS` to identify official variable types and survey missing codes. After filtering to Argentina and dropping 208 non-analytical/leakage columns (`PV2`–`PV10`, survey weights, school/student IDs), the data is split 80/20 stratified (`train.parquet`: 9,688; `test.parquet`: 2,423).
2. Missing survey codes are mapped to `NaN` and the top 100 predictors are selected on the training split using Mutual Information, ExtraTrees importance, and PISA domain anchors. Numerical features are median-imputed, nominal features use a `"MISSING"` token, and out-of-fold Target Encoding + RobustScaler are fit strictly on real training rows before transforming synthetic rows.
3. TabRep-Flow (normal quantile transform + 2D PSK encoding + MLP flow matching with discrete level snapping) is fit on real Class 1 training rows (3,207) to generate 3,274 synthetic profiles for a 1:1 split. SMOTE-NC and CTGAN are fit on the same split as oversampling baselines.
4. All 6 core candidates (Random Forest, XGBoost, and TabPFNv3 on Unbalanced and TabRep-Balanced data) are evaluated with 5x3 nested CV inside `train.parquet`. Random Forest and XGBoost are tuned via Optuna TPE; TabPFNv3 runs in fixed in-context mode.
5. All 12 model-regime configurations are refit on full `train.parquet` and evaluated once on `test.parquet`. Formal holdout comparisons use paired Wilcoxon signed-rank tests (per-student Brier error) and Exact McNemar tests (Class-1 recall and accuracy at 0.50) with per-block Holm-Bonferroni correction. SHAP explanations are computed for the CV champion and cross-checked against XGBoost TreeSHAP.

All hyperparameters and pipeline settings live in `configs/`. A full walkthrough with all tables and plots is available in [notebooks/workflow_review.ipynb](notebooks/workflow_review.ipynb).

## Results

### 5x3 Nested CV (`train.parquet`, mean ± SD)

| Rank | Candidate | F1 (High) | Recall (High) | Bal Acc | PR-AUC | ROC-AUC | Brier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **TabPFNv3 (Unbalanced)** | 0.7040 ± 0.0142 | 65.11% ± 1.72% | 77.64% ± 0.99% | 0.8073 ± 0.0153 | 0.8811 ± 0.0062 | 0.1277 ± 0.0046 |
| 2 | XGBoost (TabRep Balanced) | 0.6959 ± 0.0151 | 66.70% ± 1.81% | 77.17% ± 1.08% | 0.7868 ± 0.0117 | 0.8675 ± 0.0056 | 0.1358 ± 0.0040 |
| 3 | XGBoost (Unbalanced) | 0.6953 ± 0.0166 | 65.20% ± 2.70% | 77.08% ± 1.18% | 0.7950 ± 0.0171 | 0.8729 ± 0.0089 | 0.1325 ± 0.0056 |
| 4 | TabPFNv3 (TabRep Balanced) | 0.6926 ± 0.0192 | 62.71% ± 2.52% | 76.82% ± 1.30% | 0.8037 ± 0.0213 | 0.8774 ± 0.0089 | 0.1293 ± 0.0060 |
| 5 | Random Forest (TabRep Balanced) | 0.6763 ± 0.0150 | 66.32% ± 1.48% | 75.79% ± 1.09% | 0.7554 ± 0.0117 | 0.8430 ± 0.0070 | 0.1496 ± 0.0027 |
| 6 | Random Forest (Unbalanced) | 0.6633 ± 0.0223 | 58.50% ± 2.68% | 74.84% ± 1.45% | 0.7748 ± 0.0168 | 0.8582 ± 0.0097 | 0.1409 ± 0.0042 |

### Holdout Test Set (`test.parquet`, N = 2,423, threshold = 0.50)

| Model & Regime | ROC-AUC | PR-AUC | Accuracy | Bal Acc | F1 (High) | Recall (High) | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (Unbalanced) | 0.8497 | 0.7588 | 79.61% | 74.27% | 0.6550 | 58.48% | 0.1443 |
| Random Forest (TabRep Balanced) | 0.8334 | 0.7358 | 77.75% | 74.55% | 0.6595 | 65.09% | 0.1549 |
| Random Forest (SMOTE-NC Balanced) | 0.8499 | 0.7590 | 78.79% | 75.96% | 0.6783 | 67.58% | 0.1489 |
| Random Forest (CTGAN Balanced) | 0.8335 | 0.7341 | 77.59% | 74.59% | 0.6600 | 65.71% | 0.1546 |
| XGBoost (Unbalanced) | 0.8711 | 0.7957 | 80.64% | 77.09% | 0.6949 | 66.58% | 0.1335 |
| XGBoost (TabRep Balanced) | 0.8653 | 0.7854 | 80.27% | 76.88% | 0.6916 | 66.83% | 0.1366 |
| XGBoost (SMOTE-NC Balanced) | 0.8706 | 0.7931 | 80.73% | 77.25% | 0.6970 | 66.96% | 0.1332 |
| XGBoost (CTGAN Balanced) | 0.8691 | 0.7867 | 80.73% | 77.50% | 0.7001 | 67.96% | 0.1351 |
| **TabPFNv3 (Unbalanced)** | 0.8734 | 0.7960 | 81.18% | 77.40% | 0.6996 | 66.21% | 0.1317 |
| TabPFNv3 (TabRep Balanced) | 0.8700 | 0.7905 | 80.97% | 76.68% | 0.6900 | 63.97% | 0.1330 |
| TabPFNv3 (SMOTE-NC Balanced) | 0.8709 | 0.7935 | 81.06% | 77.12% | 0.6958 | 65.46% | 0.1325 |
| TabPFNv3 (CTGAN Balanced) | 0.8702 | 0.7929 | 81.30% | 77.87% | 0.7057 | 67.71% | 0.1331 |

TabPFNv3 (Unbalanced) is selected as the CV champion and achieves the highest holdout ROC-AUC (0.8734), PR-AUC (0.7960), and lowest Brier score (0.1317). Both TabPFNv3 and XGBoost significantly outperform Random Forest on Brier score and unbalanced recall, while performing similarly to each other on the unbalanced split.

Oversampling helps Random Forest the most: TabRep-Flow raises minority recall by +6.61 percentage points at the cost of lower specificity and accuracy due to the 50/50 training prior. On XGBoost, tuning the decision threshold on the unbalanced model ($\tau^* = 0.36$) reaches F1 = 0.7054 without synthetic data. Among oversamplers, SMOTE-NC preserves tree ROC-AUC/PR-AUC best, while CTGAN yields the highest fixed-threshold F1 on XGBoost (0.7001) and TabPFNv3 (0.7057).

TabRep-Flow reproduces the 85 numerical/discrete features well (mean KS = 0.1379, correlation MAE = 0.0393, 0% out-of-bounds, 0% exact copies), while nominal divergence (mean TVD = 0.3246) concentrates in high-cardinality occupation codes (`OCOD1`–`OCOD3`, `PROGN`) where 2D PSK packs 174–314 categories onto the unit circle. Champion TabPFNv3 SHAP rankings align significantly with exact XGBoost TreeSHAP (Spearman $\rho = 0.485$, $p = 3.19 \times 10^{-7}$; 12/20 top-20 overlap). Full metrics, statistical tests, and plots are in `outputs/tables/`, `outputs/figures/`, and [notebooks/workflow_review.ipynb](notebooks/workflow_review.ipynb).

## Repository Layout

- `configs/`: YAML configs for data paths, feature selection, models, and CV settings
- `src/data/`: OECD downloader, SAS-to-Parquet converter, `FORMAT.SAS` parser, and cohort splitter
- `src/features/`: survey missing-code cleaner, hybrid selector, imputer, and OOF target encoder
- `src/models/`: TabRep-Flow, SMOTE-NC, and CTGAN balancers, fidelity audit, and classifier wrappers
- `src/evaluation/`: metrics, plots, 5x3 nested CV tuner, Wilcoxon/McNemar tests, and SHAP
- `src/pipeline.py` and `run.py`: pipeline orchestrator and CLI
- `notebooks/workflow_review.ipynb`: end-to-end results review
- `outputs/`: saved tables and figures

## Data

Raw PISA 2022 microdata (`STU_QQQ_SAS.zip`) are published by the OECD. Raw/processed data, caches, and `.env` credentials are excluded via `.gitignore`.
