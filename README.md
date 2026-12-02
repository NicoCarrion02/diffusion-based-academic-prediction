# Prediction of Student Academic Performance Using Diffusion-Based Models

An idempotent, leakage-free tabular generative and machine learning pipeline implementing **`TabRep-Flow`** ([Si et al., arXiv:2504.04798](https://arxiv.org/abs/2504.04798)) for minority-class oversampling on mixed-type OECD PISA 2022 educational survey microdata, benchmarked against **`SMOTE-NC`** and **`CTGAN`** across **Random Forest**, **XGBoost**, and **`TabPFNv3`**.

---

## Overview & Problem Statement

Academic performance prediction on large-scale international educational assessments (such as the OECD Programme for International Student Assessment, **PISA 2022**) faces two structural challenges:
1. **High Dimensionality & Mixed Survey Modalities:** The raw PISA student questionnaire contains $1,278$ heterogeneous variables ($1,070$ analytical predictors after removing a 208-column leakage purge comprising secondary cognitive plausible values `PV2MATH`–`PV10MATH` and reading/science scores, student sampling weights `W_FSTUWT` and 80 replicate weights `W_FSTR1`–`80`, and administrative tracking identifiers such as `CNTSCHID` and `CNTSTUID`). Predictors span continuous Item Response Theory (IRT) socio-economic and attitudinal scales, discrete ordinal Likert items, binary indicators, and unordered nominal codes (`ISCO-08` parental occupations, national programme tracks).
2. **Class Imbalance at the Proficiency Threshold:** Following the OECD PISA mathematics framework, students scoring below Level 2 ($< 420.07$ points on Plausible Value 1 in Mathematics, `PV1MATH`) lack baseline mathematical proficiency. In the Argentina 2022 cohort ($N = 12,111$ students), **$66.90\%$** ($8,102$) fall below Level 2 (**Class 0: Low-Performing / At Academic Risk**), whereas only **$33.10\%$** ($4,009$) reach Level 2 or above (**Class 1: Proficient / High-Performing**)—an approximate $2:1$ class imbalance.

This repository synthesizes minority-class (`Class 1`) student profiles in native survey space using **`TabRep-Flow`** (alongside **`SMOTE-NC`** and **`CTGAN`** baselines), balances training cohorts $1:1$, and evaluates **Random Forest**, **XGBoost**, and **`TabPFNv3`** under a **Nested Cross-Validation** protocol with **Nadeau–Bengio variance-corrected inference**, **Exact McNemar, paired stratified bootstrap, & Brier Wilcoxon tests with Holm–Bonferroni adjustment**, and **SHAP (`TreeExplainer` + opt-in `PermutationExplainer`)** attributions.

### Scope & Non-Goals
- **Goals:** Faithful empirical adaptation and boundary analysis of `TabRep-Flow` on mixed-type educational survey microdata; rigorous $1:1$ balancing comparison across four regimes (`Unbalanced`, `TabRep`, `SMOTE-NC`, `CTGAN`) and three classifier families; leakage-free Nested CV statistical inference and interpretability.
- **Non-Goals:** Inventing a new diffusion model family; cross-national transfer learning beyond the Argentina PISA 2022 cohort ($N = 12,111$); real-time edge/production serving; replacing generative modeling with post-hoc threshold tuning (inner-fold optimal thresholds are reported alongside fixed $\tau = 0.50$ strictly as an operating-point diagnostic).

---

## Quickstart & CLI

All pipeline stages are **idempotent**: existing intermediate artifacts and parameter-fingerprinted caches are reused automatically unless `--force` (or an explicit CLI selection override) is passed.

### Option 1: Docker with GPU Acceleration (Recommended)
```bash
git clone https://github.com/NicoCarrion02/diffusion-based-academic-prediction.git
cd diffusion-based-academic-prediction

# Optional: configure TABPFN_TOKEN or HF_TOKEN in .env for TabPFNv3 evaluation
cp .env.example .env

# Build and execute the full pipeline with GPU acceleration
docker compose up --build
```

### Option 2: Conda / Local Workstation
```bash
conda env create -f environment.yml
conda activate pisa-diffusion

# Verify cold-clone automated test suite (passes without raw SAS/Parquet caches)
pytest tests/ -v

# Execute complete end-to-end pipeline (Automatic Nested CV selection)
python run.py --step all
```

### Pipeline Stages & CLI Execution Mapping

| CLI Command Option | Pipeline Stage & Target Module | Description & Output Artifacts |
| :--- | :--- | :--- |
| `python run.py --step download` | Stage 1 (`src/data/downloader.py`) | Idempotent download of OECD PISA 2022 `STU_QQQ_SAS.zip` with ZIP integrity verification (`--force` re-extracts from valid cached ZIP; `--force-download` forces fresh OECD download). |
| `python run.py --step convert` | Stage 2 (`src/data/converter.py`) | Streams `SAS7BDAT` in 50k chunks into compressed Parquet (`data/interim/pisa2022.parquet`). |
| `python run.py --step metadata` | Stage 3 (`src/data/metadata_explorer.py`) | Parses `FORMAT.SAS` to build the 1,278-variable survey metadata dictionary JSON. |
| `python run.py --step prepare` | Stage 4 (`src/data/loader.py`) | Filters ARG, binarizes `PV1MATH` at Level 2 (`420.07`), purges 208 leakage columns, and creates fingerprinted stratified 80/20 train/test splits. |
| `python run.py --step select` | Stage 5 (`src/features/selector.py`) | Fits intra-split feature selector ($k=100$) combining domain anchors with Mutual Information & ExtraTrees scores. |
| `python run.py --step diffusion` | Stage 6 (`src/models/diffusion/balancer.py`) | Fits `TabRep-Flow` on minority class ($N_1 = 3,207$) to generate synthetic profiles and create the 1:1 balanced training set with distribution audit diagnostics. |
| `python run.py --step benchmark` | Stages 7–8 (`src/pipeline.py`) | Executes Nested CV model tuning, refits champions on 100% training data, evaluates all regimes on held-out `test.parquet`, and produces statistical test tables and SHAP plots (add `--tabpfn-shap` for opt-in cached `TabPFNv3` PermutationSHAP + concordance). |
| `python run.py --step all` | Stages 1–8 (`src/pipeline.py`) | Runs complete end-to-end pipeline idempotently from raw OECD download to final test benchmark and figures. |

### Automatic vs. Manual Model Selection Modes
```bash
# Automatic mode (default): Nested CV tuning & ranking across candidates
python run.py --step benchmark --mode auto --metric f1_high_performing --force

# Manual mode: outputs isolated under outputs/{tables,figures}/manual/ to protect canonical auto artifacts
python run.py --step benchmark --mode manual --model xgboost --regime both --metric f1_high_performing
python run.py --step benchmark --mode manual --model random_forest --regime balanced --n-trials 20
python run.py --step benchmark --mode manual --model tabpfn --regime both

# Baseline evaluation without inner hyperparameter search
python run.py --step benchmark --no-tune --force

# Opt-in cached two-tier PermutationSHAP for TabPFNv3 + TreeSHAP rank concordance
python run.py --step benchmark --tabpfn-shap --force
```

### Optional: `TabPFNv3` Foundation Model Activation (`.env`)
The pipeline and notebook execute by default using **Random Forest** and **XGBoost**. To also evaluate **`TabPFNv3`**:
1. Register a free academic account at the [PriorLabs Portal](https://ux.priorlabs.ai) and copy your token from [Account Settings](https://ux.priorlabs.ai/account) (or authorize gated weights via `HF_TOKEN`).
2. Copy `.env.example` to `.env` and set `TABPFN_TOKEN=...` (or `HF_TOKEN=...`). Locally cached weights are also supported offline.
3. In `--mode auto`, if neither token nor cached weights are present, the pipeline logs a warning and evaluates Random Forest and XGBoost cleanly; in `--mode manual --model tabpfn`, it fails fast with a clear `RuntimeError`.

### System Requirements & Compute Footprint
- **Disk Storage:** $\approx 4.2\text{ GB}$ for the raw OECD SAS archive (`STU_QQQ_SAS.zip`); $\approx 500\text{ MB}$ for interim compressed Parquet files, metadata JSON dictionaries, and processed fold caches.
- **Hardware Requirements:** NVIDIA GPU with $\ge 6\text{ GB}$ VRAM recommended (tested on CUDA 12.1); CPU fallback supported. $\ge 16\text{ GB}$ system RAM recommended for TabPFNv3 in-context matrix evaluation.
- **Execution Times (GPU):** Diffusion balancing takes $\approx 49\text{s}$ for full training ($\approx 45\text{s}$ per CV fold). Full end-to-end execution under $5 \times 3$ Nested CV (`20` cached TabRep folds + Optuna TPE + `SMOTE-NC`/`CTGAN` baselines + `TabPFNv3` + statistical tests + SHAP) runs in $\approx 2.5\text{--}3.5\text{ hours}$ on a single 6 GB laptop GPU (cached CV splits make subsequent tuning runs much faster).

---

## Experimental Results ($k = 100$)

All results below are generated directly from the verified **$5 \times 3$ Nested CV** pipeline (`configs/models.yaml`) with 5-fold out-of-fold real-cohort `TargetEncoder` (sharing identical 5-fold OOF encoding support across real and synthetic minority rows), leakage-free raw-train baseline tuning, Holm–Bonferroni multiple-testing adjustment, dedicated Brier Wilcoxon calibration tests, and inner-fold tuned-threshold diagnostics.

### 1. Independent Held-Out Test Set Benchmark — Primary Regimes ($N_{\text{test}} = 2,423$)
Evaluated once on the held-out Argentina cohort ($1,621$ Class 0 [`66.90%`], $802$ Class 1 [`33.10%`]) at fixed decision threshold $\tau = 0.50$, alongside inner-fold optimal-threshold F1 (`Tuned F1 @ τ*`):

| Model & Training Regime | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | Specificity | High-Perf F1 | High-Perf Recall | Brier Score | Tuned F1 (`τ*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Unbalanced)** | `0.8497` | `0.7588` | `79.61%` | `74.27%` | **90.07%** | `0.6550` | `58.48%` | `0.1443` | `0.6825` (`0.36`) |
| **Random Forest (TabRep Balanced)** | `0.8334` | `0.7358` | `77.75%` | `74.55%` | `84.02%` | `0.6595` | `65.09%` | `0.1549` | `0.6696` (`0.43`) |
| **XGBoost (Unbalanced)** | `0.8711` | `0.7957` | `80.64%` | `77.09%` | `87.60%` | `0.6949` | `66.58%` | `0.1335` | **0.7054** (`0.36`) |
| **XGBoost (TabRep Balanced)** *(Tree CV Champ)* | `0.8653` | `0.7854` | `80.27%` | `76.88%` | `86.92%` | `0.6916` | **66.83%** | `0.1366` | `0.6910` (`0.40`) |
| **TabPFNv3 (Unbalanced)** | **0.8734** | **0.7960** | **81.18%** | **77.40%** | `88.59%` | **0.6996** | `66.21%` | **0.1317** | `0.6996` (`0.50`) |
| **TabPFNv3 (TabRep Balanced)** | `0.8700` | `0.7905` | `80.97%` | `76.68%` | `89.39%` | `0.6900` | `63.97%` | `0.1330` | `0.6900` (`0.50`) |

### 2. Classic Oversampling Baselines (`SMOTE-NC` & `CTGAN`, $N_{\text{test}} = 2,423$)
Evaluated on the exact same held-out test split (`outputs/tables/benchmark_results.csv`, paired statistical comparisons in `outputs/tables/holdout_baseline_comparisons.csv`, tuned hyperparameters in `outputs/tables/baseline_oversampler_hyperparameters.json`):

| Model & Training Regime | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | Specificity | High-Perf F1 | High-Perf Recall | Brier Score | Tuned F1 (`τ*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (SMOTE-NC Balanced)** | `0.8497` | `0.7581` | `79.65%` | `76.29%` | `86.24%` | `0.6834` | `66.33%` | `0.1482` | `0.6808` (`0.45`) |
| **XGBoost (SMOTE-NC Balanced)** | `0.8670` | `0.7896` | `80.77%` | **77.28%** | `87.60%` | **0.6974** | **66.96%** | `0.1362` | `0.6926` (`0.31`) |
| **TabPFNv3 (SMOTE-NC Balanced)** | **0.8709** | **0.7935** | **81.06%** | `77.12%` | **88.77%** | `0.6958` | `65.46%` | **0.1325** | **0.6958** (`0.50`) |
| **Random Forest (CTGAN Balanced)** | `0.8356` | `0.7353` | `77.75%` | `73.89%` | `85.32%` | `0.6502` | `62.47%` | `0.1525` | `0.6667` (`0.38`) |
| **XGBoost (CTGAN Balanced)** | `0.8574` | `0.7666` | `79.82%` | `76.07%` | `87.17%` | `0.6806` | `64.96%` | `0.1403` | `0.6881` (`0.41`) |
| **TabPFNv3 (CTGAN Balanced)** | `0.8680` | `0.7886` | `80.81%` | `77.09%` | `88.09%` | `0.6951` | `66.08%` | `0.1340` | `0.6951` (`0.50`) |

### 3. $5 \times 3$ Nested Cross-Validation Inference (Nadeau–Bengio Corrected + Holm, `train.parquet` Only)
Evaluated strictly on held-out outer validation folds ($n_{\text{val}} / n_{\text{tr}} = 1,937 / 7,751$, accounting for $75\%$ training-set overlap):

| Model | Metric | Mean Unbalanced | Mean Balanced | Mean Diff | 95% NB CI | Folds Improved | $t_{\text{NB}}$ | $p_{\text{NB}}$ | $p_{\text{NB,Holm}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Recall (High-Perf) | `58.50%` | `66.32%` | `+7.83%` | `[+4.37%, +11.29%]` | `5/5` | `6.28` | **0.0033** | **0.0329** |
| **Random Forest** | F1 (High-Perf) | `0.6633` | `0.6763` | `+0.0130` | `[-0.0155, +0.0416]` | `3/5` | `1.27` | `0.2729` | `1.0000` |
| **Random Forest** | Balanced Accuracy | `74.84%` | `75.79%` | `+0.95%` | `[-0.91%, +2.81%]` | `3/5` | `1.42` | `0.2283` | `1.0000` |
| **Random Forest** | ROC-AUC | `0.8582` | `0.8430` | `-0.0152` | `[-0.0225, -0.0079]` | `0/5` | `-5.79` | **0.0044** | **0.0398** |
| **XGBoost** | Recall (High-Perf) | `65.20%` | `66.70%` | `+1.50%` | `[-0.38%, +3.38%]` | `5/5` | `2.21` | `0.0914` | `0.6399` |
| **XGBoost** | F1 (High-Perf) | `0.6953` | `0.6959` | `+0.0006` | `[-0.0164, +0.0176]` | `3/5` | `0.10` | `0.9283` | `1.0000` |
| **XGBoost** | Balanced Accuracy | `77.08%` | `77.17%` | `+0.09%` | `[-1.05%, +1.22%]` | `3/5` | `0.21` | `0.8457` | `1.0000` |

### 4. Held-Out Test Inference (Bootstrap + Exact McNemar + Brier Wilcoxon + Holm, $N_{\text{test}} = 2,423$)
Exact McNemar's test is paired strictly with binary correctness metrics (**Minority Recall** on $N_1 = 802$ Class 1 rows and **Overall Accuracy** on all $N = 2,423$ rows), Wilcoxon signed-rank tests are scoped strictly to dedicated **Brier Score** calibration rows, and Phipson–Smyth $(c+1)/(B+1)$ bootstrap $p$-values are reported alongside Holm–Bonferroni adjusted $p$-values:

| Model | Metric | Unbalanced | TabRep Balanced | Difference | 95% Bootstrap CI | $p_{\text{boot}}$ (`Holm`) | Exact McNemar / Brier Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Recall (High-Perf) | `58.48%` | `65.09%` | **`+6.61%`** | `[+4.61%, +8.60%]` | `0.0010` (**0.0240**) | McNemar **$1.55 \times 10^{-10}$** ($b=63, c=10$) |
| **Random Forest** | F1 (High-Perf) | `0.6550` | `0.6595` | `+0.0045` | `[-0.0124, +0.0212]` | `0.6127` (`1.0000`) | — *(Composite metric)* |
| **Random Forest** | Overall Accuracy | `79.61%` | `77.75%` | `-1.86%` | `[-2.97%, -0.78%]` | `0.0010` (**0.0240**) | McNemar **`0.0011`** ($b=69, c=114$) |
| **Random Forest** | Brier Score (Full / C1) | `0.1443` / `0.2561` | `0.1549` / `0.2217` | `+0.0106` / `-0.0343` | `[+0.0084, +0.0129]` | `0.0010` (**0.0240**) | Wilcoxon **$1.62 \times 10^{-36}$** / **$2.18 \times 10^{-36}$** *(Holm)* |
| **XGBoost** | Recall (High-Perf) | `66.58%` | `66.83%` | `+0.25%` | `[-1.50%, +2.12%]` | `0.8476` (`1.0000`) | McNemar `0.8991` ($b=32, c=30$) |
| **XGBoost** | F1 (High-Perf) | `0.6949` | `0.6916` | `-0.0032` | `[-0.0184, +0.0120]` | `0.6487` (`1.0000`) | — *(Composite metric)* |
| **XGBoost** | Brier Score (Full) | `0.1335` | `0.1366` | `+0.0032` | `[+0.0004, +0.0060]` | `0.0260` (`0.3638`) | Wilcoxon **$4.52 \times 10^{-15}$** *(Holm)* |
| **TabPFNv3** | F1 (High-Perf) | `0.6996` | `0.6900` | `-0.0096` | `[-0.0221, +0.0033]` | `0.1319` (`1.0000`) | — *(Composite metric)* |
| **TabPFNv3** | Recall (High-Perf) | `66.21%` | `63.97%` | `-2.24%` | `[-3.74%, -0.62%]` | `0.0100` (`0.1699`) | McNemar `0.0096` ($b=13, c=31$) |
| **TabPFNv3** | Brier Score (Class 1) | `0.2283` | `0.2417` | `+0.0134` | `[+0.0092, +0.0175]` | `0.0010` (**0.0240**) | Wilcoxon **$3.23 \times 10^{-11}$** *(Holm)* |

### 5. Key Empirical Findings & Methodological Discussion
1. **Minority Recall vs. Specificity Trade-Off in Bagging (`Random Forest`):** `TabRep-Flow` $1:1$ balancing increases minority proficiency recall by **`+6.61 pp` on the held-out test set** (Class-1 Exact McNemar $p = 1.55 \times 10^{-10}$, Holm-adjusted $p_{\text{boot}} = 0.0240$, reclassifying $63 - 10 = 53$ net proficient students from false negatives to true positives) and **`+7.83 pp` across $5 \times 3$ Nested CV** ($p_{\text{NB}} = 0.0033$, $p_{\text{NB,Holm}} = 0.0329$). Because training on a $1:1$ balanced prior ($P_{\text{train}}(Y=1) = 0.500$) while evaluating at fixed $\tau = 0.50$ shifts posteriors upward, majority specificity decreases (`90.07% -> 84.02%`) and Overall Accuracy drops (`79.61% -> 77.75%`, McNemar $p = 0.0011$). Dedicated Brier Wilcoxon tests confirm opposite calibration shifts: Class-1 Brier improves (`0.2561 -> 0.2217`, $p_{\text{Holm}} = 2.18 \times 10^{-36}$) while full-cohort Brier increases (`0.1443 -> 0.1549`, $p_{\text{Holm}} = 1.62 \times 10^{-36}$).
2. **In-Context Conditioning with `TabPFNv3` & Threshold Tuning vs. Oversampling:** At fixed $\tau = 0.50$, **`TabPFNv3 (Unbalanced)`** leads the entire benchmark outright (`F1 = 0.6996`, `ROC-AUC = 0.8734`, `PR-AUC = 0.7960`, `Balanced Accuracy = 77.40%`, `Brier = 0.1317`), outperforming all three oversampling regimes (`TabRep`: `0.6900`, `SMOTE-NC`: `0.6958`, `CTGAN`: `0.6951`) with no Holm-significant discrimination gain from synthetic balancing. Furthermore, **inner-fold threshold tuning (`C25`) on `XGBoost (Unbalanced)` ($\tau^* = 0.36$) reaches `F1 = 0.7054` (`Recall = 76.43%`)** — the highest F1 in the study — while `Random Forest (Unbalanced)` at $\tau^* = 0.36$ improves from `F1 = 0.6550 -> 0.6825` (`Recall = 75.31%`), confirming that threshold calibration on well-calibrated unbalanced models dominates fixed-threshold synthetic oversampling under moderate $2:1$ imbalance.
3. **Classic Oversampling Baselines (`SMOTE-NC` & `CTGAN`):** Across tree classifiers (`outputs/tables/holdout_baseline_comparisons.csv`, `outputs/tables/baseline_oversampler_hyperparameters.json`), `SMOTE-NC` provides the strongest tree-model balance at fixed $\tau = 0.50$—lifting `Random Forest` F1 (`0.6550 -> 0.6834`, Recall `+7.86 pp`, McNemar $p = 3.52 \times 10^{-14}$) and `XGBoost` F1 (`0.6949 -> 0.6974`) while preserving `Random Forest` PR-AUC (`0.7588` vs. `0.7581`). Conversely, `CTGAN` degrades tree PR-AUC (`-0.0235` RF, `-0.0292` XGB), while `TabRep-Flow` outperforms `CTGAN` on both tree ensembles (`XGBoost` PR-AUC `+0.0189`, $p_{\text{boot}} = 0.001$).
4. **Gradient Boosting Calibration & $5 \times 3$ Nested CV (`XGBoost`):** Under $5 \times 3$ Nested CV, `XGBoost (TabRep Balanced)` (`F1 = 0.6959 ± 0.0151`) and `XGBoost (Unbalanced)` (`F1 = 0.6953 ± 0.0166`) are statistically tied ($p_{\text{NB}} = 0.9283$, $p_{\text{NB,Holm}} = 1.0000$). On the held-out test set at $\tau = 0.50$, `XGBoost (Unbalanced)` (`F1 = 0.6949`, `ROC-AUC = 0.8711`, `PR-AUC = 0.7957`, `Brier = 0.1335`) slightly edges `XGBoost (TabRep Balanced)` (`F1 = 0.6916`, `ROC-AUC = 0.8653`, `PR-AUC = 0.7854`, `Brier = 0.1366`), with no Holm-significant discrimination difference ($p_{\text{boot,Holm}} \ge 0.2559$).
5. **Disentangled Generative Fidelity & High-Cardinality 2D PSK Bottleneck:**
   - **Numerical Manifold Fidelity ($85$ Continuous & Ordinal/Binary Features):** `TabRep-Flow` achieves mean two-sample KS $= \mathbf{0.1379}$ (`median = 0.1208`), mean 1-Wasserstein $= \mathbf{0.3380}$, pairwise Pearson correlation $\text{MAE} = \mathbf{0.0398}$, and **`0.0%` exact memorization** (full-reference mixed nearest-neighbor audit). The `0.00%` out-of-bounds rate on continuous features is structurally guaranteed by `QuantileTransformer.inverse_transform()`, while `snap_discrete_levels=True` snaps the $40$ discrete Likert/binary items onto valid survey codes.
   - **Nominal Category Fidelity ($15$ Unordered Categorical Features) & Angular Crowding:** Evaluated via Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum_{c} |P_{\text{real}}(c) - P_{\text{synth}}(c)|$), nominal features yield mean TVD $= \mathbf{0.3246}$ (`median = 0.2173`). Low-cardinality items ($K \le 7$, e.g. `ST327Q07JA`, `ST327Q08JA`) achieve low TVD (`0.072–0.116`), whereas high-cardinality `ISCO-08` occupational codes and programme tracks exhibit high divergence: `OCOD3` ($\text{TVD} = 0.6566$; $K = 240$ full train / $174$ minority Class 1), `OCOD1` ($\text{TVD} = 0.5958$; $K = 336$ full train / $256$ minority), `OCOD2` ($\text{TVD} = 0.5540$; $K = 393$ full train / $314$ minority), `LANGN` (`0.5500`), and `PROGN` (`0.5264`, `#7` global SHAP driver). Under 2D unit-circle Phase-Shift Keying $(\sin(2\pi k / K), \cos(2\pi k / K))$, adjacent categories are separated by $\Delta\theta = 2\pi / K$ radians; for $K = 174\text{--}314$ in the minority cohort, $\Delta\theta \approx 0.020\text{--}0.036\text{ rad}$ ($1.15^\circ\text{--}2.07^\circ$), so small 50-step Heun ODE integration errors scatter trajectories into neighboring `atan2` sectors—explaining why `SMOTE-NC` (majority-vote categorical preservation) preserves tree PR-AUC better than 2D PSK diffusion.
6. **SHAP Interpretability:** With leak-free 5-fold OOF `TargetEncoder` preventing high-cardinality nominal memorization, exact `TreeExplainer` attributions (displayed in native unscaled survey units via `display_data=X_test`) highlight mathematics self-efficacy (`MATHEFF`, `#1`, mean $|\text{SHAP}| = 0.2967$), weekly instructional periods (`ST059Q02JA`, `#2`, `0.2560`), home digital devices (`ST253Q01JA`, `#3`, `0.2304`), leisure digital-resource hours (`ST326Q05JA`, `#4`, `0.2044`), student gender (`ST004D01T`, `#5`, `0.1839`), growth mindset (`ST263Q02JA`, `#6`, `0.1789`), study programme track (`PROGN`, `#7`, `0.1709`), and home books (`ST255Q01JA`, `#8`, `0.1546`). Opt-in `--tabpfn-shap` adds cached two-tier `PermutationExplainer` explanations for `TabPFNv3` and Spearman/Kendall rank concordance (`outputs/tables/shap_model_concordance.csv`).

---

## Pipeline Architecture & Methodology

### Pipeline Data Flow Architecture
```text
OECD Raw SAS ──> converter.py ──> Interim Parquet ──> loader.py ──> Stratified 80/20 Splits
                                                                          │
       ┌──────────────────────────────────────────────────────────────────┘
       ▼
train.parquet (5x3 Nested CV Splits)
       │
       ├──> FeatureSelector (k=100) ──> NativeImputer
       │                                   │
       │                                   ├──> TabRep-Flow / SMOTE-NC / CTGAN ──> Balanced Split
       │                                   │                                              │
       │                                   └──> Real-Cohort OOF FeatureEncoderScaler ─────┤
       │                                                                                  ▼
       └──> Nested Tuning & Model Selection (RF, XGBoost, TabPFNv3) <─────────────────────┘
                                                        │
                                                        ▼ Champion Refit
                                              Held-Out test.parquet
                                                        │
                                                        ▼
                                      Statistical Inference & SHAP Analysis
```

### 1. `TabRep-Flow` Architecture vs. PISA-2022 Adaptations
- **Core `TabRep-Flow` Components ([Si et al., arXiv:2504.04798](https://arxiv.org/abs/2504.04798)):**
  - Numerical representation via `sklearn.preprocessing.QuantileTransformer(output_distribution="normal")` and exact inverse quantile transformation.
  - Categorical representation via **2D `CatConverter` Phase-Shift Keying (PSK)** $(\sin(2\pi k / K_j), \cos(2\pi k / K_j))$ and `atan2` angular sector decoding.
  - Velocity backbone **`TabRepFlowMLP`**: `SinusoidalTimeEmbedding` ($d_t = 1024$) + 4-layer feed-forward ReLU MLP `[1024, 2048, 2048, 1024]` (`dropout = 0.0`, no `LayerNorm`), trained under linear Conditional Flow Matching with `Adam` (`lr = 1e-3`, `weight_decay = 5e-4`), `ReduceLROnPlateau`, and 50-step second-order Heun ODE integration.
- **Dataset-Specific PISA Adaptations:**
  1. `snap_discrete_levels=True`: Post-inversion nearest-level snapping for the $40$ discrete ordinal/binary questionnaire scales so generated responses remain valid integer Likert/indicator levels.
  2. `"MISSING"` nominal category token preserving structured item non-response on routing-skipped fields (`OCOD1–3`, `PROGN`).
  3. Minority-only (`Class 1`, $N_1 = 3,207$) training to synthesize $N_0 - N_1 = 3,274$ profiles ($1:1$ balance: $6,481$ vs. $6,481$).

### 2. Leakage-Free Nested Cross-Validation & Statistical Protocol
- **Intra-Split Preprocessing & Out-of-Fold Real-Cohort Target Encoding:** Every inner and outer CV split independently fits `FeatureSelector` ($k = 100$) $\to$ `NativeImputer` $\to$ `DatasetBalancer` $\to$ **real-cohort out-of-fold `FeatureEncoderScaler`** (5-fold `StratifiedKFold` `TargetEncoder` fitted strictly on observed real rows, with synthetic minority rows mapped through the exact same 5 fold-specific encoders via `transform_synthetic_oof()` to preserve identical OOF encoding support and prevent train-vs-test exact-value shortcuts).
- **Nested Model Selection ($5 \times 3$ Nested CV):** Default `configs/models.yaml` configures `outer_cv_folds: 5` and `inner_cv_folds: 3` (`"inner_validation_protocol": "stratified_k_fold"` recorded in `best_hyperparameters.json`), tuning hyperparameters $\hat{\theta}_k$ via Optuna Multivariate TPE strictly inside $\mathcal{D}_{\text{outer\_tr}}^{(k)}$ and evaluating candidates on untouched outer validation folds $\mathcal{D}_{\text{outer\_val}}^{(k)}$.
- **Statistical Inference Protocol:** Correlated $K$-fold CV comparisons use the **Nadeau & Bengio (2003) variance-corrected resampled $t$-test** with Holm–Bonferroni adjustment; held-out test comparisons ($N_{\text{test}} = 2,423$) combine **Exact McNemar binomial tests** (Recall on Class 1, Accuracy on full test), **paired stratified bootstrap $95\%$ CIs** with Phipson–Smyth $(c+1)/(B+1)$ $p$-values, **paired Wilcoxon signed-rank tests** scoped strictly to dedicated `"Brier Score"` and `"Brier Score (Class 1)"` calibration rows, and **Holm–Bonferroni adjusted $p$-values**.

---

## Project Layout

```text
├── configs/
│   ├── config.yaml               # Data paths, country filter (ARG), Level 2 threshold (420.07), seeds
│   ├── features.yaml             # Intra-split feature selection (k=100), real-cohort OOF target encoding
│   └── models.yaml               # TabRep-Flow hyperparameters, classifier search spaces, 5x3 Nested CV
├── data/                         # Ignored by git (downloaded/generated idempotently)
│   ├── raw/                      # Raw OECD STU_QQQ_SAS.zip, CY08MSP_STU_QQQ.SAS7BDAT & FORMAT.SAS
│   ├── interim/                  # Compressed Parquet (pisa2022.parquet) & SAS metadata dictionary JSON
│   └── processed/                # Fingerprinted 80/20 splits, balanced splits & Nested CV fold cache
├── Dockerfile                    # CUDA 12.1 runtime container for GPU execution
├── docker-compose.yml            # GPU container execution with volume mounts & optional .env passthrough
├── environment.yml               # Conda environment specification (incl. imbalanced-learn & sdv)
├── requirements.txt              # Pip dependencies (PyTorch, scikit-learn, XGBoost, Optuna, TabPFN, SHAP)
├── .env.example                  # Template for optional TabPFNv3 authentication (TABPFN_TOKEN / HF_TOKEN)
├── notebooks/
│   └── workflow_review.ipynb     # End-to-end walkthrough of all 8 pipeline stages
├── outputs/
│   ├── figures/                  # TabRep density audit, ROC/PR curves, Confusion Matrices, SHAP plots
│   └── tables/                   # Nested CV selection, tuned hyperparams JSON, benchmark & stat CSVs
├── src/
│   ├── data/
│   │   ├── downloader.py         # Idempotent OECD PISA 2022 downloader with ZIP integrity verification
│   │   ├── converter.py          # Streaming 50k-chunk SAS7BDAT to compressed Parquet converter
│   │   ├── metadata_explorer.py  # Quote-aware SAS PROC FORMAT parser & 1,278-variable taxonomy
│   │   └── loader.py             # Filter ARG, PV1MATH binarization, 208-col leakage purge, 80/20 split
│   ├── features/
│   │   ├── cleaner.py            # Format-declared missing-code sanitizer, leakage guard & categorizer
│   │   ├── encoders.py           # Categorical encoders (OOF Empirical Bayes TargetEncoder, CatBoost, Freq)
│   │   ├── selector.py           # Supervised FeatureSelector (Hybrid MI + ExtraTrees + Domain Anchors)
│   │   └── preprocessor.py       # Survey-native imputer & real-cohort OOF FeatureEncoderScaler
│   ├── models/
│   │   ├── diffusion/
│   │   │   ├── tabrep_adapter.py # TabRep-Flow velocity backbone & converters (NQT + 2D PSK + 4-layer MLP)
│   │   │   ├── balancer.py       # Minority-class (Class 1) synthesis & 1:1 balancer (TabRep/SMOTE-NC/CTGAN)
│   │   │   └── diagnostics.py    # Disentangled numerical KS/Wasserstein, nominal TVD & full-ref NN audit
│   │   └── classifiers/
│   │       ├── random_forest.py     # Random Forest builder & trainer
│   │       ├── xgboost_classifier.py # CPU-hist XGBoost builder & trainer
│   │       └── tabpfn_classifier.py # TabPFNv3 wrapper + single-pass raw-logit calibration helpers
│   ├── evaluation/
│   │   ├── metrics.py            # Shared binary metrics (ROC-AUC, PR-AUC, Bal Acc, Spec, F1, Recall, Brier)
│   │   ├── plots.py              # 6-curve ROC, PR, Confusion Matrix & feature importance plots
│   │   ├── tuning.py             # Nested CV Optuna TPE tuner, threshold tuning & auto/manual selector
│   │   ├── statistical_tests.py  # Nadeau-Bengio CV t-test, Exact McNemar, Bootstrap, Brier Wilcoxon & Holm
│   │   └── explainability.py     # TreeSHAP & opt-in cached PermutationSHAP + rank concordance
│   └── pipeline.py               # Master pipeline orchestrator
├── tests/
│   ├── test_workflow.py          # Cold-clone end-to-end unit & integration suite (pytest)
│   └── test_audit_regressions.py # Isolated tmp_path regression suite covering pipeline invariants
└── run.py                        # Unified CLI entrypoint supporting auto/manual modes & opt-in flags
```

---

## System Limitations, Risks & Mitigations

| System Limitation / Risk | Underlying Mechanism & Impact | Architectural Mitigation & Guidance |
| :--- | :--- | :--- |
| **2D PSK Angular Crowding on High-Cardinality Nominals** | Packing $K = 174\text{--}314$ minority categories (`OCOD1–3`) on the 2D unit circle leaves $\Delta\theta \approx 1.15^\circ\text{--}2.07^\circ$. Small Heun ODE dispersion scatters categories into neighboring `atan2` sectors ($\text{TVD} \approx 0.55\text{--}0.65$), introducing noise on top SHAP predictors (`OCOD1`, `OCOD2`). | **Documented Boundary Invariant:** Reported as an empirical finding regarding Si et al.'s representation. Downstream Random Forest mitigates noise via feature subsampling (`max_features="sqrt"`). Hierarchical 2-digit ISCO grouping ($K \approx 43$) and learned entity embeddings are scoped for future work. |
| **Prior Shift vs. Threshold Sensitivity** | Training on a 1:1 synthetic balanced prior ($P_{\text{train}}(Y=1) = 0.500$) shifts predicted posterior probabilities upward. Evaluating at fixed $\tau = 0.50$ increases minority recall (`+6.61 pp` in Random Forest) but lowers majority specificity (`-6.05 pp`) and overall accuracy (`-1.86 pp`). | **Multi-Metric & Threshold Diagnostics:** Accuracy is never evaluated in isolation; balanced accuracy, high-performing F1, inner-fold tuned-threshold metrics (`τ*`), and Holm-adjusted paired statistical tests are reported alongside ROC/PR curves. |
| **Compute Footprint & Scaling Limits** | Training a 4-layer flow velocity MLP for 500–600 epochs across $5 \times 3$ Nested CV folds with Optuna hyperparameter optimization is computationally intensive. | **Fingerprinted Idempotent Caching:** Precomputed fold splits, feature selection matrices, and balanced synthetic cohorts are cached with parameter/index SHA-256 fingerprints in `data/processed/cv_cache/`, eliminating redundant diffusion training across Optuna trials. |
| **Educational Microdata Privacy** | PISA student records contain sensitive socio-economic and attitudinal microdata. | **Zero-Data Git Policy:** Raw `.sas7bdat`, Parquet splits, and model weights are git-ignored; all synthetic cohorts are generated strictly within local user environments. |

---

## License, Data Attribution & Privacy Policy

- **Code License:** Released for academic and open-source research use (see repository license terms).
- **OECD PISA 2022 Data Attribution:** Raw student questionnaire microdata (`STU_QQQ_SAS.zip`, `CY08MSP_STU_QQQ.SAS7BDAT`) are published publicly by the **Organisation for Economic Co-operation and Development (OECD)** under the PISA 2022 International Database terms of use. Users are responsible for complying with OECD data usage conditions when downloading data via `run.py --step download`.
- **Zero-Data / Zero-Checkpoint Git Policy:** `.gitignore` excludes all `.sas7bdat`, `.zip`, `.parquet`, `.json` metadata caches, `.env` secrets, and `.pkl`/`.pt` weights so no raw survey records or credentials are ever committed to version control.
