# SentinelML

SentinelML investigates binary intrusion detection on curated [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022) network-flow records. It compares Logistic Regression, Random Forest, and HistGradientBoosting, emphasizing attack recall and false alarms on benign traffic. The public [six-page Streamlit application](https://ml-sentinel.streamlit.app/) provides data exploration, preprocessing demonstrations, model comparison, inference, and bounded interactive training.

**Research question:** How far can a binary IoT intrusion detector reduce false alarms on benign traffic while retaining attack recall under leakage-aware validation?

## 1. Environment and dataset

Install [Git](https://git-scm.com/), [Git LFS](https://git-lfs.com/), and [uv](https://docs.astral.sh/uv/). `.python-version` specifies Python 3.12. `pyproject.toml` lists package requirements, while `uv.lock` pins the native Python environment. `requirements.txt` is a hash-pinned **runtime-only** export: use `uv sync --locked` to install development tools such as `pytest` as well.

From a terminal:

```sh
git lfs install
git clone https://github.com/xalishahruh/sentinel-ml.git
cd sentinel-ml
git lfs pull
uv sync --locked
```

The following are tracked through Git LFS and **must be the actual file contents, not 132-byte pointer files**:

| File | Expected size |
| --- | ---: |
| `data/raw/rt-iot2022.zip` | 3,445,559 bytes |
| `data/processed/cleaned_dataset.parquet` | 6,136,809 bytes |

Use `git lfs ls-files` to inspect tracked assets and verify that the two files were downloaded. The source ZIP's recorded SHA-256 is `bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e`. This identifies the project's downloaded copy; it is **not** independently authenticated against a UCI-published checksum.

## 2. Verify the frozen implementation without overwriting it

Run these checks from the repository root **after** `uv sync --locked` and `git lfs pull`.

**macOS / Linux:**

```sh
PYTHONPATH=src uv run --locked python -c 'import json; from sentinel_ml.data import audit_dataset; print(json.dumps(audit_dataset("data/raw/rt-iot2022.zip")[2], indent=2))'
PYTHONPATH=.:src uv run --locked python -m pytest -q
PYTHONPATH=src uv run --locked python experiments/run_experiments.py --evaluate-only
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = '.;src'
uv run --locked python -c "from sentinel_ml.data import audit_dataset; print(audit_dataset('data/raw/rt-iot2022.zip')[2])"
uv run --locked python -m pytest -q
uv run --locked python experiments/run_experiments.py --evaluate-only
```

The data audit checks the original source schema and documented curation; the tests cover data transformation, preparation, saved inference, model evaluation, diagnostics, and selected app behaviour. `--evaluate-only` reloads the saved model artifacts and checks held-out metrics against the frozen experiment. It **does not retrain models**. That comparison uses exact numerical equality, so different numerical libraries or platforms may expose discrepancies; investigate them rather than altering frozen results.

### Jupyter Notebook

```sh
uv run --locked jupyter lab notebooks/01_sentinelml_analysis.ipynb
```

Use the project Python kernel and **Restart Kernel and Run All Cells**. Alternatively, execute the notebook in a new output file rather than rewriting the tracked source:

```sh
uv run --locked jupyter nbconvert --to notebook --execute notebooks/01_sentinelml_analysis.ipynb --output 01_sentinelml_verified.ipynb --output-dir .
```

This creates `01_sentinelml_verified.ipynb` at the repository root. Examine it and remove it after verification. **Do not use `--inplace` on the frozen coursework notebook.** The notebook fits its demonstration models in memory; numerical outputs can vary slightly across platforms and library versions.

## 3. Data curation and split

The original archive contains 123,117 observations. The transformation removes the exported row index, derives a benign (0) / malicious (1) target from `Attack_type`, excludes 107 observations whose identical predictor vectors have conflicting binary labels, and removes 5,099 additional duplicate eligible vectors. The curated dataset contains **117,911 rows and 85 columns**: 83 predictors, `Attack_type`, and `binary_target`. Of the predictors, 81 are numerical and two (`proto`, `service`) are categorical.

Duplicate exclusion is applied **before** the seed-42 binary-stratified 60/20/20 split:

| Partition | Observations |
| --- | ---: |
| Training | 70,746 |
| Validation | 23,582 |
| Held-out test | 23,583 |

Excluding ambiguous predictor vectors can remove difficult examples and deduplication changes traffic frequencies. Where two original multiclass labels share one binary target and identical predictors, the retained multiclass label follows the first source occurrence. No device- or capture-session-independent splitting has been established. The reported scores describe the curated population, not guaranteed performance on unseen networks.

The validation and cleaning evidence is tracked in `reports/data_audit.json` and `data/processed/transformation_log.json`. Schema and data checks are implemented in `src/sentinel_ml/data.py`; the original transformation is in `data/transformation_script.py`.

### Regenerating commands (not read-only checks)

**Only run these in a separate working copy when intentionally regenerating artifacts.**

```sh
PYTHONPATH=src uv run --locked python data/transformation_script.py
PYTHONPATH=src uv run --locked python experiments/run_robustness.py
PYTHONPATH=src uv run --locked python experiments/run_diagnostics.py
```

These rewrite, respectively, the processed Parquet and provenance log, the feature-sensitivity results, and the imbalance diagnostics. Parquet serialization may produce different byte hashes across environments. The baseline training script refuses to overwrite existing saved model artifacts by default. The `--evaluate-only` command in Section 2 is the recommended frozen-experiment check.

## 4. Model training, selection, and evaluation

The project fits Logistic Regression, Random Forest, and HistGradientBoosting using the same training and validation partitions. Six candidate configurations are considered: Logistic Regression `C` of 0.1 or 1.0; Random Forest `max_depth` of 12 or 18 (30 trees and `min_samples_leaf=2`); HistGradientBoosting `max_iter` of 60 or 100 with early stopping disabled. All use random seed 42.

Preprocessing is fitted only on training data: median imputation for numerical features, most-frequent imputation and one-hot encoding for categorical features, plus numerical standardization for Logistic Regression. Neither target column is a model predictor. Each algorithm's configuration and the final algorithm are selected by **validation average precision**, and decision thresholds maximize **validation F1**. The held-out test data are used to describe the frozen choices, not to select them.

The selected model is HistGradientBoosting. Its held-out results on 23,583 observations include 99.877% accuracy, 99.929% attack recall, 14 false positives, and 15 false negatives. These values and all three model comparisons are recorded in `artifacts/results/experiment.json` and supported by the executable notebook.

The sensitivity analysis compares the baseline 83 features with forward packet share added or source/destination ports excluded. These comparisons use the **training and validation** data only; they are not independent external tests. The diagnostic report groups binary errors by original traffic category and presents hypothetical precision at alternative attack prevalences, **assuming the original recall and false-positive rate do not change**. The study does not establish external generalization, formal significance, or calibrated production probabilities.

## 5. Streamlit dashboard

```sh
uv run --locked streamlit run streamlit_app.py
```

The live deployment is [https://ml-sentinel.streamlit.app/](https://ml-sentinel.streamlit.app/). Its six pages are Overview, Data Exploration, Preprocessing, Model Comparison, Prediction, and Training and Evaluation. The UI presents the frozen full-data comparison separately from the bounded interactive session. The interactive training page fits one chosen candidate using 20,000 stratified training records and the original validation partition without replacing saved artifacts.

The Prediction page supports an existing curated observation or a CSV upload with **exactly 83 raw predictor columns**, excluding `Attack_type` and `binary_target`. Uploaded CSVs are limited to **5 MiB and 10,000 records**. Classifier scores are not calibrated real-world attack probabilities. For a new cloud deployment, use `streamlit_app.py`, Python 3.12, and verify both Git LFS availability and application behaviour after release.

## 6. Submission and reproduction

The coursework requires **one ZIP containing the report, Jupyter Notebook, and dataset**. Since the notebook imports the local `sentinel_ml` package, also include the supporting source files and environment manifests so the submitted analysis is executable independently of GitHub.

Include the appropriate folders `notebooks/`, `data/` (with LFS-resolved actual bytes), `src/`, `artifacts/`, `experiments/`, `app_pages/`, and `tests/`, plus `streamlit_app.py`, `README.md`, `LICENSE`, `pyproject.toml`, `uv.lock`, `requirements.txt`, and `.python-version`. Omit `.git/`, `.venv/`, caches and temporary verified notebook outputs. After creating the ZIP, **extract it to a new directory** to confirm the actual dataset bytes and dependencies are present.

The archive must be named according to the descriptor, **without leading zeroes in the student ID** (for this coursework: `MLDA.CW1.17978.zip`). Dataset reservation, report formatting, academic integrity checks, and viva requirements are governed by the original coursework descriptor.

## 7. Repository layout

| Location | Description |
| --- | --- |
| `data/` | Original archive, processed Parquet, transformation script, and provenance |
| `src/sentinel_ml/` | Data, feature, preprocessing, training, evaluation, inference and diagnostics |
| `notebooks/` | Executable analysis notebook with saved results and figures |
| `artifacts/` | Frozen model pipelines, experiment records and diagnostics |
| `experiments/` | Experimental reproduction, sensitivity and diagnostic scripts |
| `reports/data_audit.json` | Curated dataset counts and partition audit |
| `app_pages/`, `streamlit_app.py` | Multipage Streamlit user interface |
| `tests/` | Tests for data, modelling, saved inference and app logic |

## 8. Licensing and attribution

RT-IoT2022 is distributed through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/942/rt-iot2022) and attributed to B. S. Sharmila and Rohini Nagapadma (2023), [dataset DOI 10.24432/C5P338](https://doi.org/10.24432/C5P338). It is licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The curated Parquet is an adaptation. SentinelML project code is licensed under the [MIT licence](LICENSE).
