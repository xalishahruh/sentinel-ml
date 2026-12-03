# SentinelML

SentinelML investigates binary intrusion detection using curated [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022) network-flow records. It compares Logistic Regression, Random Forest and HistGradientBoosting, with particular attention to attack recall and false alarms on benign traffic.

**Research question:** How far can a binary IoT intrusion detector reduce false alarms on benign traffic while retaining attack recall under leakage-aware validation?

- GitHub repository: [xalishahruh/sentinel-ml](https://github.com/xalishahruh/sentinel-ml)
- Streamlit application: [ml-sentinel.streamlit.app](https://ml-sentinel.streamlit.app/)
- Analysis notebook: [`notebooks/01_sentinelml_analysis.ipynb`](notebooks/01_sentinelml_analysis.ipynb)

## 1. Environment and dataset

The recorded baseline was produced on macOS ARM64 using Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 and joblib 1.6.0. The project uses [uv](https://docs.astral.sh/uv/) for reproducibility. `.python-version` selects Python 3.12, `pyproject.toml` defines dependencies, `uv.lock` records their resolved versions, and `requirements.txt` is a hash-pinned runtime-only export. Development tools such as pytest are installed by `uv sync --locked`.

### From GitHub

Install Git, [Git LFS](https://git-lfs.com/) and uv, then run:

```sh
git lfs install
git clone https://github.com/xalishahruh/sentinel-ml.git
cd sentinel-ml
git lfs pull
uv lock --check
uv sync --locked
```

### From the submitted coursework archive

Extract the ZIP to a new directory. Open a terminal in the extracted project root (the directory containing `pyproject.toml`, `uv.lock` and `README.md`) and run:

```sh
uv lock --check
uv sync --locked
```

Git and Git LFS are not needed to run the extracted submission if it contains the actual dataset files. Keep the directory structure intact because the notebook, application and scripts reference supporting files relative to the project root.

### Verify dataset integrity

Both dataset files are tracked through Git LFS in the GitHub repository. They must contain the actual dataset bytes, not 132-byte LFS pointers.

| File | Expected size (bytes) | SHA-256 |
| --- | ---: | --- |
| `data/raw/rt-iot2022.zip` | 3,445,559 | `bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e` |
| `data/processed/cleaned_dataset.parquet` | 6,136,809 | `15729a16f8b7d8c8c7b8ed43d55c558f4e7593b9060eb783541ab68f290d25c0` |

In a Git clone, use `git lfs ls-files` to inspect the tracked assets. Verify the sizes and SHA-256 hashes from the project root using either macOS/Linux or Windows PowerShell:

```sh
uv run --locked python -c "from pathlib import Path; import hashlib; files = [('data/raw/rt-iot2022.zip', 3445559, 'bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e'), ('data/processed/cleaned_dataset.parquet', 6136809, '15729a16f8b7d8c8c7b8ed43d55c558f4e7593b9060eb783541ab68f290d25c0')]; actual = [(name, Path(name).stat().st_size, hashlib.sha256(Path(name).read_bytes()).hexdigest()) for name, _, _ in files]; print(*actual, sep='\n'); assert actual == files, 'Dataset size or SHA-256 mismatch'"
```

The source SHA-256 identifies the project's downloaded copy; it is not independently authenticated against a UCI-published checksum. The processed SHA-256 is recorded in the transformation log and frozen experiment metadata.

## 2. Verify the frozen implementation

Run the following checks from the project root after installing the locked environment and verifying the dataset files.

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

The data audit verifies the original archive, schema and documented curation. The tests cover data transformation, preparation, model training, saved inference, evaluation, diagnostics and selected application behaviour. `--evaluate-only` reloads the saved models, verifies their recorded hashes and compares the held-out metrics with the frozen experiment. It does not retrain models. The comparison uses exact numerical equality; differences in numerical libraries or platforms may expose discrepancies. Investigate any discrepancy rather than altering the frozen results to force a match.

The baseline was produced on macOS; the dependency lock and commands are intended to support other platforms, but bit-for-bit numerical equivalence across platforms is not guaranteed.

### Jupyter Notebook

```sh
uv run --locked jupyter lab notebooks/01_sentinelml_analysis.ipynb
```

Select the project Python kernel and choose **Restart Kernel and Run All Cells**. The notebook loads the verified curated dataset, performs EDA, demonstrates preprocessing, fits the three classifier families, evaluates the held-out partition, and reproduces the feature-sensitivity and diagnostic analyses.

Alternatively, execute the notebook into a separate output file:

```sh
uv run --locked jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 notebooks/01_sentinelml_analysis.ipynb --output 01_sentinelml_verified.ipynb --output-dir .
```

This creates `01_sentinelml_verified.ipynb` at the project root. Inspect the outputs and remove the temporary copy after verification. Do not use `--inplace` on the frozen coursework notebook. The notebook fits demonstration models in memory; results and timings can vary slightly across platforms and library versions.

## 3. Data curation and partitions

The original archive contains 123,117 observations. The transformation removes the exported row index, derives a binary target from `Attack_type`, excludes 107 observations whose identical predictor vectors have conflicting binary labels, and removes 5,099 additional duplicate eligible vectors. The curated dataset contains **117,911 rows and 85 columns**: 81 numerical predictors, two categorical predictors (`proto` and `service`), the original `Attack_type` label and the `binary_target` label.

Benign traffic is encoded as 0 and malicious traffic as 1. The curated dataset contains 12,011 benign flows and 105,900 malicious flows. Both target columns are excluded from the predictors.

Duplicate exclusion is performed before the seed-42 binary-stratified 60/20/20 split:

| Partition | Total | Benign | Malicious |
| --- | ---: | ---: | ---: |
| Training | 70,746 | 7,207 | 63,539 |
| Validation | 23,582 | 2,402 | 21,180 |
| Held-out test | 23,583 | 2,402 | 21,181 |

Excluding ambiguous predictor vectors can remove difficult examples, and deduplication changes traffic frequencies. When two original traffic categories share one binary label and identical predictors, the first source occurrence determines the retained category. No device- or capture-session-independent splitting has been established. Consequently, the results describe the curated population and do not establish performance on unseen networks.

The curation and validation evidence is recorded in `reports/data_audit.json` and `data/processed/transformation_log.json`. The shared schema and data checks are implemented in `src/sentinel_ml/data.py`; the transformation is implemented in `data/transformation_script.py`.

### Regenerating artifacts (optional; not read-only checks)

Only perform regeneration in a separate working copy when intentionally recreating artifacts. On macOS/Linux:

```sh
PYTHONPATH=src uv run --locked python data/transformation_script.py
PYTHONPATH=src uv run --locked python experiments/run_robustness.py
PYTHONPATH=src uv run --locked python experiments/run_diagnostics.py
```

On Windows PowerShell, set `$env:PYTHONPATH = 'src'` and run the corresponding `uv run --locked python ...` commands without the shell-specific prefix.

These scripts regenerate the processed dataset and provenance log, feature-sensitivity results and imbalance diagnostics, respectively. Parquet serialization can produce different byte hashes across environments, so regeneration may invalidate downstream integrity checks. The baseline training script refuses to overwrite existing saved model artifacts. Use the notebook or the `--evaluate-only` command for normal coursework verification instead of regenerating the frozen files.

## 4. Model training, selection and evaluation

Three classifier families are fitted using the same training and validation partitions. Six candidate configurations are considered:

| Algorithm | Candidate settings | Selected setting |
| --- | --- | --- |
| Logistic Regression | `C=0.1`, `C=1.0` | `C=1.0` |
| Random Forest | `max_depth=12`, `max_depth=18` | `max_depth=18` |
| HistGradientBoosting | `max_iter=60`, `max_iter=100` | `max_iter=100` |

Logistic Regression uses a maximum of 500 iterations. Random Forest uses 30 trees, `min_samples_leaf=2` and one worker. HistGradientBoosting uses `early_stopping=False`. All three use random seed 42. The full classifier parameters are recorded in the experiment metadata.

Preprocessing is fitted only on training data. Numerical features use median imputation, categorical features use most-frequent imputation and one-hot encoding, and Logistic Regression additionally standardizes numerical features. Neither target column is a predictor. Unknown categorical values are ignored by the one-hot encoder.

The best candidate for each classifier family and the final classifier are selected using **validation average precision**. Decision thresholds maximize validation F1. The held-out test set is used to evaluate the frozen choices, not to select them.

### Held-out results

| Classifier | Accuracy | Attack recall | False-positive rate | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 99.1350% | 99.8348% | 7.0358% | 169 | 35 |
| Random Forest | 99.8601% | 99.9292% | 0.7494% | 18 | 15 |
| HistGradientBoosting | 99.8770% | 99.9292% | 0.5828% | 14 | 15 |

HistGradientBoosting was selected on validation average precision. Its held-out confusion matrix comprises 2,388 true negatives, 14 false positives, 15 false negatives and 21,166 true positives. Full-precision metrics, confusion matrices, thresholds, candidate parameters and model hashes are recorded in [`artifacts/results/experiment.json`](artifacts/results/experiment.json).

The feature-sensitivity analysis compares the baseline 83 predictors with forward packet share added or the source and destination port fields excluded. These comparisons use training and validation data only. The imbalance diagnostics compare the selected model with an always-malicious reference, group binary errors by the original traffic categories and include Wilson confidence intervals and hypothetical precision under alternative attack prevalences. The prevalence scenarios assume unchanged recall and false-positive rate. The study does not establish external generalization, formal statistical significance or calibrated production probabilities.

## 5. Streamlit application

**Public deployment:** [https://ml-sentinel.streamlit.app/](https://ml-sentinel.streamlit.app/)

To start locally from the project root:

```sh
uv run --locked streamlit run streamlit_app.py
```

The application contains six interactive pages:

| Page | Functionality |
| --- | --- |
| Overview | Research question, dataset information, selected classifier and key metrics |
| Data Exploration | Traffic distributions, numerical predictor distributions, selectable correlations and data preview |
| Preprocessing | Data quality, partition counts, preprocessing rationale and interactive feature policies |
| Model Comparison | Validation and held-out metrics, candidate settings, confusion matrices and feature sensitivity |
| Prediction | Individual curated-record predictions and CSV batch inference with downloadable results |
| Training and Evaluation | Fit one selected candidate on a reproducible stratified training subset and inspect validation results |

The interactive training page fits one candidate on 20,000 stratified training observations and evaluates it on the original validation partition. It does not use the held-out test set or replace saved models. Its results are distinguished from the frozen full-training-data baseline.

The Prediction page supports an existing curated observation or a UTF-8 CSV containing exactly 83 raw predictor columns, excluding `Attack_type` and `binary_target`. Column names must match the canonical predictor schema in `src/sentinel_ml/schema.json` after excluding the exported index and original label. Uploaded CSVs are limited to 5 MiB and 10,000 records. Classifier scores are not calibrated real-world attack probabilities. Only use appropriate, non-sensitive data in the public demonstration.

For a new cloud deployment, use `streamlit_app.py` as the entry point, select Python 3.12, and verify that both Git LFS files are available and that all six pages work. No retraining is required to launch the application.

## 6. Submission and independent reproduction

The coursework requires one ZIP containing the report, Jupyter notebook and dataset. The notebook and application also depend on the shared source code, experiment records, saved models and audit files; include these supporting components so the archive can be used without cloning GitHub.

The submission archive should be named `MLDA.CW1.17978.zip` (student ID without leading zeroes, as specified by the coursework descriptor).

Include the final coursework report and the following project files and directories:

```text
notebooks/
data/
src/
artifacts/
experiments/
reports/
app_pages/
tests/
streamlit_app.py
README.md
LICENSE
pyproject.toml
uv.lock
requirements.txt
.python-version
.gitattributes
.gitignore
```

In particular, retain `reports/data_audit.json`, `data/processed/transformation_log.json`, `src/sentinel_ml/schema.json`, the saved model pipelines and all three experiment/diagnostic JSON files. Include the actual raw ZIP and processed Parquet, not LFS pointers. Omit `.git/`, `.venv/`, caches, local credentials and temporary verification outputs.

After packaging, extract the submission to a fresh directory, verify both dataset sizes and SHA-256 hashes, install the locked environment and follow the verification instructions in Section 2. Do not rely solely on the original working tree. The final report should include the repository and live application links and comply with the descriptor's formatting, anonymity and referencing requirements.

## 7. Repository layout

| Location | Description |
| --- | --- |
| `data/` | Original archive, processed Parquet, transformation script and provenance |
| `src/sentinel_ml/` | Schema, data, features, preprocessing, training, evaluation, inference and diagnostics |
| `notebooks/` | Executable analysis notebook with saved tables and figures |
| `artifacts/models/` | Frozen classifier pipelines |
| `artifacts/results/` | Frozen experiment, feature sensitivity and imbalance diagnostics |
| `experiments/` | Experimental reproduction, sensitivity and diagnostic scripts |
| `reports/` | Dataset audit and EDA figures |
| `app_pages/`, `streamlit_app.py` | Multi-page Streamlit application |
| `tests/` | Tests for data, modelling, saved inference, diagnostics and application behaviour |

## 8. Licensing and attribution

RT-IoT2022 is distributed through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/942/rt-iot2022) and attributed to B. S. Sharmila and Rohini Nagapadma (2023), [dataset DOI 10.24432/C5P338](https://doi.org/10.24432/C5P338). The dataset is licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The curated Parquet is an adaptation of the original dataset. SentinelML project code is licensed under the [MIT licence](LICENSE).
