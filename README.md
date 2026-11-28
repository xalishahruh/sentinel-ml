# SentinelML

RT-IoT2022 data curation is the first implementation milestone. Place the unmodified UCI archive at `data/raw/rt-iot2022.zip`. With the locked Python environment installed, run:

```sh
PYTHONPATH=src python -c 'import json; from sentinel_ml.data import audit_dataset; print(json.dumps(audit_dataset("data/raw/rt-iot2022.zip")[2], indent=2))'
PYTHONPATH=src pytest -q
```

The loader checks the locally observed SHA-256, exact schema, dimensions, labels and numeric validity. The checksum identifies this copy, not an independently authenticated UCI checksum. The audit is in `reports/data_audit.json`.

Curation removes every observation whose predictors (excluding the export index and source label) have conflicting binary labels, then keeps the first observation of each remaining predictor vector. When different source labels share a binary label and identical predictors, the retained multiclass label depends on source order; the binary target is unchanged. Exclusion removes hard-to-distinguish examples and deduplication changes the class distribution and observed traffic frequencies. Thus results apply to the curated population and may overstate performance on ambiguous or repeated traffic.

The seed-42 binary-stratified 60/20/20 split follows curation, preventing identical eligible predictor vectors crossing partitions. No session or device grouping identifiers have been established, so capture-session independence cannot be guaranteed. Port fields may encode dataset-specific behavior and require sensitivity analysis. No models have yet been trained.
