# Phase 1 — Data preparation and feature engineering

Phase 1 prepares the public Telco churn snapshot for exploratory survival analysis and downstream modelling. It does not turn the snapshot into longitudinal event data.

## Input and execution

Place the source CSV at `data/raw/telco.csv`, then run from the repository root:

```bash
python -m ecomopti.phase1.pipeline
```

The core environment is defined by the repository-root `requirements.txt`. If installing from this phase directory, use:

```bash
python -m pip install -r requirements.txt
```

## Processing contract

1. Load the raw CSV.
2. Convert `TotalCharges` to numeric and drop it to prevent leakage.
3. Derive `E` from the current `Churn` status.
4. Derive `T` from reported `tenure` in months.
5. Validate the cleaned data with Pandera.
6. Create stratified train/validation/test splits.
7. Fit feature preprocessing on the training split only.
8. Transform and validate each split.
9. Publish the split files, fitted preprocessing artifacts, and manifest.

## Tenure and survival-field handling

- `tenure` is required, numeric, non-missing, and expressed in whole months.
- Missing, non-numeric, or fractional tenure is rejected with a clear `ValueError`. It is not imputed to zero: the snapshot does not provide enough information to reconstruct an individual's duration, and zero-imputation would invent a time value.
- `T` is the integer-month copy of validated `tenure`; the two fields cannot silently diverge.
- `E` is the current snapshot's `Churn == "Yes"` indicator.
- The source does not supply event dates, account-start dates, a dated extraction boundary, or a documented cohort sampling design. Therefore, `E` and `T` are snapshot-derived exploratory fields, not validated longitudinal event records. See [the survival-data limitations](../../../docs/survival_data_limitations.md).

## Feature handling

| Type | Columns | Treatment |
|---|---|---|
| Metadata | `E`, `T`, `customerID` | Preserved; not model features |
| Numeric | `tenure`, `MonthlyCharges`, `SeniorCitizen` | Median imputation fitted on training data; no scaling |
| Categorical | Demographic, service, contract, billing, and payment fields | Most-frequent imputation followed by one-hot encoding |

The numeric `tenure` feature and survival duration `T` both originate from the same validated source field. The Phase 2 feature contract excludes tenure from its CLV-proxy regression features.

## Outputs

- `data/splits/train.csv`, `val.csv`, `test.csv`: processed splits with `E`, `T`, `customerID`, and encoded features.
- `artifacts/phase1/preprocessor.pkl`: fitted feature `ColumnTransformer`.
- `artifacts/phase1/categorical_pipeline.pkl`: fitted categorical imputation and one-hot-encoding pipeline.
- `artifacts/phase1/numeric_imputer.pkl`: fitted numeric median imputer; no scaling is performed.
- `artifacts/phase1/preprocessor.pkl`: complete fitted column transformer.

The manifest records these artifact names. The old ambiguous `encoder.pkl` and `scaler.pkl` filenames are no longer emitted.
- `artifacts/phase1/manifest.json`: input provenance, split sizes, churn rates, and feature count.

## Tests

```bash
pytest -q tests/test_phase1.py tests/test_phase1_atomic_publish.py
```

The tests cover the cleaned-data schema contract, rejection of missing/non-numeric/fractional tenure, feature preprocessing, metadata preservation, and staged-publication rollback.


## Tracked source snapshot contract

The default `data/raw/telco.csv` input is a pinned public snapshot: the pipeline verifies its SHA-256 fingerprint (`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`) and expected 7,043 rows before producing splits. A different source snapshot must be introduced deliberately by updating the provenance contract and revalidating the split assumptions; it is not silently accepted as the same dataset.
