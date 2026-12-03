# Predictive Health Radar

An educational demo that integrates several public health datasets, trains a
risk-scoring model, and serves it through a Streamlit app with a similar-profile
search and WHO population context.

> **Not medical advice.** This is a student/educational project. It is not a
> diagnostic tool and must not be used to make health decisions. See
> [Limitations](#limitations).

## What it does

1. **Ingests** raw data from files, CSV mirrors and a REST API, and logs where
   each file came from (URL, row count, SHA-256, timestamp).
2. **Integrates** the patient datasets with PySpark into one common schema and
   saves everything to SQLite.
3. **Checks data quality** on the integrated database.
4. **Trains** a gradient-boosting classifier and saves overall and per-group
   evaluation metrics.
5. **Indexes** patient profiles as text embeddings in a Chroma vector database.
6. **Serves** a Streamlit app: enter measurements, get a risk tier, see similar
   profiles and US WHO indicators.

## Project structure

```
project-root/
├── README.md
├── requirements.txt
├── src/
│   ├── common.py              # shared paths, FEATURES list, describe()
│   ├── ingest.py              # step 1: download raw data + provenance log
│   ├── integrate_spark.py     # step 2: PySpark integration -> SQLite
│   ├── check_data.py          # step 3: data quality checks
│   ├── train_model.py         # step 4: train + evaluate model
│   ├── build_vector_index.py  # step 5: build Chroma index
│   └── app.py                 # step 6: Streamlit app
└── data/                      # created at runtime (not committed)
    ├── raw/                   # downloaded files + provenance_log.jsonl
    ├── health.db              # SQLite database
    ├── model.joblib           # trained model
    ├── metrics.json           # evaluation metrics
    └── chroma/                # vector index
```

## Prerequisites

- **Python 3.10+**
- **Java (JDK 17 recommended)**, required by PySpark. Check with `java -version`.
- Internet access for the first run (ingest) and the first embedding-model
  download (`all-MiniLM-L6-v2`, fetched automatically by `sentence-transformers`).

## Setup

```bash
py -3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Running the pipeline

Run every command **from the project root** (the scripts use relative paths such
as `data/raw`). Run the steps in this order:

```bash
python src/ingest.py              # 1. download raw data, write provenance log
python src/integrate_spark.py     # 2. join sources, write data/health.db
python src/check_data.py          # 3. verify the integrated data
python src/train_model.py         # 4. train model, write model.joblib + metrics.json
python src/build_vector_index.py  # 5. build Chroma index in data/chroma
streamlit run src/app.py          # 6. launch the app
```

Re-running a step rebuilds its outputs. If you re-run `integrate_spark.py`,
re-run steps 3-5 too so the model and index match the new database.

## Data sources

| Source | Access | Used for | Label definition |
|---|---|---|---|
| CDC NHANES 2017-2018 (8 files, SAS XPT) | CDC download | Patient records (adults) | Told by a doctor: diabetes **or** hypertension (self-reported) |
| UCI Heart Disease (Cleveland) | `ucimlrepo` | Patient records | Angiographic heart disease (`num > 0`) |
| Pima Indians Diabetes | CSV mirror on GitHub | Patient records (all female) | Diabetes onset within 5 years (`outcome = 1`) |
| WHO Global Health Observatory | REST/OData JSON API | Country-level context in the app | n/a |

The three patient sources define "at risk" differently. The label definition is
stored with every record in `patient_record.label_definition`.

## Database tables (`data/health.db`)

| Table | Contents |
|---|---|
| `patient_record` | Integrated patient rows in a common schema (`source_dataset`, `age`, `sex`, `race_ethnicity`, `bmi`, `systolic_bp`, `diastolic_bp`, `glucose_mgdl`, `cholesterol_mgdl`, `smoker`, `risk_label`, `label_definition`, `record_id`, `age_band`) |
| `risk_summary` | Counts, risk rate and missingness by source, sex and age band |
| `country_indicator` | WHO indicators by country and year |
| `provenance` | Download log plus transform version and processing time |

### Missing data by design

Each source measures different things, so some columns are always empty for some
sources (for example UCI has no BMI or glucose; Pima has no cholesterol or
systolic BP). NHANES glucose is only measured on a fasting subsample, so it is
also frequently missing. The model (`HistGradientBoostingClassifier`) handles
missing values natively. `check_data.py` prints the missing-value share per
source so this is visible.

## Data quality checks

`python src/check_data.py` reports `PASS` / `WARN` / `FAIL` for checks including:

- all tables and expected columns exist; `record_id` is unique
- labels are 0/1, sex and smoker codes are valid
- each source is present with the expected number of rows
- values fall in plausible ranges; diastolic < systolic BP
- columns a source should not provide are fully null; others are not mostly empty
- Pima zero placeholders were converted to missing
- label rates per source are not extreme
- `risk_summary` totals match `patient_record`
- WHO indicators exist for the country shown in the app
- raw files still match their SHA-256 hashes in the provenance log

The script exits with a non-zero code if any check fails.

## Model and evaluation

`train_model.py` holds out 25% of records (stratified by label), trains a
gradient-boosting classifier on 8 features, and writes `data/metrics.json` with
overall AUC and Brier score plus per-group AUC and mean predicted vs. actual
rate by source, sex, age band, and (NHANES only) race/ethnicity code.

## Limitations

- **Labels are not future outcomes.** Most labels reflect existing diagnoses or
  findings, so the model estimates similarity to people who already have a
  condition rather than predicting who will develop one.
- **Mixed label definitions.** The model is trained on a pool of datasets whose
  labels mean different things. Compare pooled metrics with per-source metrics
  in `metrics.json` before drawing conclusions.
- **Scores are not calibrated probabilities.** The percentage shown in the app
  depends on how many rows each source contributes. Tier cutoffs (20% / 50%) are
  illustrative.
- **Similar-profile search uses text embeddings**, which are not precise for
  numeric closeness.
- **Population coverage is limited.** Pima is all female and from one population;
  UCI is a small clinical sample. Results may not generalize.
- **Self-reported and medicated values.** NHANES labels are self-reported, and
  treated patients may have normal measurements.
- Race/ethnicity is stored as raw NHANES codes in `metrics.json`.

## Troubleshooting

- **`JAVA_HOME` / Java errors in `integrate_spark.py`:** install a JDK
  (17 recommended) and make sure `java -version` works.
- **NHANES download fails:** file names or URLs may have changed. Verify at
  https://wwwn.cdc.gov/nchs/nhanes/ and update `NHANES_BASE` / `NHANES_FILES`
  in `ingest.py`.
- **A WHO indicator is empty:** confirm its code with the GHO `Indicator`
  endpoint (see the comment in `ingest.py`). `check_data.py` flags indicators
  with no rows.
- **`FileNotFoundError` for `data/...` paths:** run scripts from the project
  root (`python src/<script>.py`). The data paths are relative, so they only
  resolve from the root.
- **App shows no WHO table:** the app hides WHO errors silently; run
  `check_data.py` to see what is missing.
