"""Step 3b - Data quality checks for the integrated SQLite database.

Run from the project root AFTER integrate_spark.py (and before train_model.py):
    python src/check_data.py

Why this script exists
----------------------
The pipeline merges three very different patient datasets plus WHO indicators.
If a download is truncated, a join drops rows, or a sentinel value (like a 0 that
really means "missing") slips through, nothing in the pipeline would fail -- the
model would just quietly train on bad data. These checks make those problems loud.

How to read the output
----------------------
  PASS  the check succeeded
  WARN  something looks unusual; review it, but the pipeline can continue
  FAIL  something is wrong enough that results should not be trusted

The script exits with code 1 if any FAIL occurred, so it can also be used in
automation (e.g. `python src/check_data.py && python src/train_model.py`).
"""
import hashlib
import pathlib
import sqlite3
import sys

import pandas as pd

from src.common import DB_PATH

# --------------------------------------------------------------------------
# Expectations (edit these if you change the pipeline)
# --------------------------------------------------------------------------

# Columns the integration step is supposed to produce in patient_record.
# If one is missing, the schema in integrate_spark.py (TYPES / COLS) has changed.
PATIENT_COLUMNS = [
    "source_dataset", "age", "sex", "race_ethnicity", "bmi", "systolic_bp",
    "diastolic_bp", "glucose_mgdl", "cholesterol_mgdl", "smoker", "risk_label",
    "label_definition", "record_id", "age_band",
]

# Measurement columns used by the model (matches FEATURES in common.py,
# except sex_m, which is derived from sex at training time).
MEASURES = ["age", "sex", "bmi", "systolic_bp", "diastolic_bp",
            "glucose_mgdl", "cholesterol_mgdl", "smoker"]

# Row counts. The two small public datasets have well-known sizes, so a
# different count suggests a truncated or changed download. NHANES size depends on
# the adult/label filters, so we only set a loose minimum.
EXPECTED_ROWS = {
    "UCI Heart Disease": 303,   # Cleveland subset
    "Pima Diabetes": 768,
}
NHANES_NAME = "NHANES 2017-18"
NHANES_MIN_ROWS = 2000

# Columns each source never provides. integrate_spark.py fills these with NULL.
# Checking that they ARE all null confirms the column mapping did what we intended
# (e.g. no accidental copy of a wrong column into bmi).
ALWAYS_NULL = {
    "UCI Heart Disease": ["bmi", "diastolic_bp", "glucose_mgdl", "smoker", "race_ethnicity"],
    "Pima Diabetes": ["cholesterol_mgdl", "systolic_bp", "smoker", "race_ethnicity"],
    NHANES_NAME: [],
}

# Plausible human ranges (generous on purpose; we want to catch impossible
# values such as BMI 0 or BP 900, not unusual-but-real patients).
RANGES = {
    "age": (18, 120),
    "bmi": (10, 80),
    "systolic_bp": (60, 260),
    "diastolic_bp": (30, 150),
    "glucose_mgdl": (30, 600),
    "cholesterol_mgdl": (50, 600),
}

# Pima encodes missing measurements as 0. integrate_spark.py converts these to
# NULL; this list is what we verify afterwards.
PIMA_ZERO_MEANS_MISSING = ["glucose_mgdl", "diastolic_bp", "bmi"]

# A column that should be populated but is mostly empty deserves a look.
# The threshold is high because NHANES glucose is only measured on a fasting
# subsample of participants, so a lot of missingness there is normal.
MAX_NULL_SHARE_WHEN_EXPECTED = 0.80

# Label sanity: a source with almost all 0s or all 1s would be suspicious.
LABEL_RATE_BOUNDS = (0.05, 0.95)

# WHO indicators that ingest.py downloads, and the country the app displays.
WHO_INDICATORS = ["NCD_BMI_30A", "NCD_GLUC_04", "NCD_HYP_PREVALENCE_A"]
APP_COUNTRY = "USA"

# --------------------------------------------------------------------------
# Result bookkeeping
# --------------------------------------------------------------------------
results = []


def add(status, name, detail=""):
    results.append((status, name, detail))


def check(ok, name, detail="", fail_status="FAIL"):
    """Record PASS if ok, otherwise record fail_status (FAIL or WARN)."""
    add("PASS" if ok else fail_status, name, detail)


# --------------------------------------------------------------------------
# Check groups
# --------------------------------------------------------------------------
def check_tables_exist(con):
    """All four tables written by integrate_spark.py must exist.

    Missing tables mean the integration step crashed part-way or was never run.
    """
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ["patient_record", "risk_summary", "country_indicator", "provenance"]:
        check(table in names, f"table '{table}' exists")
    return names


def check_patient_schema_and_ids(df):
    """Schema, label validity and ID uniqueness for patient_record."""
    missing = [c for c in PATIENT_COLUMNS if c not in df.columns]
    check(not missing, "patient_record has all expected columns",
          f"missing: {missing}" if missing else "")

    check(len(df) > 0, "patient_record is not empty", f"{len(df)} rows")

    # record_id is the key used by the Chroma index (build_vector_index.py).
    # Duplicate IDs would make index entries overwrite or collide.
    check(df["record_id"].is_unique, "record_id is unique")

    # train_model.py and the vector index both filter on risk_label; the labels
    # must be exactly 0/1 for AUC and the app's "at-risk label" display to be valid.
    labeled = df["risk_label"].dropna()
    check(set(labeled.unique()) <= {0, 1}, "risk_label values are only 0/1",
          f"found: {sorted(labeled.unique().tolist())}")
    n_null = int(df["risk_label"].isna().sum())
    check(n_null == 0, "no records with a missing risk_label",
          f"{n_null} null labels (these would be dropped by training)",
          fail_status="WARN")

    # sex feeds sex_m. Unexpected codes would silently become 'not male'.
    bad_sex = df[~df["sex"].isin(["M", "F"])]
    check(bad_sex.empty, "sex is only 'M' or 'F'", f"{len(bad_sex)} other/null values")

    # smoker is binary or missing.
    bad_smoker = df["smoker"].dropna()
    check(set(bad_smoker.unique()) <= {0, 1}, "smoker is only 0/1/null")


def check_sources(df):
    """Each source made it through the join and has the expected row count."""
    counts = df["source_dataset"].value_counts()

    expected_sources = [NHANES_NAME, *EXPECTED_ROWS]
    for src in expected_sources:
        check(src in counts.index, f"source present: {src}",
              f"{int(counts.get(src, 0))} rows")

    # NHANES: loose minimum. A big drop usually means a failed left join or file
    # read, which would leave far fewer labeled adults.
    n_nhanes = int(counts.get(NHANES_NAME, 0))
    check(n_nhanes >= NHANES_MIN_ROWS, f"{NHANES_NAME} has at least {NHANES_MIN_ROWS} rows",
          f"{n_nhanes} rows")

    # UCI/Pima: exact sizes are well known. Different counts are a WARN, not a FAIL,
    # because a mirror could legitimately serve a slightly different version.
    for src, expected in EXPECTED_ROWS.items():
        got = int(counts.get(src, 0))
        check(got == expected, f"{src} row count matches expected ({expected})",
              f"got {got}", fail_status="WARN")


def check_value_ranges(df):
    """Measurements must fall in plausible human ranges.

    A tiny number of outliers is a WARN (real data has odd records). More than 1%
    of a column being out of range is a FAIL, which usually points to a unit or
    parsing problem rather than genuine outliers.
    """
    for col, (lo, hi) in RANGES.items():
        vals = df[col].dropna()
        if vals.empty:
            add("WARN", f"{col} in [{lo}, {hi}]", "no non-null values to check")
            continue
        bad = int(((vals < lo) | (vals > hi)).sum())
        share = bad / len(vals)
        if bad == 0:
            add("PASS", f"{col} within [{lo}, {hi}]", f"{len(vals)} values checked")
        elif share > 0.01:
            add("FAIL", f"{col} within [{lo}, {hi}]", f"{bad} out of range ({share:.1%})")
        else:
            add("WARN", f"{col} within [{lo}, {hi}]", f"{bad} out of range ({share:.2%})")

    # Physiological consistency: diastolic should be lower than systolic whenever
    # both exist. Violations point to swapped or mis-mapped columns.
    both = df.dropna(subset=["systolic_bp", "diastolic_bp"])
    bad_bp = int((both["diastolic_bp"] >= both["systolic_bp"]).sum())
    check(bad_bp == 0, "diastolic BP < systolic BP when both present",
          f"{bad_bp} of {len(both)} records violate this", fail_status="WARN")


def check_missingness_structure(df):
    """Verify the pattern of missing values matches how each source is built.

    This matters for modeling: because each source lacks different columns, the
    pattern of NULLs can act as a fingerprint of the dataset. Confirming the
    structure here makes that effect explicit instead of accidental.
    """
    for src, group in df.groupby("source_dataset"):
        # 1) Columns that this source should NEVER provide must be entirely null.
        for col in ALWAYS_NULL.get(src, []):
            n_filled = int(group[col].notna().sum())
            check(n_filled == 0, f"{src}: '{col}' is entirely null (not provided by source)",
                  f"{n_filled} unexpected non-null values")

        # 2) Columns it SHOULD provide must not be mostly empty.
        expected_cols = [c for c in MEASURES if c not in ALWAYS_NULL.get(src, [])]
        for col in expected_cols:
            share = group[col].isna().mean()
            check(share <= MAX_NULL_SHARE_WHEN_EXPECTED,
                  f"{src}: '{col}' mostly populated",
                  f"{share:.0%} null", fail_status="WARN")


def check_pima_zero_sentinels(df):
    """Pima uses 0 for 'not measured'. Zeros must be converted to NULL.

    A glucose, blood pressure or BMI of 0 is not physiologically possible. If any
    survive, the model would learn from fake measurements. (The range checks above
    would also catch this, but this check names the cause directly.)
    """
    pima = df[df["source_dataset"] == "Pima Diabetes"]
    if pima.empty:
        return
    for col in PIMA_ZERO_MEANS_MISSING:
        zeros = int((pima[col] == 0).sum())
        check(zeros == 0, f"Pima '{col}' has no leftover 0 placeholders",
              f"{zeros} zeros remain")


def check_labels(df):
    """Label balance per source.

    Each source defines the label differently (see label_definition), so the rates
    differ by design. We only flag extreme cases, which can indicate a broken label
    rule (e.g. the NHANES condition logic matching everyone or no one).
    """
    lo, hi = LABEL_RATE_BOUNDS
    for src, group in df.dropna(subset=["risk_label"]).groupby("source_dataset"):
        rate = group["risk_label"].mean()
        check(lo <= rate <= hi, f"{src}: positive label rate in [{lo:.0%}, {hi:.0%}]",
              f"rate = {rate:.1%} (n={len(group)})", fail_status="WARN")

    # Each source should have exactly one label definition, so results can always
    # be traced back to what 'at risk' means for that dataset.
    n_defs = df.groupby("source_dataset")["label_definition"].nunique()
    check((n_defs == 1).all(), "each source has exactly one label_definition")


def check_age_bands(df):
    """age_band must agree with age (derived in integrate_spark.py)."""
    def expected_band(a):
        if pd.isna(a):
            return "60+"          # Spark's .otherwise() branch also catches null ages
        return "18-39" if a < 40 else "40-59" if a < 60 else "60+"

    mismatch = int((df["age"].map(expected_band) != df["age_band"]).sum())
    check(mismatch == 0, "age_band matches age", f"{mismatch} mismatches")
    n_null_age = int(df["age"].isna().sum())
    check(n_null_age == 0, "no missing ages",
          f"{n_null_age} null ages (they would fall into the '60+' band)",
          fail_status="WARN")


def check_risk_summary(summary, patients):
    """risk_summary must account for every patient record.

    If the totals disagree, the summary and the patient table came from different
    runs or a groupBy dropped rows.
    """
    total = int(summary["n"].sum())
    check(total == len(patients), "risk_summary row counts add up to patient_record",
          f"summary={total}, patients={len(patients)}")
    rates = summary["risk_rate"].dropna()
    check(rates.between(0, 1).all(), "risk_summary rates are between 0 and 1")


def check_who(who):
    """WHO country indicators used by the app's 'population context' section."""
    needed = ["indicator_code", "country", "year", "dim1", "value"]
    missing = [c for c in needed if c not in who.columns]
    check(not missing, "country_indicator has expected columns",
          f"missing: {missing}" if missing else "")
    if missing or who.empty:
        check(not who.empty, "country_indicator is not empty")
        return

    # The app silently hides this section on any error (try/except), so failures
    # here would otherwise go unnoticed.
    for code in WHO_INDICATORS:
        sub = who[who["indicator_code"] == code]
        check(len(sub) > 0, f"WHO indicator {code} has rows", f"{len(sub)} rows")
        us = sub[sub["country"] == APP_COUNTRY]
        check(len(us) > 0, f"WHO indicator {code} has {APP_COUNTRY} rows",
              f"{len(us)} rows", fail_status="WARN")

    null_vals = int(who["value"].isna().sum())
    check(null_vals == 0, "WHO values are not null", f"{null_vals} null values",
          fail_status="WARN")

    years = pd.to_numeric(who["year"], errors="coerce")
    check(years.between(1950, pd.Timestamp.now().year + 1).all(),
          "WHO years are plausible (1950 to next year)")


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def check_provenance(prov):
    """Provenance log: every raw file is recorded and unchanged since download.

    This is what lets you say exactly which data produced a result. A hash that no
    longer matches means the file was edited or re-downloaded after the log was
    written, so the database may not reflect the file on disk.
    """
    expected_cols = ["source", "format", "url", "file", "rows", "sha256",
                     "retrieved_at", "transform_version", "processed_at"]
    missing = [c for c in expected_cols if c not in prov.columns]
    check(not missing, "provenance has expected columns",
          f"missing: {missing}" if missing else "")

    # 8 NHANES files + UCI + Pima + 3 WHO indicators.
    expected_entries = 8 + 1 + 1 + len(WHO_INDICATORS)
    check(len(prov) >= expected_entries,
          f"provenance has at least {expected_entries} entries", f"{len(prov)} entries",
          fail_status="WARN")

    if missing:
        return
    for _, row in prov.iterrows():
        path = pathlib.Path(row["file"])
        if not path.exists():
            add("WARN", f"raw file exists: {row['source']}", f"{path} not found")
        elif sha256(path) != row["sha256"]:
            add("FAIL", f"raw file unchanged: {row['source']}",
                "SHA-256 differs from provenance log (re-run ingest.py and integrate_spark.py)")
        else:
            add("PASS", f"raw file unchanged: {row['source']}")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def print_null_rates(df):
    """Informational table: share of missing values by source and measurement."""
    rates = df.groupby("source_dataset")[MEASURES].apply(lambda g: g.isna().mean()).round(2)
    print("\nMissing-value share by source (1.00 = always missing):")
    print(rates.to_string())


def print_report():
    width = max(len(name) for _, name, _ in results) if results else 0
    for status, name, detail in results:
        line = f"[{status}] {name:<{width}}"
        print(f"{line}  {detail}" if detail else line)
    counts = {s: sum(1 for r in results if r[0] == s) for s in ("PASS", "WARN", "FAIL")}
    print(f"\nSummary: {counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed")


def main():
    if not pathlib.Path(DB_PATH).exists():
        print(f"[FAIL] Database not found at {DB_PATH}. Run integrate_spark.py first.")
        sys.exit(1)

    with sqlite3.connect(DB_PATH) as con:
        tables = check_tables_exist(con)
        patients = (pd.read_sql("SELECT * FROM patient_record", con)
                    if "patient_record" in tables else None)
        summary = (pd.read_sql("SELECT * FROM risk_summary", con)
                   if "risk_summary" in tables else None)
        who = (pd.read_sql("SELECT * FROM country_indicator", con)
               if "country_indicator" in tables else None)
        prov = (pd.read_sql("SELECT * FROM provenance", con)
                if "provenance" in tables else None)

    if patients is not None and not patients.empty:
        check_patient_schema_and_ids(patients)
        # The remaining patient checks need the expected columns to exist.
        if all(c in patients.columns for c in PATIENT_COLUMNS):
            check_sources(patients)
            check_value_ranges(patients)
            check_missingness_structure(patients)
            check_pima_zero_sentinels(patients)
            check_labels(patients)
            check_age_bands(patients)
            if summary is not None:
                check_risk_summary(summary, patients)
    elif patients is not None:
        check(False, "patient_record is not empty")

    if who is not None:
        check_who(who)
    if prov is not None:
        check_provenance(prov)

    print_report()
    if patients is not None and all(c in patients.columns for c in MEASURES + ["source_dataset"]):
        print_null_rates(patients)

    sys.exit(1 if any(r[0] == "FAIL" for r in results) else 0)


if __name__ == "__main__":
    main()
