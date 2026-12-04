"""Rebuild the 2001–02 source cohort from the private raw-input archive.

Two replay modes are distinct. The native bootstrap spline PMM independently
selects donors. The historical replay uses matched observed values corresponding
to the author R run, which lets us check every value in every completed table.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

if __package__:
    from .replay import locate_workspace
else:
    from replay import locate_workspace

ORIGINAL_COLUMNS = (
    "SEQN SDDSRVYR WTINT2YR WTMEC2YR SDMVPSU SDMVSTRA Age edu pir Total_Chol "
    "Trig HDL DM_family BMI height weight dm_self HbA1c Glucose ogtt chd mi Stroke "
    "Female Race SBP DBP HPT_Txt Smoking dm_rx angina Diabetes HBP CVD_history WT_TOTAL Subject_ID"
).split()


def compare(series, operator, threshold):
    """R comparisons return an unknown logical value when the input is missing."""
    return getattr(series.astype("Float64"), operator)(threshold)


def before_imputation(raw):
    from decision_garden.docm.preprocessing import derive_clinical_inputs, read_nhanes_raw

    frame = derive_clinical_inputs(*read_nhanes_raw(raw))
    glucose = compare(frame.Glucose, "gt", 125)
    ogtt = compare(frame.ogtt, "ge", 200)
    a1c = compare(frame.HbA1c, "ge", 6.5)
    positive = pd.concat([frame.dm_self, frame.dm_rx, glucose, ogtt, a1c], axis=1).astype("Float64").sum(axis=1).gt(0)
    # This preserves the author's executable ifelse() condition for historical parity.
    undefined = frame.dm_self.isna() & glucose & ogtt & a1c
    frame["Diabetes"] = positive.astype(float).mask(undefined.fillna(True))
    frame["Subject_ID"] = np.arange(1, len(frame) + 1)
    return frame[ORIGINAL_COLUMNS].copy()


def derive_after_imputation(frame):
    """Recompute the five source derived fields after missing predictors are filled."""
    frame = frame.copy()
    treated = compare(frame.HPT_Txt, "eq", 1)
    frame["HBP"] = treated | compare(frame.SBP, "ge", 130) | compare(frame.DBP, "ge", 85)
    frame["CVD_history"] = (compare(frame.angina, "eq", 1) | compare(frame.chd, "eq", 1)
                            | compare(frame.mi, "eq", 1) | compare(frame.Stroke, "eq", 1))
    for name, glucose, ogtt, a1c in [("Diabetes", 126, 200, 6.5), ("Prediabetes", 100, 140, 5.7)]:
        glucose_positive = compare(frame.Glucose, "gt", 125) if name == "Diabetes" else compare(frame.Glucose, "ge", glucose)
        frame[name] = (compare(frame.dm_self, "eq", 1) | compare(frame.dm_rx, "eq", 1) | glucose_positive
                       | compare(frame.ogtt, "ge", ogtt) | compare(frame.HbA1c, "ge", a1c))
    frame["WT_TOTAL"] = frame.WTINT2YR
    return frame


def numeric(series):
    return pd.to_numeric(series).to_numpy(dtype=float, na_value=np.nan)


def fingerprint(series):
    # Round to six decimal places to absorb source CSV's decimal serialization.
    values = numeric(series).copy()
    values[np.isnan(values)] = -1e10
    quantized = np.rint(values * 1e6).astype("<i8")
    return hashlib.sha256(quantized.tobytes()).hexdigest()


def archive_donors(source_directory, target):
    """Archive observed donor positions, confirming each value occurs in original data."""
    from decision_garden.docm.preprocessing import IMPUTATION_COLUMNS

    reference = pd.read_csv(source_directory / "r_before_imp.csv")
    completed = pd.read_csv(source_directory / "NHANES_0102_Imp.csv")
    n = len(reference)
    arrays = {}
    for name in IMPUTATION_COLUMNS:
        baseline = numeric(reference[name])
        missing = np.flatnonzero(~np.isfinite(baseline))
        if not len(missing):
            continue
        known = np.flatnonzero(np.isfinite(baseline))
        ordered = known[np.argsort(baseline[known], kind="stable")]
        expected = numeric(completed[name]).reshape(-1, n)[:, missing]
        indices = np.searchsorted(baseline[ordered], expected)
        donors = ordered[indices]
        np.testing.assert_allclose(baseline[donors], expected, rtol=0, atol=1e-9)
        # Equal-valued donors can be exchanged; this stores one matching observed
        # row and does not identify which tied row R originally chose.
        arrays[name] = donors.astype(np.int32)
    np.savez_compressed(target / "matched_donors.npz", **arrays)
    hashes = {"before": {c:fingerprint(reference[c]) for c in reference},
              "completed": {c:fingerprint(completed[c]) for c in completed}}
    (target / "r_field_digests.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def replay_donors(before, checkpoints):
    with np.load(checkpoints / "matched_donors.npz") as archived:
        completed = []
        for draw in range(10):
            frame = before.copy()
            for col in archived.files:
                baseline = numeric(before[col])
                missing = np.flatnonzero(~np.isfinite(baseline))
                frame.loc[missing, col] = baseline[archived[col][draw]]
            completed.append(derive_after_imputation(frame))
    return pd.concat(completed, ignore_index=True)


def run(workspace, output, native=False):
    from decision_garden.docm.preprocessing import multiple_impute_pmm

    data = workspace / "data" / "docm_2001_2002"
    with TemporaryDirectory() as temp:
        with ZipFile(data / "raw_inputs.zip") as archive:
            archive.extractall(temp)
        before = before_imputation(Path(temp))
    hashes = json.loads((data / "r_field_digests.json").read_text(encoding="utf-8"))
    for col, expected in hashes["before"].items():
        if fingerprint(before[col]) != expected:
            raise AssertionError(f"Pre-imputation field disagrees with R: {col}")
    replay = replay_donors(before, data)
    for col, expected in hashes["completed"].items():
        if fingerprint(replay[col]) != expected:
            raise AssertionError(f"Completed field disagrees with R: {col}")
    report = {"before_rows":len(before), "before_fields":len(before.columns),
              "completed_rows": len(replay), "completed_fields":len(replay.columns),
              "imputations": 10, "imputed_predictor_cells_all_draws":0,
              "matched_R_digest_precision_decimal_places":6,
              "aged_40_to_79_each_completion":int(before.Age.between(40,79).sum()),
              "method": "Archived R imputed values mapped to observed donor rows; Python rederives outcomes. Native donor fitting is checked separately."}
    with np.load(data / "matched_donors.npz") as values:
        report["imputed_predictor_cells_all_draws"] = sum(values[name].size for name in values.files)
    if native:
        own = multiple_impute_pmm(before, m=10, seed=1899, burn_in=3, donors=5)
        rows = []
        with np.load(data / "matched_donors.npz") as values:
            for col in values.files:
                mask = before[col].isna().to_numpy()
                original = numeric(replay[col]).reshape(10, -1)[:, mask]
                fitted = np.stack([numeric(frame[col])[mask] for frame in own])
                rows.append({"field":col, "missing_per_draw":int(mask.sum()),
                             "r_imputed_mean":original.mean(), "native_imputed_mean":fitted.mean(),
                             "exact_agreement_fraction":np.isclose(original, fitted, rtol=0, atol=1e-9).mean()})
        pd.DataFrame(rows).to_csv(output / "native_donor_comparison.csv", index=False)
    (output / "raw_preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "docm")
    parser.add_argument("--native", action="store_true", help="Also estimate new donors in Python")
    parser.add_argument("--archive-reference", type=Path, help="Build donor checkpoints from the two fresh R tables")
    args = parser.parse_args()
    workspace = locate_workspace(args.workspace)
    sys.path.insert(0, str(workspace / "python"))
    if args.archive_reference:
        archive_donors(args.archive_reference, workspace / "data" / "docm_2001_2002")
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(workspace, args.output, args.native), indent=2))
