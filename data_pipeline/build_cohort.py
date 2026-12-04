"""Build one row per NHANES examination participant aged 65+.

Run from the folder containing the notebook. Participant records belong in a private
directory; --reports writes only aggregate audit tables. No fitted parameters are
learned here. Models learn imputations and normalizations on their training set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CYCLES = {2009: "F", 2011: "G", 2013: "H", 2015: "I", 2017: "P", 2021: "L"}
CYCLE_SLUGS = {2009: "2009-2010", 2011: "2011-2012", 2013: "2013-2014",
               2015: "2015-2016", 2017: "2017-mar2020", 2021: "2021-2023"}
TEETH = [tooth for tooth in range(1, 33) if tooth not in (1, 16, 17, 32)]
INTERPROXIMAL_SITES = ("D", "S", "P", "A")
FEATURES = {
    "survey": ["age", "female", "race", "education", "pir", "ever_smoked", "diabetes", "insured"],
    "diet": ["kcal", "fiber_g", "sugar_g", "protein_g", "food_items", "food_groups"],
    "exam": ["bmi", "hba1c"],
}


def component_path(raw, year, component):
    suffix = CYCLES[year]
    name = f"P_{component}" if suffix == "P" else f"{component}_{suffix}"
    return raw / f"{name}.xpt"


def clean_sas_zeros(table):
    # Some SAS XPORT zeros decode as tiny positive floating-point values.
    numeric = table.select_dtypes(include="number").columns
    table[numeric] = table[numeric].mask(table[numeric].abs() < 1e-65, 0)
    return table


def person_table(raw, year, component):
    frame = pd.read_sas(component_path(raw, year, component), format="xport")
    if frame.SEQN.isna().any() or not frame.SEQN.is_unique:
        raise ValueError(f"{year} {component} is not one row per person.")
    return clean_sas_zeros(frame).set_index("SEQN")


def demographic_features(raw, year, minimum_age=65):
    people = person_table(raw, year, "DEMO")
    mec_weight = "WTMECPRP" if year == 2017 else "WTMEC2YR"
    eligible = (people.RIDAGEYR >= minimum_age) & (people.RIDSTATR == 2) & (people[mec_weight] > 0)
    adults = people.loc[eligible]
    features = pd.DataFrame(index=adults.index)
    features["year"] = year
    features["weight"] = adults[mec_weight]
    features["strata"] = adults.SDMVSTRA
    features["psu"] = adults.SDMVPSU
    features["age"] = adults.RIDAGEYR
    features["female"] = adults.RIAGENDR.map({1: 0, 2: 1})
    features["race"] = adults.RIDRETH1.where(adults.RIDRETH1.between(1, 5))
    features["education"] = adults.DMDEDUC2.where(adults.DMDEDUC2.between(1, 5))
    features["pir"] = adults.INDFMPIR.where(adults.INDFMPIR.between(0, 5))
    return features


def survey_features(raw, year):
    # Prefer the same question across cycles. Refusal, unknown and skip remain missing.
    smoked = person_table(raw, year, "SMQ")["SMQ020"].map({1: 1, 2: 0})
    diabetes = person_table(raw, year, "DIQ")["DIQ010"].map({1: 1, 2: 0, 3: 2})
    insured = person_table(raw, year, "HIQ")["HIQ011"].map({1: 1, 2: 0})
    return pd.DataFrame({"ever_smoked": smoked, "diabetes": diabetes, "insured": insured})


def diet_features(raw, year, participants):
    totals = person_table(raw, year, "DR1TOT")
    # Use day one for all releases. DR1DRSTZ=1 is a reliable, complete recall.
    totals = totals.loc[totals.DR1DRSTZ.eq(1)]
    columns = {"DR1TKCAL": "kcal", "DR1TFIBE": "fiber_g",
               "DR1TSUGR": "sugar_g", "DR1TPROT": "protein_g"}
    result = totals[list(columns)].rename(columns=columns).copy()
    result = result.where(result >= 0)
    diet_weight = "WTDRD1PP" if year == 2017 else "WTDRD1"
    result["dietary_day1_weight"] = totals[diet_weight]

    # One food line is not one person. Select reliable records, then count lines
    # and distinct major USDA groups (the first digit of the 8-digit food code).
    pieces = []
    path = component_path(raw, year, "DR1IFF")
    with pd.read_sas(path, format="xport", chunksize=12000) as batches:
        for batch in batches:
            selected = batch.SEQN.isin(participants) & batch.DR1DRSTZ.eq(1)
            pieces.append(batch.loc[selected, ["SEQN", "DR1ILINE", "DR1IFDCD"]])
    foods = pd.concat(pieces, ignore_index=True)
    food_counts = summarize_food_lines(foods)
    return result.join(food_counts, how="left", validate="one_to_one")


def summarize_food_lines(foods):
    """Count individual food lines and major groups within a reliable day-one recall."""
    if foods.duplicated(["SEQN", "DR1ILINE"]).any():
        raise ValueError("Repeated food-line key within a participant.")
    food_code = foods.DR1IFDCD.where(foods.DR1IFDCD.between(10000000, 99999999))
    foods = foods.assign(major_group=np.floor(food_code / 10000000))
    grouped = foods.groupby("SEQN")
    counts = grouped.size().rename("food_items").to_frame()
    counts["food_groups"] = grouped.major_group.nunique().replace(0, np.nan)
    return counts


def exam_features(raw, year):
    # BMI and HbA1c are measured near the oral examination and do not define
    # either target. No site measurements, tooth codes or exam status enter X.
    bmi = person_table(raw, year, "BMX")["BMXBMI"]
    hba1c = person_table(raw, year, "GHB")["LBXGH"]
    return pd.DataFrame({"bmi": bmi.where(bmi.between(5, 150)),
                         "hba1c": hba1c.where(hba1c.between(1, 30))})


def interproximal_values(periodontal_exam, measurement):
    columns = [f"OHX{tooth:02}{measurement}{side}"
               for tooth in TEETH for side in INTERPROXIMAL_SITES]
    values = periodontal_exam[columns].to_numpy().reshape(-1, len(TEETH), 4)
    # Values of 99 are not measured. Comparisons against NaN evaluate to false.
    return np.where((values >= 0) & (values < 99), values, np.nan)


def periodontal_label(raw, year):
    exam = person_table(raw, year, "OHXPER")
    attachment = interproximal_values(exam, "LA")
    pocket = interproximal_values(exam, "PC")
    # Two distinct teeth with >=6 mm attachment loss at an interproximal site,
    # and at least one interproximal pocket >=5 mm anywhere in the mouth.
    affected_teeth = (attachment >= 6).any(axis=2).sum(axis=1)
    deep_pocket = (pocket >= 5).any(axis=(1, 2))
    severe = (affected_teeth >= 2) & deep_pocket
    paired = np.isfinite(attachment) & np.isfinite(pocket)
    eligible = exam.OHDPDSTS.eq(1).to_numpy() & paired.any(axis=(1, 2))
    # CDC/AAP surveillance definition. Apply the severe rule first, then moderate.
    # https://stacks.cdc.gov/view/cdc/56160
    moderate_attachment = (attachment >= 4).any(axis=2).sum(axis=1) >= 2
    moderate_pocket = (pocket >= 5).any(axis=2).sum(axis=1) >= 2
    moderate = moderate_attachment | moderate_pocket
    classification = np.select([severe, moderate], [2, 1], default=0)
    return pd.Series(np.where(eligible, classification, np.nan),
                     index=exam.index, name="periodontal_class")


def tooth_count_label(raw, year):
    exam = person_table(raw, year, "OHXDEN")
    columns = [f"OHX{tooth:02}TC" for tooth in TEETH]
    codes = exam[columns]
    complete = codes.isin([1, 2, 3, 4, 5]).all(axis=1)
    # Count code 2 (permanent tooth present) across 28 non-third-molar positions.
    retained = codes.eq(2).sum(axis=1).where(complete)
    return retained.rename("retained")


def build_cycle(raw, year, minimum_age=65):
    participants = demographic_features(raw, year, minimum_age)
    for predictors in (survey_features(raw, year), diet_features(raw, year, participants.index),
                       exam_features(raw, year)):
        participants = participants.join(predictors, how="left", validate="one_to_one")
    participants["periodontal_class"] = periodontal_label(raw, year) if year <= 2013 else np.nan
    diagnosis = participants["periodontal_class"]
    participants["severe"] = diagnosis.eq(2).astype(float).where(diagnosis.notna())
    participants["retained"] = tooth_count_label(raw, year) if year <= 2017 else np.nan
    participants["severe_observed"] = participants.severe.notna()
    participants["retained_observed"] = participants.retained.notna()
    participants.index = participants.index.astype("int64")
    return participants.reset_index()


def validate_cohort(frame):
    if not frame.SEQN.is_unique or frame.SEQN.isna().any():
        raise ValueError("Person keys overlap or are missing.")
    if frame[["weight", "strata", "psu"]].isna().any().any() or not frame.weight.gt(0).all():
        raise ValueError("Survey-design fields are missing or not valid.")
    if not frame.age.ge(65).all():
        raise ValueError("Participant is younger than 65.")
    if not frame.severe.dropna().isin([0, 1]).all():
        raise ValueError("Periodontal label must be 0, 1 or unavailable.")
    if not frame.periodontal_class.dropna().isin([0, 1, 2]).all():
        raise ValueError("Periodontal class is outside its 0, 1, 2 coding.")
    if not frame.periodontal_class.notna().equals(frame.severe.notna()):
        raise ValueError("The severe and three-class labels have different eligibility masks.")
    if not frame.retained.dropna().isin(range(29)).all():
        raise ValueError("Retained tooth count must be an integer between 0 and 28.")
    if frame.loc[frame.year > 2013, "severe"].notna().any() or frame.loc[frame.year > 2017, "retained"].notna().any():
        raise ValueError("A clinical label was assigned in a cycle without its source exam.")
    if not frame.severe.notna().equals(frame.severe_observed) or not frame.retained.notna().equals(frame.retained_observed):
        raise ValueError("Target/mask mismatch.")


def write_audit(frame, reports):
    reports.mkdir(parents=True, exist_ok=True)
    counts, coverage, weights, splits = [], [], [], []
    for year, people in frame.groupby("year", sort=True):
        counts.append({"year": year, "n": len(people),
                       "periodontal_observed": int(people.severe_observed.sum()),
                       "pd_none_or_mild": int(people.periodontal_class.eq(0).sum()),
                       "pd_moderate": int(people.periodontal_class.eq(1).sum()),
                       "periodontal_events": int(people.severe.eq(1).sum()),
                       "tooth_observed": int(people.retained_observed.sum()),
                       "edentulous": int(people.retained.eq(0).sum()),
                       "paired_labels": int((people.severe_observed & people.retained_observed).sum())})
        for domain, features in FEATURES.items():
            for col in features:
                coverage.append({"year": year, "modality": domain, "feature": col,
                                 "n": len(people), "observed": int(people[col].notna().sum()),
                                 "missing_rate": float(people[col].isna().mean())})
        weights.append({"year": year, "mec_field": "WTMECPRP" if year == 2017 else "WTMEC2YR",
                        "strata_n": people.strata.nunique(),
                        "psu_within_stratum_n": len(people[["strata", "psu"]].drop_duplicates()),
                        "sum_weights": people.weight.sum(),
                        "effective_n_kish": people.weight.sum() ** 2 / (people.weight ** 2).sum()})
        for target, test_year in (("severe", 2013), ("retained", 2017)):
            role = "development" if year < test_year else "temporal_test" if year == test_year else "excluded"
            splits.append({"target": target, "year": year, "role": role, "observed_labels": int(people[target].notna().sum())})
    for records, filename in ((counts, "cohorts.csv"), (coverage, "coverage.csv"),
                              (weights, "design_weights.csv"), (splits, "temporal_split.csv")):
        pd.DataFrame(records).to_csv(reports / filename, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Private path for individual records")
    parser.add_argument("--reports", required=True, type=Path, help="Directory for aggregate analysis checks")
    parser.add_argument("--cycle-dir", type=Path, help="Optional private output directory for individual cycle CSVs")
    args = parser.parse_args()
    frames = []
    for year in CYCLES:
        frames.append(build_cycle(args.raw, year))
        print(f"{year}: {len(frames[-1])} examined older adults", flush=True)
    cohort = pd.concat(frames, ignore_index=True)
    validate_cohort(cohort)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    cohort.to_csv(tmp, index=False)
    tmp.replace(args.output)
    if args.cycle_dir is not None:
        args.cycle_dir.mkdir(parents=True, exist_ok=True)
        for year, frame in cohort.groupby("year", sort=True):
            frame.to_csv(args.cycle_dir / f"nhanes65_{CYCLE_SLUGS[year]}.csv", index=False)
    write_audit(cohort, args.reports)


if __name__ == "__main__":
    main()
