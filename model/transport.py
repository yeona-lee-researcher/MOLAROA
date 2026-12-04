"""Transport a frozen age-by-income NHANES tooth-loss rate table to two surveys.

The two NHANES releases/groups provide clinical exams. MCBS contributes a separate
self-reported population margin. Outputs contain group summaries only.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

KIT = Path(__file__).resolve().parents[1]
TRAIN_YEARS = [2009, 2011, 2013, 2015]
AGE_BANDS = ("65-74", "75+")
INCOME_BANDS = ("<=200% FPL", ">200% FPL")
MCBS_FIELDS = ["DEM_AGE", "DEM_IPR_IND", "HLT_DISTEETH", "PUFFWGT"]
REPLICATES = [f"PUFF{number:03d}" for number in range(1, 101)]
ARCHIVE_DIGEST = "4614a352fb01d6b1b0b7b682f4a3321bfa6f0eb23ecca284aae083819f3a4569"


def examination_samples(path):
    people = pd.read_csv(path)
    if people.duplicated(["year", "SEQN"]).any():
        raise ValueError("NHANES contains a duplicate person within a release.")
    people = people.loc[people.age.ge(65)].copy()
    people["age_band"] = np.where(people.age.lt(75), AGE_BANDS[0], AGE_BANDS[1])
    people["income_band"] = np.where(people.pir.le(2), INCOME_BANDS[0], INCOME_BANDS[1])
    people.loc[~people.pir.between(0, 5), "income_band"] = pd.NA
    people["outcome"] = people.retained.eq(0).astype(float).where(people.retained.between(0, 28))
    training = people.loc[people.year.isin(TRAIN_YEARS)].copy()
    if set(training.year) != set(TRAIN_YEARS):
        raise ValueError("Training requires all four complete two-year cycles.")
    # A pooled eight-year sample gives each two-year release a 2/8 multiplier.
    training["weight"] *= 2 / 8
    temporal = people.loc[people.year.eq(2017)].copy()  # Its own pre-pandemic MEC weight.
    return training, temporal


def ordered_row_digest(table):
    """Hash every prepared row in order using consistent text and binary-float representations."""
    digest = hashlib.sha256()
    for age, income, answer, weight in table[MCBS_FIELDS].itertuples(index=False, name=None):
        row = [str(age), str(income), str(answer), float(weight).hex()]
        digest.update(("\t".join(row) + "\n").encode("ascii"))
    return digest.hexdigest()


def extract_replicates(archive, prepared):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_DIGEST:
            raise ValueError("The MCBS archive does not match the 2023 reference archive.")
    with zipfile.ZipFile(archive) as bundle:
        with bundle.open("sfpuf2023_1_fall.csv") as fall:
            source = pd.read_csv(fall, usecols=MCBS_FIELDS + REPLICATES, low_memory=False,
                                 float_precision="round_trip")
    older = source.loc[source.DEM_AGE.isin([2, 3])].reset_index(drop=True)
    for name in MCBS_FIELDS:
        pd.testing.assert_series_equal(older[name], prepared[name], check_dtype=False)
    return np.ascontiguousarray(older[REPLICATES], dtype="<f8")


def survey_sample(prepared_path, archive, offline_path, save_path=None):
    """Use the source archive or its checksummed, participant-aligned private weight bundle."""
    prepared = pd.read_csv(prepared_path, low_memory=False, float_precision="round_trip")
    row_hash = ordered_row_digest(prepared)
    if archive is not None:
        weights = extract_replicates(archive, prepared)
    else:
        with np.load(offline_path, allow_pickle=False) as bundle:
            if str(bundle["archive_sha256"]) != ARCHIVE_DIGEST:
                raise ValueError("The offline weights name an unexpected CMS source archive.")
            if str(bundle["ordered_rows_sha256"]) != row_hash:
                raise ValueError("Prepared MCBS rows changed in value or order. Rebuild from the official archive.")
            if list(bundle["columns"]) != REPLICATES:
                raise ValueError("The offline BRR columns are not PUFF001 through PUFF100 in order.")
            weights = np.ascontiguousarray(bundle["weights"], dtype="<f8")
            if hashlib.sha256(weights.tobytes()).hexdigest() != str(bundle["weights_sha256"]):
                raise ValueError("The offline replicate weight matrix failed its checksum.")
    if weights.shape != (len(prepared), len(REPLICATES)):
        raise ValueError("The replicate matrix shape does not match the prepared survey.")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid MCBS replicate weight.")
    matrix_hash = hashlib.sha256(weights.tobytes()).hexdigest()
    if save_path is not None:
        if archive is None:
            raise ValueError("Rebuilding the private replicate bundle requires the official archive.")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, weights=weights, columns=np.asarray(REPLICATES),
                            archive_sha256=ARCHIVE_DIGEST, ordered_rows_sha256=row_hash,
                            weights_sha256=matrix_hash)
    provenance = dict(archive_member="sfpuf2023_1_fall.csv", source_archive_sha256=ARCHIVE_DIGEST,
                      ordered_fields=MCBS_FIELDS, ordered_rows_sha256=row_hash, shape=list(weights.shape),
                      dtype="little-endian float64 in row-major order", columns=REPLICATES,
                      matrix_sha256=matrix_hash)
    survey_weights = pd.DataFrame(weights, columns=REPLICATES, index=prepared.index)
    data = pd.concat([prepared.rename(columns={"PUFFWGT": "weight"}), survey_weights], axis=1)
    data["age_band"] = data.DEM_AGE.map({2: AGE_BANDS[0], 3: AGE_BANDS[1]})
    income = pd.to_numeric(data.DEM_IPR_IND, errors="coerce")
    data["income_band"] = income.map({1: INCOME_BANDS[0], 2: INCOME_BANDS[0],
                                      3: INCOME_BANDS[0], 4: INCOME_BANDS[0], 5: INCOME_BANDS[1]})
    answer = pd.to_numeric(data.HLT_DISTEETH, errors="coerce")
    data["outcome"] = answer.map({1: 1.0, 2: 0.0})
    return data, provenance


def complete(data):
    return (data.weight.gt(0) & data.age_band.notna()
            & data.income_band.notna() & data.outcome.notna())


def flow_row(name, data):
    good_weight = data.weight.gt(0)
    both = complete(data)
    return dict(cohort=name, age_eligible_n=len(data), positive_weight_n=int(good_weight.sum()),
                valid_age_income_n=int((good_weight & data.age_band.notna() & data.income_band.notna()).sum()),
                observed_outcome_n=int((good_weight & data.outcome.notna()).sum()),
                complete_case_n=int(both.sum()), excluded_n=int((~both).sum()),
                weighted_complete_fraction=data.loc[both, "weight"].sum()/data.loc[good_weight, "weight"].sum())


def rate_interval(data, domain, values, survey):
    """Domain mean and a pointwise design interval, conditional on the frozen rate table."""
    w = data.loc[domain, "weight"].to_numpy()
    x = values.loc[domain].to_numpy(dtype=float)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("The analysis domain is empty or its outcomes are missing.")
    mean = np.average(x, weights=w)

    if survey == "MCBS":
        # CMS Survey File PUF guide, section 7.1. 100 BRR weights with Fay factor 0.3.
        rep = data.loc[domain, REPLICATES].to_numpy()
        if np.any(rep.sum(axis=0) == 0):
            raise ValueError("A replicate has no support for this domain.")
        replicate_means = x @ rep / rep.sum(axis=0)
        variance = np.mean((replicate_means - mean) ** 2) / (1 - 0.3) ** 2
        critical = norm.ppf(0.975)
    else:
        # Every sampled PSU contributes, even when its contribution to this domain is zero.
        design = data[["year", "strata", "psu"]].copy()
        design["contribution"] = 0.0
        design.loc[domain, "contribution"] = w * (x - mean) / w.sum()
        psu_totals = design.groupby(["year", "strata", "psu"]).contribution.sum()
        strata = psu_totals.groupby(level=["year", "strata"])
        counts = strata.size()
        if counts.min() < 2:
            raise ValueError("Variance requires checking a singleton design stratum.")
        variance = (counts * strata.var(ddof=1)).sum()
        degrees = int(counts.sum() - len(counts))
        critical = t.ppf(0.975, degrees)
    half_width = critical * np.sqrt(variance)
    return mean, mean - half_width, mean + half_width


def freeze_rates(training):
    rows = []
    for age in AGE_BANDS:
        for income in INCOME_BANDS:
            domain = complete(training) & training.age_band.eq(age) & training.income_band.eq(income)
            mean, lower, upper = rate_interval(training, domain, training.outcome, "NHANES")
            weights = training.loc[domain, "weight"]
            events = int(training.loc[domain, "outcome"].sum())
            rows.append(dict(age_band=age, income_band=income, n=int(domain.sum()), events=events,
                             weight_sum=weights.sum(), clinical_zero_rate=mean, lower95=lower, upper95=upper))
    return pd.DataFrame(rows)


def evaluate(name, survey, data, table):
    rates = table.set_index(["age_band", "income_band"]).clinical_zero_rate
    people = data.join(rates, on=["age_band", "income_band"], validate="many_to_one")
    eligible = complete(people)
    if people.loc[eligible, "clinical_zero_rate"].isna().any():
        raise ValueError("A target age-income cell is outside development support.")
    difference = people.outcome - people.clinical_zero_rate
    domains = [("all", eligible)]
    for income in INCOME_BANDS:
        domains.append((income, eligible & people.income_band.eq(income)))
    for age in AGE_BANDS:
        for income in INCOME_BANDS:
            domains.append((age + " / " + income, eligible & people.age_band.eq(age) & people.income_band.eq(income)))
    rows = []
    for label, selected in domains:
        row = dict(cohort=name, domain=label, n=int(selected.sum()),
                   events=int(people.loc[selected, "outcome"].sum()),
                   case_weight_sum=people.loc[selected, "weight"].sum())
        for key, values in [("predicted", people.clinical_zero_rate), ("observed", people.outcome), ("gap", difference)]:
            estimate, low, high = rate_interval(people, selected, values, survey)
            row.update({key: estimate, key + "_lower95": low, key + "_upper95": high})
        rows.append(row)
    return pd.DataFrame(rows)


def figure(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    candidates = ["Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "Apple SD Gothic Neo"]
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in installed), "DejaVu Sans")
    plt.rcParams["font.family"] = font
    panel, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharex=True, sharey=True)
    for axis, (name, sub) in zip(axes, results.groupby("cohort", sort=False)):
        sub = sub.iloc[:3].reset_index(drop=True)
        for key, label, color, offset in [("predicted", "Frozen score · 고정 예측", "#387269", 0.12),
                                         ("observed", "Observed · 관찰", "#9d532f", -0.12)]:
            mid = sub[key].to_numpy()
            errors = np.array([mid - sub[key + "_lower95"], sub[key + "_upper95"] - mid])
            axis.errorbar(mid, np.arange(3) + offset, xerr=errors, fmt="o", color=color,
                          capsize=3, ms=6, label=label)
        title = "NHANES 2017–Mar 2020\nClinical exam · 구강검진" if name.startswith("NHANES") else "MCBS 2023\nSelf-report · 자기보고"
        axis.set_title(title, fontsize=12)
        axis.grid(axis="x", alpha=.24)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_yticks([0, 1, 2], ["All · 전체", "≤200% FPL", ">200% FPL"])
        axis.spines[["right","top"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    panel.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5,.05))
    panel.suptitle("Zero natural teeth · 자연치 0개", fontsize=16, fontweight="bold")
    panel.text(.5,.015,"95% survey intervals conditional on the fixed score · 고정 점수에 조건부인 조사설계 95% 구간", ha="center", fontsize=9)
    panel.tight_layout(rect=(0,.16,1,.90))
    panel.savefig(path, dpi=185, bbox_inches="tight")
    plt.close(panel)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--nhanes", type=Path, default=KIT/"data/nhanes65_model.csv")
    args.add_argument("--mcbs", type=Path, default=KIT/"data/mcbs_2023_survey.csv")
    args.add_argument("--mcbs-archive", type=Path, help="Use the official SFPUF2023_Data.zip to rebuild the weights")
    args.add_argument("--replicates", type=Path, default=KIT/"data/mcbs_2023_replicates.npz",
                      help="Default offline input with the 100 private MCBS replicate weights")
    args.add_argument("--write-replicates", type=Path,
                      help="Write the participant-level offline bundle in a private data directory")
    args.add_argument("--reports", type=Path, default=KIT/"results/model/transport")
    paths = args.parse_args()
    training, temporal = examination_samples(paths.nhanes)
    mcbs, provenance = survey_sample(paths.mcbs, paths.mcbs_archive, paths.replicates, paths.write_replicates)
    names = ["NHANES development", "NHANES temporal", "MCBS proxy"]
    flow = pd.DataFrame([flow_row(name, d) for name, d in zip(names, [training, temporal, mcbs])])
    frozen = freeze_rates(training)
    results = pd.concat([evaluate(names[1], "NHANES", temporal, frozen),
                         evaluate(names[2], "MCBS", mcbs, frozen)], ignore_index=True)
    destination = paths.reports
    destination.mkdir(parents=True, exist_ok=True)
    (destination/"input_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    flow.to_csv(destination/"sample_flow.csv", index=False)
    frozen.to_csv(destination/"frozen_rates.csv", index=False)
    results.to_csv(destination/"transport_margins.csv", index=False)
    figure(results, destination/"transport_margins.png")
    print(results.loc[results.domain.eq("all"), ["cohort", "n", "predicted", "observed", "gap", "gap_lower95", "gap_upper95"]].to_string(index=False))


if __name__ == "__main__":
    main()
