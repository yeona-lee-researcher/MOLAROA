"""Identify measurement windows and data blocks worth a controlled ablation."""
from pathlib import Path
import pandas as pd

from model.feature_search import development
from model.tabm_candidates import CORE, EXTRA
from data_pipeline.food_profile import FOOD

ROOT = Path(__file__).resolve().parents[1]
IDEAS = {
    "OHQ845": ("perceived oral health", "available at screening", "single question vs smoking vs both"),
    "SMD641": ("smoking frequency", "review skip logic", "compare smoker-only missingness to true zero"),
    "SMD650": ("smoking intensity", "review skip logic", "conditional quantity; examine by smoking status"),
    "OHQ770": ("unmet dental need", "potential access indicator", "verify common question wording and skip pattern before pooling"),
    "OHQ030": ("time since last dental visit", "possible reverse causation", "separate surveillance from future risk"),
    "DR1IGRMS": ("item-level food amount", "reliable day-one recall", "contrast nine groups with a permutation-invariant item encoder"),
    "LBXGH": ("glycated hemoglobin", "lab availability at deployment", "test added value and coverage in eligible people"),
    "BMXBMI": ("measured BMI", "exam measurement at deployment", "compare survey-only and exam-enhanced branches"),
}


def run(output):
    output.mkdir(exist_ok=True,parents=True)
    development_people=development()
    cols=CORE+EXTRA+FOOD
    stats=[]
    for year, sub in development_people.groupby("year"):
        for name in cols:
            x=sub[name]
            stats.append(dict(year=year,field=name,n=len(sub),observed=int(x.notna().sum()),
                              missing_fraction=x.isna().mean(),unique=x.nunique(),
                              q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75)))
    pd.DataFrame(stats).to_csv(output/"data_audit.csv",index=False)
    profile=ROOT/"results/variable_profile.csv"
    if profile.is_file():
        catalog=pd.read_csv(profile)
        rows=[]
        for code,(concept,availability,idea) in IDEAS.items():
            seen=catalog.loc[catalog.variable.eq(code)]
            rows.append(dict(code=code,concept=concept,documented_files=" | ".join(seen.file.unique()),
                             years=" | ".join(map(str,sorted(seen.year.unique()))),
                             timing=availability,hypothesis=idea))
        pd.DataFrame(rows).to_csv(output/"discovery.csv",index=False)
