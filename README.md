# MOLAROA

Python methods for predicting examined oral health in adults aged 65 years and older. The public repository contains the cohort builder, survey-aware evaluations, a masked two-task attention model, baseline comparisons, and replay entry points for authorized legacy data.

- [Run the introductory notebook](METHODS_WALKTHROUGH.ipynb). It includes a small attention calculation that can be run before downloading any data.
- [Read the inputs and outcome definitions](data_pipeline/FEATURES.md) and [open the versioned CDC manifest](data_pipeline/source_files.csv).
- Inspect [preprocessing](data_pipeline/build_cohort.py), [the model](model/attention.py), [training and temporal splits](model/train.py), [validation metrics](model/metrics.py), and [comparators](model/comparators.py).
- For researchers with access to the private engine and original study files, [periodontal replay](legacy/run_periodontal.py), [tooth-count reconstruction](legacy/run_tooth_counts.py), and [DOC-M replay](docm/replay.py) accept paths to those files. In the private workbench, the numbered HTML, Windows launcher and executed meeting notebook are at the folder root.

Use Python 3.12. Run from the repository root in a local virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s data_pipeline -p test_preprocessing.py
python -m model.check
python data_pipeline/download.py --raw private/raw
python data_pipeline/build_cohort.py --raw private/raw --output private/cohort.csv --reports runs/data_checks
python -m model.train --data private/cohort.csv --output runs/full --device auto --feature-set full
python -m model.train --data private/cohort.csv --output runs/shared --device auto --feature-set shared
```

The two checkpoints test different outcomes at different calendar times. The model estimates oral status at examination. Prospective disease, treatment benefits and policy effects require appropriate follow-up and intervention evidence.

CMS provides separate [MCBS survey and cost documentation](https://www.cms.gov/data-research/research/medicare-current-beneficiary-survey/data-documentation-codebooks). The CDC maintains the [NHANES catalogs](https://wwwn.cdc.gov/nchs/nhanes/default.aspx).
