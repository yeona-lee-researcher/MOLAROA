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

The [cohort preparation audit](docm/raw_preparation.py) and [matched-R replay](docm/reference_default.py) use inputs supplied through the private workspace. The [BMI scenario](docm/updated_bmi.py) separates an age-band change from a change in annual percentage slopes. To rerun legacy oral multiple imputation, [trace the structural mask](legacy/run_imputation.py), [run deterministic chains](legacy/run_full_imputation.py), and [check the pooled summaries](legacy/check_imputation_tables.py). Study outputs and participant tables are distributed within the lab.

[Transport analysis](model/transport.py) freezes the same age-by-income rate table before applying it to a later NHANES exam and to the 2023 MCBS Survey PUF. The MCBS target is a self-reported aggregate margin. Follow the script's help for official source inputs and local results.

## Local GPU research in VS Code

Use 64-bit Python 3.12 and an NVIDIA driver. From a local copy, build the input tables before starting the experiment worker. The official manifests identify each release and SHA-256. The data-first search uses only development respondents for candidate selection.

```powershell
.\07_SETUP_GPU.cmd --no-pause
$p = ".\.venv-gpu\Scripts\python.exe"
& $p -m data_pipeline.download --raw private/raw
& $p -m data_pipeline.download --raw private/raw --manifest data_pipeline/screening_sources.csv
& $p -m data_pipeline.build_cohort --raw private/raw --output data/nhanes65_model.csv --reports runs/data_checks
& $p -m data_pipeline.enrich_screening --raw private/raw --output data/screening65.csv
& $p -m data_pipeline.food_profile --raw private/raw --output data/food65.csv
.\10_CONTINUE_RESEARCH.cmd --no-pause
```

The local worker compares pre-examination data blocks, tests field-token attention as an independent predictor and as a cross-fitted correction to XGBoost, and estimates a separate contribution of food-group data using Deep Sets. Each finished task is reusable. [Local run protocol](gpu/README.md).

## Neural component study

The neural runner compares a single MLP, an eight-member TabM-mini and full TabM, field-token attention and boosted trees using fixed development PSUs. The numeric representation and training population are crossed separately. The Windows run writes an optimizer/weight/RNG checkpoint after every epoch. Launch 13_RUN_NEURAL.cmd from the configured private workspace. The additional historical training table for the strict cohort and the historical replay material require private lab access. The local runnable kit includes these inputs.
