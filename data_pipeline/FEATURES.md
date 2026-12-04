# NHANES 데이터 한 행 읽기 · Reading the model table

먼저 한 사람을 생각하세요. 이 사람이 검진을 받았고 65세 이상이면 한 행에 들어옵니다. 면접 답변, 검진 수치, 하루치 식사 회상은 입력입니다. 치주 측정치와 치아 위치 코드는 정답을 만드는 데만 씁니다. 식사를 말하지 못한 사람도 행은 남습니다. 빈칸과 숫자 0은 의미가 다릅니다.

Each row represents one examined participant at one survey visit. Age, interview responses, dietary recalls and clinical measurements are candidate inputs. The two oral outputs describe states at examination. Measuring future disease incidence would require observing the same people again.

## 어느 파일을 열까 · Source files

[source_files.csv](source_files.csv) pairs every official XPT download with its CDC codebook, size and SHA-256. Find the row by release start year and component. For example, use the 2013 OHXPER row to inspect the site measurements and the 2017 OHXDEN row to inspect the tooth codes. The 2017 entry is the **combined 2017–March 2020 pre-pandemic release**. The overlapping 2017–2018 standalone release is excluded.

| Table fields | NHANES source | Meaning and cleaning |
|---|---|---|
| SEQN, year | DEMO, SEQN + release metadata | 한 사람의 번호와 조사 시작 연도. SEQN is unique across the included releases. These fields group or split rows. |
| age | DEMO, RIDAGEYR | Age at screening, years. Age 80 represents 80 or older in these releases. |
| female | DEMO, RIAGENDR | Survey-coded sex. 1 for female, 0 for male, missing otherwise. |
| race | DEMO, RIDRETH1 | Five harmonized categories. Mexican American, other Hispanic, non-Hispanic White, non-Hispanic Black, other/multiracial. Numbers are category IDs. |
| education | DEMO, DMDEDUC2 | Categories 1–5 from less than 9th grade through college graduate or above. Refusal/unknown are missing. |
| pir | DEMO, INDFMPIR | Family income divided by the poverty guideline. 5 includes values at or above the public top code. |
| ever_smoked | SMQ, SMQ020 | Has smoked at least 100 cigarettes in life. Yes=1, no=0. Other responses are missing. |
| diabetes | DIQ, DIQ010 | Ever told by a doctor or other health professional of diabetes. Yes=1, no=0, borderline=2. Treat as categorical. |
| insured | HIQ, HIQ011 | General health insurance, yes=1/no=0. A separate dental benefit requires its own measure. |
| kcal, fiber_g, sugar_g, protein_g | DR1TOT, DR1TKCAL/DR1TFIBE/DR1TSUGR/DR1TPROT | Energy and grams from one reliable first-day recall, DR1DRSTZ=1. A single day represents reported intake on that day. |
| food_items, food_groups | DR1IFF, DR1ILINE/DR1IFDCD | Count reliable individual-food lines and the number of distinct first digits of valid eight-digit USDA food codes within one participant and day. Multiple ingredients/lines can represent one eating occasion. |
| bmi, hba1c | BMX, BMXBMI; GHB, LBXGH | BMI in kg/m² and glycated hemoglobin in %. The pipeline checks broad physical ranges and leaves missing values unfilled. |
| strata, psu | DEMO, SDMVSTRA/SDMVPSU | Sampling stratum and primary sampling unit within stratum. These fields identify the survey design. |
| weight, dietary_day1_weight | DEMO, WTMEC2YR or WTMECPRP; DR1TOT, WTDRD1 or WTDRD1PP | Examination and reliable day-one dietary weights. 2017–March 2020 uses the pre-pandemic fields. |

## 치주와 치아의 정답 · Reference outcomes

- **periodontal_class** uses the four interproximal sites on each of 28 non-third-molar tooth positions. For a complete periodontal exam status (OHDPDSTS=1) with at least one paired valid CAL/PD measurement, assign severe (2) when at least two distinct teeth have interproximal CAL ≥6 mm and there is any interproximal probing depth ≥5 mm. Otherwise assign moderate (1) when at least two distinct teeth have CAL ≥4 mm or at least two distinct teeth have PD ≥5 mm. The remaining observed cases are grouped as none/mild (0). A valid exam status can still include missing sites. The corresponding prior appendix contains a stricter site-completeness sensitivity analysis. [CDC/AAP definitions](https://stacks.cdc.gov/view/cdc/56160)
- **severe** is 1 when class is 2 and 0 for the other two observed classes. If the periodontal exam is unavailable or unassessable, both outputs are missing.
- **retained** counts permanent teeth present (code 2) across 28 non-third-molar positions with a recognized count code at all positions. The observed range is 0–28. Zero is a valid outcome, with implants or residual fragments excluded from the count of permanent teeth. A missing or unassessable position makes this definition unavailable.
- **severe_observed / retained_observed** are boolean eligibility masks. A person with measured tooth status and no periodontal exam can contribute to the tooth-count training objective exclusively. The observed natural tooth count and tooth-position codes never predict periodontal status in this feature contract. [Preprocessing and label code](build_cohort.py)

## 가중치를 다르게 쓰면 어떤 질문에 답하는가 · Weights and population

하루치 식사를 상세하게 기억한 사람만 골라내면, 처음 검진을 받은 사람들과 구성이 달라질 수 있습니다. 그래서 포함 조건과 가중치를 각각 한 번씩 바꿔 봅니다. 표에서 세 열을 나란히 읽으면 누가 빠졌는지와 가중치를 바꾼 효과를 따로 볼 수 있습니다.

| Analysis in weight_sensitivity.py | Included participants in each release | Weight and interpretation |
|---|---|---|
| mec_all | Examined adults aged 65+ with the observed outcome | MEC-weighted mean or prevalence in the measured oral-outcome domain. Available diet may be missing for some participants. |
| complete_diet_mec | Same label requirement, plus reliable day-one recall, six usable dietary fields and positive day-one weight | Keep MEC weights. The shift from mec_all describes selection into the complete-diet analytic group. |
| complete_diet_day1 | Exactly the same complete-diet rows | Apply day-one weights, which adjust dietary participation and weekday allocation. Contrast with complete_diet_mec on the same rows. |

The main full-MEC prediction experiment retains people with missing dietary inputs and learns a missingness mask. An analysis of typical dietary intake, a diet-complete performance claim, or deployment requiring a dietary assessment needs its own estimand and weight choice. The sensitivity table compares observed target distributions. It does not estimate the improvement in prediction from including a diet branch. Model ablation needs predictions from the same held-out participants.

Within one release, the mean of a value x is Σ(w·x)/Σw over eligible observed rows. For the design-based standard error, sum the linearized contributions w·(x−mean)/Σw within each PSU. Compare PSU totals inside the same stratum, retaining zero contributions outside the observed domain. The reported 95% interval uses a t critical value with number of PSUs minus number of strata degrees of freedom. An analysis combining releases needs weights for the intended time coverage. These comparison tables are estimated separately for each release. [CDC weighting tutorial](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx) · [Pre-pandemic day-one dietary data](https://wwwn.cdc.gov/NCHS/Data/Nhanes/Public/2017/DataFiles/P_DR1TOT.htm)

## MCBS에 가져갈 때 · Transport to Medicare data

| Candidate input | Corresponding concept in 2023 MCBS Survey PUF | Decision before fitting a portable model |
|---|---|---|
| age | DEM_AGE | Map both to 65–74 and 75+ or secure an exact-age source. A 65+ model does not by itself identify outcomes at exactly age 65. |
| female, race, education | DEM_SEX, DEM_RACE, DEM_EDU | Compare category meanings for the chosen year. Collapse to a common partition before development. Treat unavailable categories explicitly. |
| pir | DEM_IPR_IND | Match the definition, categories and timing of income before transfer. A poverty-eligibility rule belongs in its own policy definition. |
| diabetes | HLT_OCBETES | Compare diabetes wording (including high blood sugar), handling of borderline responses and eligible question universe. |
| insured | Insurance and dental-benefit fields, e.g. INS_PRIVDS or MA_MADVDENT | General health coverage cannot be directly substituted for dental coverage. Define an equivalent variable or omit it from the portable branch. |
| ever_smoked | Tobacco-use history in selected product | Need the same threshold of 100 lifetime cigarettes and compatible missing codes. Confirm in the chosen codebook before transport. |
| Diet, BMI, HbA1c | A common measured recall/exam/lab panel is not established in this PUF | Restrict enhanced inputs to their measured setting. Retrain or test a portable-only estimator and audit performance when modalities are absent. |
| Clinical periodontal status / retained count | HLT_DISTEETH is a self-report about loss of natural teeth | No comparable full-mouth PD gold standard was identified. At most compare harmonized edentulism margins after population and wording checks. |

No person-level linkage is used between NHANES and MCBS public files. Document cross-survey overlap, calibration, subgroup support and measurable target margins before using a risk score in simulation. Assigning a policy effect also needs evidence on intervention effects, uptake, costs and transitions. [CMS MCBS documentation](https://www.cms.gov/data-research/research/medicare-current-beneficiary-survey/data-documentation-codebooks)

## 실행 · Reproduction

Run from the kit root after installing the project requirements. The download script accepts Python 3.11+. Supply paths for the private row-level data and aggregate outputs. The same commands work in Windows CMD.

```sh
python data_pipeline/download.py --raw private/nhanes_xpt
python data_pipeline/build_cohort.py --raw private/nhanes_xpt --output private/nhanes65_model.csv --cycle-dir private/nhanes65_cycles --reports results/data_checks
python -m unittest discover -s data_pipeline -p test_preprocessing.py -v
python data_pipeline/weight_sensitivity.py --cohort private/nhanes65_model.csv --raw private/nhanes_xpt --reports results/data_checks
```

For a kit with the original meeting aggregates, add `--reference results/outcomes.csv` to the final command to verify all available estimates and survey standard errors.

Use the cycle membership in temporal_split.csv separately for each prediction task. A shared model being tested on periodontal outcomes in 2013 must exclude those participants and all later cycles from every training head of that checkpoint. This preserves a genuinely forward test.
