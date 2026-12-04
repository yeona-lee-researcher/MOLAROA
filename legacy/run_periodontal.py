"""Run either of the two published study scripts with the lab's native Python implementation."""
import argparse
import json
import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r_folds import RSampler, caret_binary_folds, glmnet_folds


def load_private_engine(repo):
    root = Path(repo) / 'python'
    if not (root / 'decision_garden/oral_health/modeling.py').is_file():
        raise FileNotFoundError('Use --repo with the root of the private Decision_Garden checkout.')
    sys.path.insert(0, str(root.resolve()))


def show_performance(frame, score, name, output, mode):
    from decision_garden.metrics import plot_weighted_roc_with_bands, calibration_bins, plot_calibration_zoom
    columns = dict(weight_col='WTMEC6YR', psu_col='SDMVPSU', strata_col='SDMVSTRA')
    # Recompute uncertainty from resampled PSUs while keeping each person's prediction fixed.
    graph = plot_weighted_roc_with_bands(frame, score, **columns, B_auc=400, B_band=200,
                                         main_title=name, mode=mode, output=output / f'roc_{name}.png')
    plt.close(graph['figure'])
    if name in ('full', 'nested_lasso'):
        calibration = calibration_bins(frame, score, w_col='WTMEC6YR', psu_col='SDMVPSU',
                                       strata_col='SDMVSTRA', B=200, seed=2031)
        calibration['points'].to_csv(output / f'calibration_{name}.csv', index=False)
        plot_calibration_zoom(calibration, x_max=0.4, y_max=0.4, output=output / f'calibration_{name}.png')
        plt.close('all')
    return graph['auc']


def original_apparent_interval(frame, outcome, score, weight, psu, strata):
    """Recreate the apparent model's original R PSU draws and normal 95% interval."""
    from decision_garden.metrics import weighted_auc
    data = frame.reset_index(drop=True)
    groups = []
    for _, stratum in data.groupby(strata, sort=True):
        groups.append([block.index.to_numpy() for _,block in stratum.groupby(psu,sort=False)])
    labels = data[outcome].to_numpy()
    scores = data[score].to_numpy()
    weights = data[weight].to_numpy()
    rng = RSampler(2026)
    samples = []
    for _ in range(400):
        parts = []
        for blocks in groups:
            choices = rng.sample(range(len(blocks)),len(blocks),replace=True)
            parts.extend(blocks[i] for i in choices)
        ids = np.concatenate(parts)
        samples.append(weighted_auc(labels[ids],scores[ids],weights[ids]))
    point = weighted_auc(labels,scores,weights)
    half_width = 1.96 * np.std(samples,ddof=1)
    return dict(weighted_auc=point,lower=point-half_width,upper=point+half_width,
                replicates=len(samples),seed=2026)


def run(input_path, output, mode, groups, roc_mode):
    from decision_garden.oral_health.cv import run_model_comparison, default_xgb_grid
    from decision_garden.oral_health.lasso import plot_lasso_cv
    from decision_garden.oral_health.modeling import prepare_model_data, fit_lasso_survey_refit
    output.mkdir(parents=True, exist_ok=True)
    people = pd.read_csv(input_path, low_memory=False)
    quick = mode == 'meeting'
    rows = []
    for name in groups:
        print('Running', name, flush=True)
        profile = 'logistic' if name == 'apparent' else 'ml'
        prepared = prepare_model_data(people, profile=profile)
        eligible = prepared.complete_frame()
        if name == 'apparent':
            internal = glmnet_folds(len(eligible))
            refit = fit_lasso_survey_refit(people, fold_ids=internal, n_lambdas=18 if quick else 100)
            refit.fit.coefficient_table().to_csv(output / 'survey_coefficients.csv')
            refit.wald_table.to_csv(output / 'joint_wald.csv', index=False)
            plot_lasso_cv(refit.cv).figure.savefig(output / 'lasso_path.png', bbox_inches='tight')
            plt.close('all')
            diagnostics = dict(selection_n=len(eligible), refit_n=len(refit.refit_frame),
                               selected=refit.selected_variables, lambda_1se=refit.cv.lambda_1se,
                               lambda_min=refit.cv.lambda_min, auc_unweighted=refit.unweighted_auc,
                               convergence_notes=refit.cv.warnings)
            (output / 'lasso_selection.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
            frame, score, design = refit.refit_frame, 'pred_prob', 'apparent survey refit'
            original_interval = original_apparent_interval(frame,prepared.outcome,score,prepared.weight,
                                                          prepared.psu,prepared.strata)
            pd.DataFrame([original_interval]).to_csv(output / "apparent_r_seed_interval.csv",index=False)
        else:
            outer = caret_binary_folds(eligible[prepared.outcome])
            internal = [glmnet_folds(int((outer != k).sum()), seed=43+k) for k in range(5)]
            options = dict(fold_ids=outer, inner_fold_ids=internal, B_auc=0,
                           n_lambdas=18 if quick else 100, n_jobs=1)
            # Stock private checkouts predate the explicit global-screen fold argument.
            # The teaching ZIP adds it so R and Python use the same screening participants.
            if name == 'legacy_lasso' and 'screening_fold_ids' in inspect.signature(run_model_comparison).parameters:
                options['screening_fold_ids'] = glmnet_folds(len(eligible))
            elif name == 'legacy_lasso':
                print("Using the original checkout RNG for global screening.",flush=True)
            if quick and name == 'rf':
                options.update(n_trees=100, rf_grid=[
                    {'mtry':5,'splitrule':'gini','min_node_size':10},
                    {'mtry':5,'splitrule':'extratrees','min_node_size':10}])
            if quick and name == 'xgb':
                candidates = [dict(default_xgb_grid()[0], nrounds=200, max_depth=depth) for depth in [3,5]]
                options['xgb_grid'] = candidates
            comparison = run_model_comparison(people, models=(name,), **options)
            frame = comparison.frame
            score = comparison.results[name]['prediction_column']
            design = '5-fold pooled OOF'
            if name == 'legacy_lasso':
                design = '5-fold OOF; selection used all rows'
            for k, (train, test) in enumerate(comparison.folds):
                assert not set(train).intersection(test)
                assert np.all(outer[test] == k)
        if not np.isfinite(frame[score]).all():
            raise ValueError(f'Non-finite predictions for {name}.')
        boot = show_performance(frame, score, name, output, roc_mode)
        row = dict(model=name, design=design, n=len(frame), cases=int(frame.severe_PD.sum()),
                   weighted_auc=boot.est, lower=boot.ci[0], upper=boot.ci[1], run_mode=mode)
        rows.append(row)
        pd.DataFrame([row]).to_csv(output / f'metric_{name}.csv', index=False)
        print(row, flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1] / 'private_engine')
    parser.add_argument('--mode', choices=['meeting','original-grid'], default='meeting')
    parser.add_argument('--models', nargs='+', default=['apparent','full','nested_lasso','legacy_lasso','rf','xgb'])
    parser.add_argument('--roc-mode', choices=['weighted','legacy_unweighted'], default='weighted')
    args = parser.parse_args()
    load_private_engine(args.repo)
    with threadpool_limits(limits=1):
        run(args.input, args.output, args.mode, args.models, args.roc_mode)
