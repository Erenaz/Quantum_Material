"""Reproduce the stable baselines, feature sweep, ensembles and joint model on CPU."""
import json
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge

from script.benchmark_data import (TARGETS as targets, UNITS as units, SEEDS as seeds, ENSEMBLE_SEEDS as ensemble_seeds,
                                   arguments, prepare_stable)
from script.metrics import errors, uncertainty_summary
from script.regression import fit_network, predict


def fit_baselines(data, out):
    train_idx, val_idx = data.indices['train'], data.indices['validation']
    X_train, X_val = data.inputs['train'], data.inputs['validation']
    Y = data.properties[targets].to_numpy(dtype=float)
    alpha_grid = np.logspace(-2, 4, 7)
    classical, full, baseline_rows, ridge_rows = {}, {}, [], []
    alpha_choices = {}
    for j,t in enumerate(targets):
        yt,yv = Y[train_idx,j],Y[val_idx,j]
        search = []
        for a in alpha_grid:
            reg = Ridge(alpha=a).fit(X_train,yt)
            search.append(dict(target=t,alpha=float(a),**errors(yv,reg.predict(X_val),t)))
        ridge_rows.extend(search)
        alpha_choices[t] = min(search,key=lambda row:row['RMSE'])['alpha']
        classical[t] = {'mean':DummyRegressor(strategy='mean'),'median':DummyRegressor(strategy='median'),
                        'Ridge':Ridge(alpha=alpha_choices[t])}
        for name, reg in classical[t].items():
            reg.fit(X_train,yt)
            baseline_rows.append(dict(target=t,model=name,**errors(yv,reg.predict(X_val),t)))
    for j, target in enumerate(targets):
        full[target, 42] = fit_network(X_train,Y[train_idx,j],X_val,Y[val_idx,j],42,'cpu')
        baseline_rows.append(dict(target=target,model='MLP',**errors(Y[val_idx,j],predict(full[target,42],X_val),target)))
    pd.DataFrame(baseline_rows).to_csv(out/'validation_baselines.csv',index=False)
    pd.DataFrame(ridge_rows).to_csv(out/'ridge_search.csv',index=False)
    return classical, full, alpha_choices


def select_inputs(data, full, out):
    train_idx, val_idx = data.indices['train'], data.indices['validation']
    X_train, X_val = data.inputs['train'], data.inputs['validation']
    Y = data.properties[targets].to_numpy(dtype=float)
    feature_names = data.names
    device = 'cpu'
    sizes = [n for n in (5, 10, 20, 40, 80) if n < len(feature_names)] + [len(feature_names)]
    rank_rows, orders = [], {}
    for j, target in enumerate(targets):
        train_target = Y[train_idx, j]
        ridge = Ridge(alpha=1).fit(X_train, train_target)
        scores = {
            'ridge': abs(ridge.coef_),
            'MI': mutual_info_regression(X_train, train_target, random_state=42),
        }
        for method, values in scores.items():
            order = np.argsort(-values, kind='stable')
            orders[target, method] = order
            for rank, column in enumerate(order, start=1):
                rank_rows.append(dict(target=target, method=method, rank=rank,
                                      descriptor=feature_names[column], score=values[column]))
    rankings = pd.DataFrame(rank_rows)
    rankings.to_csv(out / 'rankings.csv', index=False)

    fits, sweep_rows = {}, []
    def run_subset(target, column_indices, method, seed):
        j = targets.index(target)
        train_inputs = X_train[:, column_indices].copy()
        val_inputs = X_val[:, column_indices].copy()
        if method == 'full' and (target, seed) in full:
            fit = full[target, seed]
        else:
            fit = fit_network(train_inputs, Y[train_idx, j], val_inputs, Y[val_idx, j], seed, device)
        if method == 'full':
            full[target, seed] = fit
        count = len(column_indices)
        fits[target, method, count, seed] = fit
        metrics = errors(Y[val_idx, j], predict(fit, val_inputs), target)
        parameters = sum(parameter.numel() for parameter in fit[0].parameters())
        return dict(target=target, method=method, N=count, seed=seed, epoch=fit[3],
                    parameters=parameters, **metrics)
    for target in targets:
        for count in sizes:
            if count == len(feature_names):
                subsets = {'full': np.arange(count)}
            else:
                subsets = {method: orders[target, method][:count] for method in ('ridge', 'MI')}
            for method, columns in subsets.items():
                for seed in seeds:
                    sweep_rows.append(run_subset(target, columns, method, seed))

    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(out / 'feature_seed_metrics.csv', index=False)
    summary = sweep.groupby(['target','method','N','parameters']).RMSE.agg(['mean','std']).reset_index()
    choices, compact = {}, {}
    for t in targets:
        tab = summary[summary.target==t]
        best = tab.sort_values(['mean','N','method']).iloc[0]
        choices[t] = (best.method,int(best.N))
        small = tab[tab.N<len(feature_names)].sort_values(['mean','N','method']).iloc[0]
        compact[t] = (small.method,int(small.N))
    return fits, orders, choices, compact


def finish_networks(data, full, out):
    train_idx, val_idx = data.indices['train'], data.indices['validation']
    X_train, X_val = data.inputs['train'], data.inputs['validation']
    Y = data.properties[targets].to_numpy(dtype=float)
    device = 'cpu'
    joint, epoch_rows = {}, []
    for j,t in enumerate(targets):
        for seed in ensemble_seeds:
            if (t,seed) not in full:
                full[t,seed] = fit_network(X_train,Y[train_idx,j],X_val,Y[val_idx,j],seed,device)
            epoch_rows.append(dict(model=t,seed=seed,epoch=full[t,seed][3]))
    for seed in seeds:
        joint[seed] = fit_network(X_train,Y[train_idx],X_val,Y[val_idx],seed,device)
        epoch_rows.append(dict(model='joint',seed=seed,epoch=joint[seed][3]))
    pd.DataFrame(epoch_rows).to_csv(out/'full_joint_epochs.csv',index=False)

    return joint


def evaluate_stable(data, classical, full, fits, orders, compact, joint, out):
    test_idx, X_test = data.indices['test'], data.inputs['test']
    Y = data.properties[targets].to_numpy(dtype=float)
    metadata, manifest = data.metadata, data.manifest
    def test_columns(target, j):
        columns = {}
        for name, reg in classical[target].items():
            columns[name, 0] = reg.predict(X_test)
        method, count = compact[target]
        inputs = orders[target, method][:count]
        for seed in ensemble_seeds:
            columns['full', seed] = predict(full[target, seed], X_test).ravel()
            if seed in seeds:
                fit = fits[target, method, count, seed]
                columns['reduced', seed] = predict(fit, X_test[:, inputs].copy()).ravel()
                columns['joint', seed] = predict(joint[seed], X_test)[:, j]
        return columns
    held, prediction_tables = [], {}
    for j, t in enumerate(targets):
        actual = Y[test_idx, j]
        frame = metadata.iloc[test_idx].reset_index(drop=True).assign(observed=actual)
        for (name, seed), values in test_columns(t, j).items():
            frame[f'{name}_{seed}'] = values
            held.append(dict(target=t, model=name, seed=seed, **errors(actual, values, t)))
        members = frame[[f'full_{seed}' for seed in ensemble_seeds]]
        frame['ensemble_mean'] = members.mean(axis=1)
        frame['sample_variance'] = members.var(axis=1,ddof=1)
        frame['ensemble_sd'] = np.sqrt(frame.sample_variance)
        frame['signed_residual'] = actual-frame.ensemble_mean
        held.append(dict(target=t,model='ensemble',seed=-1,**errors(actual,frame.ensemble_mean,t)))
        assert frame.material_id.is_unique and frame.material_id.tolist()==manifest.iloc[test_idx].material_id.tolist()
        frame.to_csv(out/f'heldout_{t}.csv',index=False)
        prediction_tables[t] = frame
    held = pd.DataFrame(held)
    held.to_csv(out/'heldout_metrics.csv',index=False)

    paired = held.query('seed in @seeds and model in ["full","reduced","joint"]')
    avg = paired.groupby(['target','model'])[['RMSE','MAE']].mean().unstack()
    for m in ['reduced','joint']:
        for metric in ['RMSE','MAE']:
            avg[metric,m+' minus full'] = avg[metric,m] - avg[metric,'full']
    avg.to_csv(out/'matched_comparisons.csv')
    joint_rows = []
    for t in targets:
        by_seed = paired[paired.target == t].pivot(index='seed', columns='model', values='RMSE')
        paired_difference = by_seed.joint - by_seed.full
        row = dict(target=t, unit=units[t], paired_RMSE_delta_sd=paired_difference.std())
        for metric in ['MAE','RMSE']:
            for model in ['full','joint','joint minus full']:
                row[f'{metric} {model}'] = avg.loc[t, (metric, model)]
        joint_rows.append(row)
    joint_table = pd.DataFrame(joint_rows)

    joint_table.to_csv(out / 'joint_vs_single.csv', index=False)

    bin_tables, correlations = [], []
    for target, frame in prediction_tables.items():
        groups = {'all':frame}
        if target == 'band_gap':
            groups.update(zero=frame[frame.observed==0], positive=frame[frame.observed>0])
        for group, sub in groups.items():
            _, rho, bins = uncertainty_summary(sub)
            bin_tables.append(bins.assign(target=target,group=group,unit=units[target]))
            correlations.append(dict(target=target,group=group,n=len(sub),spearman=rho))
    pd.concat(bin_tables,ignore_index=True).to_csv(out/'uncertainty_bins.csv',index=False)
    pd.DataFrame(correlations).to_csv(out/'uncertainty_correlations.csv',index=False)

def main():
    args = arguments(__doc__, 'stable')
    out = args.output_dir
    data = prepare_stable(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    data.manifest.to_csv(out/'split_manifest.csv', index=False)
    torch.set_num_threads(1)
    classical, full, alpha = fit_baselines(data, out)
    fits, orders, choices, compact = select_inputs(data, full, out)
    joint = finish_networks(data, full, out)
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, scipy=scipy.__version__, torch=str(torch.__version__), device='cpu')
    config = dict(versions=versions,split_seed=42,seeds=seeds,ensemble_seeds=ensemble_seeds,
                  ridge_alpha=alpha,validation_winners=choices,selected_reduced=compact)
    (out/'selection.json').write_text(json.dumps(config, indent=2))
    evaluate_stable(data, classical, full, fits, orders, compact, joint, out)
    print('Validation winners:', choices)
    print('Stable test results:', out/'heldout_metrics.csv')


if __name__ == '__main__':
    main()
