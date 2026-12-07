"""Compare stable and combined training on the same held-out materials at three seeds."""
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from script.benchmark_data import SEEDS, TARGETS, arguments, load_cache, prepare_stable
from script.metrics import errors
from script.regression import fit_network, predict


def assign_partitions(stable_manifest, unstable_meta):
    partition_by_formula = stable_manifest.drop_duplicates('formula').set_index('formula').partition
    manifest = unstable_meta.copy()
    manifest['partition'] = manifest.formula.map(partition_by_formula)
    new = np.array(sorted(manifest.loc[manifest.partition.isna(), 'formula'].unique()))
    if len(new):
        dev, test = train_test_split(new, test_size=.15, random_state=42)
        train, val = train_test_split(dev, test_size=.15/.85, random_state=43)
        for part, formulas in [('train',train), ('validation',val), ('test',test)]:
            manifest.loc[manifest.formula.isin(formulas), 'partition'] = part
    combined = pd.concat([stable_manifest.assign(cohort='stable'), manifest.assign(cohort='unstable')], ignore_index=True)
    assert combined.material_id.is_unique and combined.partition.notna().all()
    assert combined.groupby('formula').partition.nunique().max() == 1
    return manifest, combined


def audit(data, features, properties, out):
    rows = []
    for cohort, x, y in [('stable', data.raw, data.properties), ('unstable', features, properties)]:
        row = dict(cohort=cohort, n=len(x), missing_fraction=x.isna().mean().mean(), zero_gap=(y.band_gap==0).mean())
        for target in TARGETS:
            row.update({f'{target}_{key}':value for key,value in y[target].describe().items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'cohort_audit.csv', index=False)
    pd.DataFrame({'stable':data.raw.isna().mean(), 'unstable':features.isna().mean()}).to_csv(
        out/'cohort_descriptor_missingness.csv')


def run(data_dir, out):
    data = prepare_stable(data_dir)
    x, y, meta = load_cache(data_dir/'features_1or2_unstable.pkl')
    assert x.columns.equals(data.raw.columns) and y.is_stable.eq(False).all()
    keep = ~meta.material_id.isin(data.metadata.material_id)
    x, y, meta = [table.loc[keep].reset_index(drop=True) for table in (x,y,meta)]
    meta, manifest = assign_partitions(data.manifest, meta)
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out/'expanded_manifest.csv', index=False)
    audit(data, x, y, out)
    tr, val, test = (data.indices[p] for p in ('train','validation','test'))
    added = meta.partition.eq('train')
    held = meta.partition.eq('test')
    assert added.any() and held.any()
    combined = pd.concat([data.raw.iloc[tr], x.loc[added]], ignore_index=True)
    prep = clone(data.preprocessor)
    train_x = prep.fit_transform(combined[list(data.names)]).astype('float32')
    val_x = prep.transform(data.raw.iloc[val][list(data.names)]).astype('float32')
    predictions, metrics = [], []
    torch.set_num_threads(1)
    for seed in SEEDS:
        for target in TARGETS:
            stable_y = data.properties[target].to_numpy(dtype=float)
            union_y = np.r_[stable_y[tr], y.loc[added,target].to_numpy()]
            stable_fit = fit_network(data.inputs['train'], stable_y[tr], data.inputs['validation'], stable_y[val], seed, 'cpu')
            union_fit = fit_network(train_x, union_y, val_x, stable_y[val], seed, 'cpu')
            populations = [
                ('stable', data.raw.iloc[test], data.metadata.iloc[test].material_id, stable_y[test]),
                ('unstable', x.loc[held], meta.loc[held,'material_id'], y.loc[held,target].to_numpy()),
            ]
            for cohort, inputs, ids, actual in populations:
                table = pd.DataFrame(dict(material_id=ids.to_numpy(), cohort=cohort, target=target, observed=actual))
                networks = [('stable only',stable_fit,data.preprocessor,data.usable),
                            ('stable + unstable',union_fit,prep,list(data.names))]
                for training, fit, scaler, cols in networks:
                    values = predict(fit, scaler.transform(inputs[cols]).astype('float32')).ravel()
                    table[training] = values
                    metrics.append(dict(target=target,cohort=cohort,training=training,seed=seed,
                                        epoch=fit[3],**errors(actual,values,target)))
                predictions.append(table.assign(seed=seed))
    records = pd.DataFrame(metrics)
    frames = pd.concat(predictions, ignore_index=True)
    records.to_csv(out/'expanded_seed_metrics.csv', index=False)
    records.loc[records.seed==42].to_csv(out/'expanded_comparison.csv', index=False)
    frames.to_csv(out/'expanded_seed_predictions.csv', index=False)
    frames.loc[frames.seed==42].drop(columns='seed').to_csv(out/'expanded_predictions.csv', index=False)
    comparison = records.pivot(index=['target','unit','cohort','seed'], columns='training', values='RMSE')
    changes = (comparison['stable + unstable']-comparison['stable only']).unstack('seed')
    changes.to_csv(out/'expanded_seed_deltas.csv')
    print(changes.round(4).to_string())


if __name__ == '__main__':
    args = arguments(__doc__, 'expanded')
    run(args.data_dir, args.output_dir)
