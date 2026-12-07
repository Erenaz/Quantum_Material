"""Training-only preprocessing and formula-grouped partitions shared by the CLIs."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['band_gap', 'formation_energy_per_atom']
UNITS = dict(zip(TARGETS, ['eV', 'eV/atom']))
SEEDS = [42, 43, 44]
ENSEMBLE_SEEDS = [42, 43, 44, 45, 46]


class MaterialID(str):
    pass


class CourseUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('emmet.core.mpid', 'MPID'):
            return MaterialID
        return super().find_class(module, name)


def load_cache(path):
    """Read a trusted course-format cache."""
    with Path(path).open('rb') as stream:
        data = CourseUnpickler(stream).load()
    meta = pd.DataFrame({'material_id': list(map(str, data['material_id'])), 'formula': data['formula_pretty']})
    assert meta.material_id.is_unique and meta.formula.notna().all()
    assert len(meta) == len(data['X']) == len(data['y'])
    assert np.isfinite(data['y'][TARGETS]).all().all()
    return data['X'], data['y'], meta


@dataclass
class StableData:
    raw: pd.DataFrame
    properties: pd.DataFrame
    metadata: pd.DataFrame
    indices: dict
    inputs: dict
    names: np.ndarray
    usable: pd.Index
    preprocessor: Pipeline
    manifest: pd.DataFrame


def prepare_stable(data_dir):
    x, y, meta = load_cache(data_dir / 'features_1or2_stable.pkl')
    assert y.is_stable.eq(True).all()
    groups = meta.formula.astype(str).to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42)
    dev, test = next(outer.split(x, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=.15/.85, random_state=43)
    train, val = next(inner.split(dev, groups=groups[dev]))
    ix = {'train': dev[train], 'validation': dev[val], 'test': test}
    manifest = meta.copy()
    for part, rows in ix.items():
        manifest.loc[manifest.index[rows], 'partition'] = part
    assert manifest.partition.notna().all() and manifest.groupby('formula').partition.nunique().max() == 1
    training = x.iloc[ix['train']]
    usable = training.columns[training.notna().any()]
    prep = Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('nonconstant', VarianceThreshold(0.0)), ('scaler', StandardScaler())])
    inputs = {'train': prep.fit_transform(training[usable]).astype(np.float32)}
    for part in ['validation', 'test']:
        inputs[part] = prep.transform(x.iloc[ix[part]][usable]).astype(np.float32)
    names = np.asarray(usable)[prep.named_steps['nonconstant'].get_support()]
    return StableData(x, y, meta, ix, inputs, names, usable, prep, manifest)


def arguments(description, experiment):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs' / experiment)
    return parser.parse_args()
