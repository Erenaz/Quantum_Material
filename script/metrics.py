"""Physical-unit errors and ensemble diagnostics used by the benchmark."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from script.benchmark_data import UNITS as units

def errors(obs, pred, target):
    d = np.ravel(obs)-np.ravel(pred)
    row = dict(RMSE=np.sqrt(np.mean(d*d)), MAE=np.mean(np.abs(d)), n=len(d), unit=units[target])
    if target == 'band_gap':
        for group,mask in [('zero',np.ravel(obs)==0),('positive',np.ravel(obs)>0)]:
            row['n_'+group] = int(mask.sum())
            row['MAE_'+group] = np.mean(abs(d[mask])) if mask.any() else np.nan
    return row

def uncertainty_summary(frame):
    absolute_error = frame.signed_residual.abs()
    rho = spearmanr(frame.ensemble_sd, absolute_error).statistic
    quartile = pd.qcut(frame.ensemble_sd, 4, labels=False, duplicates='drop') + 1
    grouped = frame.assign(abs_error=absolute_error, quartile=quartile).groupby('quartile')
    bins = grouped.agg(n=('observed','size'), mean_sd=('ensemble_sd','mean'),
                       MAE=('abs_error','mean')).reset_index()
    return absolute_error, rho, bins
