import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression

STEPWISE_HALF_LIFE = 10


def stepwise_ols(sample, factor_cols):
    def _unit_ranks(values):
        ranks = rankdata(values, method='average')
        ranks -= ranks.mean()
        norm = np.linalg.norm(ranks)
        return ranks / norm if norm else ranks

    X = sample[factor_cols].to_numpy(dtype=float)
    y = sample['return_open'].to_numpy(dtype=float)
    actual_ranks = _unit_ranks(y)
    selected = ()
    score = -np.inf
    while True:
        best = selected
        best_score = score
        for j in range(len(factor_cols)):
            candidate = tuple(sorted(set(selected) ^ {j}))
            if not candidate:
                continue
            design = X[:, candidate]
            model = LinearRegression(fit_intercept=False).fit(design, y)
            if model.rank_ < len(candidate):
                continue
            value = actual_ranks @ _unit_ranks(model.predict(design))
            if value > best_score + 1e-8:
                best, best_score, best_beta = candidate, value, model.coef_
        if not best:
            raise ValueError(f"{sample.trade_date.iloc[0]} 没有有效的单因子模型")
        if best == selected:
            return [factor_cols[j] for j in selected], beta
        selected, score, beta = best, best_score, best_beta


def return_stepwise(full_data, calendar, factor_exposure, *, factor_cols, keys, window):
    selection = pd.DataFrame(pd.NA, index=calendar, columns=factor_cols, dtype='boolean')
    daily = pd.DataFrame(np.nan, index=calendar, columns=factor_cols)
    for date, sample in full_data.groupby('trade_date', sort=True):
        names, beta = stepwise_ols(sample, factor_cols)
        selection.loc[date] = False
        selection.loc[date, names] = True
        daily.loc[date, names] = beta
        print(f'{pd.Timestamp(date):%Y-%m-%d} 双向逐步策略回归计算完成', flush=True)

    ages = np.arange(window - 1, -1, -1)
    time_weights = np.exp2(-ages / STEPWISE_HALF_LIFE)
    time_weights /= time_weights.sum()
    coefficients = daily.mask(selection.eq(False).fillna(False), 0)
    average = coefficients.rolling(window).apply(time_weights.dot, raw=True)
    predictions = factor_exposure[keys].copy()
    predictions['return_open_pre'] = np.nan
    for date, rows in factor_exposure.groupby('trade_date', sort=False).groups.items():
        weights = average.loc[date]
        if weights.isna().any():
            continue
        active = weights.index[weights.ne(0)]
        predictions.loc[rows, 'return_open_pre'] = factor_exposure.loc[rows, active].to_numpy() @ weights[active].to_numpy()

    selection['n_factors'] = selection.sum(axis=1, min_count=1).astype('Int64')
    return {'factor_selected': selection.reset_index(), 'factor_return': daily.reset_index(),
            'factor_return_pre': average.reset_index(), 'return_open_pre': predictions}
