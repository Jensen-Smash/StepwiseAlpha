"""估计每日截面因子收益，并记录 Alpha 入选状态。"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression


def stepwise_ols(sample, style_cols, alpha_cols):
    def _unit_ranks(values):
        ranks = rankdata(values, method='average')
        ranks -= ranks.mean()
        norm = np.linalg.norm(ranks)
        return ranks / norm if norm else ranks

    factor_cols = style_cols + alpha_cols
    X = sample[factor_cols].to_numpy(dtype=float)
    y = sample['return_open'].to_numpy(dtype=float)
    actual_ranks = _unit_ranks(y)
    fixed = tuple(range(len(style_cols)))
    style_design = X[:, fixed]
    style_model = LinearRegression(fit_intercept=False).fit(style_design, y)
    selected = ()
    beta = style_model.coef_
    score = actual_ranks @ _unit_ranks(style_model.predict(style_design))
    while True:
        best = selected
        best_score = score
        best_beta = beta
        for j in range(len(fixed), len(factor_cols)):
            candidate = tuple(sorted(set(selected) ^ {j}))
            design = X[:, fixed + candidate]
            model = LinearRegression(fit_intercept=False).fit(design, y)
            if model.rank_ < style_model.rank_ + len(candidate):
                continue
            value = actual_ranks @ _unit_ranks(model.predict(design))
            if value > best_score + 1e-8:
                best, best_score, best_beta = candidate, value, model.coef_
        if best == selected:
            return [factor_cols[j] for j in fixed + selected], beta
        selected, score, beta = best, best_score, best_beta


def estimate_factor_returns(full_data, calendar, *, style_cols, alpha_cols):
    """返回以交易日为索引的日度系数和 Alpha 入选表。"""
    selection = pd.DataFrame(pd.NA, index=calendar, columns=alpha_cols, dtype='boolean')
    daily = pd.DataFrame(np.nan, index=calendar, columns=style_cols + alpha_cols)
    for date, sample in full_data.groupby('trade_date', sort=True):
        names, beta = stepwise_ols(sample, style_cols, alpha_cols)
        selected = selection.columns.isin(names)
        selection.loc[date] = selected
        daily.loc[date, names] = beta
        print(f'{pd.Timestamp(date):%Y-%m-%d} {selected.sum()} 个 alpha 因子入选', flush=True)

    return daily, selection
