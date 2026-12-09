"""用双向逐步截面回归生成个股收益预测。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
FACTOR_EXPOSURE = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
OUTPUT_DIR = Path(__file__).resolve().parent

FACTOR_STEPWISE = OUTPUT_DIR / 'factor_stepwise.parquet'
FACTOR_RETURN_STEPWISE = OUTPUT_DIR / 'factor_return_stepwise.parquet'
FACTOR_RETURN_PRE_STEPWISE = OUTPUT_DIR / 'factor_return_pre_stepwise.parquet'
RETURN_OPEN_PRE_STEPWISE = OUTPUT_DIR / 'return_open_pre_stepwise.parquet'

RETURN_PRE_WD = 20
STEPWISE_HALF_LIFE = 10

keys = ['trade_date', 'ts_code']
factor_cols = [f'factor{i}' for i in range(1, 33)]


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


def load_regression_inputs():
    regression_Y = pd.read_parquet(PANEL, columns=keys + ['return_open'])
    factor_exposure = pd.read_parquet(FACTOR_EXPOSURE)

    regression_X = factor_exposure.copy()
    regression_X[factor_cols] = factor_exposure.groupby('ts_code', sort=False)[factor_cols].shift(2)

    full_data = (
        regression_Y.merge(regression_X, on=keys, how='left', validate='one_to_one')
        .dropna(subset=factor_cols + ['return_open'])
        .reset_index(drop=True)
    )

    calendar = pd.DatetimeIndex(factor_exposure['trade_date'].unique(), name='trade_date').sort_values()
    return full_data, calendar, factor_exposure


def main():
    full_data, calendar, factor_exposure = load_regression_inputs()
    result_stepwise = return_stepwise(
        full_data, calendar, factor_exposure, factor_cols=factor_cols, keys=keys, window=RETURN_PRE_WD
    )
    result_stepwise['factor_selected'].to_parquet(FACTOR_STEPWISE, index=False)
    result_stepwise['factor_return'].to_parquet(FACTOR_RETURN_STEPWISE, index=False)
    result_stepwise['factor_return_pre'].to_parquet(FACTOR_RETURN_PRE_STEPWISE, index=False)
    result_stepwise['return_open_pre'].to_parquet(RETURN_OPEN_PRE_STEPWISE, index=False)
    print(f'双向逐步策略结果文件已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == "__main__":
    main()
