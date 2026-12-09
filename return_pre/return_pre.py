"""固定纳入风格因子，并用双向逐步回归筛选 Alpha 因子。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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
style_cols = [f'style{i}' for i in range(1, 8)]
alpha_cols = [f'alpha{i}' for i in range(1, 23)]
stepwise_factor_cols = style_cols + alpha_cols
# 全部因子暴露包括用于容量监控的 style8。
factor_cols = style_cols + ['style8'] + alpha_cols


def stepwise_ols(sample):
    def _unit_ranks(values):
        ranks = rankdata(values, method='average')
        ranks -= ranks.mean()
        norm = np.linalg.norm(ranks)
        return ranks / norm if norm else ranks

    X = sample[stepwise_factor_cols].to_numpy(dtype=float)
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
        for j in range(len(fixed), len(stepwise_factor_cols)):
            candidate = tuple(sorted(set(selected) ^ {j}))
            design = X[:, fixed + candidate]
            model = LinearRegression(fit_intercept=False).fit(design, y)
            if model.rank_ < style_model.rank_ + len(candidate):
                continue
            value = actual_ranks @ _unit_ranks(model.predict(design))
            if value > best_score + 1e-8:
                best, best_score, best_beta = candidate, value, model.coef_
        if best == selected:
            return [stepwise_factor_cols[j] for j in fixed + selected], beta
        selected, score, beta = best, best_score, best_beta


def return_stepwise(full_data, calendar, factor_exposure, *, keys, window):
    selection = pd.DataFrame(pd.NA, index=calendar, columns=stepwise_factor_cols, dtype='boolean')
    daily = pd.DataFrame(np.nan, index=calendar, columns=stepwise_factor_cols)
    for date, sample in full_data.groupby('trade_date', sort=True):
        names, beta = stepwise_ols(sample)
        selection.loc[date] = False
        selection.loc[date, names] = True
        daily.loc[date, names] = beta
        n_selected_alphas = int(selection.loc[date, alpha_cols].sum())
        print(f'{pd.Timestamp(date):%Y-%m-%d} {n_selected_alphas} 个 alpha 因子入选', flush=True)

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

    return {'factor_selected': selection[alpha_cols].reset_index(), 'factor_return': daily.reset_index(),
            'factor_return_pre': average.reset_index(), 'return_open_pre': predictions}


def load_regression_inputs(exposure_cols=factor_cols):
    if any(col.startswith('alpha') for col in exposure_cols):
        parquet_alpha_cols = {col for col in pq.read_schema(FACTOR_EXPOSURE).names if col.startswith('alpha')}
        if parquet_alpha_cols != set(alpha_cols):
            raise ValueError('因子暴露的 Alpha 列与当前编号不一致，请先重新生成 factor_exposure.parquet')

    regression_Y = pd.read_parquet(PANEL, columns=keys + ['return_open'])
    factor_exposure = pd.read_parquet(FACTOR_EXPOSURE, columns=keys + exposure_cols)

    regression_X = factor_exposure.copy()
    regression_X[exposure_cols] = factor_exposure.groupby('ts_code', sort=False)[exposure_cols].shift(2)

    full_data = (
        regression_Y.merge(regression_X, on=keys, how='left', validate='one_to_one')
        .dropna(subset=exposure_cols + ['return_open'])
        .reset_index(drop=True)
    )

    calendar = pd.DatetimeIndex(factor_exposure['trade_date'].unique(), name='trade_date').sort_values()
    return full_data, calendar, factor_exposure


def main():
    full_data, calendar, factor_exposure = load_regression_inputs(stepwise_factor_cols)
    result_stepwise = return_stepwise(
        full_data, calendar, factor_exposure, keys=keys, window=RETURN_PRE_WD
    )
    result_stepwise['factor_selected'].to_parquet(FACTOR_STEPWISE, index=False)
    result_stepwise['factor_return'].to_parquet(FACTOR_RETURN_STEPWISE, index=False)
    result_stepwise['factor_return_pre'].to_parquet(FACTOR_RETURN_PRE_STEPWISE, index=False)
    result_stepwise['return_open_pre'].to_parquet(RETURN_OPEN_PRE_STEPWISE, index=False)
    print(f'双向逐步策略结果文件已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == "__main__":
    main()
