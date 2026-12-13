"""运行逐步回归并保存日度因子收益和 Alpha 入选状态。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression


OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUTPUT_DIR.parent
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
FACTOR_EXPOSURE = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
SELECTED_ALPHA = OUTPUT_DIR / 'selected_alpha.parquet'
FACTOR_RETURN_STEPWISE = OUTPUT_DIR / 'factor_return_stepwise.parquet'

keys = ['trade_date', 'ts_code']
style_cols = [f'style{i}' for i in range(1, 9)]
alpha_cols = [f'alpha{i}' for i in range(1, 33)]
factor_cols = style_cols + alpha_cols


def stepwise_ols(sample, fixed_cols, alpha_cols):
    def _unit_ranks(values):
        ranks = rankdata(values, method='average')
        ranks -= ranks.mean()
        norm = np.linalg.norm(ranks)
        return ranks / norm if norm else ranks

    factor_cols = fixed_cols + alpha_cols
    X = sample[factor_cols].to_numpy(dtype=float)
    y = sample['return_open'].to_numpy(dtype=float)
    actual_ranks = _unit_ranks(y)
    fixed = tuple(range(len(fixed_cols)))
    fixed_design = X[:, fixed]
    fixed_model = LinearRegression(fit_intercept=False).fit(fixed_design, y)
    selected = ()
    beta = fixed_model.coef_
    score = actual_ranks @ _unit_ranks(fixed_model.predict(fixed_design))
    while True:
        best = selected
        best_score = score
        best_beta = beta
        for j in range(len(fixed), len(factor_cols)):
            candidate = tuple(sorted(set(selected) ^ {j}))
            design = X[:, fixed + candidate]
            model = LinearRegression(fit_intercept=False).fit(design, y)
            if model.rank_ < fixed_model.rank_ + len(candidate):
                continue
            value = actual_ranks @ _unit_ranks(model.predict(design))
            if value > best_score + 1e-8:
                best, best_score, best_beta = candidate, value, model.coef_
        if best == selected:
            return [factor_cols[j] for j in fixed + selected], beta
        selected, score, beta = best, best_score, best_beta


def estimate_factor_returns(full_data, calendar, *, style_cols, alpha_cols, industry_cols=()):
    """返回以交易日为索引的日度系数和 Alpha 入选表。"""
    fixed_cols = [*style_cols, *industry_cols]
    selection = pd.DataFrame(pd.NA, index=calendar, columns=alpha_cols, dtype='boolean')
    daily = pd.DataFrame(np.nan, index=calendar, columns=fixed_cols + alpha_cols)
    for date, sample in full_data.groupby('trade_date', sort=True):
        names, beta = stepwise_ols(sample, fixed_cols, alpha_cols)
        selected = selection.columns.isin(names)
        selection.loc[date] = selected
        daily.loc[date, names] = beta
        print(f'{pd.Timestamp(date):%Y-%m-%d} {selected.sum()} 个 alpha 因子入选', flush=True)

    return daily, selection


def load_factor_exposure(exposure_cols=factor_cols):
    if any(col.startswith('alpha') for col in exposure_cols):
        parquet_alpha_cols = {col for col in pq.read_schema(FACTOR_EXPOSURE).names if col.startswith('alpha')}
        if parquet_alpha_cols != set(alpha_cols):
            raise ValueError('因子暴露的 Alpha 列与当前编号不一致，请先重新生成 factor_exposure.parquet')
    return pd.read_parquet(FACTOR_EXPOSURE, columns=keys + exposure_cols)


def load_regression_inputs(exposure_cols=factor_cols):
    regression_Y = pd.read_parquet(PANEL, columns=keys + ['return_open'])
    factor_exposure = load_factor_exposure(exposure_cols)

    regression_X = factor_exposure.copy()
    regression_X[exposure_cols] = factor_exposure.groupby('ts_code', sort=False)[exposure_cols].shift(2)

    full_data = (
        regression_Y.merge(regression_X, on=keys, how='left', validate='one_to_one')
        .dropna(subset=exposure_cols + ['return_open'])
        .reset_index(drop=True)
    )

    calendar = pd.DatetimeIndex(factor_exposure['trade_date'].unique(), name='trade_date').sort_values()
    return full_data, calendar, factor_exposure


def load_industry_columns():
    industry_cols = [col for col in pq.read_schema(FACTOR_EXPOSURE).names if col.startswith('industry_')]
    if not industry_cols:
        raise ValueError('因子暴露缺少行业哑变量，请先重新生成 factor_exposure.parquet')
    return industry_cols


def main():
    industry_cols = load_industry_columns()
    full_data, calendar, _ = load_regression_inputs(style_cols + industry_cols + alpha_cols)
    daily, selection = estimate_factor_returns(
        full_data, calendar, style_cols=style_cols, alpha_cols=alpha_cols, industry_cols=industry_cols,
    )
    selection.reset_index().to_parquet(SELECTED_ALPHA, index=False)
    daily.reset_index().to_parquet(FACTOR_RETURN_STEPWISE, index=False)
    print(f'逐步回归的因子收益和 Alpha 入选结果已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
