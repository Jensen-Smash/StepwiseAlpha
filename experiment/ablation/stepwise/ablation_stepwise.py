"""对全部风格因子做截面回归，沿用逐步回归的系数平滑。"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[2]))

from return_pre.return_pre import RETURN_PRE_WD, STEPWISE_HALF_LIFE, keys, load_regression_inputs, style_cols


def return_all(full_data, calendar, factor_exposure, *, factor_cols, keys, window, half_life):
    model = LinearRegression(fit_intercept=False)
    coefficients = {}
    for date, group in full_data.groupby('trade_date', sort=False):
        model.fit(group[factor_cols], group['return_open'])
        coefficients[date] = model.coef_
        print(f'{pd.Timestamp(date):%Y-%m-%d} 全风格因子回归计算完成', flush=True)
    factor_return = pd.DataFrame.from_dict(coefficients, orient='index', columns=factor_cols)
    factor_return.index = pd.DatetimeIndex(factor_return.index, name='trade_date')

    ages = np.arange(window - 1, -1, -1)
    weights = np.exp2(-ages / half_life)
    weights /= weights.sum()
    factor_return_pre = (
        factor_return.reindex(calendar).rolling(window).apply(weights.dot, raw=True).reset_index()
    )

    return_open_pre = factor_exposure[keys + factor_cols]
    return_open_pre = return_open_pre.merge(
        factor_return_pre, on='trade_date', how='left', suffixes=('_exposure', '_return_pre')
    )
    predicted_return = np.zeros(len(return_open_pre))
    for col in factor_cols:
        predicted_return += (
            return_open_pre[f'{col}_exposure'].to_numpy() * return_open_pre[f'{col}_return_pre'].to_numpy()
        )
    return_open_pre['return_open_pre'] = predicted_return

    return {
        'factor_return': factor_return.reset_index(),
        'factor_return_pre': factor_return_pre,
        'return_open_pre': return_open_pre[keys + ['return_open_pre']],
    }


def main():
    all_style_cols = [*style_cols, 'style8']
    full_data, calendar, factor_exposure = load_regression_inputs(all_style_cols)
    results = return_all(
        full_data, calendar, factor_exposure,
        factor_cols=all_style_cols, keys=keys, window=RETURN_PRE_WD, half_life=STEPWISE_HALF_LIFE,
    )
    for name, table in results.items():
        table.to_parquet(OUTPUT_DIR / f'ablation_stepwise_{name}.parquet', index=False)
    print(f'全风格因子指数加权预测结果已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
