import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def return_all(full_data, calendar, factor_exposure, *, factor_cols, keys, window):
    model = LinearRegression(fit_intercept=False)
    coefficients = {}
    for date, group in full_data.groupby('trade_date', sort=False):
        model.fit(group[factor_cols], group['return_open'])
        coefficients[date] = model.coef_
        print(f'{pd.Timestamp(date):%Y-%m-%d} 全因子策略回归计算完成', flush=True)
    factor_return = pd.DataFrame.from_dict(coefficients, orient='index', columns=factor_cols)
    factor_return.index = pd.DatetimeIndex(factor_return.index, name='trade_date')

    factor_return_pre = (
        factor_return
        .reindex(calendar)
        .rolling(window)
        .mean()
        .reset_index()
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
