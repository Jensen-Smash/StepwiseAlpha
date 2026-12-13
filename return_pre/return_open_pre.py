"""用信号日的预测系数和股票暴露计算开盘到开盘收益预测。"""

import numpy as np


def forecast_stock_returns(factor_exposure, factor_forecast, *, keys):
    predictions = factor_exposure[keys].copy()
    predictions['return_open_pre'] = np.nan
    for date, rows in factor_exposure.groupby('trade_date', sort=False).groups.items():
        weights = factor_forecast.loc[date]
        if weights.isna().any():
            continue
        active = weights.index[weights.ne(0)]
        predictions.loc[rows, 'return_open_pre'] = factor_exposure.loc[rows, active].to_numpy() @ weights[active].to_numpy()

    return predictions
