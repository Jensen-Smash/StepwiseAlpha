"""将日度因子收益平滑为各信号日可用的预测系数。"""

import numpy as np


def smooth_coefficients(coefficients, window, half_life):
    ages = np.arange(window - 1, -1, -1)
    time_weights = np.exp2(-ages / half_life)
    time_weights /= time_weights.sum()
    return coefficients.rolling(window).apply(time_weights.dot, raw=True)


def forecast_factor_returns(daily, alpha_selection, *, window, half_life):
    coefficients = daily.copy()
    alpha_cols = alpha_selection.columns
    coefficients[alpha_cols] = daily[alpha_cols].mask(alpha_selection.eq(False).fillna(False), 0)
    return smooth_coefficients(coefficients, window, half_life)
