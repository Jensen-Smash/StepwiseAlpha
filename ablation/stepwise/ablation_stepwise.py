"""固定纳入全部因子，预测开盘收益并运行逐步筛选消融回测。"""

from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[1]))

from backtest.backtest import load_market_data, run_optimized_backtest
from return_pre.factor_return_pre import smooth_coefficients
from return_pre.return_open_pre import forecast_stock_returns
from return_pre.return_pre import (
    ALPHA_HALF_LIFE,
    ALPHA_WINDOW,
    INDUSTRY_HALF_LIFE,
    INDUSTRY_WINDOW,
    STYLE_HALF_LIFE,
    STYLE_WINDOW,
)
from stepwise_factor_return.stepwise_factor_return import (
    alpha_cols,
    keys,
    load_industry_columns,
    load_regression_inputs,
    style_cols,
)


def forecast_all_factor_returns(full_data, calendar, factor_exposure, *, industry_cols):
    factor_cols = style_cols + industry_cols + alpha_cols
    model = LinearRegression(fit_intercept=False)
    coefficients = {}
    for date, group in full_data.groupby('trade_date', sort=False):
        model.fit(group[factor_cols], group['return_open'])
        coefficients[date] = model.coef_
        print(f'{pd.Timestamp(date):%Y-%m-%d} 全因子回归计算完成', flush=True)

    factor_return = pd.DataFrame.from_dict(coefficients, orient='index', columns=factor_cols)
    factor_return.index = pd.DatetimeIndex(factor_return.index, name='trade_date')
    factor_return = factor_return.reindex(calendar)
    factor_forecast = pd.concat([
        smooth_coefficients(factor_return[style_cols], STYLE_WINDOW, STYLE_HALF_LIFE),
        smooth_coefficients(factor_return[industry_cols], INDUSTRY_WINDOW, INDUSTRY_HALF_LIFE),
        smooth_coefficients(factor_return[alpha_cols], ALPHA_WINDOW, ALPHA_HALF_LIFE),
    ], axis=1)
    return forecast_stock_returns(factor_exposure, factor_forecast, keys=keys)


def main():
    industry_cols = load_industry_columns()
    full_data, calendar, factor_exposure = load_regression_inputs(style_cols + industry_cols + alpha_cols)
    forecasts = forecast_all_factor_returns(full_data, calendar, factor_exposure, industry_cols=industry_cols)
    results = run_optimized_backtest(forecasts, load_market_data())
    for name, table in results.items():
        table.to_parquet(OUTPUT_DIR / f'ablation_stepwise_{name}.parquet', index=False)
    print(f'全因子回测结果已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
