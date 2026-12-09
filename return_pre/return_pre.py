"""运行逐步回归、因子收益预测和个股收益预测。"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from .factor_return import estimate_factor_returns
    from .factor_return_pre import forecast_factor_returns
    from .stock_return_pre import forecast_stock_returns
else:
    from factor_return import estimate_factor_returns
    from factor_return_pre import forecast_factor_returns
    from stock_return_pre import forecast_stock_returns

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
FACTOR_EXPOSURE = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
OUTPUT_DIR = Path(__file__).resolve().parent

SELECTED_ALPHA = OUTPUT_DIR / 'selected_alpha.parquet'
FACTOR_RETURN_STEPWISE = OUTPUT_DIR / 'factor_return_stepwise.parquet'
FACTOR_RETURN_PRE_STEPWISE = OUTPUT_DIR / 'factor_return_pre_stepwise.parquet'
RETURN_OPEN_PRE_STEPWISE = OUTPUT_DIR / 'return_open_pre_stepwise.parquet'

# 逐步回归和全风格消融共用系数平滑参数。
RETURN_PRE_WD = 20
HALF_LIFE = 10

keys = ['trade_date', 'ts_code']
style_cols = [f'style{i}' for i in range(1, 9)]
alpha_cols = [f'alpha{i}' for i in range(1, 23)]
stepwise_factor_cols = style_cols + alpha_cols
factor_cols = stepwise_factor_cols


def return_stepwise(full_data, calendar, factor_exposure, *, keys, window):
    daily, alpha_selection = estimate_factor_returns(
        full_data, calendar, style_cols=style_cols, alpha_cols=alpha_cols,
    )
    factor_forecast = forecast_factor_returns(daily, alpha_selection, window=window, half_life=HALF_LIFE)
    predictions = forecast_stock_returns(factor_exposure, factor_forecast, keys=keys)

    return {'factor_selected': alpha_selection.reset_index(), 'factor_return': daily.reset_index(),
            'factor_return_pre': factor_forecast.reset_index(), 'return_open_pre': predictions}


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
    result_stepwise['factor_selected'].to_parquet(SELECTED_ALPHA, index=False)
    result_stepwise['factor_return'].to_parquet(FACTOR_RETURN_STEPWISE, index=False)
    result_stepwise['factor_return_pre'].to_parquet(FACTOR_RETURN_PRE_STEPWISE, index=False)
    result_stepwise['return_open_pre'].to_parquet(RETURN_OPEN_PRE_STEPWISE, index=False)
    print(f'双向逐步策略结果文件已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == "__main__":
    main()
