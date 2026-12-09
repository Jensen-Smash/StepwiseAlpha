"""读取逐步回归结果，预测因子收益和个股开盘到开盘收益。"""
from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parent))

from stepwise_factor_return.stepwise_factor_return import (
    FACTOR_RETURN_STEPWISE,
    SELECTED_ALPHA,
    alpha_cols,
    factor_cols,
    keys,
    load_factor_exposure,
)

if __package__:
    from .factor_return_pre import forecast_factor_returns
    from .return_open_pre import forecast_stock_returns
else:
    from factor_return_pre import forecast_factor_returns
    from return_open_pre import forecast_stock_returns

FACTOR_RETURN_PRE_STEPWISE = OUTPUT_DIR / 'factor_return_pre_stepwise.parquet'
RETURN_OPEN_PRE_STEPWISE = OUTPUT_DIR / 'return_open_pre_stepwise.parquet'

# 逐步回归和全风格消融共用系数平滑参数。
RETURN_PRE_WD = 20
HALF_LIFE = 10

def load_factor_returns():
    daily = pd.read_parquet(FACTOR_RETURN_STEPWISE).set_index('trade_date').sort_index()
    selection = pd.read_parquet(SELECTED_ALPHA).set_index('trade_date').sort_index()
    if not daily.index.is_unique or not daily.index.equals(selection.index):
        raise ValueError('日度因子收益与 Alpha 入选结果的交易日必须唯一且一致')
    if set(daily.columns) != set(factor_cols) or set(selection.columns) != set(alpha_cols):
        raise ValueError('逐步回归结果的因子列与当前编号不一致，请重新运行 stepwise_factor_return.py')
    return daily[factor_cols], selection[alpha_cols]


def main():
    daily, selection = load_factor_returns()
    factor_exposure = load_factor_exposure()
    calendar = pd.DatetimeIndex(factor_exposure['trade_date'].unique(), name='trade_date').sort_values()
    if not daily.index.equals(calendar):
        raise ValueError('逐步回归结果与因子暴露的交易日不一致，请重新运行 stepwise_factor_return.py')

    factor_forecast = forecast_factor_returns(daily, selection, window=RETURN_PRE_WD, half_life=HALF_LIFE)
    predictions = forecast_stock_returns(factor_exposure, factor_forecast, keys=keys)
    factor_forecast.reset_index().to_parquet(FACTOR_RETURN_PRE_STEPWISE, index=False)
    predictions.to_parquet(RETURN_OPEN_PRE_STEPWISE, index=False)
    print(f'因子收益和个股收益预测已保存至 {OUTPUT_DIR}', flush=True)


if __name__ == "__main__":
    main()
