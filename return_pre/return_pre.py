"""用全因子与双向逐步截面回归生成个股收益预测。"""
from pathlib import Path
import pandas as pd
if __package__:
    from .return_pre_all import return_all
    from .return_pre_stepwise import return_stepwise
else:
    from return_pre_all import return_all
    from return_pre_stepwise import return_stepwise

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
FACTOR_EXPOSURE = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
ALL_FACTOR_DIR = PROJECT_ROOT / 'return_pre/all_factor'
STEPWISE_FACTOR_DIR = PROJECT_ROOT / 'return_pre/stepwise_factor'
FACTOR_RETURN_ALL = ALL_FACTOR_DIR / 'factor_return_all.parquet'
FACTOR_RETURN_PRE_ALL = ALL_FACTOR_DIR / 'factor_return_pre_all.parquet'
RETURN_OPEN_PRE_ALL = ALL_FACTOR_DIR / 'return_open_pre_all.parquet'

FACTOR_STEPWISE = STEPWISE_FACTOR_DIR / 'factor_stepwise.parquet'
FACTOR_RETURN_STEPWISE = STEPWISE_FACTOR_DIR / 'factor_return_stepwise.parquet'
FACTOR_RETURN_PRE_STEPWISE = STEPWISE_FACTOR_DIR / 'factor_return_pre_stepwise.parquet'
RETURN_OPEN_PRE_STEPWISE = STEPWISE_FACTOR_DIR / 'return_open_pre_stepwise.parquet'

RETURN_PRE_WD = 20

keys = ['trade_date', 'ts_code']
factor_cols = [f'factor{i}' for i in range(1, 33)]


def main():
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

    ALL_FACTOR_DIR.mkdir(exist_ok=True)
    STEPWISE_FACTOR_DIR.mkdir(exist_ok=True)

    result_all = return_all(
        full_data, calendar, factor_exposure, factor_cols=factor_cols, keys=keys, window=RETURN_PRE_WD
    )
    result_all['factor_return'].to_parquet(FACTOR_RETURN_ALL, index=False)
    result_all['factor_return_pre'].to_parquet(FACTOR_RETURN_PRE_ALL, index=False)
    result_all['return_open_pre'].to_parquet(RETURN_OPEN_PRE_ALL, index=False)
    print(f'全因子策略结果文件已保存至 {ALL_FACTOR_DIR}', flush=True)

    result_stepwise = return_stepwise(
        full_data, calendar, factor_exposure, factor_cols=factor_cols, keys=keys, window=RETURN_PRE_WD
    )
    result_stepwise['factor_selected'].to_parquet(FACTOR_STEPWISE, index=False)
    result_stepwise['factor_return'].to_parquet(FACTOR_RETURN_STEPWISE, index=False)
    result_stepwise['factor_return_pre'].to_parquet(FACTOR_RETURN_PRE_STEPWISE, index=False)
    result_stepwise['return_open_pre'].to_parquet(RETURN_OPEN_PRE_STEPWISE, index=False)
    print(f'双向逐步策略结果文件已保存至 {STEPWISE_FACTOR_DIR}', flush=True)


if __name__ == "__main__":
    main()
