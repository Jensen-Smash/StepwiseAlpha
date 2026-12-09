from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import alpha_factor, style_factor
else:
    import alpha_factor
    import style_factor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
INDEX = PROJECT_ROOT / 'data/processed/index.parquet'
FACTOR_EXPOSURE_OUTPUT = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
FACTOR_EXPOSURE_START = pd.Timestamp('20260101')

keys = ['trade_date', 'ts_code']


def residualize_alpha_exposures(factor_exposure):
    """按交易日剔除 Alpha 的线性风格暴露。"""
    style_cols = [f'style{i}' for i in range(1, 8)]
    alpha_cols = [f'alpha{i}' for i in range(1, 24)]
    residuals = pd.DataFrame(np.nan, index=factor_exposure.index, columns=alpha_cols)

    for _, sample in factor_exposure.groupby('trade_date', sort=False):
        valid = sample.dropna(subset=style_cols + alpha_cols)
        if len(valid) < 2:
            continue

        styles = valid[style_cols].to_numpy()
        alphas = valid[alpha_cols].to_numpy()
        design = np.column_stack([np.ones(len(valid)), styles])
        coefficients, _, rank, _ = np.linalg.lstsq(design, alphas, rcond=None)
        if len(valid) <= rank:
            continue

        residuals.loc[valid.index, alpha_cols] = alphas - design @ coefficients

    return residuals


def main():
    panel = pd.read_parquet(PANEL, columns=keys + [
        'total_mv', 'pb', 'ps_ttm', 'open_hfq', 'high_hfq', 'low_hfq', 'close_hfq',
        'vwap_hfq', 'turnover_rate', 'volume', 'amount', 'suspend', 'ST', 'l1_code',
        'return_close'
    ])
    index = pd.read_parquet(INDEX, columns=['trade_date', 'return', 'open', 'close'])

    panel.loc[
        panel['ST'].eq(True),
        [
            'total_mv', 'pb', 'ps_ttm', 'open_hfq', 'high_hfq', 'low_hfq', 'close_hfq',
            'vwap_hfq', 'turnover_rate', 'volume', 'amount',
        ]
        ] = np.nan

    factor_calculators = {
        'style1': style_factor.compute_style1,
        'style2': style_factor.compute_style2,
        'style3': style_factor.compute_style3,
        'style4': style_factor.compute_style4,
        'style5': style_factor.compute_style5,
        'style6': partial(style_factor.compute_style6, index=index),
        'style7': style_factor.compute_style7,
        'style8': style_factor.compute_style8,
        'alpha1': alpha_factor.compute_alpha1,
        'alpha2': alpha_factor.compute_alpha2,
        'alpha3': alpha_factor.compute_alpha3,
        'alpha4': alpha_factor.compute_alpha4,
        'alpha5': alpha_factor.compute_alpha5,
        'alpha6': alpha_factor.compute_alpha6,
        'alpha7': alpha_factor.compute_alpha7,
        'alpha8': alpha_factor.compute_alpha8,
        'alpha9': alpha_factor.compute_alpha9,
        'alpha10': alpha_factor.compute_alpha10,
        'alpha11': alpha_factor.compute_alpha11,
        'alpha12': alpha_factor.compute_alpha12,
        'alpha13': alpha_factor.compute_alpha13,
        'alpha14': alpha_factor.compute_alpha14,
        'alpha15': partial(alpha_factor.compute_alpha15, index=index),
        'alpha16': alpha_factor.compute_alpha16,
        'alpha17': alpha_factor.compute_alpha17,
        'alpha18': alpha_factor.compute_alpha18,
        'alpha19': alpha_factor.compute_alpha19,
        'alpha20': alpha_factor.compute_alpha20,
        'alpha21': alpha_factor.compute_alpha21,
        'alpha22': alpha_factor.compute_alpha22,
        'alpha23': alpha_factor.compute_alpha23,
    }
    factor_cols = list(factor_calculators)
    factor_exposure_parts = []
    for col, compute_factor in factor_calculators.items():
        factor_exposure_parts.append(compute_factor(panel))
        print(f'{col} 计算完成', flush=True)

    factor_exposure = panel[keys + ['suspend', 'ST']].copy()
    for part in factor_exposure_parts:
        factor_exposure = factor_exposure.merge(part, on=keys, how='left', validate='one_to_one')

    excluded = factor_exposure['suspend'].eq(True) | factor_exposure['ST'].eq(True)
    factor_exposure.loc[excluded, factor_cols] = np.nan
    factor_exposure = (
        factor_exposure.loc[factor_exposure['trade_date'] >= FACTOR_EXPOSURE_START, keys + factor_cols]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    trade_dates = factor_exposure['trade_date']
    for col in factor_cols:
        values = factor_exposure[col].replace([np.inf, -np.inf], np.nan)
        daily = values.groupby(trade_dates, sort=False)
        lower = daily.transform('quantile', q=0.05)
        upper = daily.transform('quantile', q=0.95)
        values = values.clip(lower=lower, upper=upper)

        daily = values.groupby(trade_dates, sort=False)
        mean = daily.transform('mean')
        std = daily.transform('std')
        factor_exposure[col] = (values - mean) / std.where(std > 0, np.nan)

    alpha_residuals = residualize_alpha_exposures(factor_exposure)
    factor_exposure[alpha_residuals.columns] = alpha_residuals

    factor_exposure.to_parquet(FACTOR_EXPOSURE_OUTPUT, index=False)
    print(f'因子暴露文件已保存至 {FACTOR_EXPOSURE_OUTPUT}', flush=True)


if __name__ == "__main__":
    main()
