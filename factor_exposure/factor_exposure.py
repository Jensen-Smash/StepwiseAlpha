from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import alpha_factor, industry_factor, style_factor
else:
    import alpha_factor
    import industry_factor
    import style_factor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
INDEX = PROJECT_ROOT / 'data/processed/index.parquet'
FACTOR_EXPOSURE_OUTPUT = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
FACTOR_EXPOSURE_START = pd.Timestamp('20260101')

keys = ['trade_date', 'ts_code']


def residualize_alpha_exposures(factor_exposure, industry_cols):
    """按交易日剔除 Alpha 的线性风格与行业暴露。"""
    style_cols = [f'style{i}' for i in range(1, 9)]
    alpha_cols = [f'alpha{i}' for i in range(1, 33)]
    residuals = pd.DataFrame(np.nan, index=factor_exposure.index, columns=alpha_cols)
    controls = style_cols + industry_cols

    for _, sample in factor_exposure.groupby('trade_date', sort=False):
        valid = sample.dropna(subset=controls + alpha_cols)
        if len(valid) < 2:
            continue

        alphas = valid[alpha_cols].to_numpy()
        # 全套行业哑变量已包含截距所张成的空间。
        design = valid[controls].to_numpy()
        coefficients, _, rank, _ = np.linalg.lstsq(design, alphas, rcond=None)
        if len(valid) <= rank:
            continue

        residuals.loc[valid.index, alpha_cols] = alphas - design @ coefficients

    return residuals


def calculate_factors(panel, calculators):
    for col, compute_factor in calculators.items():
        result = compute_factor(panel)
        print(f'{col} 计算完成', flush=True)
        yield result


def main():
    panel = pd.read_parquet(PANEL, columns=keys + [
        'total_mv', 'pb', 'ps_ttm', 'open_hfq', 'high_hfq', 'low_hfq', 'close_hfq',
        'vwap_hfq', 'turnover_rate', 'volume', 'amount', 'suspend', 'ST', 'l1_code',
        'return_close', 'open_limit_up', 'open_limit_down'
    ])
    index = pd.read_parquet(INDEX, columns=['trade_date', 'return', 'open', 'close'])

    panel.loc[
        panel['ST'].eq(True),
        [
            'total_mv', 'pb', 'ps_ttm', 'open_hfq', 'high_hfq', 'low_hfq', 'close_hfq',
            'vwap_hfq', 'turnover_rate', 'volume', 'amount',
        ]
        ] = np.nan

    style_calculators = {
        'style1': style_factor.compute_style1,
        'style2': style_factor.compute_style2,
        'style3': style_factor.compute_style3,
        'style4': style_factor.compute_style4,
        'style5': style_factor.compute_style5,
        'style6': partial(style_factor.compute_style6, index=index),
        'style7': style_factor.compute_style7,
        'style8': partial(style_factor.compute_style8, index=index),
    }
    alpha_calculators = {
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
        'alpha15': alpha_factor.compute_alpha15,
        'alpha16': alpha_factor.compute_alpha16,
        'alpha17': alpha_factor.compute_alpha17,
        'alpha18': alpha_factor.compute_alpha18,
        'alpha19': alpha_factor.compute_alpha19,
        'alpha20': alpha_factor.compute_alpha20,
        'alpha21': alpha_factor.compute_alpha21,
        'alpha22': alpha_factor.compute_alpha22,
        'alpha23': alpha_factor.compute_alpha23,
        'alpha24': alpha_factor.compute_alpha24,
        'alpha25': alpha_factor.compute_alpha25,
        'alpha26': alpha_factor.compute_alpha26,
        'alpha27': alpha_factor.compute_alpha27,
        'alpha28': alpha_factor.compute_alpha28,
        'alpha29': alpha_factor.compute_alpha29,
        'alpha30': alpha_factor.compute_alpha30,
        'alpha31': alpha_factor.compute_alpha31,
        'alpha32': alpha_factor.compute_alpha32,
    }
    style_cols = list(style_calculators)
    alpha_cols = list(alpha_calculators)
    factor_exposure_parts = list(calculate_factors(panel, style_calculators))
    industries = industry_factor.compute_industry_factors(panel)
    industry_cols = industries.columns.drop(keys).tolist()
    if not industry_cols:
        raise ValueError('因子面板缺少有效的申万一级行业分类')
    factor_exposure_parts.append(industries)
    print(f'{len(industry_cols)} 个行业因子计算完成', flush=True)
    factor_exposure_parts.extend(calculate_factors(panel, alpha_calculators))
    continuous_cols = style_cols + alpha_cols
    factor_cols = style_cols + industry_cols + alpha_cols

    factor_exposure = panel[keys + ['suspend', 'ST']].copy()
    for part in factor_exposure_parts:
        factor_exposure = factor_exposure.merge(part, on=keys, how='left', validate='one_to_one')

    excluded = factor_exposure['suspend'].eq(True) | factor_exposure['ST'].eq(True)
    factor_exposure.loc[excluded, continuous_cols] = np.nan
    factor_exposure = (
        factor_exposure.loc[factor_exposure['trade_date'] >= FACTOR_EXPOSURE_START, keys + factor_cols]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    trade_dates = factor_exposure['trade_date']
    for col in continuous_cols:
        values = factor_exposure[col].replace([np.inf, -np.inf], np.nan)
        daily = values.groupby(trade_dates, sort=False)
        # 开盘涨跌停净频率有界且稀疏，分位数缩尾会抹去有效事件。
        if col != 'alpha32':
            lower = daily.transform('quantile', q=0.05)
            upper = daily.transform('quantile', q=0.95)
            values = values.clip(lower=lower, upper=upper)
            daily = values.groupby(trade_dates, sort=False)

        mean = daily.transform('mean')
        std = daily.transform('std')
        factor_exposure[col] = (values - mean) / std.where(std > 0, np.nan)

    alpha_residuals = residualize_alpha_exposures(factor_exposure, industry_cols)
    factor_exposure[alpha_residuals.columns] = alpha_residuals

    factor_exposure.to_parquet(FACTOR_EXPOSURE_OUTPUT, index=False)
    print(f'因子暴露文件已保存至 {FACTOR_EXPOSURE_OUTPUT}', flush=True)


if __name__ == "__main__":
    main()
