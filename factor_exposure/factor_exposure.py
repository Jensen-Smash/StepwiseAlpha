from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
INDEX = PROJECT_ROOT / 'data/processed/index.parquet'
FACTOR_EXPOSURE_OUTPUT = PROJECT_ROOT / 'factor_exposure/factor_exposure.parquet'
FACTOR_EXPOSURE_START = pd.Timestamp('20260101')

keys = ['trade_date', 'ts_code']


def rolling_corr(x, y, window):
    x_window = x.rolling(window)
    y_window = y.rolling(window)
    corr = x_window.corr(y)
    constant = (x_window.max() == x_window.min()) | (y_window.max() == y_window.min())
    corr.loc[constant] = np.nan
    return corr.replace([np.inf, -np.inf], np.nan).clip(-1, 1)


def compute_factor1(panel):
    """规模。"""
    factor1 = panel[['trade_date','ts_code',"total_mv"]].copy()
    factor1['factor1'] = np.log(factor1["total_mv"])

    factor1 = factor1[['trade_date','ts_code','factor1']]
    return factor1


def compute_factor2(panel):
    """价值。"""
    factor2 = panel[['trade_date', 'ts_code', 'pb']].copy()
    factor2['factor2'] = np.log1p(1.0 / factor2['pb'])

    factor2 = factor2[['trade_date', 'ts_code', 'factor2']]
    return factor2


def compute_factor3(panel):
    """销售收益率。"""
    factor3 = panel[['trade_date', 'ts_code', 'ps_ttm']].copy()
    factor3['factor3'] = np.log1p(1.0 / factor3['ps_ttm'].where(factor3['ps_ttm'] > 0))

    factor3 = factor3[['trade_date', 'ts_code', 'factor3']]
    return factor3


def compute_factor4(panel):
    """动量。"""
    MOM_WD = 60
    MOM_HF = 20
    MOM_SKIP = 10


    factor4 = panel[["trade_date", "ts_code", "return_close"]].copy()
    factor4["log_return_close"] = np.log1p(factor4["return_close"])

    weights = 2.0 ** (-np.arange(MOM_WD) / MOM_HF)
    weights /= weights.sum()
    weights = weights[::-1]

    factor4["factor4"] = (
        factor4
        .groupby("ts_code", sort=False)["log_return_close"]
        .transform(
            lambda s: s
            .shift(MOM_SKIP)
            .rolling(MOM_WD)
            .apply(lambda values: np.dot(values, weights), raw=True)
                )
        )

    factor4 = factor4[["trade_date", "ts_code", "factor4"]]
    return factor4


def compute_factor5(panel):
    """累计涨跌幅。"""
    T5 = 5

    factor5 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    factor5['close_hfq_lagT'] = factor5.groupby('ts_code', sort=False)['close_hfq'].shift(T5)
    
    factor5['factor5'] = (
        factor5['close_hfq'] / factor5['close_hfq_lagT'] - 1
    ) * 100

    factor5 = factor5[['trade_date', 'ts_code', 'factor5']]
    return factor5


def compute_factor6(panel):
    """收盘价乖离率。"""
    T6 = 5

    factor6 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()


    factor6['close_meanT'] = (
        factor6.groupby('ts_code', sort=False)['close_hfq']
        .transform(
            lambda s: s.rolling(T6).mean()
        )
    )

    factor6['factor6'] = (
        factor6['close_hfq'] / factor6['close_meanT'] - 1
    ) * 100

    factor6 = factor6[['trade_date', 'ts_code', 'factor6']]
    return factor6


def compute_factor7(panel):
    """上涨日占比。"""
    T7 = 10

    factor7 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    factor7['close_lag1'] = (
        factor7.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    )

    factor7['up'] = (
        factor7['close_hfq'] > factor7['close_lag1']
    ).astype(float)

    factor7.loc[
        factor7['close_hfq'].isna() | factor7['close_lag1'].isna(),
        'up'
    ] = np.nan

    factor7['factor7'] = (
        factor7.groupby('ts_code', sort=False)['up']
        .transform(lambda s: s.rolling(T7).mean())
    ) * 100

    factor7 = factor7[['trade_date', 'ts_code', 'factor7']]
    return factor7


def compute_factor8(panel):
    """上涨幅度占比。"""
    T8 = 10

    factor8 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    factor8['price_change'] = (
        factor8.groupby('ts_code', sort=False)['close_hfq'].diff()
    )

    factor8['up_move'] = factor8['price_change'].clip(lower=0)
    factor8['down_move'] = (-factor8['price_change']).clip(lower=0)

    factor8['up_sumT'] = (
        factor8.groupby('ts_code', sort=False)['up_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    factor8['down_sumT'] = (
        factor8.groupby('ts_code', sort=False)['down_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    factor8['factor8'] = factor8['up_sumT'] / (factor8['up_sumT'] + factor8['down_sumT']) * 100

    factor8 = factor8[['trade_date', 'ts_code', 'factor8']]
    return factor8


def compute_factor9(panel):
    """高点新近度。"""
    T9 = 10

    factor9 = panel[['trade_date', 'ts_code', 'high_hfq']].copy()

    factor9['highdayT'] = (
        factor9.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T9).apply(
                lambda values: np.argmax(values[::-1]), raw=True
            )
        )
    )

    factor9['factor9'] = (T9 - 1 - factor9['highdayT']) * 100 / (T9 -1)

    factor9 = factor9[['trade_date', 'ts_code', 'factor9']]
    return factor9


def compute_factor10(panel):
    """低点新近度。"""
    T10 = 10

    factor10 = panel[['trade_date', 'ts_code', 'low_hfq']].copy()

    factor10['lowdayT'] = (
        factor10.groupby('ts_code', sort=False)['low_hfq']
        .transform(
            lambda s: s.rolling(T10).apply(
                lambda values: np.argmin(values[::-1]), raw=True
            )
        )
    )

    factor10['factor10'] = (T10 - 1 - factor10['lowdayT']) * 100 / (T10 -1)

    factor10 = factor10[['trade_date', 'ts_code', 'factor10']]
    return factor10


def compute_factor11(panel):
    """隔夜跳空幅度。"""
    factor11 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq']].copy()

    factor11['close_hfq_lag1'] = factor11.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    factor11['factor11'] = (
        factor11['open_hfq'] / factor11['close_hfq_lag1'] - 1
    ) * 100

    factor11 = factor11[['trade_date', 'ts_code', 'factor11']]

    return factor11


def compute_factor12(panel):
    """收盘位置变化。"""
    factor12 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    factor12['close_position'] = (
        (2 * factor12['close_hfq'] - factor12['high_hfq'] - factor12['low_hfq'])
        / (factor12['high_hfq'] - factor12['low_hfq']).replace(0, np.nan)
    )

    factor12['factor12'] = factor12['close_position'] - factor12.groupby('ts_code', sort=False)['close_position'].shift(1)

    factor12 = factor12[['trade_date', 'ts_code', 'factor12']]
    return factor12


def compute_factor13(panel):
    """区间收盘位置。"""
    T13 = 5

    factor13 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    factor13['high_maxT'] = (
        factor13.groupby('ts_code', sort=False)['high_hfq']
        .transform(lambda s: s.rolling(T13).max())
    )

    factor13['low_minT'] = (
        factor13.groupby('ts_code', sort=False)['low_hfq']
        .transform(lambda s: s.rolling(T13).min())
    )

    factor13['factor13'] = (
        (factor13['close_hfq'] - factor13['low_minT'])
        / (factor13['high_maxT'] - factor13['low_minT']).replace(0, np.nan)
    ) * 100

    factor13 = factor13[['trade_date', 'ts_code', 'factor13']]
    return factor13


def compute_factor14(panel):
    """向上价格延伸占比。"""
    T14 = 5

    factor14 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    factor14['close_lag1'] = factor14.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    factor14['up_range'] = (
        factor14['high_hfq'] - factor14['close_lag1']
    ).clip(lower=0)

    factor14['down_range'] = (
        factor14['close_lag1'] - factor14['low_hfq']
    ).clip(lower=0)

    factor14['up_sumT'] = (
        factor14.groupby('ts_code', sort=False)['up_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    factor14['down_sumT'] = (
        factor14.groupby('ts_code', sort=False)['down_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    factor14['factor14'] = (
        factor14['up_sumT'] / (factor14['up_sumT'] + factor14['down_sumT'])
    ) * 100

    factor14 = factor14[['trade_date', 'ts_code', 'factor14']]
    return factor14


def compute_factor15(panel):
    """日内实体相对振幅。"""
    factor15 = panel[['trade_date', 'ts_code', 'close_hfq', 'open_hfq', 'high_hfq', 'low_hfq']].copy()

    factor15['factor15'] = (
        (factor15['close_hfq'] - factor15['open_hfq']) / 
        (factor15['high_hfq'] - factor15['low_hfq']).replace(0, np.nan)
        )

    factor15 = factor15[['trade_date', 'ts_code', 'factor15']]
    return factor15


def compute_factor16(panel):
    """收盘价相对 VWAP 偏离。"""
    T16 = 5

    factor16 = panel[['trade_date', 'ts_code', 'close_hfq', 'vwap_hfq']].copy()

    factor16['relative_abs_deviation'] = (
        (factor16['close_hfq'] - factor16['vwap_hfq']).abs()
        / factor16['vwap_hfq']
    )

    factor16['factor16'] = (
        factor16.groupby('ts_code', sort=False)['relative_abs_deviation']
        .transform(lambda s: s.rolling(T16).mean())
    )

    factor16 = factor16[['trade_date', 'ts_code', 'factor16']]
    return factor16


def compute_factor17(panel):
    """开盘价相对近期 VWAP 偏离。"""
    T17 = 5

    factor17 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'vwap_hfq']].copy()

    factor17['vwap_meanT'] = (
        factor17.groupby('ts_code', sort=False)['vwap_hfq']
        .transform(lambda s: s.rolling(T17).mean())
    )

    factor17['open_deviation'] = factor17['open_hfq'] - factor17['vwap_meanT']

    factor17['factor17'] = 100 * factor17['open_deviation'] / factor17['vwap_meanT']

    factor17 = factor17[['trade_date', 'ts_code', 'factor17']]
    return factor17


def compute_factor18(panel):
    """收益率波动。"""
    VOL_WD = 60
    VOL_HF = 20

    weights = 2.0 ** (-np.arange(VOL_WD) / VOL_HF)
    weights /= weights.sum()
    weights = weights[::-1]  # 最新权重大

    def weighted_vol(x):
        mu = np.dot(x, weights)
        var = np.dot((x - mu) ** 2, weights)
        return np.sqrt(var)

    factor18 = panel[["trade_date", "ts_code", "return_close"]].copy()

    factor18["factor18"] = (
        factor18
        .groupby("ts_code", sort=False)["return_close"]
        .transform(lambda s: s.rolling(VOL_WD, min_periods=VOL_WD)
                    .apply(weighted_vol, raw=True))
    )

    factor18 = factor18[["trade_date", "ts_code", "factor18"]]
    return factor18


def compute_factor19(panel):
    """平均相对真实波幅。"""
    T19 = 5

    factor19 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    factor19['close_lag1'] = factor19.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    factor19['true_range'] = np.maximum(
        factor19['high_hfq'] - factor19['low_hfq'],
        np.maximum(
            (factor19['high_hfq'] - factor19['close_lag1']).abs(),
            (factor19['low_hfq'] - factor19['close_lag1']).abs()
        )
    )

    factor19['relative_true_range'] = (
        factor19['true_range'] / factor19['close_lag1']
    )

    factor19['factor19'] = (
        factor19.groupby('ts_code', sort=False)['relative_true_range']
        .transform(lambda s: s.rolling(T19).mean())
    )

    factor19 = factor19[['trade_date', 'ts_code', 'factor19']]
    return factor19


def compute_factor20(panel):
    """波动收缩与价格走弱。"""
    T20_SHORT = 5
    T20_LONG = 10

    factor20 = panel[['trade_date', 'ts_code', 'return_close']].copy()

    factor20['volatility_short'] = (
        factor20.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_SHORT).std()))
    factor20['volatility_long'] = (
        factor20.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_LONG).std()))

    factor20['ratio'] = factor20['volatility_short'] / factor20['volatility_long'].replace(0, np.nan)
    factor20['score'] = (
        (1 - factor20.groupby('trade_date', sort=False)['ratio'].rank(pct=True)) + 
        (1 - factor20.groupby('trade_date', sort=False)['return_close'].rank(pct=True))
        )
    factor20['factor20'] = 100 * factor20.groupby('trade_date', sort=False)['score'].rank(pct=True)

    factor20 = factor20[['trade_date', 'ts_code', 'factor20']]
    return factor20


def compute_factor21(panel, index):
    """市场敏感度。"""
    BETA_WD = 60
    BETA_HL = 20


    factor21 = panel[['trade_date','ts_code',"return_close"]].copy()

    # 按交易日期匹配沪深 300 指数收益率
    index_return = index.set_index("trade_date")["return"]
    factor21["index_return"] = factor21["trade_date"].map(index_return)

    weights = 2.0 ** (-np.arange(BETA_WD, dtype=np.float64) / BETA_HL)
    weights /= weights.sum()

    stock_returns_all = factor21["return_close"].to_numpy(dtype=np.float64)
    market_returns_all = factor21["index_return"].to_numpy(dtype=np.float64)

    beta_values = np.full(len(factor21), np.nan)

    for pos in factor21.groupby(
        "ts_code", sort=False
    ).indices.values():

        stock_returns = stock_returns_all[pos]
        market_returns = market_returns_all[pos]

        if len(pos) < BETA_WD:
            continue

        mu_i = np.convolve(
            stock_returns, weights, mode="valid"
        )

        mu_m = np.convolve(
            market_returns, weights, mode="valid"
        )

        # 加权二阶交叉矩
        cross_moment = np.convolve(
            stock_returns * market_returns, weights, mode="valid"
        )

        # 指数收益率的加权二阶矩
        market_second_moment = np.convolve(
            market_returns * market_returns, weights, mode="valid"
        )

        # 加权协方差与加权方差
        cov_im = cross_moment - mu_i * mu_m

        var_m = market_second_moment - mu_m**2

        # 避免浮点误差造成极小负方差
        var_m = np.maximum(var_m, 0.0)

        # Beta = 加权协方差 / 加权市场方差
        beta = np.divide(
            cov_im,
            var_m,
            out=np.full_like(cov_im, np.nan),
            where=var_m > 0
        )

        beta_values[pos[BETA_WD - 1:]] = beta

    factor21["factor21"] = beta_values

    factor21 = factor21[['ts_code','trade_date','factor21']]
    return factor21


def compute_factor22(panel, index):
    """市场下跌日的上涨比例。"""
    RESILIENCE_WD = 60

    factor22 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'suspend', 'ST']].copy()
    market = index.set_index('trade_date')
    factor22['market_open'] = factor22['trade_date'].map(market['open'])
    factor22['market_close'] = factor22['trade_date'].map(market['close'])

    valid = (
        factor22[['open_hfq', 'close_hfq', 'market_open', 'market_close']].notna().all(axis=1)
        & factor22['suspend'].eq(False)
        & factor22['ST'].eq(False)
    )
    factor22['market_down'] = (
        (factor22['market_close'] < factor22['market_open']).astype(float).where(valid)
    )
    factor22['up_on_market_down'] = (
        (factor22['close_hfq'] > factor22['open_hfq']).astype(float)
        * factor22['market_down']
    )

    factor22['market_down_count'] = (
        factor22.groupby('ts_code', sort=False)['market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    factor22['up_on_market_down_count'] = (
        factor22.groupby('ts_code', sort=False)['up_on_market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    factor22['factor22'] = (
        factor22['up_on_market_down_count']
        / factor22['market_down_count'].where(factor22['market_down_count'] > 0)
    )

    factor22 = factor22[['trade_date', 'ts_code', 'factor22']]
    return factor22


def compute_factor23(panel):
    """行业敏感度。"""
    INDUSTRY_BETA_WD = 10
    INDUSTRY_BETA_HL = 5

    industry = panel[['trade_date', 'ts_code', 'return_close', 'l1_code']].copy()

    # Industry daily returns remain equal-weighted, including the stock itself.
    l1_code_lis = panel['l1_code'].dropna().unique()
    calendar = pd.DatetimeIndex(panel['trade_date'].unique(), name='trade_date').sort_values()
    industry_index = (
        panel.loc[panel['suspend'].eq(False) & panel['ST'].eq(False)]
        .groupby(['trade_date', 'l1_code'])['return_close'].mean().unstack('l1_code')
        .reindex(index=calendar, columns=l1_code_lis).rename_axis(columns=None)
    )

    industry = industry.merge(industry_index, on='trade_date', how='left')
    industry['factor23'] = np.nan
    industry_weights = 2.0 ** (-np.arange(INDUSTRY_BETA_WD) / INDUSTRY_BETA_HL)
    industry_weights /= industry_weights.sum()

    for _, group in industry.groupby('ts_code', sort=False):
        industry_segment = (
            group['l1_code'].ne(group['l1_code'].shift())
            .fillna(True).astype('int64').cumsum()
        )
        for _, group_industry in group.groupby(industry_segment, sort=False):
            l1_code = group_industry['l1_code'].iloc[0]
            if pd.isna(l1_code) or len(group_industry) < INDUSTRY_BETA_WD:
                continue
            stock_returns = group_industry['return_close'].to_numpy()
            sector_returns = group_industry[l1_code].to_numpy()
            # Convolution assigns industry_weights[0] to the newest observation.
            stock_mean = np.convolve(stock_returns, industry_weights, mode='valid')
            sector_mean = np.convolve(sector_returns, industry_weights, mode='valid')
            covariance = (
                np.convolve(stock_returns * sector_returns, industry_weights, mode='valid')
                - stock_mean * sector_mean
            )
            sector_variance = np.maximum(
                np.convolve(sector_returns ** 2, industry_weights, mode='valid') - sector_mean ** 2,
                0.0,
            )
            beta = np.divide(covariance, sector_variance,
                             out=np.full_like(covariance, np.nan), where=sector_variance > 0)
            industry.loc[group_industry.index[INDUSTRY_BETA_WD - 1:], 'factor23'] = beta

    industry = industry[['trade_date', 'ts_code', 'factor23']]
    return industry


def compute_factor24(panel):
    """流动性。"""
    T_LIQ = 60

    factor24 = panel[['trade_date', 'ts_code', 'turnover_rate']].copy()

    factor24["turnover_sumT"] = (
        factor24.groupby("ts_code", sort=False)["turnover_rate"]
        .transform(lambda s: s.rolling(T_LIQ).sum())
    )

    factor24["factor24"] = np.log(
        factor24["turnover_sumT"]
    )

    factor24 = factor24[['trade_date','ts_code', 'factor24']]
    return factor24


def compute_factor25(panel):
    """成交额变化率。"""
    T25 = 5

    factor25 = panel[['trade_date', 'ts_code', 'amount']].copy()

    factor25['amount_lagT'] = factor25.groupby('ts_code', sort=False)['amount'].shift(T25)
    factor25['factor25'] = (
        factor25['amount'] / factor25['amount_lagT'] - 1
    ) * 100

    factor25 = factor25[['trade_date', 'ts_code', 'factor25']]
    return factor25


def compute_factor26(panel):
    """Amihud 非流动性。"""
    T26 = 10

    factor26 = panel[['trade_date', 'ts_code', 'return_close', 'amount']].copy()

    factor26['abs_return_per_amount'] = (
        factor26['return_close'].abs()
        / (factor26['amount'] * 1000)
    )

    factor26['factor26'] = (
        factor26.groupby('ts_code', sort=False)['abs_return_per_amount']
        .transform(lambda s: s.rolling(T26).mean())
    )

    factor26 = factor26[['trade_date', 'ts_code', 'factor26']]

    return factor26


def compute_factor27(panel):
    """成交活跃度与价格走弱。"""
    T27_A = 10
    T27_C = 5

    factor27 = panel[['trade_date', 'ts_code', 'amount', 'close_hfq']].copy()

    factor27['amount_meanT'] = (
        factor27.groupby('ts_code', sort=False)['amount']
        .transform(lambda s: s.rolling(T27_A).mean())
    )
    factor27['relative_amount'] = (
        factor27['amount']
        / factor27['amount_meanT']
    )
    factor27['relative_amount_rank'] = (
        factor27.groupby('ts_code', sort=False)['relative_amount']
        .transform(lambda s: s.rolling(T27_A).rank(pct=True))
    )

    factor27['negative_price_changeT'] = (
        factor27.groupby('ts_code', sort=False)['close_hfq'].shift(T27_C)
        - factor27['close_hfq']
    )
    factor27['negative_price_change_rank'] = (
        factor27.groupby('ts_code', sort=False)['negative_price_changeT']
        .transform(lambda s: s.rolling(T27_C).rank(pct=True))
    )

    factor27['factor27'] = (
        factor27['relative_amount_rank'] * factor27['negative_price_change_rank']
    )

    factor27 = factor27[['trade_date', 'ts_code', 'factor27']]
    return factor27


def compute_factor28(panel):
    """上涨日成交量占比。"""
    T28 = 10

    factor28 = panel[['trade_date', 'ts_code', 'close_hfq', 'volume']].copy()

    factor28['close_lag1'] = (
        factor28.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    )

    factor28['up'] = (
        factor28['close_hfq'] > factor28['close_lag1']
    ).astype(float)
    factor28.loc[
        factor28['close_hfq'].isna() | factor28['close_lag1'].isna(),
        'up'
    ] = np.nan

    factor28['up_volume'] = factor28['volume'] * factor28['up']
    factor28['up_volume_sumT'] = (
        factor28.groupby('ts_code', sort=False)['up_volume']
        .transform(lambda s: s.rolling(T28).sum())
    )
    factor28['volume_sumT'] = (
        factor28.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T28).sum())
    )

    factor28['factor28'] = (
        factor28['up_volume_sumT']
        / factor28['volume_sumT']
    ) * 100

    factor28 = factor28[['trade_date', 'ts_code', 'factor28']]
    return factor28


def compute_factor29(panel):
    """成交量加权收盘位置。"""
    T29 = 10

    factor29 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq', 'volume']].copy()

    factor29['close_position'] = (
        (2 * factor29['close_hfq'] - factor29['high_hfq'] - factor29['low_hfq'])
        / (factor29['high_hfq'] - factor29['low_hfq']).replace(0, np.nan)
    )

    factor29['weighted_position'] = factor29['volume'] * factor29['close_position']

    factor29['weighted_position_sumT'] = (
        factor29.groupby('ts_code', sort=False)['weighted_position']
        .transform(lambda s: s.rolling(T29).sum())
    )

    factor29['volume_sumT'] = (
        factor29.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T29).sum())
    )

    factor29['factor29'] = (
        factor29['weighted_position_sumT']
        / factor29['volume_sumT']
    )

    factor29 = factor29[['trade_date', 'ts_code', 'factor29']]
    return factor29


def compute_factor30(panel):
    """量增与日内收益排名相关性。"""
    T30 = 10

    factor30 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'volume']].copy()

    factor30['volume_return'] = factor30.groupby('ts_code', sort=False)['volume'].pct_change(fill_method=None)

    factor30['intraday_return'] = (
        (factor30['close_hfq'] - factor30['open_hfq'])
        / factor30['open_hfq']
    )

    factor30['volume_return_rank'] = (
        factor30.groupby('trade_date')['volume_return']
        .rank(pct=True)
    )
    factor30['intraday_return_rank'] = (
        factor30.groupby('trade_date')['intraday_return']
        .rank(pct=True)
    )

    factor30['factor30'] = np.nan
    for _, group in factor30.groupby('ts_code', sort=False):
        factor30.loc[group.index, 'factor30'] = rolling_corr(group['volume_return_rank'], group['intraday_return_rank'], T30)

    factor30 = factor30[['trade_date', 'ts_code', 'factor30']]
    return factor30


def compute_factor31(panel):
    """成交量与最高价历史位置反向联动。"""
    T31_RANK = 10
    T31_CORR = 10
    T31_MAX = 5

    factor31 = panel[['trade_date', 'ts_code', 'volume', 'high_hfq']].copy()

    factor31['vol_tsrankT'] = (
        factor31.groupby('ts_code', sort=False)['volume']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    factor31['high_tsrankT'] = (
        factor31.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    factor31['rank_corrT'] = np.nan
    for _, group in factor31.groupby('ts_code', sort=False):
        factor31.loc[group.index, 'rank_corrT'] = (
            rolling_corr(group['vol_tsrankT'], group['high_tsrankT'], T31_CORR)
        )

    factor31['factor31'] = -(
        factor31.groupby('ts_code', sort=False)['rank_corrT']
        .transform(lambda s: s.rolling(T31_MAX).max())
    )

    factor31 = factor31[['trade_date', 'ts_code', 'factor31']]
    return factor31


def compute_factor32(panel):
    """成交量与收盘位置相关性。"""
    T32 = 5

    factor32 = panel[['trade_date', 'ts_code', 'high_hfq', 'low_hfq', 'close_hfq', 'volume']].copy()
    factor32['close_position'] = (
        (2 * factor32['close_hfq'] - factor32['high_hfq'] - factor32['low_hfq'])
        / (factor32['high_hfq'] - factor32['low_hfq']).replace(0, np.nan)
    )

    factor32['factor32'] = np.nan

    for _, group in factor32.groupby('ts_code', sort=False):
        factor32.loc[group.index, 'factor32'] = rolling_corr(group['close_position'], group['volume'], T32)

    factor32 = factor32[['trade_date', 'ts_code', 'factor32']]
    return factor32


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

    factor_calculators = [
        compute_factor1,
        compute_factor2,
        compute_factor3,
        compute_factor4,
        compute_factor5,
        compute_factor6,
        compute_factor7,
        compute_factor8,
        compute_factor9,
        compute_factor10,
        compute_factor11,
        compute_factor12,
        compute_factor13,
        compute_factor14,
        compute_factor15,
        compute_factor16,
        compute_factor17,
        compute_factor18,
        compute_factor19,
        compute_factor20,
        partial(compute_factor21, index=index),
        partial(compute_factor22, index=index),
        compute_factor23,
        compute_factor24,
        compute_factor25,
        compute_factor26,
        compute_factor27,
        compute_factor28,
        compute_factor29,
        compute_factor30,
        compute_factor31,
        compute_factor32,
    ]
    factor_cols = [f'factor{i}' for i in range(1, len(factor_calculators) + 1)]
    factor_exposure_parts = []
    for col, compute_factor in zip(factor_cols, factor_calculators):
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

    factor_exposure.to_parquet(FACTOR_EXPOSURE_OUTPUT, index=False)
    print(f'因子暴露文件已保存至 {FACTOR_EXPOSURE_OUTPUT}', flush=True)


if __name__ == "__main__":
    main()
