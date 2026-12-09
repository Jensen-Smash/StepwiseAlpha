"""计算短周期量价因子。"""
import numpy as np
import pandas as pd


def rolling_corr(x, y, window):
    x_window = x.rolling(window)
    y_window = y.rolling(window)
    corr = x_window.corr(y)
    constant = (x_window.max() == x_window.min()) | (y_window.max() == y_window.min())
    corr.loc[constant] = np.nan
    return corr.replace([np.inf, -np.inf], np.nan).clip(-1, 1)


def compute_alpha1(panel):
    """累计涨跌幅。"""
    T5 = 5

    alpha1 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    alpha1['close_hfq_lagT'] = alpha1.groupby('ts_code', sort=False)['close_hfq'].shift(T5)
    
    alpha1['alpha1'] = (
        alpha1['close_hfq'] / alpha1['close_hfq_lagT'] - 1
    ) * 100

    alpha1 = alpha1[['trade_date', 'ts_code', 'alpha1']]
    return alpha1


def compute_alpha2(panel):
    """收盘价乖离率。"""
    T6 = 5

    alpha2 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()


    alpha2['close_meanT'] = (
        alpha2.groupby('ts_code', sort=False)['close_hfq']
        .transform(
            lambda s: s.rolling(T6).mean()
        )
    )

    alpha2['alpha2'] = (
        alpha2['close_hfq'] / alpha2['close_meanT'] - 1
    ) * 100

    alpha2 = alpha2[['trade_date', 'ts_code', 'alpha2']]
    return alpha2


def compute_alpha3(panel):
    """上涨日占比。"""
    T7 = 10

    alpha3 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    alpha3['close_lag1'] = (
        alpha3.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    )

    alpha3['up'] = (
        alpha3['close_hfq'] > alpha3['close_lag1']
    ).astype(float)

    alpha3.loc[
        alpha3['close_hfq'].isna() | alpha3['close_lag1'].isna(),
        'up'
    ] = np.nan

    alpha3['alpha3'] = (
        alpha3.groupby('ts_code', sort=False)['up']
        .transform(lambda s: s.rolling(T7).mean())
    ) * 100

    alpha3 = alpha3[['trade_date', 'ts_code', 'alpha3']]
    return alpha3


def compute_alpha4(panel):
    """上涨幅度占比。"""
    T8 = 10

    alpha4 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    alpha4['price_change'] = (
        alpha4.groupby('ts_code', sort=False)['close_hfq'].diff()
    )

    alpha4['up_move'] = alpha4['price_change'].clip(lower=0)
    alpha4['down_move'] = (-alpha4['price_change']).clip(lower=0)

    alpha4['up_sumT'] = (
        alpha4.groupby('ts_code', sort=False)['up_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    alpha4['down_sumT'] = (
        alpha4.groupby('ts_code', sort=False)['down_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    alpha4['alpha4'] = alpha4['up_sumT'] / (alpha4['up_sumT'] + alpha4['down_sumT']) * 100

    alpha4 = alpha4[['trade_date', 'ts_code', 'alpha4']]
    return alpha4


def compute_alpha5(panel):
    """高点新近度。"""
    T9 = 10

    alpha5 = panel[['trade_date', 'ts_code', 'high_hfq']].copy()

    alpha5['highdayT'] = (
        alpha5.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T9).apply(
                lambda values: np.argmax(values[::-1]), raw=True
            )
        )
    )

    alpha5['alpha5'] = (T9 - 1 - alpha5['highdayT']) * 100 / (T9 -1)

    alpha5 = alpha5[['trade_date', 'ts_code', 'alpha5']]
    return alpha5


def compute_alpha6(panel):
    """低点新近度。"""
    T10 = 10

    alpha6 = panel[['trade_date', 'ts_code', 'low_hfq']].copy()

    alpha6['lowdayT'] = (
        alpha6.groupby('ts_code', sort=False)['low_hfq']
        .transform(
            lambda s: s.rolling(T10).apply(
                lambda values: np.argmin(values[::-1]), raw=True
            )
        )
    )

    alpha6['alpha6'] = (T10 - 1 - alpha6['lowdayT']) * 100 / (T10 -1)

    alpha6 = alpha6[['trade_date', 'ts_code', 'alpha6']]
    return alpha6


def compute_alpha7(panel):
    """隔夜跳空幅度。"""
    alpha7 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq']].copy()

    alpha7['close_hfq_lag1'] = alpha7.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    alpha7['alpha7'] = (
        alpha7['open_hfq'] / alpha7['close_hfq_lag1'] - 1
    ) * 100

    alpha7 = alpha7[['trade_date', 'ts_code', 'alpha7']]

    return alpha7


def compute_alpha8(panel):
    """收盘位置变化。"""
    alpha8 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha8['close_position'] = (
        (2 * alpha8['close_hfq'] - alpha8['high_hfq'] - alpha8['low_hfq'])
        / (alpha8['high_hfq'] - alpha8['low_hfq']).replace(0, np.nan)
    )

    alpha8['alpha8'] = alpha8['close_position'] - alpha8.groupby('ts_code', sort=False)['close_position'].shift(1)

    alpha8 = alpha8[['trade_date', 'ts_code', 'alpha8']]
    return alpha8


def compute_alpha9(panel):
    """区间收盘位置。"""
    T13 = 5

    alpha9 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha9['high_maxT'] = (
        alpha9.groupby('ts_code', sort=False)['high_hfq']
        .transform(lambda s: s.rolling(T13).max())
    )

    alpha9['low_minT'] = (
        alpha9.groupby('ts_code', sort=False)['low_hfq']
        .transform(lambda s: s.rolling(T13).min())
    )

    alpha9['alpha9'] = (
        (alpha9['close_hfq'] - alpha9['low_minT'])
        / (alpha9['high_maxT'] - alpha9['low_minT']).replace(0, np.nan)
    ) * 100

    alpha9 = alpha9[['trade_date', 'ts_code', 'alpha9']]
    return alpha9


def compute_alpha10(panel):
    """向上价格延伸占比。"""
    T14 = 5

    alpha10 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha10['close_lag1'] = alpha10.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    alpha10['up_range'] = (
        alpha10['high_hfq'] - alpha10['close_lag1']
    ).clip(lower=0)

    alpha10['down_range'] = (
        alpha10['close_lag1'] - alpha10['low_hfq']
    ).clip(lower=0)

    alpha10['up_sumT'] = (
        alpha10.groupby('ts_code', sort=False)['up_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    alpha10['down_sumT'] = (
        alpha10.groupby('ts_code', sort=False)['down_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    alpha10['alpha10'] = (
        alpha10['up_sumT'] / (alpha10['up_sumT'] + alpha10['down_sumT'])
    ) * 100

    alpha10 = alpha10[['trade_date', 'ts_code', 'alpha10']]
    return alpha10


def compute_alpha11(panel):
    """日内实体相对振幅。"""
    alpha11 = panel[['trade_date', 'ts_code', 'close_hfq', 'open_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha11['alpha11'] = (
        (alpha11['close_hfq'] - alpha11['open_hfq']) / 
        (alpha11['high_hfq'] - alpha11['low_hfq']).replace(0, np.nan)
        )

    alpha11 = alpha11[['trade_date', 'ts_code', 'alpha11']]
    return alpha11


def compute_alpha12(panel):
    """收盘价相对 VWAP 偏离。"""
    T16 = 5

    alpha12 = panel[['trade_date', 'ts_code', 'close_hfq', 'vwap_hfq']].copy()

    alpha12['relative_abs_deviation'] = (
        (alpha12['close_hfq'] - alpha12['vwap_hfq']).abs()
        / alpha12['vwap_hfq']
    )

    alpha12['alpha12'] = (
        alpha12.groupby('ts_code', sort=False)['relative_abs_deviation']
        .transform(lambda s: s.rolling(T16).mean())
    )

    alpha12 = alpha12[['trade_date', 'ts_code', 'alpha12']]
    return alpha12


def compute_alpha13(panel):
    """开盘价相对近期 VWAP 偏离。"""
    T17 = 5

    alpha13 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'vwap_hfq']].copy()

    alpha13['vwap_meanT'] = (
        alpha13.groupby('ts_code', sort=False)['vwap_hfq']
        .transform(lambda s: s.rolling(T17).mean())
    )

    alpha13['open_deviation'] = alpha13['open_hfq'] - alpha13['vwap_meanT']

    alpha13['alpha13'] = 100 * alpha13['open_deviation'] / alpha13['vwap_meanT']

    alpha13 = alpha13[['trade_date', 'ts_code', 'alpha13']]
    return alpha13


def compute_alpha14(panel):
    """平均相对真实波幅。"""
    T19 = 5

    alpha14 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha14['close_lag1'] = alpha14.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    alpha14['true_range'] = np.maximum(
        alpha14['high_hfq'] - alpha14['low_hfq'],
        np.maximum(
            (alpha14['high_hfq'] - alpha14['close_lag1']).abs(),
            (alpha14['low_hfq'] - alpha14['close_lag1']).abs()
        )
    )

    alpha14['relative_true_range'] = (
        alpha14['true_range'] / alpha14['close_lag1']
    )

    alpha14['alpha14'] = (
        alpha14.groupby('ts_code', sort=False)['relative_true_range']
        .transform(lambda s: s.rolling(T19).mean())
    )

    alpha14 = alpha14[['trade_date', 'ts_code', 'alpha14']]
    return alpha14


def compute_alpha15(panel):
    """波动收缩与价格走弱。"""
    T20_SHORT = 5
    T20_LONG = 10

    alpha15 = panel[['trade_date', 'ts_code', 'return_close']].copy()

    alpha15['volatility_short'] = (
        alpha15.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_SHORT).std()))
    alpha15['volatility_long'] = (
        alpha15.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_LONG).std()))

    alpha15['ratio'] = alpha15['volatility_short'] / alpha15['volatility_long'].replace(0, np.nan)
    alpha15['score'] = (
        (1 - alpha15.groupby('trade_date', sort=False)['ratio'].rank(pct=True)) + 
        (1 - alpha15.groupby('trade_date', sort=False)['return_close'].rank(pct=True))
        )
    alpha15['alpha15'] = 100 * alpha15.groupby('trade_date', sort=False)['score'].rank(pct=True)

    alpha15 = alpha15[['trade_date', 'ts_code', 'alpha15']]
    return alpha15


def compute_alpha16(panel, index):
    """市场下跌日的上涨比例。"""
    RESILIENCE_WD = 60

    alpha16 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'suspend', 'ST']].copy()
    market = index.set_index('trade_date')
    alpha16['market_open'] = alpha16['trade_date'].map(market['open'])
    alpha16['market_close'] = alpha16['trade_date'].map(market['close'])

    valid = (
        alpha16[['open_hfq', 'close_hfq', 'market_open', 'market_close']].notna().all(axis=1)
        & alpha16['suspend'].eq(False)
        & alpha16['ST'].eq(False)
    )
    alpha16['market_down'] = (
        (alpha16['market_close'] < alpha16['market_open']).astype(float).where(valid)
    )
    alpha16['up_on_market_down'] = (
        (alpha16['close_hfq'] > alpha16['open_hfq']).astype(float)
        * alpha16['market_down']
    )

    alpha16['market_down_count'] = (
        alpha16.groupby('ts_code', sort=False)['market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    alpha16['up_on_market_down_count'] = (
        alpha16.groupby('ts_code', sort=False)['up_on_market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    alpha16['alpha16'] = (
        alpha16['up_on_market_down_count']
        / alpha16['market_down_count'].where(alpha16['market_down_count'] > 0)
    )

    alpha16 = alpha16[['trade_date', 'ts_code', 'alpha16']]
    return alpha16


def compute_alpha17(panel):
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
    industry['alpha17'] = np.nan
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
            industry.loc[group_industry.index[INDUSTRY_BETA_WD - 1:], 'alpha17'] = beta

    industry = industry[['trade_date', 'ts_code', 'alpha17']]
    return industry


def compute_alpha18(panel):
    """成交额变化率。"""
    T25 = 5

    alpha18 = panel[['trade_date', 'ts_code', 'amount']].copy()

    alpha18['amount_lagT'] = alpha18.groupby('ts_code', sort=False)['amount'].shift(T25)
    alpha18['alpha18'] = (
        alpha18['amount'] / alpha18['amount_lagT'] - 1
    ) * 100

    alpha18 = alpha18[['trade_date', 'ts_code', 'alpha18']]
    return alpha18


def compute_alpha19(panel):
    """成交活跃度与价格走弱。"""
    T27_A = 10
    T27_C = 5

    alpha19 = panel[['trade_date', 'ts_code', 'amount', 'close_hfq']].copy()

    alpha19['amount_meanT'] = (
        alpha19.groupby('ts_code', sort=False)['amount']
        .transform(lambda s: s.rolling(T27_A).mean())
    )
    alpha19['relative_amount'] = (
        alpha19['amount']
        / alpha19['amount_meanT']
    )
    alpha19['relative_amount_rank'] = (
        alpha19.groupby('ts_code', sort=False)['relative_amount']
        .transform(lambda s: s.rolling(T27_A).rank(pct=True))
    )

    alpha19['negative_price_changeT'] = (
        alpha19.groupby('ts_code', sort=False)['close_hfq'].shift(T27_C)
        - alpha19['close_hfq']
    )
    alpha19['negative_price_change_rank'] = (
        alpha19.groupby('ts_code', sort=False)['negative_price_changeT']
        .transform(lambda s: s.rolling(T27_C).rank(pct=True))
    )

    alpha19['alpha19'] = (
        alpha19['relative_amount_rank'] * alpha19['negative_price_change_rank']
    )

    alpha19 = alpha19[['trade_date', 'ts_code', 'alpha19']]
    return alpha19


def compute_alpha20(panel):
    """上涨日成交量占比。"""
    T28 = 10

    alpha20 = panel[['trade_date', 'ts_code', 'close_hfq', 'volume']].copy()

    alpha20['close_lag1'] = (
        alpha20.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    )

    alpha20['up'] = (
        alpha20['close_hfq'] > alpha20['close_lag1']
    ).astype(float)
    alpha20.loc[
        alpha20['close_hfq'].isna() | alpha20['close_lag1'].isna(),
        'up'
    ] = np.nan

    alpha20['up_volume'] = alpha20['volume'] * alpha20['up']
    alpha20['up_volume_sumT'] = (
        alpha20.groupby('ts_code', sort=False)['up_volume']
        .transform(lambda s: s.rolling(T28).sum())
    )
    alpha20['volume_sumT'] = (
        alpha20.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T28).sum())
    )

    alpha20['alpha20'] = (
        alpha20['up_volume_sumT']
        / alpha20['volume_sumT']
    ) * 100

    alpha20 = alpha20[['trade_date', 'ts_code', 'alpha20']]
    return alpha20


def compute_alpha21(panel):
    """成交量加权收盘位置。"""
    T29 = 10

    alpha21 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq', 'volume']].copy()

    alpha21['close_position'] = (
        (2 * alpha21['close_hfq'] - alpha21['high_hfq'] - alpha21['low_hfq'])
        / (alpha21['high_hfq'] - alpha21['low_hfq']).replace(0, np.nan)
    )

    alpha21['weighted_position'] = alpha21['volume'] * alpha21['close_position']

    alpha21['weighted_position_sumT'] = (
        alpha21.groupby('ts_code', sort=False)['weighted_position']
        .transform(lambda s: s.rolling(T29).sum())
    )

    alpha21['volume_sumT'] = (
        alpha21.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T29).sum())
    )

    alpha21['alpha21'] = (
        alpha21['weighted_position_sumT']
        / alpha21['volume_sumT']
    )

    alpha21 = alpha21[['trade_date', 'ts_code', 'alpha21']]
    return alpha21


def compute_alpha22(panel):
    """量增与日内收益排名相关性。"""
    T30 = 10

    alpha22 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'volume']].copy()

    alpha22['volume_return'] = alpha22.groupby('ts_code', sort=False)['volume'].pct_change(fill_method=None)

    alpha22['intraday_return'] = (
        (alpha22['close_hfq'] - alpha22['open_hfq'])
        / alpha22['open_hfq']
    )

    alpha22['volume_return_rank'] = (
        alpha22.groupby('trade_date')['volume_return']
        .rank(pct=True)
    )
    alpha22['intraday_return_rank'] = (
        alpha22.groupby('trade_date')['intraday_return']
        .rank(pct=True)
    )

    alpha22['alpha22'] = np.nan
    for _, group in alpha22.groupby('ts_code', sort=False):
        alpha22.loc[group.index, 'alpha22'] = rolling_corr(group['volume_return_rank'], group['intraday_return_rank'], T30)

    alpha22 = alpha22[['trade_date', 'ts_code', 'alpha22']]
    return alpha22


def compute_alpha23(panel):
    """成交量与最高价历史位置反向联动。"""
    T31_RANK = 10
    T31_CORR = 10
    T31_MAX = 5

    alpha23 = panel[['trade_date', 'ts_code', 'volume', 'high_hfq']].copy()

    alpha23['vol_tsrankT'] = (
        alpha23.groupby('ts_code', sort=False)['volume']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    alpha23['high_tsrankT'] = (
        alpha23.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    alpha23['rank_corrT'] = np.nan
    for _, group in alpha23.groupby('ts_code', sort=False):
        alpha23.loc[group.index, 'rank_corrT'] = (
            rolling_corr(group['vol_tsrankT'], group['high_tsrankT'], T31_CORR)
        )

    alpha23['alpha23'] = -(
        alpha23.groupby('ts_code', sort=False)['rank_corrT']
        .transform(lambda s: s.rolling(T31_MAX).max())
    )

    alpha23 = alpha23[['trade_date', 'ts_code', 'alpha23']]
    return alpha23


def compute_alpha24(panel):
    """成交量与收盘位置相关性。"""
    T32 = 5

    alpha24 = panel[['trade_date', 'ts_code', 'high_hfq', 'low_hfq', 'close_hfq', 'volume']].copy()
    alpha24['close_position'] = (
        (2 * alpha24['close_hfq'] - alpha24['high_hfq'] - alpha24['low_hfq'])
        / (alpha24['high_hfq'] - alpha24['low_hfq']).replace(0, np.nan)
    )

    alpha24['alpha24'] = np.nan

    for _, group in alpha24.groupby('ts_code', sort=False):
        alpha24.loc[group.index, 'alpha24'] = rolling_corr(group['close_position'], group['volume'], T32)

    alpha24 = alpha24[['trade_date', 'ts_code', 'alpha24']]
    return alpha24
