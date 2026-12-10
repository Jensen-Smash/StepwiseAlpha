"""计算逐步回归候选的 Alpha 暴露。"""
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
    """上涨幅度占比。"""
    T8 = 10

    alpha3 = panel[['trade_date', 'ts_code', 'close_hfq']].copy()

    alpha3['price_change'] = (
        alpha3.groupby('ts_code', sort=False)['close_hfq'].diff()
    )

    alpha3['up_move'] = alpha3['price_change'].clip(lower=0)
    alpha3['down_move'] = (-alpha3['price_change']).clip(lower=0)

    alpha3['up_sumT'] = (
        alpha3.groupby('ts_code', sort=False)['up_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    alpha3['down_sumT'] = (
        alpha3.groupby('ts_code', sort=False)['down_move']
        .transform(lambda s: s.rolling(T8).sum())
    )

    alpha3['alpha3'] = alpha3['up_sumT'] / (alpha3['up_sumT'] + alpha3['down_sumT']) * 100

    alpha3 = alpha3[['trade_date', 'ts_code', 'alpha3']]
    return alpha3


def compute_alpha4(panel):
    """高点新近度。"""
    T9 = 10

    alpha4 = panel[['trade_date', 'ts_code', 'high_hfq']].copy()

    alpha4['highdayT'] = (
        alpha4.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T9).apply(
                lambda values: np.argmax(values[::-1]), raw=True
            )
        )
    )

    alpha4['alpha4'] = (T9 - 1 - alpha4['highdayT']) * 100 / (T9 -1)

    alpha4 = alpha4[['trade_date', 'ts_code', 'alpha4']]
    return alpha4


def compute_alpha5(panel):
    """低点新近度。"""
    T10 = 10

    alpha5 = panel[['trade_date', 'ts_code', 'low_hfq']].copy()

    alpha5['lowdayT'] = (
        alpha5.groupby('ts_code', sort=False)['low_hfq']
        .transform(
            lambda s: s.rolling(T10).apply(
                lambda values: np.argmin(values[::-1]), raw=True
            )
        )
    )

    alpha5['alpha5'] = (T10 - 1 - alpha5['lowdayT']) * 100 / (T10 -1)

    alpha5 = alpha5[['trade_date', 'ts_code', 'alpha5']]
    return alpha5


def compute_alpha6(panel):
    """隔夜跳空幅度。"""
    alpha6 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq']].copy()

    alpha6['close_hfq_lag1'] = alpha6.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    alpha6['alpha6'] = (
        alpha6['open_hfq'] / alpha6['close_hfq_lag1'] - 1
    ) * 100

    alpha6 = alpha6[['trade_date', 'ts_code', 'alpha6']]

    return alpha6


def compute_alpha7(panel):
    """收盘位置变化。"""
    alpha7 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha7['close_position'] = (
        (2 * alpha7['close_hfq'] - alpha7['high_hfq'] - alpha7['low_hfq'])
        / (alpha7['high_hfq'] - alpha7['low_hfq']).replace(0, np.nan)
    )

    alpha7['alpha7'] = alpha7['close_position'] - alpha7.groupby('ts_code', sort=False)['close_position'].shift(1)

    alpha7 = alpha7[['trade_date', 'ts_code', 'alpha7']]
    return alpha7


def compute_alpha8(panel):
    """区间收盘位置。"""
    T13 = 5

    alpha8 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha8['high_maxT'] = (
        alpha8.groupby('ts_code', sort=False)['high_hfq']
        .transform(lambda s: s.rolling(T13).max())
    )

    alpha8['low_minT'] = (
        alpha8.groupby('ts_code', sort=False)['low_hfq']
        .transform(lambda s: s.rolling(T13).min())
    )

    alpha8['alpha8'] = (
        (alpha8['close_hfq'] - alpha8['low_minT'])
        / (alpha8['high_maxT'] - alpha8['low_minT']).replace(0, np.nan)
    ) * 100

    alpha8 = alpha8[['trade_date', 'ts_code', 'alpha8']]
    return alpha8


def compute_alpha9(panel):
    """向上价格延伸占比。"""
    T14 = 5

    alpha9 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha9['close_lag1'] = alpha9.groupby('ts_code', sort=False)['close_hfq'].shift(1)

    alpha9['up_range'] = (
        alpha9['high_hfq'] - alpha9['close_lag1']
    ).clip(lower=0)

    alpha9['down_range'] = (
        alpha9['close_lag1'] - alpha9['low_hfq']
    ).clip(lower=0)

    alpha9['up_sumT'] = (
        alpha9.groupby('ts_code', sort=False)['up_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    alpha9['down_sumT'] = (
        alpha9.groupby('ts_code', sort=False)['down_range']
        .transform(lambda s: s.rolling(T14).sum())
    )

    alpha9['alpha9'] = (
        alpha9['up_sumT'] / (alpha9['up_sumT'] + alpha9['down_sumT'])
    ) * 100

    alpha9 = alpha9[['trade_date', 'ts_code', 'alpha9']]
    return alpha9


def compute_alpha10(panel):
    """日内实体相对振幅。"""
    alpha10 = panel[['trade_date', 'ts_code', 'close_hfq', 'open_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha10['alpha10'] = (
        (alpha10['close_hfq'] - alpha10['open_hfq']) /
        (alpha10['high_hfq'] - alpha10['low_hfq']).replace(0, np.nan)
        )

    alpha10 = alpha10[['trade_date', 'ts_code', 'alpha10']]
    return alpha10


def compute_alpha11(panel):
    """收盘价相对 VWAP 偏离。"""
    T16 = 5

    alpha11 = panel[['trade_date', 'ts_code', 'close_hfq', 'vwap_hfq']].copy()

    alpha11['relative_abs_deviation'] = (
        (alpha11['close_hfq'] - alpha11['vwap_hfq']).abs()
        / alpha11['vwap_hfq']
    )

    alpha11['alpha11'] = (
        alpha11.groupby('ts_code', sort=False)['relative_abs_deviation']
        .transform(lambda s: s.rolling(T16).mean())
    )

    alpha11 = alpha11[['trade_date', 'ts_code', 'alpha11']]
    return alpha11


def compute_alpha12(panel):
    """平均相对真实波幅。"""
    T19 = 5

    alpha12 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq']].copy()

    alpha12['close_lag1'] = alpha12.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    alpha12['true_range'] = np.maximum(
        alpha12['high_hfq'] - alpha12['low_hfq'],
        np.maximum(
            (alpha12['high_hfq'] - alpha12['close_lag1']).abs(),
            (alpha12['low_hfq'] - alpha12['close_lag1']).abs()
        )
    )

    alpha12['relative_true_range'] = (
        alpha12['true_range'] / alpha12['close_lag1']
    )

    alpha12['alpha12'] = (
        alpha12.groupby('ts_code', sort=False)['relative_true_range']
        .transform(lambda s: s.rolling(T19).mean())
    )

    alpha12 = alpha12[['trade_date', 'ts_code', 'alpha12']]
    return alpha12


def compute_alpha13(panel):
    """波动收缩与价格走弱。"""
    T20_SHORT = 5
    T20_LONG = 10

    alpha13 = panel[['trade_date', 'ts_code', 'return_close']].copy()

    alpha13['volatility_short'] = (
        alpha13.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_SHORT).std()))
    alpha13['volatility_long'] = (
        alpha13.groupby('ts_code', sort=False)['return_close']
        .transform(lambda s: s.rolling(T20_LONG).std()))

    alpha13['ratio'] = alpha13['volatility_short'] / alpha13['volatility_long'].replace(0, np.nan)
    alpha13['score'] = (
        (1 - alpha13.groupby('trade_date', sort=False)['ratio'].rank(pct=True)) +
        (1 - alpha13.groupby('trade_date', sort=False)['return_close'].rank(pct=True))
        )
    alpha13['alpha13'] = 100 * alpha13.groupby('trade_date', sort=False)['score'].rank(pct=True)

    alpha13 = alpha13[['trade_date', 'ts_code', 'alpha13']]
    return alpha13


def compute_alpha14(panel):
    """10 日等权 Amihud 非流动性。"""
    window = 10

    alpha14 = panel[['trade_date', 'ts_code', 'return_close', 'amount']].copy()

    alpha14['abs_return_per_amount'] = (
        alpha14['return_close'].abs()
        / (alpha14['amount'] * 1000)
    )

    alpha14['alpha14'] = (
        alpha14.groupby('ts_code', sort=False)['abs_return_per_amount']
        .transform(lambda s: s.rolling(window).mean())
    )

    alpha14 = alpha14[['trade_date', 'ts_code', 'alpha14']]

    return alpha14


def compute_alpha15(panel):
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
    industry['alpha15'] = np.nan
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
            industry.loc[group_industry.index[INDUSTRY_BETA_WD - 1:], 'alpha15'] = beta

    industry = industry[['trade_date', 'ts_code', 'alpha15']]
    return industry


def compute_alpha16(panel):
    """成交额变化率。"""
    T25 = 5

    alpha16 = panel[['trade_date', 'ts_code', 'amount']].copy()

    alpha16['amount_lagT'] = alpha16.groupby('ts_code', sort=False)['amount'].shift(T25)
    alpha16['alpha16'] = (
        alpha16['amount'] / alpha16['amount_lagT'] - 1
    ) * 100

    alpha16 = alpha16[['trade_date', 'ts_code', 'alpha16']]
    return alpha16


def compute_alpha17(panel):
    """成交活跃度与价格走弱。"""
    T27_A = 10
    T27_C = 5

    alpha17 = panel[['trade_date', 'ts_code', 'amount', 'close_hfq']].copy()

    alpha17['amount_meanT'] = (
        alpha17.groupby('ts_code', sort=False)['amount']
        .transform(lambda s: s.rolling(T27_A).mean())
    )
    alpha17['relative_amount'] = (
        alpha17['amount']
        / alpha17['amount_meanT']
    )
    alpha17['relative_amount_rank'] = (
        alpha17.groupby('ts_code', sort=False)['relative_amount']
        .transform(lambda s: s.rolling(T27_A).rank(pct=True))
    )

    alpha17['negative_price_changeT'] = (
        alpha17.groupby('ts_code', sort=False)['close_hfq'].shift(T27_C)
        - alpha17['close_hfq']
    )
    alpha17['negative_price_change_rank'] = (
        alpha17.groupby('ts_code', sort=False)['negative_price_changeT']
        .transform(lambda s: s.rolling(T27_C).rank(pct=True))
    )

    alpha17['alpha17'] = (
        alpha17['relative_amount_rank'] * alpha17['negative_price_change_rank']
    )

    alpha17 = alpha17[['trade_date', 'ts_code', 'alpha17']]
    return alpha17


def compute_alpha18(panel):
    """上涨日成交量占比。"""
    T28 = 10

    alpha18 = panel[['trade_date', 'ts_code', 'close_hfq', 'volume']].copy()

    alpha18['close_lag1'] = (
        alpha18.groupby('ts_code', sort=False)['close_hfq'].shift(1)
    )

    alpha18['up'] = (
        alpha18['close_hfq'] > alpha18['close_lag1']
    ).astype(float)
    alpha18.loc[
        alpha18['close_hfq'].isna() | alpha18['close_lag1'].isna(),
        'up'
    ] = np.nan

    alpha18['up_volume'] = alpha18['volume'] * alpha18['up']
    alpha18['up_volume_sumT'] = (
        alpha18.groupby('ts_code', sort=False)['up_volume']
        .transform(lambda s: s.rolling(T28).sum())
    )
    alpha18['volume_sumT'] = (
        alpha18.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T28).sum())
    )

    alpha18['alpha18'] = (
        alpha18['up_volume_sumT']
        / alpha18['volume_sumT']
    ) * 100

    alpha18 = alpha18[['trade_date', 'ts_code', 'alpha18']]
    return alpha18


def compute_alpha19(panel):
    """成交量加权收盘位置。"""
    T29 = 10

    alpha19 = panel[['trade_date', 'ts_code', 'close_hfq', 'high_hfq', 'low_hfq', 'volume']].copy()

    alpha19['close_position'] = (
        (2 * alpha19['close_hfq'] - alpha19['high_hfq'] - alpha19['low_hfq'])
        / (alpha19['high_hfq'] - alpha19['low_hfq']).replace(0, np.nan)
    )

    alpha19['weighted_position'] = alpha19['volume'] * alpha19['close_position']

    alpha19['weighted_position_sumT'] = (
        alpha19.groupby('ts_code', sort=False)['weighted_position']
        .transform(lambda s: s.rolling(T29).sum())
    )

    alpha19['volume_sumT'] = (
        alpha19.groupby('ts_code', sort=False)['volume']
        .transform(lambda s: s.rolling(T29).sum())
    )

    alpha19['alpha19'] = (
        alpha19['weighted_position_sumT']
        / alpha19['volume_sumT']
    )

    alpha19 = alpha19[['trade_date', 'ts_code', 'alpha19']]
    return alpha19


def compute_alpha20(panel):
    """量增与日内收益排名相关性。"""
    T30 = 10

    alpha20 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'volume']].copy()

    alpha20['volume_return'] = alpha20.groupby('ts_code', sort=False)['volume'].pct_change(fill_method=None)

    alpha20['intraday_return'] = (
        (alpha20['close_hfq'] - alpha20['open_hfq'])
        / alpha20['open_hfq']
    )

    alpha20['volume_return_rank'] = (
        alpha20.groupby('trade_date')['volume_return']
        .rank(pct=True)
    )
    alpha20['intraday_return_rank'] = (
        alpha20.groupby('trade_date')['intraday_return']
        .rank(pct=True)
    )

    alpha20['alpha20'] = np.nan
    for _, group in alpha20.groupby('ts_code', sort=False):
        alpha20.loc[group.index, 'alpha20'] = rolling_corr(group['volume_return_rank'], group['intraday_return_rank'], T30)

    alpha20 = alpha20[['trade_date', 'ts_code', 'alpha20']]
    return alpha20


def compute_alpha21(panel):
    """成交量与最高价历史位置反向联动。"""
    T31_RANK = 10
    T31_CORR = 10
    T31_MAX = 5

    alpha21 = panel[['trade_date', 'ts_code', 'volume', 'high_hfq']].copy()

    alpha21['vol_tsrankT'] = (
        alpha21.groupby('ts_code', sort=False)['volume']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    alpha21['high_tsrankT'] = (
        alpha21.groupby('ts_code', sort=False)['high_hfq']
        .transform(
            lambda s: s.rolling(T31_RANK).rank(pct=True)
        )
    )

    alpha21['rank_corrT'] = np.nan
    for _, group in alpha21.groupby('ts_code', sort=False):
        alpha21.loc[group.index, 'rank_corrT'] = (
            rolling_corr(group['vol_tsrankT'], group['high_tsrankT'], T31_CORR)
        )

    alpha21['alpha21'] = -(
        alpha21.groupby('ts_code', sort=False)['rank_corrT']
        .transform(lambda s: s.rolling(T31_MAX).max())
    )

    alpha21 = alpha21[['trade_date', 'ts_code', 'alpha21']]
    return alpha21


def compute_alpha22(panel):
    """成交量与收盘位置相关性。"""
    T32 = 5

    alpha22 = panel[['trade_date', 'ts_code', 'high_hfq', 'low_hfq', 'close_hfq', 'volume']].copy()
    alpha22['close_position'] = (
        (2 * alpha22['close_hfq'] - alpha22['high_hfq'] - alpha22['low_hfq'])
        / (alpha22['high_hfq'] - alpha22['low_hfq']).replace(0, np.nan)
    )

    alpha22['alpha22'] = np.nan

    for _, group in alpha22.groupby('ts_code', sort=False):
        alpha22.loc[group.index, 'alpha22'] = rolling_corr(group['close_position'], group['volume'], T32)

    alpha22 = alpha22[['trade_date', 'ts_code', 'alpha22']]
    return alpha22


def _tradable_days(panel):
    return (panel['suspend'].eq(False) & panel['ST'].eq(False)).fillna(False)


def _intraday_return(panel):
    open_price = panel['open_hfq'].where(panel['open_hfq'].gt(0))
    return (panel['close_hfq'] / open_price - 1).where(_tradable_days(panel))


def _amount_shock(panel):
    amount = panel['amount'].where(_tradable_days(panel) & panel['amount'].gt(0))
    past_median = amount.groupby(panel['ts_code'], sort=False).transform(lambda s: s.shift(1).rolling(20).median())
    return np.log(amount / past_median)


def _tradable_close_returns(panel):
    returns = panel['return_close']
    return returns.where(_tradable_days(panel) & np.isfinite(returns))


def compute_alpha23(panel):
    """带符号的当日收盘价相对 VWAP 偏离。"""
    vwap = panel['vwap_hfq'].where(panel['vwap_hfq'].gt(0))
    deviation = (panel['close_hfq'] / vwap - 1).where(_tradable_days(panel))
    return panel[['trade_date', 'ts_code']].assign(alpha23=deviation)


def compute_alpha24(panel):
    """当日开盘至收盘收益率。"""
    return panel[['trade_date', 'ts_code']].assign(alpha24=_intraday_return(panel))


def compute_alpha25(panel):
    """近 10 日高开低收与低开高收的发生频率之差。"""
    close = panel['close_hfq'].where(_tradable_days(panel) & panel['close_hfq'].gt(0))
    previous_close = close.groupby(panel['ts_code'], sort=False).shift(1)
    overnight = panel['open_hfq'] / previous_close - 1
    intraday = _intraday_return(panel)
    high_open_reversal = (overnight.gt(0) & intraday.lt(0)).astype(float)
    low_open_reversal = (overnight.lt(0) & intraday.gt(0)).astype(float)
    reversals = (high_open_reversal - low_open_reversal).where(overnight.notna() & intraday.notna())
    frequency = reversals.groupby(panel['ts_code'], sort=False).transform(lambda s: s.rolling(10).mean())
    return panel[['trade_date', 'ts_code']].assign(alpha25=frequency)


def compute_alpha26(panel):
    """当日成交额相对前 20 个交易日成交额中位数的对数比值。"""
    return panel[['trade_date', 'ts_code']].assign(alpha26=_amount_shock(panel))


def compute_alpha27(panel):
    """日内收益率乘以成交额放量强度的正部。"""
    volume_conditioned_return = _intraday_return(panel) * _amount_shock(panel).clip(lower=0)
    return panel[['trade_date', 'ts_code']].assign(alpha27=volume_conditioned_return)


def compute_alpha28(panel):
    """近 3 日相对同行业其他股票的累计超额收益。"""
    returns = _tradable_close_returns(panel)
    industry = returns.groupby([panel['trade_date'], panel['l1_code']], sort=False)
    peer_count = industry.transform('count') - 1
    peer_return = (industry.transform('sum') - returns) / peer_count.where(peer_count.gt(0))
    relative_return = (returns - peer_return).groupby(panel['ts_code'], sort=False)
    cumulative_return = relative_return.transform(lambda s: s.rolling(3).sum())
    return panel[['trade_date', 'ts_code']].assign(alpha28=cumulative_return)


def compute_alpha29(panel):
    """近 20 日最大单日收盘收益率。"""
    returns = _tradable_close_returns(panel).groupby(panel['ts_code'], sort=False)
    return panel[['trade_date', 'ts_code']].assign(alpha29=returns.transform(lambda s: s.rolling(20).max()))


def compute_alpha30(panel):
    """近 20 日最小单日收盘收益率。"""
    returns = _tradable_close_returns(panel).groupby(panel['ts_code'], sort=False)
    return panel[['trade_date', 'ts_code']].assign(alpha30=returns.transform(lambda s: s.rolling(20).min()))


def compute_alpha31(panel):
    """近 20 日负收益平方和占全部收益平方和的比例。"""
    returns = _tradable_close_returns(panel)
    squares = returns.pow(2)
    downside = squares.where(returns.le(0), 0).where(returns.notna())
    downside_sum = downside.groupby(panel['ts_code'], sort=False).transform(lambda s: s.rolling(20).sum())
    total_sum = squares.groupby(panel['ts_code'], sort=False).transform(lambda s: s.rolling(20).sum())
    return panel[['trade_date', 'ts_code']].assign(alpha31=downside_sum / total_sum.where(total_sum.gt(0)))


def compute_alpha32(panel):
    """近 20 日开盘涨停与跌停的净频率，按有效交易日计。"""
    flags = panel[['open_limit_up', 'open_limit_down']].astype(float)
    valid = _tradable_days(panel) & flags.notna().all(axis=1)
    direction = (flags['open_limit_up'] - flags['open_limit_down']).where(valid, 0)
    net_count = direction.groupby(panel['ts_code'], sort=False).transform(lambda s: s.rolling(20).sum())
    valid_count = valid.groupby(panel['ts_code'], sort=False).transform(lambda s: s.rolling(20).sum())
    return panel[['trade_date', 'ts_code']].assign(alpha32=net_count / valid_count.where(valid_count.gt(0)))
