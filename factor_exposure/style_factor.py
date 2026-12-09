"""计算风格暴露的描述变量。"""
import numpy as np
import pandas as pd


def compute_style1(panel):
    """规模。"""
    style1 = panel[['trade_date','ts_code',"total_mv"]].copy()
    style1['style1'] = np.log(style1["total_mv"])

    style1 = style1[['trade_date','ts_code','style1']]
    return style1


def compute_style2(panel):
    """价值。"""
    style2 = panel[['trade_date', 'ts_code', 'pb']].copy()
    style2['style2'] = np.log1p(1.0 / style2['pb'])

    style2 = style2[['trade_date', 'ts_code', 'style2']]
    return style2


def compute_style3(panel):
    """销售收益率。"""
    style3 = panel[['trade_date', 'ts_code', 'ps_ttm']].copy()
    style3['style3'] = np.log1p(1.0 / style3['ps_ttm'].where(style3['ps_ttm'] > 0))

    style3 = style3[['trade_date', 'ts_code', 'style3']]
    return style3


def compute_style4(panel):
    """动量。"""
    MOM_WD = 60
    MOM_HF = 20
    MOM_SKIP = 10


    style4 = panel[["trade_date", "ts_code", "return_close"]].copy()
    style4["log_return_close"] = np.log1p(style4["return_close"])

    weights = 2.0 ** (-np.arange(MOM_WD) / MOM_HF)
    weights /= weights.sum()
    weights = weights[::-1]

    style4["style4"] = (
        style4
        .groupby("ts_code", sort=False)["log_return_close"]
        .transform(
            lambda s: s
            .shift(MOM_SKIP)
            .rolling(MOM_WD)
            .apply(lambda values: np.dot(values, weights), raw=True)
                )
        )

    style4 = style4[["trade_date", "ts_code", "style4"]]
    return style4


def compute_style5(panel):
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

    style5 = panel[["trade_date", "ts_code", "return_close"]].copy()

    style5["style5"] = (
        style5
        .groupby("ts_code", sort=False)["return_close"]
        .transform(lambda s: s.rolling(VOL_WD, min_periods=VOL_WD)
                    .apply(weighted_vol, raw=True))
    )

    style5 = style5[["trade_date", "ts_code", "style5"]]
    return style5


def compute_style6(panel, index):
    """市场敏感度。"""
    BETA_WD = 60
    BETA_HL = 20


    style6 = panel[['trade_date','ts_code',"return_close"]].copy()

    # 按交易日期匹配沪深 300 指数收益率
    index_return = index.set_index("trade_date")["return"]
    style6["index_return"] = style6["trade_date"].map(index_return)

    weights = 2.0 ** (-np.arange(BETA_WD, dtype=np.float64) / BETA_HL)
    weights /= weights.sum()

    stock_returns_all = style6["return_close"].to_numpy(dtype=np.float64)
    market_returns_all = style6["index_return"].to_numpy(dtype=np.float64)

    beta_values = np.full(len(style6), np.nan)

    for pos in style6.groupby(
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

    style6["style6"] = beta_values

    style6 = style6[['ts_code','trade_date','style6']]
    return style6


def compute_style7(panel):
    """流动性。"""
    T_LIQ = 60

    style7 = panel[['trade_date', 'ts_code', 'turnover_rate']].copy()

    style7["turnover_sumT"] = (
        style7.groupby("ts_code", sort=False)["turnover_rate"]
        .transform(lambda s: s.rolling(T_LIQ).sum())
    )

    style7["style7"] = np.log(
        style7["turnover_sumT"]
    )

    style7 = style7[['trade_date','ts_code', 'style7']]
    return style7


def compute_style8(panel, index):
    """市场下跌日的上涨比例。"""
    RESILIENCE_WD = 60

    style8 = panel[['trade_date', 'ts_code', 'open_hfq', 'close_hfq', 'suspend', 'ST']].copy()
    market = index.set_index('trade_date')
    style8['market_open'] = style8['trade_date'].map(market['open'])
    style8['market_close'] = style8['trade_date'].map(market['close'])

    valid = (
        style8[['open_hfq', 'close_hfq', 'market_open', 'market_close']].notna().all(axis=1)
        & style8['suspend'].eq(False)
        & style8['ST'].eq(False)
    )
    style8['market_down'] = (
        (style8['market_close'] < style8['market_open']).astype(float).where(valid)
    )
    style8['up_on_market_down'] = (
        (style8['close_hfq'] > style8['open_hfq']).astype(float)
        * style8['market_down']
    )

    style8['market_down_count'] = (
        style8.groupby('ts_code', sort=False)['market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    style8['up_on_market_down_count'] = (
        style8.groupby('ts_code', sort=False)['up_on_market_down']
        .transform(lambda s: s.rolling(RESILIENCE_WD).sum())
    )
    style8['style8'] = (
        style8['up_on_market_down_count']
        / style8['market_down_count'].where(style8['market_down_count'] > 0)
    )

    style8 = style8[['trade_date', 'ts_code', 'style8']]
    return style8
