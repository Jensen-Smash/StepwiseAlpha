"""按日开盘执行三组回测并保存账户、持仓和成交记录。"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from .backtest_equal import equal_targets
    from .backtest_optimized import optimized_targets
else:
    from backtest_equal import equal_targets
    from backtest_optimized import optimized_targets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
RESULTS = PROJECT_ROOT / 'backtest'

RETURN_OPEN_PRE_ALL = PROJECT_ROOT / 'return_pre/all_factor/return_open_pre_all.parquet'
RETURN_OPEN_PRE_STEPWISE = PROJECT_ROOT / 'return_pre/stepwise_factor/return_open_pre_stepwise.parquet'

BACKTEST_START = pd.Timestamp('20260501')
BACKTEST_END = pd.Timestamp('20260731')

# 初始资金
INITIAL_CAPITAL = 1000000.0

# 买卖费用
TRANSFER_FEE = 0.00001    # 过户费
STAMP_TAX = 0.0005        # 印花税
COMMISSION_RATE = 0.0001       # 佣金

BUY_RATE  = COMMISSION_RATE + TRANSFER_FEE                # 佣金 + 过户费
SELL_RATE = COMMISSION_RATE + TRANSFER_FEE + STAMP_TAX    # 佣金 + 过户费 + 印花税

# 风险窗口与惩罚强度
RISK_WINDOW = 120


DELISTING_PERIODS = {
    '000622.SZ': ('2025-06-25', '2025-07-15'),
    '600387.SH': ('2025-06-16', '2025-07-04'),
    '002750.SZ': ('2025-06-06', '2025-06-26'),
    '600225.SH': ('2025-02-07', '2025-02-27'),
    '300379.SZ': ('2025-12-30', '2026-01-21'),
    '300630.SZ': ('2025-04-28', '2025-05-21'),
    '300208.SZ': ('2025-06-30', '2025-07-18'),
    '301139.SZ': ('2026-09-30', '2026-10-27'),
}
SHARE_EXCHANGE_EVENTS = [
    ('601995.SH', pd.Timestamp('2026-10-19'), pd.Timestamp('2026-10-29'),
     {'601059.SH': 0.5210, '601198.SH': 0.4376}),
    ('600150.SH', pd.Timestamp('2025-09-05'), pd.Timestamp('2025-09-16'),
     {'601989.SH': 0.1339}),
]

POSITION_COLS = [
    'trade_date',           # 持仓快照日期
    'ts_code',              # 股票代码
    'quantity_hfq',         # 调仓后持仓的后复权合成数量
    'open_hfq',             # 当日后复权开盘价，停牌时为空
    'open_trade_status',    # 开盘状态（suspended、limit_up、limit_down、normal）
    'forced_exit_blocked',  # 当日强制卖出是否受阻
    'last_valid_price',     # 后复权估值价，非停牌用当日开盘价，停牌用此前最后有效收盘价
    'last_price_date',      # 估值价格对应的交易日
    'l1_code',              # 当日申万一级行业代码
]

ACCOUNT_COLS = [
    'trade_date',               # 账户记录日期
    'buy_amount',               # 当日买入成交额，不含费用（元）
    'sell_amount',              # 当日卖出成交额，不含费用（元）
    'buy_fee',                  # 当日买入费用（元）
    'sell_fee',                 # 当日卖出费用（元）
    'cash_before',              # 当日交易前可用现金（元）
    'cash_after',               # 当日交易扣费后可用现金（元）
    'nonsuspend_value_before',  # 开盘估值后、交易前的非停牌持仓市值（元）
    'nonsuspend_value_after',   # 交易后非停牌持仓市值，按开盘价估值（元）
    'suspend_value',            # 开盘估值后的停牌持仓市值，交易前后共用（元）
    'capital_before',           # 开盘估值后、交易前的总资产（元）
    'capital_after',            # 交易扣费后总资产（元）
    'turnover_rate',            # 双边换手率，买卖成交额之和除以调仓前总资产
]

TRADE_COLS = [
    'trade_date',    # 成交日期
    'ts_code',       # 股票代码
    'side',          # 成交方向（buy 买入，sell 卖出）
    'quantity_hfq',  # 成交的后复权合成数量（正值）
    'price_hfq',     # 后复权开盘成交价
    'amount',        # 本笔成交额，不含费用（元）
    'fee',           # 本笔成交费用（元）
    'reason',        # 成交原因（常规调仓或强制退出）
]


@dataclass
class MarketData:
    backtest_dates: pd.DatetimeIndex
    previous_trade_date: dict
    market_quotes: pd.DataFrame
    risk_returns: pd.DataFrame
    risk_history_complete: pd.DataFrame


def load_market_data():
    panel = pd.read_parquet(PANEL, columns=
        ['trade_date', 'ts_code',
        'open', 'close', 
        'open_hfq', 'close_hfq', 
        'return_open', 'ST', 'suspend', 'open_limit_up', 'open_limit_down', 'l1_code',]
        ).sort_values(['ts_code', 'trade_date']).reset_index(drop=True)

    keys = ['trade_date', 'ts_code']
    calendar = pd.DatetimeIndex(panel['trade_date'].unique()).sort_values()
    backtest_dates = calendar[(calendar >= BACKTEST_START) & (calendar <= BACKTEST_END)]
    if backtest_dates.empty:
        raise ValueError('回测区间内没有交易日')
    previous_trade_date = dict(zip(calendar[1:], calendar[:-1]))

    active = panel['trade_date'].isin(backtest_dates) & panel['suspend'].eq(False)
    opening_prices = panel.loc[active, ['open', 'open_hfq']]
    if not (np.isfinite(opening_prices) & opening_prices.gt(0)).all(axis=None):
        raise ValueError('回测区间内的非停牌股票存在无效开盘价')
    if panel.loc[active, ['open_limit_up', 'open_limit_down']].isna().any(axis=None):
        raise ValueError('回测区间内的非停牌股票缺少涨跌停标记')
    del active, opening_prices

    valid_close = panel['close_hfq'].where(
        np.isfinite(panel['close_hfq']) & panel['close_hfq'].gt(0)
    )
    panel['previous_close'] = valid_close.groupby(panel['ts_code'], sort=False).transform(
        lambda s: s.ffill().shift(1)
    )
    close_date = panel['trade_date'].where(valid_close.notna())
    panel['previous_close_date'] = close_date.groupby(panel['ts_code'], sort=False).transform(
        lambda s: s.ffill().shift(1)
    )
    panel['delisting_period'] = False
    for code, (start, end) in DELISTING_PERIODS.items():
        panel.loc[
            panel['ts_code'].eq(code) & panel['trade_date'].between(start, end),
            'delisting_period',
        ] = True
    risk_returns = panel.pivot(index='trade_date', columns='ts_code', values='return_open').sort_index()
    risk_history_complete = (
        np.isfinite(risk_returns).rolling(RISK_WINDOW).sum().eq(RISK_WINDOW).shift(1, fill_value=False)
    )
    market_quotes = panel.set_index(keys).sort_index()
    return MarketData(backtest_dates, previous_trade_date, market_quotes, risk_returns, risk_history_complete)


def update_position(date, position, quotes, market_quotes):
    """Apply share exchanges, then mark holdings using prices known at the open."""
    quantities = position.set_index('ts_code')['quantity_hfq'].astype(float).copy()
    for replacement_code, delist_date, listing_date, ratios in SHARE_EXCHANGE_EVENTS:
        exchanging = quantities.index.intersection(list(ratios))
        if date < delist_date or exchanging.empty:
            continue
        for code in exchanging:
            history = market_quotes.xs(code, level='ts_code').loc[lambda d: d.index < delist_date]
            last_quote = history.loc[history['close'].gt(0) & history['close_hfq'].gt(0)].iloc[-1]
            if date < listing_date:
                quotes.loc[code] = last_quote
                quotes.loc[code, ['suspend', 'previous_close', 'previous_close_date']] = [
                    True, last_quote['close_hfq'], last_quote.name,
                ]
                continue
            old_quantity = quantities.pop(code)
            target_quote = quotes.loc[replacement_code]
            old_adjustment = last_quote['close_hfq'] / last_quote['close']
            target_adjustment = target_quote['open_hfq'] / target_quote['open']
            new_quantity = old_quantity * old_adjustment * ratios[code] / target_adjustment
            quantities.loc[replacement_code] = quantities.get(replacement_code, 0.0) + new_quantity

    is_open = quotes['suspend'].eq(False)
    quotes['open_trade_status'] = np.where(quotes['suspend'].eq(True), 'suspended', 'normal')
    limit_flags = quotes.loc[is_open, ['open_limit_up', 'open_limit_down']]
    quotes.loc[limit_flags.index[limit_flags['open_limit_up']], 'open_trade_status'] = 'limit_up'
    quotes.loc[limit_flags.index[limit_flags['open_limit_down']], 'open_trade_status'] = 'limit_down'
    quotes['can_buy'] = is_open & quotes['open_trade_status'].ne('limit_up')
    quotes['can_sell'] = is_open & quotes['open_trade_status'].ne('limit_down')
    quotes['forced_exit_blocked'] = False
    missing_quotes = quantities.index.difference(quotes.index)
    if not missing_quotes.empty:
        raise ValueError(f'{date.date()}: 持仓缺少行情: {missing_quotes.tolist()}')
    quotes['last_valid_price'] = quotes['open_hfq'].where(
        is_open, quotes['previous_close']
    )
    quotes['last_price_date'] = pd.Series(date, index=quotes.index).where(
        is_open, quotes['previous_close_date']
    )
    quotes.loc[~is_open, 'open_hfq'] = np.nan
    if not np.isfinite(quotes.loc[quantities.index, 'last_valid_price']).all():
        raise ValueError(f'{date.date()}: 冻结持仓缺少有效历史估值价')
    return make_position(date, quantities, quotes), quotes


def make_position(date, quantities, quotes):
    """Record quantities and their opening valuation."""
    snapshot = quotes.reindex(quantities.index)[[
        'open_hfq', 'open_trade_status', 'forced_exit_blocked',
        'last_valid_price', 'last_price_date', 'l1_code',
    ]].copy()
    snapshot['quantity_hfq'] = quantities
    snapshot['trade_date'] = date
    return snapshot.rename_axis('ts_code').reset_index()[POSITION_COLS]


def make_trade_plan(date, held_quantities, target_quantities, quotes, reasons=None):
    """Convert target quantities to actual trades, ordered sales before buys."""
    changes = target_quantities - held_quantities.reindex(target_quantities.index, fill_value=0)
    changes = changes.loc[changes.ne(0)]
    is_buy = changes.gt(0)
    plan = pd.DataFrame(index=changes.index)
    plan['trade_date'] = date
    plan['side'] = np.where(is_buy, 'buy', 'sell')
    plan['quantity_hfq'] = changes.abs()
    plan['price_hfq'] = quotes['open_hfq'].reindex(plan.index)
    plan['amount'] = plan['quantity_hfq'] * plan['price_hfq']
    plan['fee'] = plan['amount'] * np.where(is_buy, BUY_RATE, SELL_RATE)
    if reasons is None:
        plan['reason'] = pd.Series('rebalance', index=plan.index, dtype='object')
    else:
        plan['reason'] = reasons.reindex(plan.index).fillna('rebalance')
    return (
        plan.rename_axis('ts_code').reset_index()
        .assign(_is_buy=lambda d: d['side'].eq('buy'))
        .sort_values(['_is_buy', 'amount', 'ts_code'], ascending=[True, False, True])
        .drop(columns='_is_buy').reset_index(drop=True)
    )[TRADE_COLS]


def execute_forced_exits(date, position, quotes, predictions,
                         cash):
    """Sell mandatory exits and pay their fees before rebalancing."""
    held_quantities = position.set_index('ts_code')['quantity_hfq']
    held_quotes = quotes.reindex(held_quantities.index)
    reasons = pd.Series(index=held_quantities.index, dtype='object')
    missing_prediction = predictions.reindex(held_quantities.index).isna()
    reasons.loc[missing_prediction] = 'missing_prediction_exit'
    reasons.loc[held_quotes['ST'].eq(True)] = 'ST_exit'
    reasons.loc[held_quotes['delisting_period']] = 'delisting_exit'
    must_exit = reasons.notna()
    can_exit = must_exit & held_quotes['can_sell']
    blocked = must_exit & ~held_quotes['can_sell']
    quotes.loc[held_quantities.index[blocked], 'forced_exit_blocked'] = True
    target_quantities = held_quantities.copy()
    target_quantities.loc[can_exit] = 0.0
    plan = make_trade_plan(date, held_quantities, target_quantities, quotes, reasons)
    cash += (plan['amount'] - plan['fee']).sum()
    remaining = position.loc[~position['ts_code'].isin(held_quantities.index[can_exit])].copy()
    return remaining, cash, plan


def execute_trade_plan(date, target_quantities, plan, quotes, cash):
    """Execute ordinary sales and then buys, both with their actual fees."""
    buys = plan['side'].eq('buy')
    cash_after_sales = cash + (plan.loc[~buys, 'amount'] - plan.loc[~buys, 'fee']).sum()
    new_cash = cash_after_sales - (plan.loc[buys, 'amount'] + plan.loc[buys, 'fee']).sum()
    if new_cash < -1e-6:
        raise RuntimeError(f'{date.date()}: 含买卖费用的交易计划资金不足，缺口 {-new_cash:.6f} 元')
    new_cash = max(new_cash, 0.0)  # Only removes floating-point roundoff.
    return make_position(date, target_quantities, quotes), new_cash


def summarize_before_rebalance(position, cash_before):
    values = position['quantity_hfq'] * position['last_valid_price']
    suspended = position['open_trade_status'].eq('suspended')
    return {
        'cash_before': cash_before,
        'nonsuspend_value_before': values.loc[~suspended].sum(),
        'capital_before': cash_before + values.sum(),
    }


def record_account(date, position, cash, daily_trades, account_before):
    """Aggregate both trading stages and verify the full day's cash accounting."""
    buys = daily_trades['side'].eq('buy')
    buy_amount = daily_trades.loc[buys, 'amount'].sum()
    sell_amount = daily_trades.loc[~buys, 'amount'].sum()
    buy_fee = daily_trades.loc[buys, 'fee'].sum()
    sell_fee = daily_trades.loc[~buys, 'fee'].sum()
    values = position['quantity_hfq'] * position['last_valid_price']
    suspended = position['open_trade_status'].eq('suspended')
    nonsuspend_value_after = values.loc[~suspended].sum()
    suspend_value = values.loc[suspended].sum()
    capital_before = account_before['capital_before']
    capital_after = cash + nonsuspend_value_after + suspend_value
    if not np.isclose(capital_after, capital_before - buy_fee - sell_fee, rtol=1e-10, atol=1e-6):
        raise RuntimeError(f'{date.date()}: 调仓后总资产不等于调仓前总资产减实际费用')
    return {
        'trade_date': date, 'buy_amount': buy_amount, 'sell_amount': sell_amount,
        'buy_fee': buy_fee, 'sell_fee': sell_fee,
        **account_before,
        'cash_after': cash,
        'nonsuspend_value_after': nonsuspend_value_after,
        'suspend_value': suspend_value, 'capital_after': capital_after,
        'turnover_rate': (buy_amount + sell_amount) / capital_before,
    }


def run_strategy(return_open_pre, build_targets, market, *, require_valid_predictions=False):
    forecasts = (
        return_open_pre.set_index(['trade_date', 'ts_code'])['return_open_pre']
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
    )
    if not forecasts.index.is_unique:
        raise ValueError('预测存在重复的 trade_date、ts_code')
    signal_dates = forecasts.index.levels[0]
    cash = INITIAL_CAPITAL
    position = pd.DataFrame(columns=POSITION_COLS)
    account_rows, position_history, trade_history = [], [], []

    for date in market.backtest_dates:
        quotes = market.market_quotes.xs(date, level='trade_date').copy()
        position, quotes = update_position(date, position, quotes, market.market_quotes)
        account_before = summarize_before_rebalance(position, cash)
        signal_date = market.previous_trade_date[date]
        if signal_date not in signal_dates:
            raise ValueError(f'{date.date()}: 缺少前一交易日 {signal_date.date()} 的预测')
        predictions = forecasts.xs(signal_date, level='trade_date').reindex(quotes.index)
        if require_valid_predictions and not predictions.notna().any():
            raise ValueError(f'{date.date()}: 前一交易日预测全部无效')
        position, cash, forced_trades = execute_forced_exits(
            date, position, quotes, predictions, cash,
        )
        capital_available = cash + (
            position['quantity_hfq'] * position['last_valid_price']
        ).sum()
        target_quantities = build_targets(
            date, position, quotes, predictions,
            capital_available,
        )
        held_quantities = position.set_index("ts_code")["quantity_hfq"]
        rebalance_trades = make_trade_plan(date, held_quantities, target_quantities, quotes)
        target_quantities = target_quantities.loc[target_quantities.gt(0)]
        position, cash = execute_trade_plan(
            date, target_quantities, rebalance_trades, quotes, cash,
        )
        daily_trades = pd.concat([forced_trades, rebalance_trades], ignore_index=True)
        account_rows.append(record_account(date, position, cash, daily_trades, account_before))
        position_history.append(position)
        trade_history.append(daily_trades)

    return {
        'account_record': pd.DataFrame(account_rows, columns=ACCOUNT_COLS),
        'position_record': pd.concat(position_history, ignore_index=True),
        'trade_record': pd.concat(trade_history, ignore_index=True),
    }


def run_equal_backtest(return_open_pre, market):
    build_targets = partial(equal_targets, buy_rate=BUY_RATE, sell_rate=SELL_RATE)
    return run_strategy(return_open_pre, build_targets, market)


def run_optimized_backtest(return_open_pre, market):
    if market.risk_returns.index.get_loc(market.backtest_dates[0]) < RISK_WINDOW:
        raise ValueError('回测开始前不足风险估计所需的交易日历史')
    build_targets = partial(optimized_targets, market=market, risk_window=RISK_WINDOW,
                            buy_rate=BUY_RATE, sell_rate=SELL_RATE)
    return run_strategy(return_open_pre, build_targets, market, require_valid_predictions=True)


def main():
    market = load_market_data()
    return_open_pre_all = pd.read_parquet(RETURN_OPEN_PRE_ALL)
    return_open_pre_stepwise = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)

    strategy_results = {
        'all_equal': run_equal_backtest(return_open_pre_all, market),
        'stepwise_equal': run_equal_backtest(return_open_pre_stepwise, market),
        'stepwise_optimized': run_optimized_backtest(return_open_pre_stepwise, market),
    }

    for strategy_id, result in strategy_results.items():
        output_dir = RESULTS / strategy_id
        output_dir.mkdir(parents=True, exist_ok=True)
        for table_name, table in result.items():
            table.to_parquet(output_dir / f'{table_name}.parquet', index=False)


if __name__ == "__main__":
    main()
