"""按日开盘回测逐步回归优化组合，保存账户、持仓和成交记录。"""
from dataclasses import dataclass, replace
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL = PROJECT_ROOT / 'data/processed/panel.parquet'
RESULTS = Path(__file__).resolve().parent

RETURN_OPEN_PRE_ALL = PROJECT_ROOT / 'return_pre/all_factor/return_open_pre_all.parquet'
RETURN_OPEN_PRE_STEPWISE = PROJECT_ROOT / 'return_pre/return_open_pre_stepwise.parquet'

BACKTEST_START = pd.Timestamp('20260501')
BACKTEST_END = pd.Timestamp('20261030')

# 初始资金
INITIAL_CAPITAL = 1000000.0

# 买卖费用
TRANSFER_FEE = 0.00001    # 过户费
STAMP_TAX = 0.0005        # 印花税
COMMISSION_RATE = 0.0001       # 佣金

BUY_RATE  = COMMISSION_RATE + TRANSFER_FEE                # 佣金 + 过户费
SELL_RATE = COMMISSION_RATE + TRANSFER_FEE + STAMP_TAX    # 佣金 + 过户费 + 印花税
BUY_SLIPPAGE_RATE = 0.0005                               # 买入滑点 5 bp
SELL_SLIPPAGE_RATE = 0.0005                             # 卖出滑点 5 bp
SLIPPAGE_RATES = (BUY_SLIPPAGE_RATE, SELL_SLIPPAGE_RATE)

# 风险窗口与惩罚强度
RISK_WINDOW = 120
MIN_PREDICTED_RETURN = 0.001
WEIGHT_L2_LAMBDA = 0.01  # 权重平方和惩罚
INDUSTRY_WEIGHT_CAP = 0.25
INDUSTRY_PENALTY_LAMBDA = 0.2  # 行业超限部分的平方惩罚
RISK_LAMBDA = 3


@dataclass
class MarketData:
    backtest_dates: pd.DatetimeIndex
    previous_trade_date: dict
    market_quotes: pd.DataFrame
    risk_returns: pd.DataFrame
    risk_history_complete: pd.DataFrame


def complete_risk_history(risk_returns, risk_window):
    return np.isfinite(risk_returns).rolling(risk_window).sum().eq(risk_window).shift(1, fill_value=False)


def load_market_data():
    panel = pd.read_parquet(PANEL, columns=
        ['trade_date', 'ts_code',
        'open',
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
    risk_returns = panel.pivot(index='trade_date', columns='ts_code', values='return_open').sort_index()
    risk_history_complete = complete_risk_history(risk_returns, RISK_WINDOW)
    market_quotes = panel.set_index(keys).sort_index()
    return MarketData(backtest_dates, previous_trade_date, market_quotes, risk_returns, risk_history_complete)


def update_position(date, position, quotes):
    """Mark holdings using prices known at the open."""
    quantities = position.set_index('ts_code')['quantity_hfq'].astype(float)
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
    return snapshot.rename_axis('ts_code').reset_index()[[
        'trade_date',           # 持仓快照日期
        'ts_code',              # 股票代码
        'quantity_hfq',         # 调仓后持仓的后复权合成数量
        'open_hfq',             # 当日后复权开盘价，停牌时为空
        'open_trade_status',    # 开盘状态（suspended、limit_up、limit_down、normal）
        'forced_exit_blocked',  # 当日强制卖出是否受阻
        'last_valid_price',     # 后复权估值价，非停牌用当日开盘价，停牌用此前最后有效收盘价
        'last_price_date',      # 估值价格对应的交易日
        'l1_code',              # 当日申万一级行业代码
    ]]


def make_trade_plan(date, held_quantities, target_quantities, quotes, reasons=None, *, slippage_rates=SLIPPAGE_RATES):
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
    buy_slippage_rate, sell_slippage_rate = slippage_rates
    plan['slippage_cost'] = plan['amount'] * np.where(is_buy, buy_slippage_rate, sell_slippage_rate)
    if reasons is None:
        plan['reason'] = pd.Series('rebalance', index=plan.index, dtype='object')
    else:
        plan['reason'] = reasons.reindex(plan.index).fillna('rebalance')
    return (
        plan.rename_axis('ts_code').reset_index()
        .assign(_is_buy=lambda d: d['side'].eq('buy'))
        .sort_values(['_is_buy', 'amount', 'ts_code'], ascending=[True, False, True])
        .drop(columns='_is_buy').reset_index(drop=True)
    )[[
        'trade_date',    # 成交日期
        'ts_code',       # 股票代码
        'side',          # 成交方向（buy 买入，sell 卖出）
        'quantity_hfq',  # 成交的后复权合成数量（正值）
        'price_hfq',     # 后复权开盘成交价
        'amount',        # 本笔成交额，不含费用（元）
        'fee',           # 本笔成交费用（元）
        'slippage_cost', # 按开盘参考成交额计算的滑点成本（元）
        'reason',        # 成交原因（常规调仓或强制退出）
    ]]


def execute_forced_exits(date, position, quotes, predictions,
                         cash, *, slippage_rates=SLIPPAGE_RATES):
    """Settle mandatory sales, including fees and slippage, before rebalancing."""
    held_quantities = position.set_index('ts_code')['quantity_hfq']
    held_quotes = quotes.reindex(held_quantities.index)
    reasons = pd.Series(index=held_quantities.index, dtype='object')
    missing_prediction = predictions.reindex(held_quantities.index).isna()
    reasons.loc[missing_prediction] = 'missing_prediction_exit'
    reasons.loc[held_quotes['ST'].eq(True)] = 'ST_exit'
    must_exit = reasons.notna()
    can_exit = must_exit & held_quotes['can_sell']
    blocked = must_exit & ~held_quotes['can_sell']
    quotes.loc[held_quantities.index[blocked], 'forced_exit_blocked'] = True
    target_quantities = held_quantities.copy()
    target_quantities.loc[can_exit] = 0.0
    plan = make_trade_plan(date, held_quantities, target_quantities, quotes, reasons, slippage_rates=slippage_rates)
    cash += (plan['amount'] - plan['fee'] - plan['slippage_cost']).sum()
    remaining = position.loc[~position['ts_code'].isin(held_quantities.index[can_exit])].copy()
    return remaining, cash, plan


def execute_trade_plan(date, target_quantities, plan, quotes, cash):
    """Execute ordinary sales and then buys, including fees and slippage."""
    buys = plan['side'].eq('buy')
    costs = plan['fee'] + plan['slippage_cost']
    cash_after_sales = cash + (plan.loc[~buys, 'amount'] - costs.loc[~buys]).sum()
    new_cash = cash_after_sales - (plan.loc[buys, 'amount'] + costs.loc[buys]).sum()
    if new_cash < -1e-6:
        raise RuntimeError(f'{date.date()}: 计入费用和滑点后资金不足，缺口 {-new_cash:.6f} 元')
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
    slippage_cost = daily_trades['slippage_cost'].sum()
    values = position['quantity_hfq'] * position['last_valid_price']
    suspended = position['open_trade_status'].eq('suspended')
    nonsuspend_value_after = values.loc[~suspended].sum()
    suspend_value = values.loc[suspended].sum()
    capital_before = account_before['capital_before']
    capital_after = cash + nonsuspend_value_after + suspend_value
    if not np.isclose(capital_after, capital_before - buy_fee - sell_fee - slippage_cost, rtol=1e-10, atol=1e-6):
        raise RuntimeError(f'{date.date()}: 调仓后总资产不等于调仓前总资产减费用和滑点成本')
    return {
        'trade_date': date, 'buy_amount': buy_amount, 'sell_amount': sell_amount,
        'buy_fee': buy_fee, 'sell_fee': sell_fee,
        'slippage_cost': slippage_cost,
        **account_before,
        'cash_after': cash,
        'nonsuspend_value_after': nonsuspend_value_after,
        'suspend_value': suspend_value, 'capital_after': capital_after,
        'turnover_rate': (buy_amount + sell_amount) / capital_before,
    }


def build_candidates(quotes, predictions, position, has_risk_history, risk_window, *,
                     min_predicted_return=MIN_PREDICTED_RETURN):
    """Include all eligible stocks and all adjustable existing holdings."""
    has_risk_history = has_risk_history.reindex(quotes.index, fill_value=False)
    held_codes = position['ts_code']
    held_limit_up = quotes['open_trade_status'].eq('limit_up') & quotes.index.isin(held_codes)
    eligible = (
        (quotes['can_buy'] | held_limit_up) & quotes['ST'].eq(False)
        & predictions.ge(min_predicted_return) & has_risk_history
    )
    eligible_codes = predictions.loc[eligible].index
    missing_history = ~has_risk_history.reindex(held_codes)
    if missing_history.any():
        missing = held_codes.loc[missing_history.to_numpy()].tolist()
        raise ValueError(f'可交易旧持仓缺少完整的 {risk_window} 日收益: {missing}')
    return pd.Index(sorted(set(eligible_codes) | set(held_codes)), name='ts_code')


def optimize_weights(predictions, old_weights, covariance, industry_matrix,
                     fixed_industry_weights, tradable_fraction, lower_weights, upper_weights, *,
                     buy_rate, sell_rate, slippage_rates=SLIPPAGE_RATES,
                     risk_lambda=RISK_LAMBDA, weight_l2_lambda=WEIGHT_L2_LAMBDA,
                     industry_weight_cap=INDUSTRY_WEIGHT_CAP, industry_penalty_lambda=INDUSTRY_PENALTY_LAMBDA):
    """Optimize remaining holdings after mandatory sales have been settled."""
    if min(risk_lambda, weight_l2_lambda, industry_penalty_lambda) < 0:
        raise ValueError("权重惩罚系数必须非负")
    weights = cp.Variable(len(predictions))
    weight_change = weights - old_weights
    buy_turnover = cp.sum(cp.pos(weight_change))
    sell_turnover = cp.sum(cp.pos(-weight_change))
    fee_fraction = buy_rate * buy_turnover + sell_rate * sell_turnover
    buy_slippage_rate, sell_slippage_rate = slippage_rates
    slippage_fraction = buy_slippage_rate * buy_turnover + sell_slippage_rate * sell_turnover
    execution_cost = fee_fraction + slippage_fraction
    portfolio_variance = cp.quad_form(weights, cp.psd_wrap(covariance))
    weight_penalty = weight_l2_lambda * cp.sum_squares(weights)
    industry_weights = fixed_industry_weights + industry_matrix @ weights
    industry_excess = cp.pos(industry_weights - industry_weight_cap)
    industry_penalty = industry_penalty_lambda * cp.sum_squares(industry_excess)
    problem = cp.Problem(
        cp.Maximize(predictions @ weights - execution_cost - risk_lambda * portfolio_variance - weight_penalty - industry_penalty),
        [weights >= lower_weights, weights <= upper_weights,
         cp.sum(weights) + execution_cost <= tradable_fraction],
    )
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9,
                  tol_feas=1e-10, max_iter=500)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f'组合优化失败: {problem.status}')
    return np.maximum(weights.value, 0.0)


def optimized_targets(date, position, quotes, predictions, capital_available, *,
                      market, risk_window, buy_rate, sell_rate, slippage_rates=SLIPPAGE_RATES,
                      min_predicted_return=MIN_PREDICTED_RETURN, risk_lambda=RISK_LAMBDA,
                      weight_l2_lambda=WEIGHT_L2_LAMBDA, industry_weight_cap=INDUSTRY_WEIGHT_CAP,
                      industry_penalty_lambda=INDUSTRY_PENALTY_LAMBDA):
    """Optimize only the remaining account, using capital after forced exits."""
    held_quantities = position.set_index('ts_code')['quantity_hfq']
    target_quantities = held_quantities.copy()
    is_fixed = (
        position['open_trade_status'].eq('suspended')
        | position['ts_code'].isin(quotes.index[quotes['forced_exit_blocked']])
    )
    candidate_codes = build_candidates(
        quotes, predictions, position.loc[~is_fixed], market.risk_history_complete.loc[date], risk_window,
        min_predicted_return=min_predicted_return,
    )
    if not candidate_codes.empty and capital_available > 0:
        unknown_industry = 'Unknown'
        fixed_positions = position.loc[is_fixed]
        fixed_values = fixed_positions['quantity_hfq'] * fixed_positions['last_valid_price']
        fixed_by_industry = fixed_values.groupby(fixed_positions['l1_code'].fillna(unknown_industry)).sum()
        industries = quotes.loc[candidate_codes, 'l1_code'].fillna(unknown_industry)
        industry_membership = pd.get_dummies(industries, dtype=float).T
        industry_matrix = industry_membership.to_numpy()
        history_end = market.risk_returns.index.get_loc(date)
        return_history = market.risk_returns.iloc[history_end - risk_window:history_end]
        covariance = return_history[candidate_codes].cov().to_numpy()
        old_quantities = held_quantities.reindex(candidate_codes, fill_value=0)
        raw_open = quotes.loc[candidate_codes, 'open']
        adjusted_open = quotes.loc[candidate_codes, 'open_hfq']
        old_weights = (old_quantities * adjusted_open / capital_available).to_numpy()
        can_buy = quotes.loc[candidate_codes, 'can_buy']
        can_sell = quotes.loc[candidate_codes, 'can_sell']
        lower_weights = np.where(can_sell, 0.0, old_weights)
        upper_weights = np.where(can_buy, 1.0, old_weights)
        fixed_industry_weights = fixed_by_industry.reindex(industry_membership.index, fill_value=0) / capital_available
        weights = optimize_weights(
            predictions.loc[candidate_codes].to_numpy(), old_weights,
            covariance, industry_matrix, fixed_industry_weights.to_numpy(),
            (capital_available - fixed_values.sum()) / capital_available,
            lower_weights, upper_weights, buy_rate=buy_rate, sell_rate=sell_rate,
            slippage_rates=slippage_rates, risk_lambda=risk_lambda, weight_l2_lambda=weight_l2_lambda,
            industry_weight_cap=industry_weight_cap, industry_penalty_lambda=industry_penalty_lambda,
        )
        target_quantities = target_quantities.reindex(target_quantities.index.union(candidate_codes), fill_value=0)
        target_amount = weights * capital_available
        shares = np.floor(target_amount / raw_open)
        quantities = shares * (raw_open / adjusted_open)
        quantities = quantities.clip(
            lower=old_quantities.where(~can_sell), upper=old_quantities.where(~can_buy),
        )
        target_quantities.loc[candidate_codes] = quantities.where(
            ~np.isclose(quantities, old_quantities, rtol=0, atol=1e-10), old_quantities,
        )
    return target_quantities


def run_optimized_backtest(
    return_open_pre, market, *, slippage_rates=SLIPPAGE_RATES, risk_window=RISK_WINDOW,
    min_predicted_return=MIN_PREDICTED_RETURN, risk_lambda=RISK_LAMBDA,
    weight_l2_lambda=WEIGHT_L2_LAMBDA, industry_weight_cap=INDUSTRY_WEIGHT_CAP,
    industry_penalty_lambda=INDUSTRY_PENALTY_LAMBDA,
):
    if risk_window < 2:
        raise ValueError('风险窗口至少需要两个交易日')
    if market.risk_returns.index.get_loc(market.backtest_dates[0]) < risk_window:
        raise ValueError('回测开始前不足风险估计所需的交易日历史')
    if risk_window != RISK_WINDOW:
        market = replace(market, risk_history_complete=complete_risk_history(market.risk_returns, risk_window))

    forecasts = (
        return_open_pre.set_index(['trade_date', 'ts_code'])['return_open_pre']
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
    )
    if not forecasts.index.is_unique:
        raise ValueError('预测存在重复的 trade_date、ts_code')
    signal_dates = forecasts.index.levels[0]
    cash = INITIAL_CAPITAL
    position = pd.DataFrame(columns=['ts_code', 'quantity_hfq'])
    account_rows, position_history, trade_history = [], [], []

    for date in market.backtest_dates:
        quotes = market.market_quotes.xs(date, level='trade_date').copy()
        position, quotes = update_position(date, position, quotes)
        account_before = summarize_before_rebalance(position, cash)
        signal_date = market.previous_trade_date[date]
        if signal_date not in signal_dates:
            raise ValueError(f'{date.date()}: 缺少前一交易日 {signal_date.date()} 的预测')
        predictions = forecasts.xs(signal_date, level='trade_date').reindex(quotes.index)
        if not predictions.notna().any():
            raise ValueError(f'{date.date()}: 前一交易日预测全部无效')
        position, cash, forced_trades = execute_forced_exits(
            date, position, quotes, predictions, cash, slippage_rates=slippage_rates,
        )
        capital_available = cash + (
            position['quantity_hfq'] * position['last_valid_price']
        ).sum()
        target_quantities = optimized_targets(
            date, position, quotes, predictions, capital_available,
            market=market, risk_window=risk_window, buy_rate=BUY_RATE, sell_rate=SELL_RATE,
            slippage_rates=slippage_rates, min_predicted_return=min_predicted_return,
            risk_lambda=risk_lambda, weight_l2_lambda=weight_l2_lambda,
            industry_weight_cap=industry_weight_cap, industry_penalty_lambda=industry_penalty_lambda,
        )
        held_quantities = position.set_index("ts_code")["quantity_hfq"]
        rebalance_trades = make_trade_plan(date, held_quantities, target_quantities, quotes, slippage_rates=slippage_rates)
        target_quantities = target_quantities.loc[target_quantities.gt(0)]
        position, cash = execute_trade_plan(
            date, target_quantities, rebalance_trades, quotes, cash,
        )
        daily_trades = pd.concat([forced_trades, rebalance_trades], ignore_index=True)
        account_rows.append(record_account(date, position, cash, daily_trades, account_before))
        position_history.append(position)
        trade_history.append(daily_trades)
        print(f'{date:%Y-%m-%d} 优化策略调仓完成', flush=True)

    account_columns = [
        'trade_date',               # 账户记录日期
        'buy_amount',               # 当日买入成交额，不含费用（元）
        'sell_amount',              # 当日卖出成交额，不含费用（元）
        'buy_fee',                  # 当日买入费用（元）
        'sell_fee',                 # 当日卖出费用（元）
        'slippage_cost',            # 当日买卖滑点成本（元）
        'cash_before',              # 当日交易前可用现金（元）
        'cash_after',               # 当日交易扣费后可用现金（元）
        'nonsuspend_value_before',  # 开盘估值后、交易前的非停牌持仓市值（元）
        'nonsuspend_value_after',   # 交易后非停牌持仓市值，按开盘价估值（元）
        'suspend_value',            # 开盘估值后的停牌持仓市值，交易前后共用（元）
        'capital_before',           # 开盘估值后、交易前的总资产（元）
        'capital_after',            # 交易扣费后总资产（元）
        'turnover_rate',            # 双边换手率，买卖成交额之和除以调仓前总资产
    ]
    return {
        'account_record': pd.DataFrame(account_rows, columns=account_columns),
        'position_record': pd.concat(position_history, ignore_index=True),
        'trade_record': pd.concat(trade_history, ignore_index=True),
    }


def main():
    market = load_market_data()
    return_open_pre_stepwise = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)
    result = run_optimized_backtest(return_open_pre_stepwise, market)

    for table_name, table in result.items():
        table.to_parquet(RESULTS / f'{table_name}.parquet', index=False)


if __name__ == "__main__":
    main()
