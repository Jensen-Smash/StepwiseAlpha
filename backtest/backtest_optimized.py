import cvxpy as cp
import numpy as np
import pandas as pd

MIN_PREDICTED_RETURN = 0.001
WEIGHT_L2_LAMBDA = 0.01  # 权重平方和惩罚
INDUSTRY_WEIGHT_CAP = 0.25
INDUSTRY_PENALTY_LAMBDA = 0.2  # 行业超限部分的平方惩罚
RISK_LAMBDA = 3
UNKNOWN_INDUSTRY = 'Unknown'


def build_candidates(quotes, predictions, position, has_risk_history, risk_window):
    """Include all eligible stocks and all adjustable existing holdings."""
    has_risk_history = has_risk_history.reindex(quotes.index, fill_value=False)
    held_codes = position['ts_code']
    held_limit_up = quotes['open_trade_status'].eq('limit_up') & quotes.index.isin(held_codes)
    eligible = (
        (quotes['can_buy'] | held_limit_up) & quotes['ST'].eq(False) & ~quotes['delisting_period']
        & predictions.ge(MIN_PREDICTED_RETURN) & has_risk_history
    )
    eligible_codes = predictions.loc[eligible].index
    missing_history = ~has_risk_history.reindex(held_codes)
    if missing_history.any():
        missing = held_codes.loc[missing_history.to_numpy()].tolist()
        raise ValueError(f'可交易旧持仓缺少完整的 {risk_window} 日收益: {missing}')
    return pd.Index(sorted(set(eligible_codes) | set(held_codes)), name='ts_code')


def optimize_weights(predictions, old_weights, covariance, industry_matrix,
                     fixed_industry_weights, tradable_fraction, lower_weights, upper_weights, *, buy_rate, sell_rate):
    """Optimize remaining holdings after mandatory sales have been settled."""
    if WEIGHT_L2_LAMBDA < 0 or INDUSTRY_PENALTY_LAMBDA < 0:
        raise ValueError("权重惩罚系数必须非负")
    weights = cp.Variable(len(predictions))
    weight_change = weights - old_weights
    fee_fraction = (buy_rate * cp.sum(cp.pos(weight_change))
            + sell_rate * cp.sum(cp.pos(-weight_change)))
    portfolio_variance = cp.quad_form(weights, cp.psd_wrap(covariance))
    weight_penalty = WEIGHT_L2_LAMBDA * cp.sum_squares(weights)
    industry_weights = fixed_industry_weights + industry_matrix @ weights
    industry_excess = cp.pos(industry_weights - INDUSTRY_WEIGHT_CAP)
    industry_penalty = INDUSTRY_PENALTY_LAMBDA * cp.sum_squares(industry_excess)
    problem = cp.Problem(
        cp.Maximize(predictions @ weights - fee_fraction - RISK_LAMBDA * portfolio_variance - weight_penalty - industry_penalty),
        [weights >= lower_weights, weights <= upper_weights,
         cp.sum(weights) + fee_fraction <= tradable_fraction],
    )
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9,
                  tol_feas=1e-10, max_iter=500)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f'组合优化失败: {problem.status}')
    return np.maximum(weights.value, 0.0)


def optimized_targets(date, position, quotes, predictions, capital_available, *, market, risk_window, buy_rate, sell_rate):
    """Optimize only the remaining account, using capital after forced-exit fees."""
    held_quantities = position.set_index('ts_code')['quantity_hfq']
    target_quantities = held_quantities.copy()
    is_fixed = (
        position['open_trade_status'].eq('suspended')
        | position['ts_code'].isin(quotes.index[quotes['forced_exit_blocked']])
    )
    candidate_codes = build_candidates(quotes, predictions, position.loc[~is_fixed], market.risk_history_complete.loc[date], risk_window)
    if not candidate_codes.empty and capital_available > 0:
        fixed_positions = position.loc[is_fixed]
        fixed_values = fixed_positions['quantity_hfq'] * fixed_positions['last_valid_price']
        fixed_by_industry = fixed_values.groupby(fixed_positions['l1_code'].fillna(UNKNOWN_INDUSTRY)).sum()
        industries = quotes.loc[candidate_codes, 'l1_code'].fillna(UNKNOWN_INDUSTRY)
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
