import numpy as np

TOP_N = 30


def rank_candidates(predictions, eligible):
    ranked = (
        predictions.loc[eligible].rename('prediction').rename_axis('ts_code').reset_index()
        .sort_values(['prediction', 'ts_code'], ascending=[False, True])
    )
    return ranked['ts_code'].head(TOP_N)


def equal_targets(date, position, quotes, predictions, capital_available, *, buy_rate, sell_rate):
    held_quantities = position.set_index('ts_code')['quantity_hfq'].astype(float)
    locked_quantities = held_quantities.loc[~quotes.loc[held_quantities.index, 'can_sell']]
    target_quantities = locked_quantities.reindex(held_quantities.index, fill_value=0.0)

    held_limit_up = quotes['open_trade_status'].eq('limit_up') & quotes.index.isin(held_quantities.index)
    eligible = (
        (quotes['can_buy'] | held_limit_up) & ~quotes['forced_exit_blocked'] & quotes['ST'].eq(False)
        & ~quotes['delisting_period'] & predictions.notna()
    )
    selected_codes = rank_candidates(predictions, eligible)
    if not selected_codes.empty:
        locked_outside = locked_quantities.loc[locked_quantities.index.difference(selected_codes)]
        locked_value = (locked_outside * quotes.loc[locked_outside.index, 'last_valid_price']).sum()
        budget = max(0.0, capital_available - locked_value)
        raw_open = quotes.loc[selected_codes, 'open'].to_numpy()
        adjusted_open = quotes.loc[selected_codes, 'open_hfq'].to_numpy()
        old_quantities = held_quantities.reindex(selected_codes, fill_value=0).to_numpy()
        old_values = old_quantities * adjusted_open
        min_quantities = locked_quantities.reindex(selected_codes, fill_value=0).to_numpy()
        max_quantities = np.where(quotes.loc[selected_codes, 'can_buy'], np.inf, old_quantities)
        sellable_outside = held_quantities.index.difference(selected_codes).difference(locked_quantities.index)
        outside_sell_value = (held_quantities.loc[sellable_outside] * quotes.loc[sellable_outside, 'open_hfq']).sum()

        def allocate(per_stock_budget):
            shares = np.floor(per_stock_budget / raw_open)
            quantities = shares * (raw_open / adjusted_open)
            quantities = np.clip(quantities, min_quantities, max_quantities)
            quantities = np.where(
                np.isclose(quantities, old_quantities, rtol=0, atol=1e-10),
                old_quantities, quantities,
            )
            values = quantities * adjusted_open
            change = values - old_values
            fees = (
                buy_rate * np.maximum(change, 0).sum()
                + sell_rate * (np.maximum(-change, 0).sum() + outside_sell_value)
            )
            return quantities, values.sum() + fees

        # Find the largest common allotment up to the equal split.
        feasible_budget, budget_ceiling = 0.0, budget / len(selected_codes)
        quantities, required_cash = allocate(budget_ceiling)
        if required_cash > budget:
            for _ in range(50):
                trial_budget = (feasible_budget + budget_ceiling) / 2
                _, required_cash = allocate(trial_budget)
                if required_cash <= budget:
                    feasible_budget = trial_budget
                else:
                    budget_ceiling = trial_budget
            quantities, _ = allocate(feasible_budget)

        target_quantities = target_quantities.reindex(target_quantities.index.union(selected_codes), fill_value=0.0)
        target_quantities.loc[selected_codes] = quantities

    return target_quantities
