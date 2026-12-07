from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .performance import compare_performance, format_summary
    from .plots import plot_backtest
else:
    from performance import compare_performance, format_summary
    from plots import plot_backtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / 'backtest'
INDEX = PROJECT_ROOT / 'data/processed/index.parquet'

STRATEGIES = {
    'all_equal': 'all 等权',
    'stepwise_equal': 'stepwise 等权',
    'stepwise_optimized': 'stepwise 优化',
}
BENCHMARK_NAME = '沪深 300 指数'


def prepare_performance_inputs(strategies, benchmark_open):
    if not strategies:
        raise ValueError('至少传入一个策略名称和回测结果')

    accounts = {}
    for strategy_name, records in strategies.items():
        if strategy_name in accounts or strategy_name == BENCHMARK_NAME:
            raise ValueError(f'策略名称重复或与指数名称冲突: {strategy_name}')
        account = records.set_index('trade_date').sort_index()
        if account.empty:
            raise ValueError(f'{strategy_name}: 账户记录为空')
        initial_capital = account['capital_before'].iloc[0]
        if not np.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError(f'{strategy_name}: 首日调仓前资产必须为有限正数')
        if not account.index.is_unique:
            raise ValueError(f'{strategy_name}: 账户记录存在重复的 trade_date')
        if accounts and not account.index.equals(next(iter(accounts.values())).index):
            raise ValueError(f'{strategy_name}: 交易日期与其他策略不一致')
        accounts[strategy_name] = account

    comparison_dates = next(iter(accounts.values())).index
    index_open = benchmark_open.reindex(comparison_dates)
    if index_open.isna().any():
        raise ValueError('沪深 300 开盘点位未覆盖全部回测日期')
    nav = pd.DataFrame({
        name: account['capital_before'] / account['capital_before'].iloc[0]
        for name, account in accounts.items()
    })
    nav[BENCHMARK_NAME] = index_open / index_open.iloc[0]
    daily_returns = nav.pct_change(fill_method=None).iloc[1:]
    drawdown = nav / nav.cummax().clip(lower=1.0) - 1.0
    turnover = pd.DataFrame({name: a['turnover_rate'] for name, a in accounts.items()})
    return accounts, nav, daily_returns, drawdown, turnover


def main():
    benchmark_open = pd.read_parquet(INDEX, columns=['trade_date', 'open']).set_index('trade_date')['open']
    strategies = {
        name: pd.read_parquet(RESULTS / strategy_id / 'account_record.parquet')
        for strategy_id, name in STRATEGIES.items()
    }
    accounts, nav, returns, drawdown, turnover = prepare_performance_inputs(
        strategies, benchmark_open
    )
    summary = compare_performance(accounts, nav, returns, drawdown, turnover)
    print(format_summary(summary))
    plot_backtest(nav, drawdown, turnover, BENCHMARK_NAME)


if __name__ == '__main__':
    main()
