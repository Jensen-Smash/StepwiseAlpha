from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACCOUNT_RECORD = PROJECT_ROOT / 'backtest/account_record.parquet'
PLOT_DIR = Path(__file__).resolve().parent
INDEX = PROJECT_ROOT / 'data/processed/index.parquet'

STRATEGY_NAME = '逐步回归策略'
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


def compare_performance(accounts, nav, daily_returns, drawdown, turnover):
    intervals = len(nav) - 1

    def metrics(name):
        returns = daily_returns[name]
        daily_std = returns.std(ddof=1)
        return pd.Series({
            '累计收益': nav[name].iloc[-1] - 1,
            '年化收益': nav[name].iloc[-1] ** (252 / intervals) - 1 if intervals > 0 else np.nan,
            '年化波动率': daily_std * np.sqrt(252),
            '夏普比率': returns.mean() / daily_std * np.sqrt(252) if daily_std > 0 else np.nan,
            '最大回撤': drawdown[name].min(),
            '最大单日收益': returns.max(),
            '最大单日回撤': returns.clip(upper=0).min(),
        })

    summary = pd.DataFrame({name: metrics(name) for name in nav})
    summary.loc['累计费用（元）'] = [
        (account['buy_fee'] + account['sell_fee']).sum() for account in accounts.values()
    ] + [0.0]
    summary.loc['累计滑点成本（元）'] = [
        account['slippage_cost'].sum(min_count=1) if 'slippage_cost' in account else np.nan
        for account in accounts.values()
    ] + [np.nan]
    summary.loc['平均换手率'] = turnover.mean().tolist() + [np.nan]
    summary.loc['平均现金占比'] = [
        (account['cash_after'] / account['capital_after']).mean() for account in accounts.values()
    ] + [np.nan]
    summary.loc['平均冻结持仓比例'] = [
        (account['suspend_value'] / account['capital_before']).mean() for account in accounts.values()
    ] + [np.nan]
    summary.loc['期末冻结市值（元）'] = [
        account['suspend_value'].iloc[-1] for account in accounts.values()
    ] + [np.nan]
    summary.index.name = '指标'
    return summary


def format_summary(summary):
    formatted = summary.astype(object)
    for metric in summary.index:
        pattern = '{:,.2f}' if '（元）' in metric else '{:.3f}' if metric == '夏普比率' else '{:.2%}'
        formatted.loc[metric] = summary.loc[metric].map(
            lambda value: '—' if pd.isna(value) else pattern.format(value)
        )
    return formatted.to_string()


def plot_backtest(nav, drawdown, turnover, benchmark_name, *, output_dir=PLOT_DIR, show=True):
    trading_dates = nav.index.union(drawdown.index).union(turnover.index).sort_values()
    date_ticks = np.arange(len(trading_dates))
    date_labels = trading_dates.astype(str)
    figure_width = max(10, 1 + 0.14 * len(trading_dates))
    if len(turnover.columns) > 1:
        # Keep daily observations while spacing labels for comparison charts.
        date_ticks = np.linspace(0, len(trading_dates) - 1, min(12, len(trading_dates)), dtype=int)
        date_labels = date_labels[date_ticks]
        figure_width = 12
    if len(turnover.columns) <= 10:
        palette = plt.get_cmap('tab10').colors[:len(turnover.columns)]
    else:
        palette = plt.get_cmap('turbo')(np.linspace(0.05, 0.95, len(turnover.columns)))
    colors = dict(zip(turnover.columns, palette))
    colors[benchmark_name] = '#64748b'
    plt.rcParams.update({
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False, 'font.size': 10,
    })

    def draw_lines(ax, data):
        positions = trading_dates.get_indexer(data.index)
        for name in data:
            ax.plot(
                positions, data[name], label=name, color=colors[name],
                linestyle='--' if name == benchmark_name else '-', linewidth=1.2,
            )
        ax.grid(alpha=0.2)
        ax.margins(x=0.01)

    fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(figure_width, 6), layout='constrained')
    draw_lines(upper, nav)
    draw_lines(lower, drawdown)
    upper.set_ylabel('净值')
    upper.axhline(1, color='#94a3b8', linewidth=0.8)
    upper.legend(frameon=False, ncol=len(nav.columns), loc="lower left", bbox_to_anchor=(0, 1))
    lower.set(xlabel='交易日期', ylabel='回撤')
    lower.set_xticks(date_ticks, date_labels, rotation=0 if len(turnover.columns) > 1 else 90, fontsize=8)
    lower.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output_dir / 'nav_drawdown.png', dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(figure_width, 3.8), layout='constrained')
    draw_lines(ax, turnover)
    ax.set(xlabel='交易日期', ylabel='双边换手率', ylim=(0, None))
    ax.set_xticks(date_ticks, date_labels, rotation=0 if len(turnover.columns) > 1 else 90, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=len(turnover.columns), loc="lower left", bbox_to_anchor=(0, 1))
    fig.savefig(output_dir / 'turnover.png', dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def report_performance(strategies, *, output_dir=PLOT_DIR, show=False):
    """比较各策略账户表与沪深 300 指数，打印绩效并保存图表。"""
    benchmark_open = pd.read_parquet(INDEX, columns=['trade_date', 'open']).set_index('trade_date')['open']
    accounts, nav, returns, drawdown, turnover = prepare_performance_inputs(
        strategies, benchmark_open
    )
    summary = compare_performance(accounts, nav, returns, drawdown, turnover)
    print(format_summary(summary), flush=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_backtest(nav, drawdown, turnover, BENCHMARK_NAME, output_dir=output_dir, show=show)
    return summary


def main():
    strategies = {STRATEGY_NAME: pd.read_parquet(ACCOUNT_RECORD)}
    report_performance(strategies, show=True)


if __name__ == '__main__':
    main()
