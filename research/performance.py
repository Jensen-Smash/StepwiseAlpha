import numpy as np
import pandas as pd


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
