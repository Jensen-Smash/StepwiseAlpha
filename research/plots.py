from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def plot_backtest(nav, drawdown, turnover, benchmark_name):
    output_dir = Path(__file__).resolve().parent / "plot"
    output_dir.mkdir(exist_ok=True)
    trading_dates = nav.index.union(drawdown.index).union(turnover.index).sort_values()
    date_ticks = np.arange(len(trading_dates))
    date_labels = trading_dates.astype(str)
    figure_width = max(10, 1 + 0.14 * len(trading_dates))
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
        ax.margins(x=0.02)

    fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(figure_width, 6), layout='constrained')
    draw_lines(upper, nav)
    draw_lines(lower, drawdown)
    upper.set_ylabel('净值')
    upper.axhline(1, color='#94a3b8', linewidth=0.8)
    upper.legend(frameon=False, ncol=2)
    lower.set(xlabel='交易日期', ylabel='回撤')
    lower.set_xticks(date_ticks, date_labels, rotation=90, fontsize=8)
    lower.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(output_dir / 'nav_drawdown.png', dpi=200)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(figure_width, 3.8), layout='constrained')
    draw_lines(ax, turnover)
    ax.set(xlabel='交易日期', ylabel='双边换手率', ylim=(0, None))
    ax.set_xticks(date_ticks, date_labels, rotation=90, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=3)
    fig.savefig(output_dir / 'turnover.png', dpi=200)
    plt.show()
    plt.close(fig)
