# StepwiseAlpha

沪深 A 股日频因子研究与开盘组合回测。研究设计、因子定义和实验结果见 [研究报告（PDF）](report/report.pdf) · [LaTeX 源文件](report/report.tex)。

## 环境与数据

在仓库根目录创建并激活 Python 3.11 环境。

```sh
conda env create -f environment.yml
conda activate stepwisealpha
```

下载数据需要在本地配置具备相应接口权限的 Tushare Token。若 `data/raw/` 已有覆盖目标区间的个股行情、沪深 300 指数和申万行业分类三张原始表，可用 `python data/data.py --process-only` 直接生成面板。

## 主流程

从仓库根目录按顺序运行。各步骤生成的 Parquet 由后续脚本直接读取。

| 步骤 | 命令 | 主要输出 |
| --- | --- | --- |
| 准备数据 | `python data/data.py` | `data/raw/` 下的原始表，以及 `data/processed/` 下的 `panel.parquet` 和 `index.parquet` |
| 构造因子暴露 | `python factor_exposure/factor_exposure.py` | `factor_exposure/factor_exposure.parquet` |
| 估计因子收益 | `python stepwise_factor_return/stepwise_factor_return.py` | `stepwise_factor_return/` 下的 `factor_return_stepwise.parquet` 和 `selected_alpha.parquet` |
| 预测个股收益 | `python return_pre/return_pre.py` | `return_pre/` 下的 `factor_return_pre_stepwise.parquet` 和 `return_open_pre_stepwise.parquet` |
| 运行回测 | `python backtest/backtest.py` | `backtest/` 下的 `account_record.parquet`、`position_record.parquet` 和 `trade_record.parquet` |
| 查看绩效 | `python performance/performance.py` | 终端绩效表，以及 `performance/` 下的 `nav_drawdown.png` 和 `turnover.png` |

运行参数在对应入口中设置，包括[下载区间](data/download.py)、[暴露起始日](factor_exposure/factor_exposure.py)、[预测窗口](return_pre/return_pre.py)和[回测区间与交易参数](backtest/backtest.py)。日度数据和 Parquet 产物在本地生成。

## 消融实验

完成主流程后，依次运行三组消融回测，再统一比较四组策略与沪深 300 开盘指数。已有四组账户表时可直接运行最后一条命令。

```sh
python ablation/stepwise/ablation_stepwise.py
python ablation/risk_control/ablation_risk_control.py
python ablation/alpha/ablation_alpha.py
python ablation/compare/compare.py
```

各回测在脚本所在目录保存账户、持仓和成交表。统一对比要求四组账户交易日一致，结果写入 [ablation/compare](ablation/compare/)。

- [nav_drawdown.png](ablation/compare/nav_drawdown.png) 展示四组策略及沪深 300 的净值和回撤。
- [turnover.png](ablation/compare/turnover.png) 展示四组策略每日双边换手率。
