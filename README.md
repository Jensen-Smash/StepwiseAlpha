# StepwiseAlpha

StepwiseAlpha 是一个沪深 A 股日频因子研究与开盘回测项目。主模型固定使用 8 个风格因子和申万一级行业哑变量，每日从 32 个候选 Alpha 因子中双向逐步选因子。三类因子共同参与个股收益预测，组合在下一交易日开盘调仓。项目提供两项消融实验，分别评估 Alpha 模块和协方差风险惩罚的作用。

## 项目结构

| 目录 | 入口与职责 |
| --- | --- |
| `data/` | [data.py](data/data.py) 调用 [download.py](data/download.py) 和 [process.py](data/process.py)，下载并整理个股行情、沪深 300 指数和历史行业分类 |
| `factor_exposure/` | [factor_exposure.py](factor_exposure/factor_exposure.py) 统一调用 [style_factor.py](factor_exposure/style_factor.py)、[industry_factor.py](factor_exposure/industry_factor.py) 和 [alpha_factor.py](factor_exposure/alpha_factor.py)，输出日度因子暴露 |
| `stepwise_factor_return/` | [stepwise_factor_return.py](stepwise_factor_return/stepwise_factor_return.py) 进行日度截面回归，输出因子收益与 Alpha 入选状态 |
| `return_pre/` | [return_pre.py](return_pre/return_pre.py) 读取回归产物，调用 [factor_return_pre.py](return_pre/factor_return_pre.py) 平滑因子收益，再由 [return_open_pre.py](return_pre/return_open_pre.py) 计算个股收益预测 |
| `backtest/` | [backtest.py](backtest/backtest.py) 读取个股预测，构建组合并模拟开盘成交 |
| `performance/` | [performance.py](performance/performance.py) 提供共用的绩效报告入口 `report_performance`，接收策略名与账户表的映射和输出目录 |
| `ablation/` | `stepwise/` 评估 Alpha 模块，`risk_control/` 评估协方差风险惩罚，各自包含回测和对比脚本 |
| `report/` | 历史研究报告及其源文件。[PDF](report/report.pdf) · [LaTeX](report/report.tex) |

## 模型与回测

1. **构造暴露。** 输出列按交易日和股票代码、风格、行业、Alpha 排列。连续因子按日进行 5% 和 95% 分位数缩尾及截面标准化，其中 `alpha32` 跳过缩尾。行业暴露保留 0/1。随后将标准化后的 Alpha 对当日风格和行业暴露做截面回归，用残差作为最终暴露，直接写入 Parquet。
2. **估计日度因子收益。** 在交易日 `t`，用 `t−2` 日暴露拟合 `t−1` 日开盘至 `t` 日开盘的已实现收益。回归采用无截距 OLS，固定纳入全部风格和行业因子。逐步搜索每轮尝试加入或剔除一个 Alpha，按样本内拟合收益与实际收益的 Spearman Rank IC 决定是否接受。
3. **预测下一持有期收益。** 对日度回归系数做有限窗口的指数加权平均。风格和行业均用 60 个交易日窗口及 60 日半衰期，Alpha 用 20 个交易日窗口及 20 日半衰期。有效回归日中未入选的 Alpha 系数按零计入，整日缺少回归时保留缺失。将预测系数与 `t` 日相应暴露相乘求和，得到 `t+1` 日开盘至 `t+2` 日开盘的个股收益预测。
4. **开盘调仓。** 默认回测区间为 2026 年 5 月 1 日至 10 月 31 日，初始资金 100 万元。模型仅做多，新买入候选须满足至少 0.1% 的预测收益及完整风险历史等条件。优化目标为组合预测收益减去交易费用、滑点和协方差风险惩罚。风险协方差使用调仓日前 60 个交易日的开盘到开盘收益，惩罚系数为 1，买卖滑点各为 5 bp。成交模拟纳入 ST、停牌和开盘涨跌停限制。

绩效报告以每日调仓前开盘资产计算策略净值，以沪深 300 开盘点位计算指数净值。报告打印累计收益、最大回撤、年化波动率、夏普比率等指标，并分列交易费用与滑点成本。

## 运行主流程

在项目根目录创建并激活 Python 3.11 环境。

```sh
conda env create -f environment.yml
conda activate stepwisealpha
```

按下表顺序运行。下载行情前需在本地配置具备相应接口权限的 Tushare Token。已有 `data/raw/` 下的日频行情、沪深 300 指数和申万行业分类三张原始表时，可用 `python data/data.py --process-only` 重新生成面板。

| 步骤 | 命令 | 主要产物 |
| --- | --- | --- |
| 1 | `python data/data.py` | `data/processed/panel.parquet`、`data/processed/index.parquet`。默认下载区间为 2025 年 10 月 1 日至 2026 年 11 月 30 日，原始数据写入 `data/raw/` |
| 2 | `python factor_exposure/factor_exposure.py` | `factor_exposure/factor_exposure.parquet`，暴露自 2026 年 1 月 1 日起输出 |
| 3 | `python stepwise_factor_return/stepwise_factor_return.py` | 在 `stepwise_factor_return/` 生成 `factor_return_stepwise.parquet` 和 `selected_alpha.parquet`。后者记录日期及各 Alpha 的入选状态 |
| 4 | `python return_pre/return_pre.py` | 在 `return_pre/` 生成 `factor_return_pre_stepwise.parquet` 和 `return_open_pre_stepwise.parquet` |
| 5 | `python backtest/backtest.py` | 在 `backtest/` 生成 `account_record.parquet`、`position_record.parquet` 和 `trade_record.parquet` |
| 6 | `python performance/performance.py` | 打印主策略与沪深 300 的绩效表，在 `performance/` 保存 `nav_drawdown.png` 和 `turnover.png` |

日度 Parquet 数据和回测表由本地流程生成。历史报告与仓库中的示例图供参考，当前配置的绩效以本地账户记录计算的结果为准。

## 消融实验

| 实验 | 回测命令 | 实验设置 |
| --- | --- | --- |
| Alpha 模块消融 | `python ablation/stepwise/ablation_stepwise.py` | 仅用全部风格和行业因子重新回归并预测，复用主流程的平滑参数与回测引擎。回归样本按这两类暴露的完整性筛选 |
| 协方差风险惩罚消融 | `python ablation/risk_control/ablation_risk_control.py` | 读取主流程的个股收益预测，将风险惩罚系数设为 `0.0` 进行回测 |

两项实验各自在脚本所在目录保存账户、持仓和成交三张 Parquet 表，文件名前缀分别为 `ablation_stepwise_` 和 `ablation_risk_control_`。

主策略与相应消融的账户表齐备后，可单独运行对比脚本。脚本直接读取两张账户表，要求交易日一致。每项对比同时纳入沪深 300，打印绩效表并在各自的 `compare/` 目录保存 `nav_drawdown.png` 和 `turnover.png`。

```sh
python ablation/stepwise/compare/compare.py
python ablation/risk_control/compare/compare.py
```
