# StepwiseAlpha · 双向逐步回归驱动的沪深 A 股日频因子预测与开盘组合回测

用 32 个因子预测个股下一持有期的开盘到开盘收益，并使用双向逐步回归信号构建优化组合进行回测。

[阅读研究报告（PDF）](report/report.pdf) · [报告源文件](report/report.tex) · [组合绩效](performance/performance.py)

## 历史研究结果

2026 年 5 月 6 日至 7 月 31 日，三个策略均以 100 万元起始资金回测。累计收益与回撤按每日调仓前的开盘净值计算，共 62 个交易日、61 个收益区间。基准为沪深 300 开盘指数。

| 组合 | 累计收益 | 最大回撤 | 年化波动率 | 日均双边换手率 |
| --- | ---: | ---: | ---: | ---: |
| 全因子等权 | 23.34% | −19.21% | 54.16% | 106.17% |
| 逐步回归等权 | 34.59% | −12.81% | 45.03% | 115.59% |
| 逐步回归优化 | 38.80% | −8.39% | 40.71% | 115.38% |
| 沪深 300 | −4.81% | −9.55% | 22.14% | — |

两组逐步策略的收益差异同时反映候选范围和权重分配的变化。

## 策略设计

- **预测时点。** 收益实现日使用前两个交易日的因子暴露做无截距截面回归。信号在 `t` 日收盘生成，在 `t+1` 日开盘调仓，对应 `t+1` 至 `t+2` 两次开盘之间的收益。
- **两套信号。** 全因子模型使用全部 32 个因子，对最近 20 个交易日的系数等权平均。逐步模型按当日拟合收益与实际收益的 Spearman Rank IC 双向选择因子，有效回归日的未入选系数按零计入，再取 20 日指数加权均值，半衰期为 10 个交易日。
- **优化组合。** 两套信号各自纳入预测收益至少为 0.1% 的合格新候选和可调整旧仓，结合 120 日协方差、交易费用、个股权重平方和及行业权重超过 25% 部分的平方惩罚确定目标权重。回测按开盘交易，并模拟停牌、涨跌停和买卖费用。

## 复现流程

在项目根目录创建 Python 3.11 环境：

```sh
conda env create -f environment.yml
conda activate stepwisealpha
```

在项目根目录按下表顺序运行。下载需预先配置具备相应接口权限的 Tushare Token；已有完整原始数据时，第一步可加 `--process-only`。

| 步骤 | 命令 | 产物或用途 |
| --- | --- | --- |
| 1 | `python data/data.py` | 原始行情与行业分类保存至 `data/raw/`，清洗后生成 `data/processed/panel.parquet` 和 `data/processed/index.parquet` |
| 2 | `python factor_exposure/factor_exposure.py` | 生成 `factor_exposure/factor_exposure.parquet` |
| 3 | `python stepwise_factor_return/stepwise_factor_return.py` | 将日度因子收益 `factor_return_stepwise.parquet` 和 Alpha 入选结果 `selected_alpha.parquet` 写入 `stepwise_factor_return/` |
| 4 | `python return_pre/return_pre.py` | 读取日度回归结果和因子暴露，将因子收益预测及个股开盘收益预测写入 `return_pre/` |
| 5 | `python backtest/backtest.py` | 运行逐步回归优化组合，将账户、持仓和成交记录直接保存到 `backtest/` |
| 6 | `python performance/performance.py` | 使用账户记录和沪深 300 行情，打印绩效表，将净值与回撤双面板图、每日双边换手率图保存至 `performance/` |

