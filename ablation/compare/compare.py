"""统一比较主策略、三组消融与沪深 300 开盘指数。"""
from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[1]))

from performance.performance import ACCOUNT_RECORD, STRATEGY_NAME, report_performance


def load_strategies():
    paths = {STRATEGY_NAME: ACCOUNT_RECORD}
    for key, name in [('stepwise', '全因子回归'), ('risk_control', '无协方差惩罚'),
                      ('alpha', '仅风格与行业')]:
        paths[name] = OUTPUT_DIR.parent / key / f'ablation_{key}_account_record.parquet'
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('请先完成对应回测，缺少账户表：' + '、'.join(missing))
    return {name: pd.read_parquet(path) for name, path in paths.items()}


if __name__ == '__main__':
    summary = report_performance(load_strategies(), output_dir=OUTPUT_DIR)
