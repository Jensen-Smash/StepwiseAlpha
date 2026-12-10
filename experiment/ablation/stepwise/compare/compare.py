"""比较逐步回归基准、风格与行业消融策略及沪深 300 指数。"""

from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[3]))

from performance.performance import ACCOUNT_RECORD, report_performance

ABLATION_ACCOUNT_RECORD = OUTPUT_DIR.parent / 'ablation_stepwise_account_record.parquet'


def main():
    strategies = {
        '基准（逐步选 Alpha）': pd.read_parquet(ACCOUNT_RECORD),
        '消融（仅风格与行业）': pd.read_parquet(ABLATION_ACCOUNT_RECORD),
    }
    report_performance(strategies, output_dir=OUTPUT_DIR)


if __name__ == '__main__':
    main()
