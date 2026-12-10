"""比较风险控制消融前后与沪深 300 指数的绩效。"""

from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[3]))

from performance.performance import ACCOUNT_RECORD, report_performance

ABLATION_ACCOUNT_RECORD = OUTPUT_DIR.parent / 'ablation_risk_control_account_record.parquet'


def main():
    strategies = {
        '消融前': pd.read_parquet(ACCOUNT_RECORD),
        '消融后': pd.read_parquet(ABLATION_ACCOUNT_RECORD),
    }
    report_performance(strategies, output_dir=OUTPUT_DIR)


if __name__ == '__main__':
    main()
