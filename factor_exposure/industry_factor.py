"""构造申万一级行业哑变量。"""

import numpy as np
import pandas as pd


def compute_industry_factors(panel):
    industries = panel['l1_code']
    dummies = pd.get_dummies(industries, prefix='industry', dtype=float).sort_index(axis=1)
    dummies.loc[industries.isna()] = np.nan
    return pd.concat([panel[['trade_date', 'ts_code']], dummies], axis=1)
