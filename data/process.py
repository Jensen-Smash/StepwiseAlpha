import numpy as np
import pandas as pd


def process_data(daily_path, index_path, industry_path, panel_path, processed_index_path):
    panel = pd.read_parquet(daily_path)
    index = pd.read_parquet(index_path)
    industry = pd.read_parquet(industry_path)

    panel = panel.sort_values(["trade_date", 'ts_code']).reset_index(drop=True)
    index = index.sort_values(["trade_date"]).reset_index(drop=True)

    panel["suspend"] = panel["suspend_type"].notna()
    panel['ST'] = panel["ST_type"].notna()

    panel = panel.rename(columns={'vol':'volume'})

    has_ohlc = panel[['open', 'high', 'low', 'close']].notna().all(axis=1)
    panel.loc[panel['suspend_timing'].notna() & has_ohlc, 'suspend'] = False

    open_cents = panel['open'].mul(100).round().astype('Int64')
    up_limit_cents = panel['up_limit'].mul(100).round().astype('Int64')
    down_limit_cents = panel['down_limit'].mul(100).round().astype('Int64')
    panel['open_limit_up'] = open_cents.eq(up_limit_cents).mask(panel['suspend'])
    panel['open_limit_down'] = open_cents.eq(down_limit_cents).mask(panel['suspend'])

    panel['vwap'] = panel['amount'] * 10 / panel['volume']

    hfq_cols = ['open', 'high', 'low', 'close', 'vwap']
    for col in hfq_cols:
        panel[f'{col}_hfq'] = panel[col] * panel['adj_factor']

    return_inputs = panel[['ts_code', 'open_hfq', 'close_hfq']].copy()
    return_inputs.loc[panel['ST'].eq(True), ['open_hfq', 'close_hfq']] = np.nan
    return_inputs['return_open'] = return_inputs.groupby("ts_code", sort=False)["open_hfq"].pct_change(fill_method=None)
    return_inputs['return_close'] = return_inputs.groupby("ts_code", sort=False)["close_hfq"].pct_change(fill_method=None)
    panel['return_open'] = return_inputs['return_open']
    panel['return_close'] = return_inputs['return_close']

    panel = pd.merge_asof(
        panel,
        industry.sort_values(['in_date', 'ts_code']),
        left_on='trade_date',
        right_on='in_date',
        by='ts_code',
        direction='backward',
    )

    expired = panel['out_date'].notna() & panel['trade_date'].gt(panel['out_date'])
    panel.loc[expired, 'l1_code'] = pd.NA

    panel = (
        panel
        .drop(columns=[
            "suspend_timing",
            "suspend_type",
            "ST_type",
            "adj_factor",
            "in_date",
            "out_date",
            "high",
            "low",
            "vwap",
            "up_limit",
            "down_limit",
            ]))

    panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(panel_path,index=False)

    index['return'] = index['close'].pct_change(fill_method=None)
    index.to_parquet(processed_index_path,index=False)
