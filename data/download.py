import random
import time

import pandas as pd
import requests

# 时间段设定
START = "20251001"
END = "20261130"


def retry_api(func, max_retries=5, base_delay=2, **kwargs):
    """
    API 请求失败时自动重试。

    max_retries: 最多重试 5 次（首次请求不计入）
    base_delay: 初始等待 2 秒
    """
    for attempt in range(max_retries + 1):
        try:
            return func(**kwargs)

        except requests.exceptions.RequestException as e:
            # 最后一次尝试也失败，则抛出异常
            if attempt == max_retries:
                raise

            # 指数退避：2、4、8、16、32 秒，并加入随机等待
            wait = min(base_delay * (2 ** attempt), 60)
            wait += random.uniform(0, 1)

            print(
                f"{func.__name__} 请求失败：{e}\n"
                f"第 {attempt + 1}/{max_retries} 次重试，"
                f"{wait:.1f} 秒后重新请求..."
            )

            time.sleep(wait)


def download_data(daily_path, index_path, industry_path):
    import tushare as ts

    pro = ts.pro_api()

    pool_SSE_L = pro.stock_basic(
            exchange="SSE",
            list_status="L",
            fields=['ts_code', "name", "market", 'list_date', 'delist_date'],
            )

    pool_SSE_D = pro.stock_basic(
            exchange="SSE",
            list_status="D",
            fields=['ts_code', "name", "market", 'list_date', 'delist_date'],
            )

    pool_SZSE_L = pro.stock_basic(
            exchange="SZSE",
            list_status="L",
            fields=['ts_code', "name", "market", 'list_date', 'delist_date'],
            )

    pool_SZSE_D = pro.stock_basic(
            exchange="SZSE",
            list_status="D",
            fields=['ts_code', "name", "market", 'list_date', 'delist_date'],
            )

    pool = pd.concat([pool_SSE_L, pool_SSE_D, pool_SZSE_L, pool_SZSE_D], ignore_index=True)

    pool['ts_code'] = pool['ts_code'].astype('string')

    for column in ["list_date", "delist_date"]:
        pool[column] = pd.to_datetime(
            pool[column],
            format="%Y%m%d",
        )

    pool = pool.loc[(pool["list_date"] <= END) &
                    ((pool["delist_date"].isna())|(pool["delist_date"] >= START))].sort_values('ts_code').reset_index(drop=True)

    calendar = pro.trade_cal(
        exchange='SSE',
        start_date=START,
        end_date=END,
        fields=["cal_date", "is_open"],
        )

    calendar['cal_date'] = pd.to_datetime(calendar['cal_date'], format="%Y%m%d")
    calendar = calendar.loc[calendar["is_open"] == 1,['cal_date']].rename(columns = {'cal_date': 'trade_date'})
    calendar = calendar.sort_values('trade_date').reset_index(drop=True)

    pool_days = []
    for date in calendar['trade_date']:
        pool_day = pool.loc[(pool["list_date"] <= date) & ((pool["delist_date"].isna())|(pool["delist_date"] > date)),['ts_code', 'name', 'market']]
        pool_day.insert(loc=0, column="trade_date", value=date)
        pool_days.append(pool_day)

    daily = pd.concat(pool_days, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    # 下载前初始化
    day_quotation_list = []
    day_basic_list = []
    day_adj_list = []
    day_suspend_list = []
    day_st_list = []
    day_limit_list = []
    failed_dates = []

    trade_dates = [
        d.replace('-', '')
        for d in calendar['trade_date'].astype('string')
        ]

    for date in trade_dates:
        try:
            # 1. 日线行情
            day_quotation = retry_api(
                pro.daily,
                trade_date=date,
                fields = [
                    'ts_code',       # 股票代码
                    'trade_date',    # 交易日期
                    'open',          # 开盘价
                    'close',         # 收盘价
                    'low',           # 最低价
                    'high',          # 最高价
                    'vol',           # 成交量（手）
                    'amount',        # 成交额（千元）
                    ]
            )

            # 2. 每日指标
            day_basic = retry_api(
                pro.daily_basic,
                trade_date=date,
               fields=[
                    'ts_code',
                    'trade_date',
                    "turnover_rate",   # 换手率: 成交量/流通股本
                    "total_mv",        # 总市值（万元）
                    "pb",              # 市净率: 总市值/(净资产-其他权益工具)
                    "ps_ttm",          # 滚动市销率: 总市值/滚动计算最近4个季度的收入
                    ]
            )

            # 3. 复权因子
            day_adj = retry_api(
                pro.adj_factor,
                trade_date=date,
                fields=[
                    "ts_code",
                    "trade_date",
                    "adj_factor"   # 复权因子
                    ]
            )

            # 4. 停复牌信息
            day_suspend = retry_api(
                pro.suspend_d,
                suspend_type='S',
                trade_date=date
            )

            # 5. 特殊处理信息
            day_st = retry_api(
                pro.stock_st,
                trade_date=date,
                fields = [
                    'ts_code',       # 股票代码
                    'trade_date',    # 交易日期
                    "type",          # 特殊处理类型
                    ]
            )

            # 6. 涨跌停价格

            day_limit = retry_api(
                pro.stk_limit,
                trade_date=date,
                fields = [
                    'ts_code',       # 股票代码
                    'trade_date',    # 交易日期
                    "up_limit",      # 涨停价格
                    "down_limit"     # 跌停价格
                    ]
            )

        except Exception as e:
            # 某个 API 多次重试后仍失败，记录日期并继续
            failed_dates.append(date)
            print(f'{date} 下载失败，已记录：{e}')
            continue

        # 只有当天所有 API 都成功后，才统一追加
        day_quotation_list.append(day_quotation)
        day_basic_list.append(day_basic)
        day_adj_list.append(day_adj)
        day_suspend_list.append(day_suspend)
        day_st_list.append(day_st)
        day_limit_list.append(day_limit)

        print(f'{date} 下载完成')

    print(f'\n下载结束，共有 {len(failed_dates)} 个日期失败：')
    print(failed_dates)

    daily_quotation = pd.concat(day_quotation_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    daily_basic = pd.concat(day_basic_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    daily_adj = pd.concat(day_adj_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    daily_suspend = pd.concat(day_suspend_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    daily_st = pd.concat(day_st_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    daily_limit = pd.concat(day_limit_list, ignore_index=True).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    daily_quotation = daily_quotation.drop_duplicates(subset=['trade_date', 'ts_code'])
    daily_basic = daily_basic.drop_duplicates(subset=['trade_date', 'ts_code'])
    daily_adj = daily_adj.drop_duplicates(subset=['trade_date', 'ts_code'])
    daily_suspend = daily_suspend.drop_duplicates(subset=['trade_date', 'ts_code'])
    daily_st = daily_st.drop_duplicates(subset=['ts_code', "trade_date"]).rename(columns={"type": "ST_type"})
    daily_limit = daily_limit.drop_duplicates(subset=['trade_date', 'ts_code'])

    for day in [daily_quotation, daily_basic, daily_adj, daily_suspend, daily_st, daily_limit]:
        day['ts_code'] = day['ts_code'].astype('string')
        day['trade_date'] = pd.to_datetime(day['trade_date'], format="%Y%m%d")
        daily = pd.merge(daily, day, on=['trade_date', 'ts_code'] ,how = 'left')

    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(daily_path, index=False)

    sw2021_l1 = pro.index_classify(
        level='L1',
        src='SW2021',
        fields = ["index_code", "industry_name"]
        ).rename(columns={"index_code": "l1_code", "industry_name": "l1_name"})

    industry = []

    for l1 in sw2021_l1['l1_code'].to_list():
        for is_new in ['Y','N']:
            industry_sw = pro.index_member_all(
                l1_code=l1,
                is_new=is_new,
                fields=[
                    "ts_code",
                    "l1_code",
                    "in_date",
                    "out_date"
                    ])
            industry.append(industry_sw)
    industry = pd.concat(industry).sort_values('ts_code').reset_index(drop=True)

    industry['in_date'] = pd.to_datetime(industry['in_date'], format="%Y%m%d")
    industry['out_date'] = pd.to_datetime(industry['out_date'], format="%Y%m%d")
    industry['ts_code'] = industry['ts_code'].astype('string')
    industry['l1_code'] = industry['l1_code'].astype('string')

    industry = industry[(industry['in_date']<= END) & ((industry['out_date']>= START) | (industry['out_date'].isna()))]
    industry = industry[industry['ts_code'].isin(pool['ts_code'])]
    industry = industry.merge(sw2021_l1, on='l1_code', how='left', validate='many_to_one')

    industry.to_parquet(industry_path, index=False)

    index = pro.index_daily(
        ts_code="000300.SH",
        start_date=START,
        end_date=END,
        fields=
        [
            "trade_date",
            "open",
            "close",
            "high",
            "low",
            "vol",
            "amount"
        ]
    )

    index['trade_date'] = pd.to_datetime(index['trade_date'], format="%Y%m%d")
    index = index.sort_values("trade_date").reset_index(drop=True)
    index.to_parquet(index_path, index=False)
