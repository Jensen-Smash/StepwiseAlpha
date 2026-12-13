"""下载沪深 A 股行情并生成研究面板。已有原始数据时可使用 --process-only。"""
import argparse
from pathlib import Path

if __package__:
    from .download import download_data
    from .process import process_data
else:
    from download import download_data
    from process import process_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAILY = PROJECT_ROOT / "data/raw/日频行情.parquet"
INDEX = PROJECT_ROOT / "data/raw/沪深300指数.parquet"
INDUSTRY = PROJECT_ROOT / "data/raw/申万行业分类.parquet"
PANEL = PROJECT_ROOT / "data/processed/panel.parquet"
INDEX_ = PROJECT_ROOT / "data/processed/index.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process-only", action="store_true", help="使用 data/raw 中已有的原始数据")
    args = parser.parse_args()
    if not args.process_only:
        download_data(DAILY, INDEX, INDUSTRY)
    process_data(DAILY, INDEX, INDUSTRY, PANEL, INDEX_)


if __name__ == "__main__":
    main()
