from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def print_coord_stats(name: str, df: pd.DataFrame):
    xs = df["x坐标"].astype(float)
    ys = df["y坐标"].astype(float)

    print(f"\n===== {name} =====")
    print(f"数量: {len(df)}")
    print(f"x坐标范围: min={xs.min()}, max={xs.max()}")
    print(f"y坐标范围: min={ys.min()}, max={ys.max()}")

    print("\n前 10 条坐标:")
    print(df[["x坐标", "y坐标"]].head(10).to_string(index=False))

    # 粗略判断是否像中国境内经纬度
    china_like = df[
        (xs >= 73) & (xs <= 135) &
        (ys >= 3) & (ys <= 54)
    ]
    print(f"\n看起来像中国境内经纬度的数量: {len(china_like)} / {len(df)}")

    invalid_lonlat = df[
        ~((xs >= -180) & (xs <= 180) & (ys >= -90) & (ys <= 90))
    ]
    print(f"明显不合法的经纬度数量: {len(invalid_lonlat)}")

    if len(invalid_lonlat) > 0:
        print("\n明显不合法的经纬度样例:")
        print(invalid_lonlat[["x坐标", "y坐标"]].head(10).to_string(index=False))

    abroad_like = df[
        ((xs >= -180) & (xs <= 180) & (ys >= -90) & (ys <= 90)) &
        ~((xs >= 73) & (xs <= 135) & (ys >= 3) & (ys <= 54))
    ]
    print(f"\n像合法经纬度但不在中国境内范围的数量: {len(abroad_like)}")

    if len(abroad_like) > 0:
        print("\n可能是海外/异常点样例:")
        print(abroad_like[["x坐标", "y坐标"]].head(10).to_string(index=False))


def main():
    input_path = PROJECT_ROOT / "data" / "整理后数据.xlsx"

    xls = pd.ExcelFile(input_path)
    print("所有 sheet:", xls.sheet_names)

    points_df = pd.read_excel(input_path, sheet_name="收集点总表")
    stations_df = pd.read_excel(input_path, sheet_name="中转站参数表")

    print_coord_stats("收集点总表", points_df)
    print_coord_stats("中转站参数表", stations_df)


if __name__ == "__main__":
    main()