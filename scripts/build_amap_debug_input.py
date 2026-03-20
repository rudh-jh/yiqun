from __future__ import annotations

import sys
from pathlib import Path
from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INPUT_PATH = PROJECT_ROOT / "data" / "整理后数据.xlsx"
OUTPUT_PATH = PROJECT_ROOT / "data" / "整理后数据_amap_debug.xlsx"

# 调试用：中国境内一个小范围包围盒
# 这里随便选一个国内城市范围内的局部区域即可，目的是让高德接口能正常工作
LON_MIN, LON_MAX = 120.100000, 120.220000
LAT_MIN, LAT_MAX = 30.200000, 30.320000

TARGET_SHEETS = ["收集点总表", "中转站参数表"]


def find_col_index(ws, header_name: str) -> int:
    for col in range(1, ws.max_column + 1):
        if ws.cell(row=1, column=col).value == header_name:
            return col
    raise ValueError(f"{ws.title} 中未找到列: {header_name}")


def read_all_xy(wb):
    all_x = []
    all_y = []

    for sheet_name in TARGET_SHEETS:
        ws = wb[sheet_name]
        x_col = find_col_index(ws, "x坐标")
        y_col = find_col_index(ws, "y坐标")

        for row in range(2, ws.max_row + 1):
            x = ws.cell(row=row, column=x_col).value
            y = ws.cell(row=row, column=y_col).value
            if x is None or y is None:
                continue
            all_x.append(float(x))
            all_y.append(float(y))

    if not all_x or not all_y:
        raise ValueError("没有读到任何 x/y 坐标")

    return min(all_x), max(all_x), min(all_y), max(all_y)


def linear_map(value, src_min, src_max, dst_min, dst_max):
    if src_max == src_min:
        return (dst_min + dst_max) / 2.0
    ratio = (value - src_min) / (src_max - src_min)
    return dst_min + ratio * (dst_max - dst_min)


def main():
    print("读取原始工作簿:", INPUT_PATH)
    wb = load_workbook(INPUT_PATH)

    x_min, x_max, y_min, y_max = read_all_xy(wb)

    print(f"原始 x 范围: {x_min} ~ {x_max}")
    print(f"原始 y 范围: {y_min} ~ {y_max}")
    print(f"目标 lon 范围: {LON_MIN} ~ {LON_MAX}")
    print(f"目标 lat 范围: {LAT_MIN} ~ {LAT_MAX}")

    for sheet_name in TARGET_SHEETS:
        ws = wb[sheet_name]
        x_col = find_col_index(ws, "x坐标")
        y_col = find_col_index(ws, "y坐标")

        for row in range(2, ws.max_row + 1):
            x_cell = ws.cell(row=row, column=x_col)
            y_cell = ws.cell(row=row, column=y_col)

            if x_cell.value is None or y_cell.value is None:
                continue

            old_x = float(x_cell.value)
            old_y = float(y_cell.value)

            new_lon = linear_map(old_x, x_min, x_max, LON_MIN, LON_MAX)
            new_lat = linear_map(old_y, y_min, y_max, LAT_MIN, LAT_MAX)

            x_cell.value = round(new_lon, 6)
            y_cell.value = round(new_lat, 6)

    wb.save(OUTPUT_PATH)
    print("已生成调试输入文件:", OUTPUT_PATH)


if __name__ == "__main__":
    main()