from __future__ import annotations

from pathlib import Path

import pandas as pd

from .distance_utils import build_point_point_distance, build_point_station_distance
from .solution_encoder import CAPACITY_COLS, GAR_TYPES, ProblemData, APIParams
from .providers.amap_client import AmapClient
from .network_matrix import build_point_station_matrices

def _extract_coords(df: pd.DataFrame) -> list[tuple[float, float]]:
    return list(zip(df["x坐标"].astype(float), df["y坐标"].astype(float)))


def _looks_like_lonlat(coords: list[tuple[float, float]]) -> bool:
    for lon, lat in coords:
        if not (-180 <= float(lon) <= 180 and -90 <= float(lat) <= 90):
            return False
    return True

def _looks_like_china_lonlat(coords: list[tuple[float, float]]) -> bool:
    for lon, lat in coords:
        if not (73 <= float(lon) <= 135 and 3 <= float(lat) <= 54):
            return False
    return True

def load_problem_data(
    input_path: str | Path,
    api_params: APIParams | None = None,
) -> ProblemData:
    if api_params is None:
        api_params = APIParams()
    input_path = Path(input_path)
    xls = pd.ExcelFile(input_path)

    points_df = pd.read_excel(xls, "收集点总表")
    vehicles_df = pd.read_excel(xls, "车辆参数表")
    stations_df = pd.read_excel(xls, "中转站参数表")
    long_df = pd.read_excel(xls, "建模输入表") if "建模输入表" in xls.sheet_names else None

    validate_input(points_df, vehicles_df, stations_df)

    point_ids = [int(x) for x in points_df["点编号"].tolist()]
    station_ids = [int(x) for x in stations_df["中转站编号"].tolist()]
    point_index = {pid: i for i, pid in enumerate(point_ids)}
    station_index = {sid: i for i, sid in enumerate(station_ids)}

    vehicle_map = {}
    for _, row in vehicles_df.iterrows():
        vehicle_map[str(row["对应垃圾"])] = row.to_dict()

    build_costs = stations_df["建设成本"].to_numpy(dtype=float)
    capacities = {
        gt: stations_df[CAPACITY_COLS[gt]].to_numpy(dtype=float)
        for gt in GAR_TYPES
    }
    demands = {
        gt: points_df[gt].to_numpy(dtype=float)
        for gt in GAR_TYPES
    }
    D_pp_compat = build_point_point_distance(points_df)
    # D_ps = build_point_station_distance(points_df, stations_df)
    # D_pp = build_point_point_distance(points_df)
    # ===== 矩阵构建：阶段 A 先做 点 -> 站 =====
    if api_params.map_provider == "amap":
        point_coords = _extract_coords(points_df)
        station_coords = _extract_coords(stations_df)
        all_coords = point_coords + station_coords

        if not _looks_like_lonlat(all_coords):
            raise ValueError(
                "当前 x坐标/y坐标 不是合法经纬度，不能直接调用高德接口。"
            )

        if not _looks_like_china_lonlat(all_coords):
            raise ValueError(
                "当前 x坐标/y坐标 虽然形式上像经纬度，但不在中国境内范围。"
                "这通常说明你用的还是欧式版平面样例坐标，而不是真实路网坐标。"
                "请改用 data/整理后数据_amap_debug.xlsx 或真实 lon/lat 数据。"
            )

        client = AmapClient(api_params)

        if api_params.convert_coords:
            point_coords = client.convert_coords(point_coords, api_params.coord_sys)
            station_coords = client.convert_coords(station_coords, api_params.coord_sys)

        D_ps_dist, D_ps_time_h = build_point_station_matrices(
            point_coords=point_coords,
            station_coords=station_coords,
            client=client,
        )

        # D_pp_dist = None
        # D_pp_time_h = None
        D_pp_dist = D_pp_compat
        D_pp_time_h = None

    else:
        D_ps_dist = build_point_station_distance(points_df, stations_df)
        D_ps_time_h = None
        # D_pp_dist = None
        # D_pp_time_h = None
        D_pp_dist = D_pp_compat
        D_pp_time_h = None

    return ProblemData(
        input_path=input_path,
        points_df=points_df,
        vehicles_df=vehicles_df,
        stations_df=stations_df,
        long_df=long_df,
        point_ids=point_ids,
        station_ids=station_ids,
        point_index=point_index,
        station_index=station_index,
        vehicle_map=vehicle_map,
        build_costs=build_costs,
        capacities=capacities,
        demands=demands,
        D_ps_dist=D_ps_dist,
        D_ps_time_h=D_ps_time_h,
        D_pp_dist=D_pp_dist,
        D_pp_time_h=D_pp_time_h,
    )


def validate_input(points_df: pd.DataFrame, vehicles_df: pd.DataFrame, stations_df: pd.DataFrame) -> None:
    required_point_cols = ["点编号", "x坐标", "y坐标"] + GAR_TYPES
    required_vehicle_cols = ["车辆类型", "对应垃圾", "载重", "容积", "单位距离成本", "空驶碳排放", "载货碳排放"]
    required_station_cols = [
        "中转站编号", "x坐标", "y坐标", "建设成本", "开始时间", "结束时间",
        "容量1", "容量2", "容量3", "容量4",
    ]

    for col in required_point_cols:
        if col not in points_df.columns:
            raise ValueError(f"收集点总表缺少字段：{col}")

    for col in required_vehicle_cols:
        if col not in vehicles_df.columns:
            raise ValueError(f"车辆参数表缺少字段：{col}")

    for col in required_station_cols:
        if col not in stations_df.columns:
            raise ValueError(f"中转站参数表缺少字段：{col}")

    if points_df["点编号"].duplicated().any():
        raise ValueError("收集点总表中存在重复点编号")
    if stations_df["中转站编号"].duplicated().any():
        raise ValueError("中转站参数表中存在重复中转站编号")

    for gt in GAR_TYPES:
        if (points_df[gt] < 0).any():
            raise ValueError(f"{gt} 列存在负数，不能建模")

    for cap_col in ["容量1", "容量2", "容量3", "容量4"]:
        if (stations_df[cap_col] < 0).any():
            raise ValueError(f"{cap_col} 存在负数，不能建模")
