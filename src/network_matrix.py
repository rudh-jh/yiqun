from __future__ import annotations

from typing import Sequence

import numpy as np

from .providers.amap_client import AmapClient


def _validate_lonlat(coords: Sequence[tuple[float, float]]) -> None:
    for idx, (lon, lat) in enumerate(coords):
        if not (-180.0 <= float(lon) <= 180.0):
            raise ValueError(f"第 {idx} 个坐标经度非法: {lon}")
        if not (-90.0 <= float(lat) <= 90.0):
            raise ValueError(f"第 {idx} 个坐标纬度非法: {lat}")


def build_point_station_matrices(
    point_coords: list[tuple[float, float]],
    station_coords: list[tuple[float, float]],
    client: AmapClient,
) -> tuple[np.ndarray, np.ndarray]:
    """
    构建全局 点 -> 站 真实距离/时间矩阵
    返回:
        D_ps_dist: shape = (n_points, n_stations), 单位米
        D_ps_time_h: shape = (n_points, n_stations), 单位小时
    """
    if not point_coords:
        raise ValueError("point_coords 不能为空")
    if not station_coords:
        raise ValueError("station_coords 不能为空")

    _validate_lonlat(point_coords)
    _validate_lonlat(station_coords)

    n_points = len(point_coords)
    n_stations = len(station_coords)

    D_ps_dist = np.zeros((n_points, n_stations), dtype=float)
    D_ps_time_h = np.zeros((n_points, n_stations), dtype=float)

    for j, station_coord in enumerate(station_coords):
        for start in range(0, n_points, 100):
            batch_points = point_coords[start:start + 100]
            results = client.distance_many_to_one(batch_points, station_coord, type_=1)

            if len(results) != len(batch_points):
                raise RuntimeError(
                    f"点站矩阵构建失败: 站点列 {j}, 批次返回数量不一致"
                )

            for offset, item in enumerate(results):
                i = start + offset
                D_ps_dist[i, j] = float(item["distance_m"])
                D_ps_time_h[i, j] = float(item["duration_s"]) / 3600.0

    return D_ps_dist, D_ps_time_h


def build_local_point_point_matrix(
    point_ids: list[int] | list[str],
    point_coords: list[tuple[float, float]],
    client: AmapClient,
):
    """
    阶段 B 再实现。
    """
    raise NotImplementedError("阶段 B 再实现局部点点矩阵")