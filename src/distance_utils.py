from __future__ import annotations

import math

import numpy as np
import pandas as pd


def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(float(x1) - float(x2), float(y1) - float(y2))


def build_point_station_distance(points_df: pd.DataFrame, stations_df: pd.DataFrame) -> np.ndarray:
    n_points = len(points_df)
    n_stations = len(stations_df)
    matrix = np.zeros((n_points, n_stations), dtype=float)

    for i, prow in points_df.iterrows():
        for j, srow in stations_df.iterrows():
            matrix[i, j] = euclidean_distance(
                prow["x坐标"], prow["y坐标"], srow["x坐标"], srow["y坐标"]
            )
    return matrix


def build_point_point_distance(points_df: pd.DataFrame) -> np.ndarray:
    n_points = len(points_df)
    matrix = np.zeros((n_points, n_points), dtype=float)

    for i, r1 in points_df.iterrows():
        for j, r2 in points_df.iterrows():
            matrix[i, j] = euclidean_distance(
                r1["x坐标"], r1["y坐标"], r2["x坐标"], r2["y坐标"]
            )
    return matrix
