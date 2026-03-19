from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

GAR_TYPES = ["厨余垃圾", "可回收物", "有害垃圾", "其他垃圾"]
CAPACITY_COLS = {
    "厨余垃圾": "容量1",
    "可回收物": "容量2",
    "有害垃圾": "容量3",
    "其他垃圾": "容量4",
}


@dataclass
class ACOParams:
    # 外层：点-站分配 ACO
    assign_ants: int = 8
    assign_iters: int = 10
    assign_alpha: float = 1.0
    assign_beta: float = 4.0
    assign_rho: float = 0.20
    assign_q: float = 100.0
    lambda_build: float = 2.0

    # 内层：站内路径 ACO
    route_ants: int = 6
    route_iters: int = 15
    route_alpha: float = 1.0
    route_beta: float = 4.0
    route_rho: float = 0.20
    route_q: float = 100.0

    # 调度参数
    speed: float = 30.0
    service_time_per_point: float = 0.20
    unload_time: float = 0.40
    time_tolerance: float = 0.05

    # 随机种子
    seed: int = 42


@dataclass
class ProblemData:
    input_path: Path
    points_df: pd.DataFrame
    vehicles_df: pd.DataFrame
    stations_df: pd.DataFrame
    long_df: pd.DataFrame | None
    point_ids: List[int]
    station_ids: List[int]
    point_index: Dict[int, int]
    station_index: Dict[int, int]
    vehicle_map: Dict[str, Dict[str, Any]]
    build_costs: np.ndarray
    capacities: Dict[str, np.ndarray]
    demands: Dict[str, np.ndarray]
    D_ps: np.ndarray
    D_pp: np.ndarray
