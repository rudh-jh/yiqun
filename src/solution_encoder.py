from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
class APIParams:
    map_provider: str = "amap"
    amap_key_env: str = "AMAP_WEB_KEY"
    coord_sys: str = "autonavi"
    convert_coords: bool = False
    cache_dir: Path = Path(".cache/amap")
    request_timeout: int = 20
    retry_times: int = 3
    export_geojson: bool = False


@dataclass
class ACOParams:
    assign_ants: int = 8
    assign_iters: int = 10
    assign_alpha: float = 1.0
    assign_beta: float = 4.0
    assign_rho: float = 0.20
    assign_q: float = 100.0
    lambda_build: float = 2.0

    route_ants: int = 6
    route_iters: int = 15
    route_alpha: float = 1.0
    route_beta: float = 4.0
    route_rho: float = 0.20
    route_q: float = 100.0

    speed: float = 30.0
    service_time_per_point: float = 0.20
    unload_time: float = 0.40
    time_tolerance: float = 0.05

    # 量纲/惩罚校准参数
    distance_unit_divisor: float = 1.0
    assignment_distance_divisor: float = 1.0
    build_cost_scale: float = 1.0
    capacity_penalty_per_unit: float = 10000.0
    time_window_penalty_per_h: float = 500.0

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

    D_ps_dist: np.ndarray | None = None
    D_ps_time_h: np.ndarray | None = None
    D_pp_dist: Dict[Tuple[int, str], np.ndarray] | None = None
    D_pp_time_h: Dict[Tuple[int, str], np.ndarray] | None = None
    api_params: APIParams | None = None

    @property
    def D_ps(self) -> np.ndarray:
        if self.D_ps_dist is None:
            raise ValueError("D_ps_dist 尚未构建")
        return self.D_ps_dist

    @D_ps.setter
    def D_ps(self, value: np.ndarray):
        self.D_ps_dist = value

    @property
    def D_pp(self):
        if self.D_pp_dist is None:
            raise ValueError("D_pp_dist 尚未构建")
        return self.D_pp_dist
