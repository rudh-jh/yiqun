from __future__ import annotations

import sys
from pathlib import Path

# 把项目根目录加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import pandas as pd

from src.solution_encoder import APIParams, ProblemData, GAR_TYPES


def main():
    params = APIParams()
    print("APIParams 创建成功")
    print("map_provider =", params.map_provider)
    print("coord_sys =", params.coord_sys)
    print("cache_dir =", params.cache_dir)

    points_df = pd.DataFrame(
        {
            "点编号": [1, 2],
            "x坐标": [120.1, 120.2],
            "y坐标": [30.1, 30.2],
            "厨余垃圾": [1.0, 2.0],
            "可回收物": [1.0, 2.0],
            "有害垃圾": [1.0, 2.0],
            "其他垃圾": [1.0, 2.0],
        }
    )

    stations_df = pd.DataFrame(
        {
            "中转站编号": [10, 20],
            "x坐标": [120.3, 120.4],
            "y坐标": [30.3, 30.4],
            "建设成本": [1000.0, 2000.0],
            "开始时间": [8.0, 8.0],
            "结束时间": [18.0, 18.0],
            "容量1": [100.0, 100.0],
            "容量2": [100.0, 100.0],
            "容量3": [100.0, 100.0],
            "容量4": [100.0, 100.0],
        }
    )

    vehicles_df = pd.DataFrame(
        {
            "车辆类型": ["A", "B", "C", "D"],
            "对应垃圾": GAR_TYPES,
            "载重": [5, 5, 5, 5],
            "容积": [10, 10, 10, 10],
            "单位距离成本": [1, 1, 1, 1],
            "空驶碳排放": [0.1, 0.1, 0.1, 0.1],
            "载货碳排放": [0.2, 0.2, 0.2, 0.2],
        }
    )

    data = ProblemData(
        input_path=Path("data/整理后数据.xlsx"),
        points_df=points_df,
        vehicles_df=vehicles_df,
        stations_df=stations_df,
        long_df=None,
        point_ids=[1, 2],
        station_ids=[10, 20],
        point_index={1: 0, 2: 1},
        station_index={10: 0, 20: 1},
        vehicle_map={
            "厨余垃圾": {"车辆类型": "A"},
            "可回收物": {"车辆类型": "B"},
            "有害垃圾": {"车辆类型": "C"},
            "其他垃圾": {"车辆类型": "D"},
        },
        build_costs=np.array([1000.0, 2000.0]),
        capacities={
            "厨余垃圾": np.array([100.0, 100.0]),
            "可回收物": np.array([100.0, 100.0]),
            "有害垃圾": np.array([100.0, 100.0]),
            "其他垃圾": np.array([100.0, 100.0]),
        },
        demands={
            "厨余垃圾": np.array([1.0, 2.0]),
            "可回收物": np.array([1.0, 2.0]),
            "有害垃圾": np.array([1.0, 2.0]),
            "其他垃圾": np.array([1.0, 2.0]),
        },
        D_ps_dist=np.array([[1000.0, 1200.0], [1300.0, 1400.0]]),
        D_ps_time_h=np.array([[0.1, 0.12], [0.13, 0.14]]),
        D_pp_dist={("10", "厨余垃圾"): np.array([[0.0, 500.0], [500.0, 0.0]])},
        D_pp_time_h={("10", "厨余垃圾"): np.array([[0.0, 0.05], [0.05, 0.0]])},
    )

    print("ProblemData 创建成功")
    print("D_ps_dist shape =", data.D_ps_dist.shape)
    print("D_ps_time_h shape =", data.D_ps_time_h.shape)
    print("D_ps 兼容属性是否可读 =", data.D_ps.shape)
    print("D_pp 类型 =", type(data.D_pp))
    print("检查通过")


if __name__ == "__main__":
    main()