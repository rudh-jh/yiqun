from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.solution_encoder import (
    APIParams,
    ProblemData,
    GAR_TYPES,
)


class TestSolutionEncoderSmoke(unittest.TestCase):
    def setUp(self):
        # 伪造最小可用 DataFrame，先不关心真实业务，只验证结构是否能装进去
        self.points_df = pd.DataFrame(
            {
                "点编号": [101, 102],
                "x坐标": [120.1, 120.2],
                "y坐标": [30.1, 30.2],
                "厨余垃圾": [1.0, 2.0],
                "可回收物": [0.5, 1.0],
                "有害垃圾": [0.1, 0.2],
                "其他垃圾": [0.8, 1.2],
            }
        )

        self.stations_df = pd.DataFrame(
            {
                "中转站编号": [201, 202],
                "x坐标": [120.3, 120.4],
                "y坐标": [30.3, 30.4],
                "建设成本": [1000.0, 1200.0],
                "开始时间": [8.0, 8.0],
                "结束时间": [18.0, 18.0],
                "容量1": [100.0, 100.0],
                "容量2": [100.0, 100.0],
                "容量3": [100.0, 100.0],
                "容量4": [100.0, 100.0],
            }
        )

        self.vehicles_df = pd.DataFrame(
            {
                "车辆类型": ["厨余车", "回收车", "有害车", "其他车"],
                "对应垃圾": GAR_TYPES,
                "载重": [5.0, 5.0, 5.0, 5.0],
                "容积": [10.0, 10.0, 10.0, 10.0],
                "单位距离成本": [1.0, 1.0, 1.0, 1.0],
                "空驶碳排放": [0.1, 0.1, 0.1, 0.1],
                "载货碳排放": [0.2, 0.2, 0.2, 0.2],
            }
        )

        self.long_df = None

        self.point_ids = [101, 102]
        self.station_ids = [201, 202]
        self.point_index = {101: 0, 102: 1}
        self.station_index = {201: 0, 202: 1}

        self.vehicle_map = {
            "厨余垃圾": {"车辆类型": "厨余车"},
            "可回收物": {"车辆类型": "回收车"},
            "有害垃圾": {"车辆类型": "有害车"},
            "其他垃圾": {"车辆类型": "其他车"},
        }

        self.build_costs = np.array([1000.0, 1200.0], dtype=float)

        self.capacities = {
            "厨余垃圾": np.array([100.0, 100.0], dtype=float),
            "可回收物": np.array([100.0, 100.0], dtype=float),
            "有害垃圾": np.array([100.0, 100.0], dtype=float),
            "其他垃圾": np.array([100.0, 100.0], dtype=float),
        }

        self.demands = {
            "厨余垃圾": np.array([1.0, 2.0], dtype=float),
            "可回收物": np.array([0.5, 1.0], dtype=float),
            "有害垃圾": np.array([0.1, 0.2], dtype=float),
            "其他垃圾": np.array([0.8, 1.2], dtype=float),
        }

        self.D_ps_dist = np.array([[1000.0, 1500.0], [1200.0, 1300.0]], dtype=float)
        self.D_ps_time_h = np.array([[0.10, 0.15], [0.12, 0.13]], dtype=float)

        # 局部点点矩阵先用 dict 骨架模拟
        self.D_pp_dist = {
            ("station_201", "厨余垃圾"): np.array([[0.0, 500.0], [500.0, 0.0]], dtype=float)
        }
        self.D_pp_time_h = {
            ("station_201", "厨余垃圾"): np.array([[0.0, 0.05], [0.05, 0.0]], dtype=float)
        }

    def test_api_params_can_init(self):
        params = APIParams()
        self.assertEqual(params.map_provider, "amap")
        self.assertTrue(hasattr(params, "amap_key_env"))
        self.assertTrue(hasattr(params, "coord_sys"))
        self.assertTrue(hasattr(params, "cache_dir"))

    def test_problem_data_can_init(self):
        data = ProblemData(
            input_path=Path("data/整理后数据.xlsx"),
            points_df=self.points_df,
            vehicles_df=self.vehicles_df,
            stations_df=self.stations_df,
            long_df=self.long_df,
            point_ids=self.point_ids,
            station_ids=self.station_ids,
            point_index=self.point_index,
            station_index=self.station_index,
            vehicle_map=self.vehicle_map,
            build_costs=self.build_costs,
            capacities=self.capacities,
            demands=self.demands,
            D_ps_dist=self.D_ps_dist,
            D_ps_time_h=self.D_ps_time_h,
            D_pp_dist=self.D_pp_dist,
            D_pp_time_h=self.D_pp_time_h,
        )

        self.assertEqual(data.D_ps_dist.shape, (2, 2))
        self.assertEqual(data.D_ps_time_h.shape, (2, 2))
        self.assertIsInstance(data.D_pp_dist, dict)
        self.assertIsInstance(data.D_pp_time_h, dict)

    def test_compat_property_D_ps(self):
        data = ProblemData(
            input_path=Path("data/整理后数据.xlsx"),
            points_df=self.points_df,
            vehicles_df=self.vehicles_df,
            stations_df=self.stations_df,
            long_df=self.long_df,
            point_ids=self.point_ids,
            station_ids=self.station_ids,
            point_index=self.point_index,
            station_index=self.station_index,
            vehicle_map=self.vehicle_map,
            build_costs=self.build_costs,
            capacities=self.capacities,
            demands=self.demands,
            D_ps_dist=self.D_ps_dist,
            D_ps_time_h=self.D_ps_time_h,
            D_pp_dist=self.D_pp_dist,
            D_pp_time_h=self.D_pp_time_h,
        )

        self.assertTrue(np.array_equal(data.D_ps, data.D_ps_dist))

    def test_compat_property_D_pp(self):
        data = ProblemData(
            input_path=Path("data/整理后数据.xlsx"),
            points_df=self.points_df,
            vehicles_df=self.vehicles_df,
            stations_df=self.stations_df,
            long_df=self.long_df,
            point_ids=self.point_ids,
            station_ids=self.station_ids,
            point_index=self.point_index,
            station_index=self.station_index,
            vehicle_map=self.vehicle_map,
            build_costs=self.build_costs,
            capacities=self.capacities,
            demands=self.demands,
            D_ps_dist=self.D_ps_dist,
            D_ps_time_h=self.D_ps_time_h,
            D_pp_dist=self.D_pp_dist,
            D_pp_time_h=self.D_pp_time_h,
        )

        self.assertIs(data.D_pp, data.D_pp_dist)

    def test_problem_data_allows_empty_pp(self):
        data = ProblemData(
            input_path=Path("data/整理后数据.xlsx"),
            points_df=self.points_df,
            vehicles_df=self.vehicles_df,
            stations_df=self.stations_df,
            long_df=self.long_df,
            point_ids=self.point_ids,
            station_ids=self.station_ids,
            point_index=self.point_index,
            station_index=self.station_index,
            vehicle_map=self.vehicle_map,
            build_costs=self.build_costs,
            capacities=self.capacities,
            demands=self.demands,
            D_ps_dist=self.D_ps_dist,
            D_ps_time_h=self.D_ps_time_h,
            D_pp_dist=None,
            D_pp_time_h=None,
        )

        self.assertIsNone(data.D_pp_dist)
        self.assertIsNone(data.D_pp_time_h)


if __name__ == "__main__":
    unittest.main()