from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .solution_encoder import ACOParams, ProblemData


def estimate_task_duration(distance: float, stop_count: int, params: ACOParams) -> float:
    return distance / params.speed + stop_count * params.service_time_per_point + params.unload_time


def check_time_window(duration: float, station_row: pd.Series, params: ACOParams) -> tuple[bool, float]:
    available_hours = float(station_row["结束时间"] - station_row["开始时间"])
    is_ok = duration <= available_hours + params.time_tolerance
    return is_ok, available_hours


def summarize_task_groups(tasks_df: pd.DataFrame, data: ProblemData) -> pd.DataFrame:
    if tasks_df.empty:
        return pd.DataFrame()

    rows = []
    for (sid, garbage_type), grp in tasks_df.groupby(["中转站编号", "垃圾类型"]):
        srow = data.stations_df.loc[data.stations_df["中转站编号"] == sid].iloc[0]
        available_hours = float(srow["结束时间"] - srow["开始时间"])
        total_task_hours = float(grp["任务时长"].sum())
        min_vehicles = max(1, math.ceil(total_task_hours / available_hours)) if available_hours > 0 else np.nan

        rows.append(
            {
                "中转站编号": sid,
                "垃圾类型": garbage_type,
                "任务数量": int(len(grp)),
                "总距离": round(float(grp["路线距离"].sum()), 3),
                "总运输成本": round(float(grp["运输成本"].sum()), 3),
                "总碳排放": round(float(grp["碳排放"].sum()), 3),
                "总任务时长": round(total_task_hours, 3),
                "站点可用时长": round(available_hours, 3),
                "最少车辆需求": int(min_vehicles) if not pd.isna(min_vehicles) else None,
                "时间窗全部满足": "是" if (grp["时间窗是否满足"] == "是").all() else "否",
            }
        )

    return pd.DataFrame(rows)
