from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .solution_encoder import ACOParams, ProblemData


def estimate_task_duration(distance: float, stop_count: int, params: ACOParams) -> float:
    """
    兼容旧逻辑的估时函数。
    高德模式主流程现在优先使用 compute_task_metrics() 的真实 duration，
    这里只保留给欧式回退或旧调用使用。
    """
    return distance / params.speed + stop_count * params.service_time_per_point + params.unload_time


def get_leg_distance_duration_h(
    data: ProblemData,
    params: ACOParams,
    station_id: int,
    from_pid: int | None,
    to_pid: int | None,
    route_ctx: dict | None,
) -> tuple[float, float]:
    """
    统一读取一段路程的 距离(米) / 时长(小时)

    路段类型：
    - 站 -> 点
    - 点 -> 站
    - 点 -> 点
    """
    station_idx = data.station_index[station_id]

    # 站 -> 点
    if from_pid is None and to_pid is not None:
        gi = data.point_index[to_pid]
        dist = float(data.D_ps_dist[gi, station_idx])

        if data.D_ps_time_h is not None:
            dur_h = float(data.D_ps_time_h[gi, station_idx])
        else:
            dur_h = dist / 1000.0 / params.speed

        return dist, dur_h

    # 点 -> 站
    if from_pid is not None and to_pid is None:
        gi = data.point_index[from_pid]
        dist = float(data.D_ps_dist[gi, station_idx])

        if data.D_ps_time_h is not None:
            dur_h = float(data.D_ps_time_h[gi, station_idx])
        else:
            dur_h = dist / 1000.0 / params.speed

        return dist, dur_h

    # 点 -> 点
    if from_pid is not None and to_pid is not None:
        if route_ctx is not None and route_ctx.get("local_pp_dist") is not None:
            li = route_ctx["local_index"][from_pid]
            lj = route_ctx["local_index"][to_pid]
            dist = float(route_ctx["local_pp_dist"][li, lj])

            if route_ctx.get("local_pp_time_h") is not None:
                dur_h = float(route_ctx["local_pp_time_h"][li, lj])
            else:
                dur_h = dist / 1000.0 / params.speed
        else:
            gi = data.point_index[from_pid]
            gj = data.point_index[to_pid]
            dist = float(data.D_pp_dist[gi, gj])
            dur_h = dist / 1000.0 / params.speed

        return dist, dur_h

    raise ValueError("非法路段：from_pid / to_pid 组合不合法")


def compute_task_metrics(
    data: ProblemData,
    params: ACOParams,
    station_id: int,
    route: list[int],
    route_ctx: dict | None,
) -> dict[str, float]:
    """
    计算单趟任务的真实距离、行驶时长、服务时长、卸载时长、总时长
    """
    if not route:
        return {
            "real_distance_m": 0.0,
            "drive_time_h": 0.0,
            "service_time_h": 0.0,
            "unload_time_h": 0.0,
            "real_duration_h": 0.0,
        }

    total_dist = 0.0
    drive_time_h = 0.0

    # 站 -> 第一个点
    dist, dur_h = get_leg_distance_duration_h(
        data=data,
        params=params,
        station_id=station_id,
        from_pid=None,
        to_pid=route[0],
        route_ctx=route_ctx,
    )
    total_dist += dist
    drive_time_h += dur_h

    # 点 -> 点
    for a, b in zip(route[:-1], route[1:]):
        dist, dur_h = get_leg_distance_duration_h(
            data=data,
            params=params,
            station_id=station_id,
            from_pid=a,
            to_pid=b,
            route_ctx=route_ctx,
        )
        total_dist += dist
        drive_time_h += dur_h

    # 最后一个点 -> 站
    dist, dur_h = get_leg_distance_duration_h(
        data=data,
        params=params,
        station_id=station_id,
        from_pid=route[-1],
        to_pid=None,
        route_ctx=route_ctx,
    )
    total_dist += dist
    drive_time_h += dur_h

    service_time_h = len(route) * float(params.service_time_per_point)
    unload_time_h = float(params.unload_time)
    real_duration_h = drive_time_h + service_time_h + unload_time_h

    return {
        "real_distance_m": total_dist,
        "drive_time_h": drive_time_h,
        "service_time_h": service_time_h,
        "unload_time_h": unload_time_h,
        "real_duration_h": real_duration_h,
    }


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

        duration_col = "real_duration_h" if "real_duration_h" in grp.columns else "任务时长"
        distance_col = "real_distance_m" if "real_distance_m" in grp.columns else "路线距离"

        total_task_hours = float(grp[duration_col].sum())
        min_vehicles = max(1, math.ceil(total_task_hours / available_hours)) if available_hours > 0 else np.nan

        rows.append(
            {
                "中转站编号": sid,
                "垃圾类型": garbage_type,
                "任务数量": int(len(grp)),
                "总距离": round(float(grp[distance_col].sum()), 3),
                "总运输成本": round(float(grp["运输成本"].sum()), 3),
                "总碳排放": round(float(grp["碳排放"].sum()), 3),
                "总任务时长": round(total_task_hours, 6),
                "站点可用时长": round(available_hours, 6),
                "最少车辆需求": int(min_vehicles) if not pd.isna(min_vehicles) else None,
                "时间窗全部满足": "是" if (grp["时间窗是否满足"] == "是").all() else "否",
            }
        )

    return pd.DataFrame(rows)