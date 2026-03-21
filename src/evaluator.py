from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .aco_routing import aco_route_order
from .decoder import decode_routes_by_capacity
from .scheduler import (
    check_time_window,
    summarize_task_groups,
    compute_task_metrics,
)
from .solution_encoder import ACOParams, CAPACITY_COLS, GAR_TYPES, ProblemData


def evaluate_solution(
    data: ProblemData,
    params: ACOParams,
    assignment: Dict[int, int],
    routing_seed: int,
) -> Dict[str, Any]:
    used_stations = sorted(set(assignment.values()))
    build_cost = float(
        data.stations_df.loc[
            data.stations_df["中转站编号"].isin(used_stations),
            "建设成本",
        ].sum()
    ) * float(params.build_cost_scale)

    station_loads = {sid: {gt: 0.0 for gt in GAR_TYPES} for sid in data.station_ids}
    for pid, sid in assignment.items():
        prow = data.points_df.loc[data.points_df["点编号"] == pid].iloc[0]
        for gt in GAR_TYPES:
            station_loads[sid][gt] += float(prow[gt])

    penalty = 0.0
    for sid in data.station_ids:
        srow = data.stations_df.loc[data.stations_df["中转站编号"] == sid].iloc[0]
        for gt in GAR_TYPES:
            over = max(station_loads[sid][gt] - float(srow[CAPACITY_COLS[gt]]), 0.0)
            penalty += over * float(params.capacity_penalty_per_unit)

    task_rows = []
    routing_history_rows = []
    total_distance = 0.0
    total_duration_h = 0.0
    total_transport_cost = 0.0
    total_carbon = 0.0
    total_route_count = 0
    time_violation_count = 0
    local_seed = routing_seed

    for sid in used_stations:
        srow = data.stations_df.loc[data.stations_df["中转站编号"] == sid].iloc[0]
        for gt in GAR_TYPES:
            sub_points = []
            for pid, assigned_sid in assignment.items():
                if assigned_sid != sid:
                    continue
                demand = float(data.points_df.loc[data.points_df["点编号"] == pid, gt].iloc[0])
                if demand > 0:
                    sub_points.append(pid)
            if not sub_points:
                continue

            best_order, route_history, route_ctx = aco_route_order(
                data,
                params,
                sid,
                sub_points,
                rng_seed=local_seed,
            )
            local_seed += 1
            routes = decode_routes_by_capacity(data, gt, best_order)
            vehicle = data.vehicle_map[gt]

            for idx, value in enumerate(route_history, start=1):
                routing_history_rows.append(
                    {
                        "中转站编号": sid,
                        "垃圾类型": gt,
                        "路径ACO迭代": idx,
                        "当前最优顺序距离": round(float(value), 6),
                    }
                )

            for trip_no, (route, load) in enumerate(routes, start=1):
                route_metrics = compute_task_metrics(
                    data=data,
                    params=params,
                    station_id=sid,
                    route=route,
                    route_ctx=route_ctx,
                )
                distance = float(route_metrics["real_distance_m"])
                duration = float(route_metrics["real_duration_h"])
                drive_time_h = float(route_metrics["drive_time_h"])
                service_time_h = float(route_metrics["service_time_h"])
                unload_time_h = float(route_metrics["unload_time_h"])

                distance_units = distance / max(float(params.distance_unit_divisor), 1e-9)
                transport_cost = distance_units * float(vehicle["单位距离成本"])
                carbon = (
                    distance_units * float(vehicle["空驶碳排放"])
                    + load * float(vehicle["载货碳排放"])
                )

                time_ok, available_hours = check_time_window(duration, srow, params)
                if not time_ok:
                    time_violation_count += 1
                    penalty += max(duration - available_hours, 0.0) * float(params.time_window_penalty_per_h)

                total_distance += distance
                total_duration_h += duration
                total_transport_cost += transport_cost
                total_carbon += carbon
                total_route_count += 1

                task_rows.append(
                    {
                        "中转站编号": sid,
                        "垃圾类型": gt,
                        "车辆类型": vehicle["车辆类型"],
                        "趟次": trip_no,
                        "服务点数": len(route),
                        "访问点序列": " -> ".join([str(sid)] + [str(p) for p in route] + [str(sid)]),
                        "装载量": round(load, 3),
                        "载重上限": float(vehicle["载重"]),
                        "载重利用率": round(load / float(vehicle["载重"]), 4)
                        if float(vehicle["载重"]) > 0
                        else 0.0,
                        "路线距离": round(distance, 3),
                        "任务时长": round(duration, 6),
                        "运输成本": round(transport_cost, 3),
                        "碳排放": round(carbon, 3),
                        "开始时间": float(srow["开始时间"]),
                        "结束时间": float(srow["结束时间"]),
                        "时间窗是否满足": "是" if time_ok else "否",
                        "station_id": sid,
                        "route_point_ids": ",".join(str(p) for p in route),
                        "real_distance_m": round(distance, 3),
                        "real_duration_h": round(duration, 6),
                        "drive_time_h": round(drive_time_h, 6),
                        "service_time_h": round(service_time_h, 6),
                        "unload_time_h": round(unload_time_h, 6),
                        "route_mode": route_ctx.get("route_mode", "euclid") if route_ctx else "euclid",
                    }
                )

    objective = build_cost + total_transport_cost + total_carbon + penalty
    return {
        "assignment": assignment,
        "used_stations": used_stations,
        "station_loads": station_loads,
        "build_cost": build_cost,
        "total_distance": total_distance,
        "total_duration_h": total_duration_h,
        "transport_cost": total_transport_cost,
        "carbon": total_carbon,
        "penalty": penalty,
        "objective": objective,
        "route_count": total_route_count,
        "time_violation_count": time_violation_count,
        "tasks": task_rows,
        "routing_history": routing_history_rows,
    }


def build_result_frames(
    data: ProblemData,
    params: ACOParams,
    best_solution: Dict[str, Any],
    iteration_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    assignment = best_solution["assignment"]
    used_stations = set(best_solution["used_stations"])
    station_loads = best_solution["station_loads"]

    assignment_rows = []
    for _, row in data.points_df.iterrows():
        pid = int(row["点编号"])
        sid = int(assignment[pid])
        dist = float(data.D_ps_dist[data.point_index[pid], data.station_index[sid]])
        assignment_rows.append(
            {
                "点编号": pid,
                "分配中转站": sid,
                "是否启用站": "是" if sid in used_stations else "否",
                "分配距离": round(dist, 3),
                "厨余垃圾": float(row["厨余垃圾"]),
                "可回收物": float(row["可回收物"]),
                "有害垃圾": float(row["有害垃圾"]),
                "其他垃圾": float(row["其他垃圾"]),
                "分类合计": float(
                    row["厨余垃圾"] + row["可回收物"] + row["有害垃圾"] + row["其他垃圾"]
                ),
            }
        )
    assignment_df = pd.DataFrame(assignment_rows).sort_values(["分配中转站", "点编号"]).reset_index(drop=True)

    station_rows = []
    for _, srow in data.stations_df.iterrows():
        sid = int(srow["中转站编号"])
        loads = station_loads[sid]
        food = loads["厨余垃圾"]
        rec = loads["可回收物"]
        haz = loads["有害垃圾"]
        oth = loads["其他垃圾"]
        station_rows.append(
            {
                "中转站编号": sid,
                "是否启用": "是" if sid in used_stations else "否",
                "建设成本": float(srow["建设成本"]),
                "开始时间": float(srow["开始时间"]),
                "结束时间": float(srow["结束时间"]),
                "厨余垃圾总量": round(food, 3),
                "可回收物总量": round(rec, 3),
                "有害垃圾总量": round(haz, 3),
                "其他垃圾总量": round(oth, 3),
                "分类总量": round(food + rec + haz + oth, 3),
                "厨余容量": float(srow["容量1"]),
                "可回收容量": float(srow["容量2"]),
                "有害容量": float(srow["容量3"]),
                "其他容量": float(srow["容量4"]),
                "厨余是否超限": "超限" if food > float(srow["容量1"]) + 1e-9 else "正常",
                "可回收是否超限": "超限" if rec > float(srow["容量2"]) + 1e-9 else "正常",
                "有害是否超限": "超限" if haz > float(srow["容量3"]) + 1e-9 else "正常",
                "其他是否超限": "超限" if oth > float(srow["容量4"]) + 1e-9 else "正常",
            }
        )
    station_df = pd.DataFrame(station_rows).sort_values("中转站编号").reset_index(drop=True)

    tasks_df = pd.DataFrame(best_solution["tasks"])
    if not tasks_df.empty:
        tasks_df = tasks_df.sort_values(["中转站编号", "垃圾类型", "趟次"]).reset_index(drop=True)

    task_summary_df = summarize_task_groups(tasks_df, data)
    total_metrics_df = pd.DataFrame(
        [
            {"指标": "输入文件", "数值": str(data.input_path.name), "备注": str(data.input_path.name)},
            {"指标": "随机种子", "数值": params.seed, "备注": "保证结果可复现"},
            {"指标": "启用中转站数量", "数值": len(used_stations), "备注": ",".join(str(x) for x in sorted(used_stations))},
            {"指标": "启用中转站集合", "数值": ",".join(str(x) for x in sorted(used_stations)), "备注": "隐式选址结果"},
            {"指标": "总建设成本", "数值": round(float(best_solution["build_cost"]), 3), "备注": "启用站建设成本求和（已乘 build_cost_scale）"},
            {"指标": "总运输距离", "数值": round(float(best_solution["total_distance"]), 3), "备注": "全部任务路线距离之和（米）"},
            {"指标": "总运输时间", "数值": round(float(best_solution["total_duration_h"]), 6), "备注": "全部任务真实时长之和（小时）"},
            {"指标": "总运输成本", "数值": round(float(best_solution["transport_cost"]), 3), "备注": "(距离 / distance_unit_divisor) × 单位距离成本"},
            {"指标": "总碳排放", "数值": round(float(best_solution["carbon"]), 3), "备注": "(距离 / distance_unit_divisor) × 空驶碳排放 + 载货碳排放 × 垃圾量"},
            {"指标": "总任务数", "数值": int(best_solution["route_count"]), "备注": "多趟运输任务总数"},
            {"指标": "时间窗违规任务数", "数值": int(best_solution["time_violation_count"]), "备注": "单趟任务时长超过站点可用时长"},
            {"指标": "惩罚项", "数值": round(float(best_solution["penalty"]), 3), "备注": "容量超限/时间窗违规惩罚"},
            {"指标": "综合目标值", "数值": round(float(best_solution["objective"]), 3), "备注": "建设成本 + 运输成本 + 碳排放 + 惩罚项"},
            {"指标": "最优解出现迭代", "数值": int(best_solution["iter"]), "备注": f"第 {best_solution['ant']} 只蚂蚁"},
        ]
    )
    params_df = pd.DataFrame(
        [
            ("assign_ants", params.assign_ants, "外层分配 ACO 蚂蚁数"),
            ("assign_iters", params.assign_iters, "外层分配 ACO 迭代数"),
            ("assign_alpha", params.assign_alpha, "分配信息素重要度"),
            ("assign_beta", params.assign_beta, "分配启发因子重要度"),
            ("assign_rho", params.assign_rho, "分配信息素挥发率"),
            ("assign_q", params.assign_q, "分配信息素增量系数"),
            ("lambda_build", params.lambda_build, "未开站建设成本惩罚系数"),
            ("route_ants", params.route_ants, "路径 ACO 蚂蚁数"),
            ("route_iters", params.route_iters, "路径 ACO 迭代数"),
            ("route_alpha", params.route_alpha, "路径信息素重要度"),
            ("route_beta", params.route_beta, "路径启发因子重要度"),
            ("route_rho", params.route_rho, "路径信息素挥发率"),
            ("route_q", params.route_q, "路径信息素增量系数"),
            ("speed", params.speed, "平均行驶速度"),
            ("service_time_per_point", params.service_time_per_point, "单点服务时间"),
            ("unload_time", params.unload_time, "单趟卸载时间"),
            ("time_tolerance", params.time_tolerance, "时间窗容差"),
            ("distance_unit_divisor", params.distance_unit_divisor, "成本/碳排放用距离除数，amap 建议 1000"),
            ("assignment_distance_divisor", params.assignment_distance_divisor, "点站分配启发式距离除数，amap 建议 1000"),
            ("build_cost_scale", params.build_cost_scale, "建设成本缩放系数"),
            ("capacity_penalty_per_unit", params.capacity_penalty_per_unit, "容量超限单位惩罚"),
            ("time_window_penalty_per_h", params.time_window_penalty_per_h, "时间窗超时单位惩罚"),
        ],
        columns=["参数名", "参数值", "说明"],
    )
    route_history_df = pd.DataFrame(best_solution["routing_history"])
    if not route_history_df.empty:
        route_history_df = route_history_df.sort_values(["中转站编号", "垃圾类型", "路径ACO迭代"]).reset_index(drop=True)

    input_summary_df = pd.DataFrame(
        [
            {"项目": "收集点数量", "数值": int(len(data.points_df)), "备注": "来自收集点总表"},
            {"项目": "候选中转站数量", "数值": int(len(data.stations_df)), "备注": "来自中转站参数表"},
            {"项目": "车辆类型数量", "数值": int(len(data.vehicles_df)), "备注": "来自车辆参数表"},
            {"项目": "厨余垃圾总量", "数值": round(float(data.points_df["厨余垃圾"].sum()), 3), "备注": "来自收集点总表"},
            {"项目": "可回收物总量", "数值": round(float(data.points_df["可回收物"].sum()), 3), "备注": "来自收集点总表"},
            {"项目": "有害垃圾总量", "数值": round(float(data.points_df["有害垃圾"].sum()), 3), "备注": "来自收集点总表"},
            {"项目": "其他垃圾总量", "数值": round(float(data.points_df["其他垃圾"].sum()), 3), "备注": "来自收集点总表"},
        ]
    )

    return {
        "ACO_点站分配结果": assignment_df,
        "ACO_中转站汇总": station_df,
        "ACO_任务明细": tasks_df,
        "ACO_任务汇总": task_summary_df,
        "ACO_总指标": total_metrics_df,
        "ACO_参数设置": params_df,
        "ACO_分配迭代记录": iteration_df,
        "ACO_路径迭代记录": route_history_df,
        "输入数据摘要": input_summary_df,
    }
