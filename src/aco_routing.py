from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np

from .network_matrix import build_local_point_point_matrix
from .providers.amap_client import AmapClient
from .solution_encoder import ACOParams, ProblemData


def roulette_select(choices: List[int], weights: List[float], rng: random.Random) -> int:
    total = float(sum(weights))
    if total <= 0:
        return rng.choice(choices)

    r = rng.random() * total
    cumulative = 0.0
    for choice, weight in zip(choices, weights):
        cumulative += float(weight)
        if cumulative >= r:
            return choice
    return choices[-1]


def _is_amap_mode(data: ProblemData) -> bool:
    api_params = getattr(data, "api_params", None)
    return api_params is not None and api_params.map_provider == "amap"


def _get_point_coord(data: ProblemData, point_id: int) -> tuple[float, float]:
    gi = data.point_index[point_id]
    row = data.points_df.iloc[gi]
    return float(row["x坐标"]), float(row["y坐标"])


def station_point_distance(data: ProblemData, station_id: int, point_id: int) -> float:
    """
    站 <-> 点距离：
    - 高德模式下：使用真实 D_ps_dist
    - 欧式模式下：保留原欧式距离
    """
    gi = data.point_index[point_id]
    sj = data.station_index[station_id]

    if _is_amap_mode(data) and data.D_ps_dist is not None:
        return float(data.D_ps_dist[gi, sj])

    prow = data.points_df.iloc[gi]
    srow = data.stations_df.iloc[sj]
    return math.hypot(
        float(prow["x坐标"]) - float(srow["x坐标"]),
        float(prow["y坐标"]) - float(srow["y坐标"]),
    )


def sequence_distance(
    data: ProblemData,
    station_id: int,
    seq: List[int],
    local_index: dict[int, int] | None = None,
    local_pp_dist: np.ndarray | None = None,
) -> float:
    """
    路径总长度：
    - 起点站 -> 第一个点
    - 点间转移
    - 最后一个点 -> 回站
    """
    if not seq:
        return 0.0

    total = station_point_distance(data, station_id, seq[0]) + station_point_distance(data, station_id, seq[-1])

    for a, b in zip(seq[:-1], seq[1:]):
        if local_pp_dist is not None and local_index is not None:
            total += float(local_pp_dist[local_index[a], local_index[b]])
        else:
            total += float(data.D_pp_dist[data.point_index[a], data.point_index[b]])

    return total


def aco_route_order(
    data: ProblemData,
    params: ACOParams,
    station_id: int,
    point_ids: List[int],
    rng_seed: int,
) -> Tuple[List[int], List[float], dict]:
    n = len(point_ids)
    local_index = {pid: i for i, pid in enumerate(point_ids)}

    if n <= 1:
        zero_dist = np.zeros((n, n), dtype=float)
        zero_time = np.zeros((n, n), dtype=float)
        route_ctx = {
            "route_mode": "amap" if _is_amap_mode(data) else "euclid",
            "local_index": local_index,
            "local_pp_dist": zero_dist,
            "local_pp_time_h": zero_time,
        }
        return point_ids.copy(), [0.0], route_ctx

    rng = random.Random(rng_seed)

    # ===== 阶段 B：高德模式下，构建当前子问题的局部真实点点矩阵 =====
    local_pp_dist: np.ndarray | None = None
    local_pp_time_h: np.ndarray | None = None

    if _is_amap_mode(data):
        api_params = getattr(data, "api_params", None)
        if api_params is None:
            raise ValueError("高德模式下缺少 data.api_params")

        client = AmapClient(api_params)

        # 当前默认 points_df 里的 x/y 已是可直接用于高德的 lon/lat
        sub_coords = [_get_point_coord(data, pid) for pid in point_ids]

        local_pp_dist, local_pp_time_h = build_local_point_point_matrix(
            point_ids=point_ids,
            point_coords=sub_coords,
            client=client,
        )

    tau = np.ones((n, n), dtype=float)
    eta = np.zeros((n, n), dtype=float)

    # ===== 启发式信息矩阵 =====
    for i, pi in enumerate(point_ids):
        for j, pj in enumerate(point_ids):
            if i == j:
                continue

            if local_pp_dist is not None:
                dist = float(local_pp_dist[i, j])
            else:
                dist = float(data.D_pp_dist[data.point_index[pi], data.point_index[pj]])

            eta[i, j] = 1.0 / (dist + 1e-6)

    # ===== 起点启发式：站 -> 点 =====
    start_eta = np.array(
        [1.0 / (station_point_distance(data, station_id, pid) + 1e-6) for pid in point_ids],
        dtype=float,
    )

    best_order: List[int] | None = None
    best_length = float("inf")
    history: List[float] = []

    for _ in range(params.route_iters):
        ant_solutions: List[Tuple[float, List[int]]] = []

        for _ant in range(params.route_ants):
            unvisited = point_ids.copy()
            current_pid = None
            order: List[int] = []

            while unvisited:
                if current_pid is None:
                    desirabilities = [
                        (start_eta[local_index[pid]] ** params.route_beta)
                        for pid in unvisited
                    ]
                else:
                    i = local_index[current_pid]
                    desirabilities = []
                    for pid in unvisited:
                        j = local_index[pid]
                        score = (float(tau[i, j]) ** params.route_alpha) * (
                            float(eta[i, j]) ** params.route_beta
                        )
                        desirabilities.append(score)

                next_pid = roulette_select(unvisited, desirabilities, rng)
                order.append(next_pid)
                unvisited.remove(next_pid)
                current_pid = next_pid

            total_length = sequence_distance(
                data=data,
                station_id=station_id,
                seq=order,
                local_index=local_index,
                local_pp_dist=local_pp_dist,
            )
            ant_solutions.append((total_length, order))

            if total_length < best_length:
                best_length = total_length
                best_order = order.copy()

        tau *= (1.0 - params.route_rho)

        for length, order in ant_solutions:
            deposit = params.route_q / (length + 1e-6)
            for a, b in zip(order[:-1], order[1:]):
                i = local_index[a]
                j = local_index[b]
                tau[i, j] += deposit
                tau[j, i] += deposit

        history.append(best_length)

    route_ctx = {
        "route_mode": "amap" if local_pp_dist is not None else "euclid",
        "local_index": local_index,
        "local_pp_dist": local_pp_dist,
        "local_pp_time_h": local_pp_time_h,
    }

    return best_order if best_order is not None else point_ids.copy(), history, route_ctx