from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np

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


def station_point_distance(data: ProblemData, station_id: int, point_id: int) -> float:
    prow = data.points_df.loc[data.points_df["点编号"] == point_id].iloc[0]
    srow = data.stations_df.loc[data.stations_df["中转站编号"] == station_id].iloc[0]
    return math.hypot(float(prow["x坐标"]) - float(srow["x坐标"]), float(prow["y坐标"]) - float(srow["y坐标"]))


def sequence_distance(data: ProblemData, station_id: int, seq: List[int]) -> float:
    if not seq:
        return 0.0

    total = station_point_distance(data, station_id, seq[0]) + station_point_distance(data, station_id, seq[-1])
    for a, b in zip(seq[:-1], seq[1:]):
        total += float(data.D_pp[data.point_index[a], data.point_index[b]])
    return total


def aco_route_order(
    data: ProblemData,
    params: ACOParams,
    station_id: int,
    point_ids: List[int],
    rng_seed: int,
) -> Tuple[List[int], List[float]]:
    if len(point_ids) <= 1:
        return point_ids.copy(), [0.0]

    rng = random.Random(rng_seed)
    n = len(point_ids)
    local_index = {pid: i for i, pid in enumerate(point_ids)}

    tau = np.ones((n, n), dtype=float)
    eta = np.zeros((n, n), dtype=float)

    for i, pi in enumerate(point_ids):
        for j, pj in enumerate(point_ids):
            if i != j:
                dist = float(data.D_pp[data.point_index[pi], data.point_index[pj]])
                eta[i, j] = 1.0 / (dist + 1e-6)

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
                    desirabilities = [(start_eta[local_index[pid]] ** params.route_beta) for pid in unvisited]
                else:
                    i = local_index[current_pid]
                    desirabilities = []
                    for pid in unvisited:
                        j = local_index[pid]
                        score = (float(tau[i, j]) ** params.route_alpha) * (float(eta[i, j]) ** params.route_beta)
                        desirabilities.append(score)

                next_pid = roulette_select(unvisited, desirabilities, rng)
                order.append(next_pid)
                unvisited.remove(next_pid)
                current_pid = next_pid

            total_length = sequence_distance(data, station_id, order)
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

    return best_order if best_order is not None else point_ids.copy(), history
