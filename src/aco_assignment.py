from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .evaluator import evaluate_solution
from .solution_encoder import ACOParams, GAR_TYPES, ProblemData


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


def construct_assignment_ant(
    data: ProblemData,
    params: ACOParams,
    tau_assign: np.ndarray,
    rng: random.Random,
) -> Dict[int, int]:
    remaining = {gt: data.capacities[gt].copy() for gt in GAR_TYPES}
    opened_stations = set()
    assignment: Dict[int, int] = {}

    point_order = data.point_ids.copy()
    rng.shuffle(point_order)

    for pid in point_order:
        i = data.point_index[pid]
        feasible_choices: List[int] = []
        desirabilities: List[float] = []

        for sid in data.station_ids:
            j = data.station_index[sid]
            hard_feasible = all(
                remaining[gt][j] + 1e-9 >= data.demands[gt][i]
                for gt in GAR_TYPES
            )

            # open_penalty = (
            #     params.lambda_build * float(data.build_costs[j])
            #     if sid not in opened_stations
            #     else 0.0
            # )
            #
            # # 阶段 B 开始，外层分配成本明确使用真实点站距离矩阵
            # eta = 1.0 / (float(data.D_ps_dist[i, j]) + open_penalty + 1e-6)

            open_penalty = (
                params.lambda_build * params.build_cost_scale * float(data.build_costs[j])
                if sid not in opened_stations
                else 0.0
            )
            assignment_dist = float(data.D_ps_dist[i, j]) / max(params.assignment_distance_divisor, 1e-9)
            eta = 1.0 / (assignment_dist + open_penalty + 1e-6)

            score = (float(tau_assign[i, j]) ** params.assign_alpha) * (eta ** params.assign_beta)

            if hard_feasible:
                feasible_choices.append(sid)
                desirabilities.append(score)

        if feasible_choices:
            chosen_sid = roulette_select(feasible_choices, desirabilities, rng)
        else:
            fallback_scores = []
            for sid in data.station_ids:
                j = data.station_index[sid]
                overflow = sum(
                    max(float(data.demands[gt][i]) - float(remaining[gt][j]), 0.0)
                    for gt in GAR_TYPES
                )
                open_penalty = (
                    params.lambda_build * float(data.build_costs[j])
                    if sid not in opened_stations
                    else 0.0
                )
                score = overflow * 1000.0 + float(data.D_ps_dist[i, j]) + open_penalty
                fallback_scores.append((score, sid))
            chosen_sid = min(fallback_scores, key=lambda x: x[0])[1]

        j = data.station_index[chosen_sid]
        assignment[pid] = chosen_sid
        opened_stations.add(chosen_sid)

        for gt in GAR_TYPES:
            remaining[gt][j] -= float(data.demands[gt][i])

    return assignment


def run_assignment_aco(data: ProblemData, params: ACOParams) -> tuple[Dict[str, Any], pd.DataFrame]:
    tau_assign = np.ones((len(data.point_ids), len(data.station_ids)), dtype=float)
    rng = random.Random(params.seed)

    global_best: Dict[str, Any] | None = None
    iteration_rows: List[Dict[str, Any]] = []

    for it in range(1, params.assign_iters + 1):
        generation_solutions: List[Tuple[float, Dict[int, int], Dict[str, Any]]] = []

        for ant_idx in range(1, params.assign_ants + 1):
            assignment = construct_assignment_ant(data, params, tau_assign, rng)
            evaluation = evaluate_solution(
                data,
                params,
                assignment,
                routing_seed=rng.randint(0, 10**9),
            )
            generation_solutions.append((float(evaluation["objective"]), assignment, evaluation))

            if global_best is None or float(evaluation["objective"]) < float(global_best["objective"]):
                global_best = {
                    "iter": it,
                    "ant": ant_idx,
                    **evaluation,
                }

        tau_assign *= (1.0 - params.assign_rho)

        generation_solutions.sort(key=lambda x: x[0])
        elite_count = max(1, params.assign_ants // 3)
        elites = generation_solutions[:elite_count]

        for rank, (obj_value, assignment, _evaluation) in enumerate(elites):
            # rank 0 是最强蚂蚁，赋予最高权重；rank 越高权重越低
            weight = 2.0 / (rank + 1)
            deposit = (params.assign_q * weight) / (obj_value + 1e-6)
            for pid, sid in assignment.items():
                i = data.point_index[pid]
                j = data.station_index[sid]
                tau_assign[i, j] += deposit

        best_current_obj, best_current_assignment, _ = generation_solutions[0]
        used_current = sorted(set(best_current_assignment.values()))
        iteration_rows.append(
            {
                "迭代": it,
                "当代最优目标值": round(float(best_current_obj), 6),
                "全局最优目标值": round(float(global_best["objective"]), 6),
                "当代启用站数": len(used_current),
                "当代启用站集合": ",".join(str(x) for x in used_current),
            }
        )

        print(
            f"[迭代 {it:02d}] 当代最优={best_current_obj:.3f} | "
            f"全局最优={global_best['objective']:.3f} | 启用站={used_current}"
        )

    if global_best is None:
        raise RuntimeError("ACO 未产生有效解")

    return global_best, pd.DataFrame(iteration_rows)