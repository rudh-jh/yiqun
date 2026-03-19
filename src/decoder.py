from __future__ import annotations

from typing import List, Tuple

from .solution_encoder import ProblemData


def decode_routes_by_capacity(data: ProblemData, garbage_type: str, order: List[int]) -> List[Tuple[List[int], float]]:
    vehicle = data.vehicle_map[garbage_type]
    capacity = float(vehicle["载重"])

    routes: List[Tuple[List[int], float]] = []
    current_route: List[int] = []
    current_load = 0.0

    for pid in order:
        demand = float(data.points_df.loc[data.points_df["点编号"] == pid, garbage_type].iloc[0])
        if demand <= 0:
            continue

        if current_route and current_load + demand > capacity + 1e-9:
            routes.append((current_route.copy(), current_load))
            current_route = [pid]
            current_load = demand
        else:
            current_route.append(pid)
            current_load += demand

    if current_route:
        routes.append((current_route.copy(), current_load))

    return routes
