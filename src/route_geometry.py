from __future__ import annotations

from typing import Any


def _parse_polyline(polyline: str) -> list[list[float]]:
    coords = []
    if not polyline:
        return coords

    for pair in polyline.split(";"):
        lon_str, lat_str = pair.split(",")
        coords.append([float(lon_str), float(lat_str)])
    return coords


def _merge_coords(segments: list[list[list[float]]]) -> list[list[float]]:
    merged: list[list[float]] = []
    for seg in segments:
        if not seg:
            continue
        if not merged:
            merged.extend(seg)
        else:
            # 避免相邻段首尾重复
            if merged[-1] == seg[0]:
                merged.extend(seg[1:])
            else:
                merged.extend(seg)
    return merged


def build_task_geometry(
    client,
    station_coord: tuple[float, float],
    ordered_point_coords: list[tuple[float, float]],
) -> dict[str, Any]:
    """
    根据任务访问顺序恢复真实折线：
    站 -> 点1 -> 点2 -> ... -> 点n -> 站
    """
    if not ordered_point_coords:
        return {
            "coords": [],
            "distance_m": 0.0,
            "duration_s": 0.0,
        }

    legs: list[tuple[tuple[float, float], tuple[float, float]]] = []

    # 站 -> 第一个点
    legs.append((station_coord, ordered_point_coords[0]))

    # 点 -> 点
    for a, b in zip(ordered_point_coords[:-1], ordered_point_coords[1:]):
        legs.append((a, b))

    # 最后一个点 -> 站
    legs.append((ordered_point_coords[-1], station_coord))

    segment_coords: list[list[list[float]]] = []
    total_distance = 0.0
    total_duration = 0.0

    for origin, destination in legs:
        route = client.driving_route(origin, destination)

        total_distance += float(route.get("distance_m", 0.0))
        total_duration += float(route.get("duration_s", 0.0))

        step_polylines = route.get("step_polylines", [])
        leg_coords: list[list[float]] = []

        for polyline in step_polylines:
            leg_coords.extend(_parse_polyline(polyline))

        segment_coords.append(leg_coords)

    merged_coords = _merge_coords(segment_coords)

    return {
        "coords": merged_coords,
        "distance_m": total_distance,
        "duration_s": total_duration,
    }