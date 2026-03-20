from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def export_results_to_excel(result_frames: Dict[str, pd.DataFrame], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in result_frames.items():
            safe_sheet_name = str(sheet_name)[:31]
            if df is None or df.empty:
                pd.DataFrame([{"提示": "该表暂无数据"}]).to_excel(writer, sheet_name=safe_sheet_name, index=False)
            else:
                df.to_excel(writer, sheet_name=safe_sheet_name, index=False)


def export_tasks_geojson(data, tasks_df: pd.DataFrame, output_path: str | Path) -> None:
    """
    根据任务明细表恢复真实路线并导出 GeoJSON
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if tasks_df is None or tasks_df.empty:
        geojson = {
            "type": "FeatureCollection",
            "features": [],
        }
        output_path.write_text(
            json.dumps(geojson, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    api_params = getattr(data, "api_params", None)
    if api_params is None or api_params.map_provider != "amap":
        raise ValueError("GeoJSON 导出要求 data.api_params.map_provider == 'amap'")

    # 延迟导入，避免未启用 GeoJSON 时增加耦合
    from .providers.amap_client import AmapClient
    from .route_geometry import build_task_geometry

    client = AmapClient(api_params)
    features = []

    for _, row in tasks_df.iterrows():
        station_id = int(row["station_id"])
        route_point_ids_raw = str(row["route_point_ids"]).strip()

        if not route_point_ids_raw:
            continue

        route_point_ids = [int(x) for x in route_point_ids_raw.split(",") if str(x).strip()]

        station_row = data.stations_df.iloc[data.station_index[station_id]]
        station_coord = (
            float(station_row["x坐标"]),
            float(station_row["y坐标"]),
        )

        ordered_point_coords = []
        for pid in route_point_ids:
            point_row = data.points_df.iloc[data.point_index[pid]]
            ordered_point_coords.append(
                (
                    float(point_row["x坐标"]),
                    float(point_row["y坐标"]),
                )
            )

        geom_info = build_task_geometry(
            client=client,
            station_coord=station_coord,
            ordered_point_coords=ordered_point_coords,
        )

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": geom_info["coords"],
            },
            "properties": {
                "task_id": f"{station_id}_{row['垃圾类型']}_{row['趟次']}",
                "station_id": station_id,
                "garbage_type": row["垃圾类型"],
                "trip_no": int(row["趟次"]),
                "distance_m": float(row["real_distance_m"]),
                "duration_h": float(row["real_duration_h"]),
                "load_ton": float(row["装载量"]),
                "vehicle_type": row["车辆类型"],
                "route_mode": row.get("route_mode", "amap"),
                "route_point_ids": route_point_ids_raw,
            },
        }
        features.append(feature)

    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }

    output_path.write_text(
        json.dumps(geojson, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def export_results(result_frames: Dict[str, pd.DataFrame], output_path: str | Path) -> None:
    """
    保留旧接口，避免 main.py 还没改时报错。
    """
    export_results_to_excel(result_frames, output_path)