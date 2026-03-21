#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GeoJSON 可视化脚本
适配垃圾分类运输项目中常见的 GeoJSON 输出结构，支持：

1. 自动居中与缩放
2. routes / stations / demand_points / others 分层显示
3. 路线按 vehicle_id 着色
4. 点位与站点区分显示
5. tooltip + popup 展示关键属性
6. 导出为交互式 HTML

示例：
python geojson_visualizer.py --input result_stageC_debug.geojson --output result_stageC_debug_map.html
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import folium


ROUTE_COLORS = [
    "red", "blue", "green", "purple", "orange", "darkred", "lightred", "beige",
    "darkblue", "darkgreen", "cadetblue", "darkpurple", "pink",
    "lightblue", "lightgreen", "gray", "black", "lightgray",
]

POINT_STYLE = {
    "station": {"radius": 7, "color": "#8e44ad", "fill": True, "fill_opacity": 0.95},
    "demand_point": {"radius": 5, "color": "#e67e22", "fill": True, "fill_opacity": 0.95},
    "other_point": {"radius": 4, "color": "#2c3e50", "fill": True, "fill_opacity": 0.90},
}

FEATURE_TYPE_KEYS = [
    "feature_type", "type", "kind", "category", "obj_type"
]

ROUTE_TYPE_HINTS = {"route", "path", "line", "trajectory", "trip", "segment"}
STATION_TYPE_HINTS = {"station", "transfer_station", "depot", "hub", "center"}
DEMAND_TYPE_HINTS = {"demand_point", "demand", "pickup", "collection_point", "customer", "point"}

ID_KEYS_ROUTE = ["route_id", "route", "trip_id", "path_id"]
ID_KEYS_VEHICLE = ["vehicle_id", "vehicle", "truck_id", "car_id"]
ID_KEYS_STATION = ["station_id", "station", "depot_id", "hub_id"]
ID_KEYS_POINT = ["point_id", "node_id", "customer_id", "demand_id", "id", "name"]

DISTANCE_KEYS = ["distance_m", "total_distance_m", "distance", "length_m", "route_distance_m"]
DURATION_KEYS = ["duration_s", "total_duration_s", "duration_h", "duration", "travel_time_s", "time_s"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a GeoJSON file with Folium.")
    parser.add_argument("--input", required=True, help="输入 GeoJSON 文件路径")
    parser.add_argument("--output", default=None, help="输出 HTML 文件路径，默认自动生成")
    parser.add_argument("--tiles", default="OpenStreetMap", help="底图名称，默认 OpenStreetMap")
    parser.add_argument("--zoom-start", type=int, default=12, help="初始缩放等级，默认 12")
    return parser.parse_args()


def load_geojson(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        return data

    if isinstance(data, list):
        return {"type": "FeatureCollection", "features": data}

    if isinstance(data, dict) and data.get("type") == "Feature":
        return {"type": "FeatureCollection", "features": [data]}

    raise ValueError("输入文件不是合法的 GeoJSON FeatureCollection / Feature / Feature list")


def get_first_existing(props: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in props and props[k] not in (None, "", []):
            return props[k]
    return default


def normalize_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def infer_feature_kind(feature: Dict[str, Any]) -> str:
    geom = feature.get("geometry") or {}
    gtype = normalize_str(geom.get("type")).lower()
    props = feature.get("properties") or {}

    explicit_type = normalize_str(get_first_existing(props, FEATURE_TYPE_KEYS, "")).lower()

    if explicit_type in ROUTE_TYPE_HINTS:
        return "route"
    if explicit_type in STATION_TYPE_HINTS:
        return "station"
    if explicit_type in DEMAND_TYPE_HINTS:
        return "demand_point"

    if gtype in {"linestring", "multilinestring"}:
        return "route"

    if gtype in {"point", "multipoint"}:
        if get_first_existing(props, ID_KEYS_STATION) is not None:
            return "station"
        if get_first_existing(props, ID_KEYS_POINT) is not None:
            return "demand_point"

    if "station" in explicit_type:
        return "station"
    if "demand" in explicit_type or "customer" in explicit_type or "pickup" in explicit_type:
        return "demand_point"
    if "route" in explicit_type or "path" in explicit_type or "trip" in explicit_type:
        return "route"

    return "other"


def extract_coords(geometry: Dict[str, Any]) -> List[Tuple[float, float]]:
    if not geometry:
        return []

    coords = geometry.get("coordinates")
    if coords is None:
        return []

    results: List[Tuple[float, float]] = []

    def walk(obj: Any) -> None:
        if not isinstance(obj, list):
            return
        if len(obj) >= 2 and all(isinstance(x, (int, float)) for x in obj[:2]):
            lon, lat = obj[0], obj[1]
            if -180 <= lon <= 180 and -90 <= lat <= 90:
                results.append((lat, lon))
            return
        for item in obj:
            walk(item)

    walk(coords)
    return results


def bounds_from_features(features: List[Dict[str, Any]]) -> Optional[Tuple[float, float, float, float]]:
    all_pts: List[Tuple[float, float]] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        all_pts.extend(extract_coords(geom))

    if not all_pts:
        return None

    lats = [p[0] for p in all_pts]
    lons = [p[1] for p in all_pts]
    return min(lats), min(lons), max(lats), max(lons)


def center_from_bounds(bounds: Optional[Tuple[float, float, float, float]]) -> Tuple[float, float]:
    if bounds is None:
        return 31.2304, 121.4737
    min_lat, min_lon, max_lat, max_lon = bounds
    return (min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0


def stable_color(key: Any) -> str:
    s = normalize_str(key)
    if not s:
        return "blue"
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    idx = int(h[:8], 16) % len(ROUTE_COLORS)
    return ROUTE_COLORS[idx]


def format_metric(props: Dict[str, Any], keys: Sequence[str], kind: str) -> Optional[str]:
    value = get_first_existing(props, keys)
    if value is None:
        return None

    try:
        num = float(value)
        if kind == "distance":
            if num > 1000:
                return f"{num:.1f} m ({num / 1000.0:.3f} km)"
            return f"{num:.1f} m"
        if kind == "duration":
            if "h" in str(keys[0]).lower() or (0 < num < 24):
                return f"{num:.3f} h"
            if num >= 3600:
                return f"{num:.1f} s ({num / 3600.0:.3f} h)"
            return f"{num:.1f} s"
    except Exception:
        return str(value)

    return str(value)


def build_tooltip_lines(props: Dict[str, Any], feature_kind: str) -> List[str]:
    lines: List[str] = []

    route_id = get_first_existing(props, ID_KEYS_ROUTE)
    vehicle_id = get_first_existing(props, ID_KEYS_VEHICLE)
    station_id = get_first_existing(props, ID_KEYS_STATION)
    point_id = get_first_existing(props, ID_KEYS_POINT)

    dist_text = format_metric(props, DISTANCE_KEYS, "distance")
    dur_text = format_metric(props, DURATION_KEYS, "duration")

    if feature_kind == "route":
        if route_id is not None:
            lines.append(f"route_id: {route_id}")
        if vehicle_id is not None:
            lines.append(f"vehicle_id: {vehicle_id}")
    elif feature_kind == "station":
        if station_id is not None:
            lines.append(f"station_id: {station_id}")
        if vehicle_id is not None:
            lines.append(f"vehicle_id: {vehicle_id}")
    elif feature_kind == "demand_point":
        if point_id is not None:
            lines.append(f"point_id: {point_id}")
        if vehicle_id is not None:
            lines.append(f"vehicle_id: {vehicle_id}")
    else:
        for key in ["name", "id", "feature_type"]:
            if key in props and props[key] not in (None, ""):
                lines.append(f"{key}: {props[key]}")

    if dist_text is not None:
        lines.append(f"distance: {dist_text}")
    if dur_text is not None:
        lines.append(f"duration: {dur_text}")

    if not lines:
        for k, v in list(props.items())[:5]:
            lines.append(f"{k}: {v}")

    return lines


def build_popup_html(props: Dict[str, Any], title: str) -> folium.Popup:
    rows = []
    for k, v in props.items():
        rows.append(
            "<tr>"
            f"<td style='padding:4px 8px;border:1px solid #ddd;'><b>{html.escape(str(k))}</b></td>"
            f"<td style='padding:4px 8px;border:1px solid #ddd;'>{html.escape(str(v))}</td>"
            "</tr>"
        )

    table = (
        f"<div style='max-width:500px;'>"
        f"<h4 style='margin:0 0 8px 0;'>{html.escape(title)}</h4>"
        "<table style='border-collapse:collapse;width:100%;font-size:12px;'>"
        + "".join(rows) +
        "</table></div>"
    )
    return folium.Popup(table, max_width=550)


def add_point_feature(
    feature: Dict[str, Any],
    feature_kind: str,
    group: folium.FeatureGroup
) -> None:
    geom = feature.get("geometry") or {}
    props = feature.get("properties") or {}
    coords = extract_coords(geom)

    if not coords:
        return

    if feature_kind == "station":
        style = POINT_STYLE["station"]
        title = f"Station: {get_first_existing(props, ID_KEYS_STATION, 'Unknown')}"
    elif feature_kind == "demand_point":
        style = POINT_STYLE["demand_point"]
        title = f"Point: {get_first_existing(props, ID_KEYS_POINT, 'Unknown')}"
    else:
        style = POINT_STYLE["other_point"]
        title = f"Point: {get_first_existing(props, ['name', 'id'], 'Unknown')}"

    tooltip_text = "<br>".join(build_tooltip_lines(props, feature_kind))
    popup = build_popup_html(props, title)

    for lat, lon in coords:
        folium.CircleMarker(
            location=[lat, lon],
            radius=style["radius"],
            color=style["color"],
            fill=style["fill"],
            fill_opacity=style["fill_opacity"],
            popup=popup,
            tooltip=folium.Tooltip(tooltip_text, sticky=True),
        ).add_to(group)


def add_non_point_feature(
    feature: Dict[str, Any],
    feature_kind: str,
    group: folium.FeatureGroup
) -> None:
    props = feature.get("properties") or {}
    vehicle_id = get_first_existing(props, ID_KEYS_VEHICLE)
    route_id = get_first_existing(props, ID_KEYS_ROUTE)
    color = stable_color(vehicle_id if vehicle_id is not None else route_id)

    tooltip_text = "<br>".join(build_tooltip_lines(props, feature_kind))
    popup_title = f"{feature_kind.title()}: {route_id or vehicle_id or 'Unknown'}"
    popup = build_popup_html(props, popup_title)

    gj = folium.GeoJson(
        data=feature,
        style_function=lambda _x, c=color: {
            "color": c,
            "weight": 4 if feature_kind == "route" else 2,
            "opacity": 0.85,
            "fillOpacity": 0.15,
        },
        highlight_function=lambda _x: {
            "weight": 6,
            "opacity": 1.0,
        },
        tooltip=folium.Tooltip(tooltip_text, sticky=True),
        popup=popup,
        name=popup_title,
    )
    gj.add_to(group)


def add_legend(m: folium.Map, vehicle_colors: Dict[str, str]) -> None:
    if not vehicle_colors:
        return

    items = []
    for vehicle_id, color in sorted(vehicle_colors.items(), key=lambda x: str(x[0])):
        items.append(
            f"<div style='margin:2px 0;'>"
            f"<span style='display:inline-block;width:14px;height:14px;background:{html.escape(color)};"
            f"margin-right:6px;border:1px solid #333;vertical-align:middle;'></span>"
            f"<span style='vertical-align:middle;'>vehicle_id = {html.escape(str(vehicle_id))}</span>"
            f"</div>"
        )

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 20px;
        left: 20px;
        z-index: 9999;
        background: white;
        border: 2px solid #777;
        border-radius: 6px;
        padding: 10px 12px;
        font-size: 12px;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.2);
        max-height: 280px;
        overflow-y: auto;
        min-width: 180px;
    ">
        <div style="font-weight: bold; margin-bottom: 8px;">Vehicle Colors</div>
        {''.join(items)}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_map.html")

    geojson = load_geojson(input_path)
    features = geojson.get("features", [])

    bounds = bounds_from_features(features)
    center = center_from_bounds(bounds)

    m = folium.Map(
        location=center,
        zoom_start=args.zoom_start,
        tiles=args.tiles,
        control_scale=True,
    )

    routes_group = folium.FeatureGroup(name="routes", show=True)
    stations_group = folium.FeatureGroup(name="stations", show=True)
    demand_group = folium.FeatureGroup(name="demand_points", show=True)
    others_group = folium.FeatureGroup(name="others", show=False)

    vehicle_colors: Dict[str, str] = {}

    for feature in features:
        geom = feature.get("geometry") or {}
        gtype = (geom.get("type") or "").lower()
        props = feature.get("properties") or {}
        feature_kind = infer_feature_kind(feature)

        if feature_kind == "route":
            vehicle_id = get_first_existing(props, ID_KEYS_VEHICLE)
            if vehicle_id is not None:
                vehicle_colors[str(vehicle_id)] = stable_color(vehicle_id)

        if gtype in {"point", "multipoint"}:
            if feature_kind == "station":
                add_point_feature(feature, "station", stations_group)
            elif feature_kind == "demand_point":
                add_point_feature(feature, "demand_point", demand_group)
            else:
                add_point_feature(feature, "other", others_group)
        else:
            if feature_kind == "route":
                add_non_point_feature(feature, "route", routes_group)
            else:
                add_non_point_feature(feature, "other", others_group)

    routes_group.add_to(m)
    stations_group.add_to(m)
    demand_group.add_to(m)
    others_group.add_to(m)

    if bounds is not None:
        min_lat, min_lon, max_lat, max_lon = bounds
        m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

    add_legend(m, vehicle_colors)
    folium.LayerControl(collapsed=False).add_to(m)

    m.save(str(output_path))
    print(f"[OK] HTML 地图已生成: {output_path.resolve()}")


if __name__ == "__main__":
    main()