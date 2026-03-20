from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests

from ..solution_encoder import APIParams


class AmapClient:
    """
    只负责高德 Web 服务 API 调用，不掺业务逻辑。
    """

    DISTANCE_URL = "https://restapi.amap.com/v3/distance"
    COORD_CONVERT_URL = "https://restapi.amap.com/v3/assistant/coordinate/convert"
    DRIVING_URL = "https://restapi.amap.com/v3/direction/driving"

    def __init__(self, api_params: APIParams):
        self.api_params = api_params
        self.key = self._get_key(api_params.amap_key_env)
        self.timeout = int(api_params.request_timeout)
        self.retry_times = int(api_params.retry_times)
        self.cache_dir = Path(api_params.cache_dir)

        self.coord_cache_dir = self.cache_dir / "coord"
        self.distance_cache_dir = self.cache_dir / "distance"
        self.route_cache_dir = self.cache_dir / "route"

        self.coord_cache_dir.mkdir(parents=True, exist_ok=True)
        self.distance_cache_dir.mkdir(parents=True, exist_ok=True)
        self.route_cache_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()

    @staticmethod
    def _get_key(env_name: str) -> str:
        key = os.getenv(env_name)
        if not key:
            raise RuntimeError(
                f"没有读取到高德 Key，请先设置环境变量 {env_name}"
            )
        return key

    @staticmethod
    def _fmt_coord(coord: tuple[float, float]) -> str:
        lon, lat = coord
        return f"{float(lon):.6f},{float(lat):.6f}"

    @staticmethod
    def _hash_obj(obj: Any) -> str:
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _load_cache(cache_path: Path) -> Any | None:
        if not cache_path.exists():
            return None
        with cache_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _save_cache(cache_path: Path, data: Any) -> None:
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        last_err = None

        for attempt in range(self.retry_times):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()

                data = resp.json()
                if not isinstance(data, dict):
                    raise RuntimeError("高德接口返回不是 JSON 对象")

                # 高德通用状态检查
                if data.get("status") != "1":
                    raise RuntimeError(
                        f"高德接口调用失败: info={data.get('info')}, "
                        f"infocode={data.get('infocode')}"
                    )

                return data

            except Exception as e:
                last_err = e
                if attempt < self.retry_times - 1:
                    time.sleep(1.0 * (attempt + 1))
                else:
                    raise RuntimeError(f"高德接口请求失败: {e}") from e

        raise RuntimeError(f"高德接口请求失败: {last_err}")

    def convert_coords(
        self,
        coords: list[tuple[float, float]],
        coord_sys: str,
    ) -> list[tuple[float, float]]:
        """
        坐标转换：
        - coord_sys == 'autonavi' 时直接原样返回
        - 否则调用高德坐标转换接口
        """
        if not coords:
            return []

        if coord_sys == "autonavi":
            return coords

        all_results: list[tuple[float, float]] = []

        for start in range(0, len(coords), 40):
            batch = coords[start:start + 40]
            batch_key = self._hash_obj({"coords": batch, "coord_sys": coord_sys})
            cache_path = self.coord_cache_dir / f"coord_{coord_sys}_{batch_key}.json"

            cached = self._load_cache(cache_path)
            if cached is not None:
                all_results.extend([tuple(x) for x in cached])
                continue

            params = {
                "key": self.key,
                "locations": "|".join(self._fmt_coord(c) for c in batch),
                "coordsys": coord_sys,
                "output": "json",
            }

            data = self._request_json(self.COORD_CONVERT_URL, params)

            raw_locations = data.get("locations")
            if not raw_locations:
                raise RuntimeError("坐标转换返回缺少 locations 字段")

            # 返回多个坐标时用分号分隔
            pieces = str(raw_locations).split(";")
            if len(pieces) != len(batch):
                raise RuntimeError(
                    f"坐标转换返回数量异常: 期望 {len(batch)}，实际 {len(pieces)}"
                )

            converted: list[tuple[float, float]] = []
            for item in pieces:
                lon_str, lat_str = item.split(",")
                converted.append((float(lon_str), float(lat_str)))

            self._save_cache(cache_path, converted)
            all_results.extend(converted)

        return all_results

    def distance_many_to_one(
        self,
        origins: list[tuple[float, float]],
        destination: tuple[float, float],
        type_: int = 1,
    ) -> list[dict[str, float]]:
        """
        批量距离测量：
        输入多个起点 + 一个终点
        返回每个起点到终点的 distance_m / duration_s
        """
        if not origins:
            return []

        all_results: list[dict[str, float]] = []
        dest_str = self._fmt_coord(destination)

        for start in range(0, len(origins), 100):
            batch = origins[start:start + 100]
            batch_key = self._hash_obj(
                {"origins": batch, "destination": destination, "type": type_}
            )
            cache_path = self.distance_cache_dir / f"dist_{dest_str}_{batch_key}.json"

            cached = self._load_cache(cache_path)
            if cached is not None:
                all_results.extend(cached)
                continue

            params = {
                "key": self.key,
                "origins": "|".join(self._fmt_coord(c) for c in batch),
                "destination": dest_str,
                "type": int(type_),
                "output": "json",
            }

            data = self._request_json(self.DISTANCE_URL, params)
            results = data.get("results")

            if not isinstance(results, list):
                raise RuntimeError("距离测量返回缺少 results 列表")

            if len(results) != len(batch):
                raise RuntimeError(
                    f"距离测量返回数量异常: 期望 {len(batch)}，实际 {len(results)}"
                )

            parsed: list[dict[str, float]] = []
            for idx, item in enumerate(results):
                if not isinstance(item, dict):
                    raise RuntimeError("距离测量 results 中存在非法项")

                # 单条结果也可能带 info/code
                if item.get("info"):
                    raise RuntimeError(
                        f"距离测量第 {idx} 条失败: info={item.get('info')}, code={item.get('code')}"
                    )

                distance = item.get("distance")
                duration = item.get("duration")

                if distance is None or duration is None:
                    raise RuntimeError(f"距离测量第 {idx} 条缺少 distance/duration")

                parsed.append(
                    {
                        "distance_m": float(distance),
                        "duration_s": float(duration),
                    }
                )

            self._save_cache(cache_path, parsed)
            all_results.extend(parsed)

        return all_results

    def driving_route(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        waypoints: list[tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """
        驾车路径规划：
        返回总距离、总时长、steps polyline
        """
        wp = waypoints or []
        if len(wp) > 16:
            raise ValueError("高德 driving_route 的 waypoints 最多支持 16 个")

        route_key = self._hash_obj(
            {"origin": origin, "destination": destination, "waypoints": wp}
        )
        cache_path = self.route_cache_dir / f"route_{route_key}.json"

        cached = self._load_cache(cache_path)
        if cached is not None:
            return cached

        params = {
            "key": self.key,
            "origin": self._fmt_coord(origin),
            "destination": self._fmt_coord(destination),
            "extensions": "all",
            "nosteps": 0,
            "output": "json",
        }
        if wp:
            params["waypoints"] = ";".join(self._fmt_coord(c) for c in wp)

        data = self._request_json(self.DRIVING_URL, params)

        route = data.get("route")
        if not isinstance(route, dict):
            raise RuntimeError("驾车路径规划返回缺少 route")

        paths = route.get("paths")
        if not isinstance(paths, list) or not paths:
            raise RuntimeError("驾车路径规划返回缺少 paths")

        path0 = paths[0]
        steps = path0.get("steps", [])

        step_polylines: list[str] = []
        for step in steps:
            if isinstance(step, dict) and step.get("polyline"):
                step_polylines.append(step["polyline"])

        parsed = {
            "distance_m": float(path0.get("distance", 0.0)),
            "duration_s": float(path0.get("duration", 0.0)),
            "step_polylines": step_polylines,
            "raw": data,
        }

        self._save_cache(cache_path, parsed)
        return parsed