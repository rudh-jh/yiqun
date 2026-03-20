from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.solution_encoder import APIParams
from src.data_loader import load_problem_data


def main():
    # input_path = PROJECT_ROOT / "data" / "整理后数据.xlsx"
    input_path = PROJECT_ROOT / "data" / "整理后数据_amap_debug.xlsx"

    api_params = APIParams(
        map_provider="amap",
        coord_sys="autonavi",
        convert_coords=False,
        cache_dir=PROJECT_ROOT / ".cache" / "amap",
        request_timeout=20,
        retry_times=3,
        export_geojson=False,
    )

    print("开始第一次加载……")
    data = load_problem_data(input_path, api_params=api_params)

    print("第一次加载完成")
    print("D_ps_dist is None ?", data.D_ps_dist is None)
    print("D_ps_time_h is None ?", data.D_ps_time_h is None)
    print("D_pp_dist =", data.D_pp_dist)
    print("D_pp_time_h =", data.D_pp_time_h)

    if data.D_ps_dist is not None:
        print("D_ps_dist.shape =", data.D_ps_dist.shape)
        print("D_ps_dist[:3, :3] =")
        print(data.D_ps_dist[:3, :3])

    if data.D_ps_time_h is not None:
        print("D_ps_time_h.shape =", data.D_ps_time_h.shape)
        print("D_ps_time_h[:3, :3] =")
        print(data.D_ps_time_h[:3, :3])

    print("\n开始第二次加载（检查缓存）……")
    data2 = load_problem_data(input_path, api_params=api_params)
    print("第二次加载完成")
    print("第二次 D_ps_dist.shape =", None if data2.D_ps_dist is None else data2.D_ps_dist.shape)

    cache_dir = PROJECT_ROOT / ".cache" / "amap" / "distance"
    print("\n缓存目录:", cache_dir)
    if cache_dir.exists():
        files = list(cache_dir.glob("*.json"))
        print("缓存文件数量:", len(files))
        for p in files[:5]:
            print(" -", p.name)
    else:
        print("缓存目录不存在")


if __name__ == "__main__":
    main()