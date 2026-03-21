from __future__ import annotations

import argparse
from pathlib import Path

from src.aco_assignment import run_assignment_aco
from src.data_loader import load_problem_data
from src.evaluator import build_result_frames
from src.exporter import export_results_to_excel, export_tasks_geojson
from src.solution_encoder import ACOParams, APIParams

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "整理后数据.xlsx"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "垃圾分类运输_ACO_模块化结果.xlsx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于蚁群算法的城市垃圾分类运输模块化求解程序")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT), help="输入 Excel 路径")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="输出 Excel 路径")
    parser.add_argument("--assign-ants", type=int, default=8)
    parser.add_argument("--assign-iters", type=int, default=60)
    parser.add_argument("--assign-alpha", type=float, default=1.0)
    parser.add_argument("--assign-beta", type=float, default=4.0)
    parser.add_argument("--assign-rho", type=float, default=0.20)
    parser.add_argument("--assign-q", type=float, default=100.0)
    parser.add_argument("--lambda-build", type=float, default=2.0)
    parser.add_argument("--route-ants", type=int, default=6)
    parser.add_argument("--route-iters", type=int, default=15)
    parser.add_argument("--route-alpha", type=float, default=1.0)
    parser.add_argument("--route-beta", type=float, default=4.0)
    parser.add_argument("--route-rho", type=float, default=0.20)
    parser.add_argument("--route-q", type=float, default=100.0)
    parser.add_argument("--speed", type=float, default=30.0)
    parser.add_argument("--service-time-per-point", type=float, default=0.20)
    parser.add_argument("--unload-time", type=float, default=0.40)
    parser.add_argument("--time-tolerance", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-amap", action="store_true", help="是否使用高德真实点站矩阵")
    parser.add_argument("--coord-sys", type=str, default="autonavi", help="输入坐标系: autonavi/gps/baidu/mapbar")
    parser.add_argument("--convert-coords", action="store_true", help="是否先做坐标转换")
    parser.add_argument("--cache-dir", type=str, default=".cache/amap", help="高德缓存目录")
    parser.add_argument("--export-geojson", action="store_true", help="是否导出 GeoJSON（阶段 C 使用）")

    # 量纲/惩罚校准参数
    parser.add_argument("--distance-unit-divisor", type=float, default=None, help="成本/碳排放用距离除数；amap 默认 1000，baseline 默认 1")
    parser.add_argument("--assignment-distance-divisor", type=float, default=None, help="点站分配启发式距离除数；amap 默认 1000，baseline 默认 1")
    parser.add_argument("--build-cost-scale", type=float, default=1.0, help="建设成本缩放系数")
    parser.add_argument("--capacity-penalty-per-unit", type=float, default=10000.0, help="容量超限单位惩罚")
    parser.add_argument("--time-window-penalty-per-h", type=float, default=500.0, help="时间窗超时单位惩罚")
    return parser.parse_args()


def build_params(args: argparse.Namespace) -> ACOParams:
    distance_unit_divisor = (
        args.distance_unit_divisor
        if args.distance_unit_divisor is not None
        else (1000.0 if args.use_amap else 1.0)
    )
    assignment_distance_divisor = (
        args.assignment_distance_divisor
        if args.assignment_distance_divisor is not None
        else (1000.0 if args.use_amap else 1.0)
    )
    return ACOParams(
        assign_ants=args.assign_ants,
        assign_iters=args.assign_iters,
        assign_alpha=args.assign_alpha,
        assign_beta=args.assign_beta,
        assign_rho=args.assign_rho,
        assign_q=args.assign_q,
        lambda_build=args.lambda_build,
        route_ants=args.route_ants,
        route_iters=args.route_iters,
        route_alpha=args.route_alpha,
        route_beta=args.route_beta,
        route_rho=args.route_rho,
        route_q=args.route_q,
        speed=args.speed,
        service_time_per_point=args.service_time_per_point,
        unload_time=args.unload_time,
        time_tolerance=args.time_tolerance,
        distance_unit_divisor=distance_unit_divisor,
        assignment_distance_divisor=assignment_distance_divisor,
        build_cost_scale=args.build_cost_scale,
        capacity_penalty_per_unit=args.capacity_penalty_per_unit,
        time_window_penalty_per_h=args.time_window_penalty_per_h,
        seed=args.seed,
    )


def build_api_params(args: argparse.Namespace) -> APIParams:
    return APIParams(
        map_provider="amap" if args.use_amap else "euclid",
        coord_sys=args.coord_sys,
        convert_coords=args.convert_coords,
        cache_dir=Path(args.cache_dir),
        request_timeout=20,
        retry_times=3,
        export_geojson=args.export_geojson,
    )


def resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def main() -> None:
    args = parse_args()
    params = build_params(args)
    api_params = build_api_params(args)
    input_path = resolve_path(args.input, PROJECT_ROOT)
    output_path = resolve_path(args.output, PROJECT_ROOT)

    if not input_path.exists():
        raise FileNotFoundError(
            f"未找到输入文件：{input_path}\n"
            f"请确认 ‘整理后数据.xlsx’ 是否放在项目根目录下的 data 文件夹中，\n"
            f"或者手动指定：python -m src.main --input \"你的Excel完整路径\""
        )

    print("=" * 60)
    print(f"输入文件：{input_path}")
    print(f"输出文件：{output_path}")
    print(f"矩阵模式：{'amap' if args.use_amap else 'euclid'}")
    print(f"distance_unit_divisor={params.distance_unit_divisor}")
    print(f"assignment_distance_divisor={params.assignment_distance_divisor}")
    print(f"build_cost_scale={params.build_cost_scale}")
    print(f"capacity_penalty_per_unit={params.capacity_penalty_per_unit}")
    print(f"time_window_penalty_per_h={params.time_window_penalty_per_h}")
    if args.use_amap:
        print(f"coord_sys={args.coord_sys}")
        print(f"convert_coords={args.convert_coords}")
        print(f"cache_dir={Path(args.cache_dir).resolve()}")
        print(f"export_geojson={args.export_geojson}")
    print("=" * 60)

    data = load_problem_data(input_path, api_params=api_params)
    best_solution, iteration_df = run_assignment_aco(data, params)
    result_frames = build_result_frames(data, params, best_solution, iteration_df)

    export_results_to_excel(result_frames, output_path)

    if args.export_geojson:
        geojson_path = output_path.with_suffix(".geojson")
        tasks_df = result_frames.get("ACO_任务明细")
        export_tasks_geojson(data, tasks_df, geojson_path)
        print(f"GeoJSON 文件：{geojson_path}")

    print("=" * 60)
    print("ACO 模块化求解完成")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"输入文件：{input_path}")
    print(f"输出文件：{output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
