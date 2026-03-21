from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

# 兼容两种运行方式：
# 1) python -m src.experiment_runner
# 2) python src/experiment_runner.py
if __package__ in (None, ""):
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.aco_assignment import run_assignment_aco
    from src.data_loader import load_problem_data
    from src.evaluator import build_result_frames
    from src.exporter import export_results_to_excel, export_tasks_geojson
    from src.solution_encoder import ACOParams, APIParams
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    from .aco_assignment import run_assignment_aco
    from .data_loader import load_problem_data
    from .evaluator import build_result_frames
    from .exporter import export_results_to_excel, export_tasks_geojson
    from .solution_encoder import ACOParams, APIParams

DEFAULT_BASELINE_INPUT = PROJECT_ROOT / "data" / "整理后数据.xlsx"
DEFAULT_AMAP_INPUT = PROJECT_ROOT / "data" / "整理后数据_amap_debug.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量实验脚本：baseline / amap_full / amap_full_geo")
    parser.add_argument(
        "--methods",
        type=str,
        default="baseline,amap_full,amap_full_geo",
        help="方法列表，逗号分隔，例如 baseline,amap_full,amap_full_geo",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62,72,82",
        help="随机种子列表，逗号分隔，例如 42,52,62,72,82",
    )
    parser.add_argument("--baseline-input", type=str, default=str(DEFAULT_BASELINE_INPUT))
    parser.add_argument("--amap-input", type=str, default=str(DEFAULT_AMAP_INPUT))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--coord-sys", type=str, default="autonavi")
    parser.add_argument("--convert-coords", action="store_true")
    parser.add_argument("--cache-dir", type=str, default=".cache/amap")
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

    # 量纲/惩罚校准参数
    parser.add_argument("--distance-unit-divisor", type=float, default=None, help="成本/碳排放用距离除数；amap 默认 1000，baseline 默认 1")
    parser.add_argument("--assignment-distance-divisor", type=float, default=None, help="点站分配启发式距离除数；amap 默认 1000，baseline 默认 1")
    parser.add_argument("--build-cost-scale", type=float, default=1.0, help="建设成本缩放系数")
    parser.add_argument("--capacity-penalty-per-unit", type=float, default=10000.0, help="容量超限单位惩罚")
    parser.add_argument("--time-window-penalty-per-h", type=float, default=500.0, help="时间窗超时单位惩罚")
    return parser.parse_args()


def resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def parse_methods(methods_str: str) -> List[str]:
    methods = [x.strip() for x in methods_str.split(",") if x.strip()]
    if not methods:
        raise ValueError("methods 不能为空")
    return methods


def parse_seeds(seeds_str: str) -> List[int]:
    seeds = [int(x.strip()) for x in seeds_str.split(",") if x.strip()]
    if not seeds:
        raise ValueError("seeds 不能为空")
    return seeds


def _is_amap_method(method: str) -> bool:
    return method in {"amap_full", "amap_full_geo"}


def build_aco_params(args: argparse.Namespace, seed: int, method: str) -> ACOParams:
    is_amap = _is_amap_method(method)
    distance_unit_divisor = (
        args.distance_unit_divisor
        if args.distance_unit_divisor is not None
        else (1000.0 if is_amap else 1.0)
    )
    assignment_distance_divisor = (
        args.assignment_distance_divisor
        if args.assignment_distance_divisor is not None
        else (1000.0 if is_amap else 1.0)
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
        seed=seed,
    )


def build_api_params(method: str, args: argparse.Namespace) -> APIParams:
    if method == "baseline":
        return APIParams(
            map_provider="euclid",
            coord_sys=args.coord_sys,
            convert_coords=args.convert_coords,
            cache_dir=Path(args.cache_dir),
            request_timeout=20,
            retry_times=3,
            export_geojson=False,
        )
    if method == "amap_full":
        return APIParams(
            map_provider="amap",
            coord_sys=args.coord_sys,
            convert_coords=args.convert_coords,
            cache_dir=Path(args.cache_dir),
            request_timeout=20,
            retry_times=3,
            export_geojson=False,
        )
    if method == "amap_full_geo":
        return APIParams(
            map_provider="amap",
            coord_sys=args.coord_sys,
            convert_coords=args.convert_coords,
            cache_dir=Path(args.cache_dir),
            request_timeout=20,
            retry_times=3,
            export_geojson=True,
        )
    raise ValueError(f"不支持的方法: {method}。当前仅支持 baseline / amap_full / amap_full_geo。")


def choose_input_path(method: str, baseline_input: Path, amap_input: Path) -> Path:
    if method == "baseline":
        return baseline_input
    if method in {"amap_full", "amap_full_geo"}:
        return amap_input
    raise ValueError(f"未知方法: {method}")


def metric_value(metrics_df: pd.DataFrame, name: str) -> Any:
    row = metrics_df.loc[metrics_df["指标"] == name, "数值"]
    return row.iloc[0] if not row.empty else None


def save_run_artifacts(
    run_dir: Path,
    result_frames: Dict[str, pd.DataFrame],
    excel_path: Path,
    data,
    api_params: APIParams,
) -> None:
    export_results_to_excel(result_frames, excel_path)
    mapping = {
        "ACO_任务明细": "tasks.csv",
        "ACO_总指标": "metrics.csv",
        "ACO_点站分配结果": "assignment.csv",
        "ACO_中转站汇总": "stations.csv",
        "ACO_任务汇总": "task_summary.csv",
        "ACO_分配迭代记录": "assign_history.csv",
        "ACO_路径迭代记录": "route_history.csv",
    }
    for sheet_name, filename in mapping.items():
        df = result_frames.get(sheet_name)
        if df is not None:
            df.to_csv(run_dir / filename, index=False, encoding="utf-8-sig")

    if api_params.export_geojson:
        tasks_df = result_frames.get("ACO_任务明细")
        geojson_path = run_dir / "routes.geojson"
        export_tasks_geojson(data, tasks_df, geojson_path)


def run_single_experiment(
    method: str,
    seed: int,
    args: argparse.Namespace,
    baseline_input: Path,
    amap_input: Path,
    output_root: Path,
) -> Dict[str, Any]:
    run_dir = output_root / f"{method}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = choose_input_path(method, baseline_input, amap_input)
    api_params = build_api_params(method, args)
    params = build_aco_params(args, seed, method)

    meta = {
        "method": method,
        "seed": seed,
        "input_path": str(input_path),
        "api_params": {
            "map_provider": api_params.map_provider,
            "coord_sys": api_params.coord_sys,
            "convert_coords": api_params.convert_coords,
            "cache_dir": str(api_params.cache_dir),
            "request_timeout": api_params.request_timeout,
            "retry_times": api_params.retry_times,
            "export_geojson": api_params.export_geojson,
        },
        "aco_params": {
            "assign_ants": params.assign_ants,
            "assign_iters": params.assign_iters,
            "assign_alpha": params.assign_alpha,
            "assign_beta": params.assign_beta,
            "assign_rho": params.assign_rho,
            "assign_q": params.assign_q,
            "lambda_build": params.lambda_build,
            "route_ants": params.route_ants,
            "route_iters": params.route_iters,
            "route_alpha": params.route_alpha,
            "route_beta": params.route_beta,
            "route_rho": params.route_rho,
            "route_q": params.route_q,
            "speed": params.speed,
            "service_time_per_point": params.service_time_per_point,
            "unload_time": params.unload_time,
            "time_tolerance": params.time_tolerance,
            "distance_unit_divisor": params.distance_unit_divisor,
            "assignment_distance_divisor": params.assignment_distance_divisor,
            "build_cost_scale": params.build_cost_scale,
            "capacity_penalty_per_unit": params.capacity_penalty_per_unit,
            "time_window_penalty_per_h": params.time_window_penalty_per_h,
        },
    }
    (run_dir / "params.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    start = time.perf_counter()
    data = load_problem_data(input_path, api_params=api_params)
    best_solution, iteration_df = run_assignment_aco(data, params)
    result_frames = build_result_frames(data, params, best_solution, iteration_df)

    excel_path = run_dir / "result.xlsx"
    save_run_artifacts(
        run_dir=run_dir,
        result_frames=result_frames,
        excel_path=excel_path,
        data=data,
        api_params=api_params,
    )
    runtime_s = time.perf_counter() - start

    metrics_df = result_frames["ACO_总指标"]
    tasks_df = result_frames.get("ACO_任务明细")

    cache_hits = None
    cache_files = None
    if api_params.map_provider == "amap":
        distance_cache_dir = Path(api_params.cache_dir) / "distance"
        cache_files = len(list(distance_cache_dir.glob("*.json"))) if distance_cache_dir.exists() else 0

    row = {
        "method": method,
        "seed": seed,
        "input_file": input_path.name,
        "objective": metric_value(metrics_df, "综合目标值"),
        "active_stations": metric_value(metrics_df, "启用中转站数量"),
        "active_station_ids": metric_value(metrics_df, "启用中转站集合"),
        "build_cost": metric_value(metrics_df, "总建设成本"),
        "total_distance_m": metric_value(metrics_df, "总运输距离"),
        "total_duration_h": metric_value(metrics_df, "总运输时间"),
        "transport_cost": metric_value(metrics_df, "总运输成本"),
        "carbon_emission": metric_value(metrics_df, "总碳排放"),
        "route_count": metric_value(metrics_df, "总任务数"),
        "time_window_violations": metric_value(metrics_df, "时间窗违规任务数"),
        "penalty": metric_value(metrics_df, "惩罚项"),
        "best_iter": metric_value(metrics_df, "最优解出现迭代"),
        "runtime_s": round(runtime_s, 3),
        "cache_files": cache_files,
        "cache_hits": cache_hits,
        "run_dir": str(run_dir),
        "excel_file": str(excel_path),
        "tasks_rows": len(tasks_df) if tasks_df is not None else 0,
    }
    return row


def build_summary_excel(summary_df: pd.DataFrame, output_path: Path) -> None:
    stats_rows = []
    if not summary_df.empty:
        for method, grp in summary_df.groupby("method"):
            objective = pd.to_numeric(grp["objective"], errors="coerce")
            runtime = pd.to_numeric(grp["runtime_s"], errors="coerce")
            dist = pd.to_numeric(grp["total_distance_m"], errors="coerce")
            dur = pd.to_numeric(grp["total_duration_h"], errors="coerce")
            stats_rows.append(
                {
                    "method": method,
                    "runs": len(grp),
                    "objective_mean": float(objective.mean()),
                    "objective_std": float(objective.std(ddof=1)) if len(grp) > 1 else 0.0,
                    "runtime_mean_s": float(runtime.mean()),
                    "distance_mean_m": float(dist.mean()),
                    "duration_mean_h": float(dur.mean()),
                }
            )
    stats_df = pd.DataFrame(stats_rows)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary_all", index=False)
        stats_df.to_excel(writer, sheet_name="stats_by_method", index=False)


def main() -> None:
    args = parse_args()
    methods = parse_methods(args.methods)
    seeds = parse_seeds(args.seeds)
    baseline_input = resolve_path(args.baseline_input, PROJECT_ROOT)
    amap_input = resolve_path(args.amap_input, PROJECT_ROOT)
    output_root = resolve_path(args.output_dir, PROJECT_ROOT)
    output_root.mkdir(parents=True, exist_ok=True)

    if not baseline_input.exists():
        raise FileNotFoundError(f"未找到 baseline 输入文件: {baseline_input}")
    if any(m in {"amap_full", "amap_full_geo"} for m in methods) and not amap_input.exists():
        raise FileNotFoundError(f"未找到 amap 输入文件: {amap_input}")

    print("=" * 60)
    print("开始批量实验")
    print(f"methods = {methods}")
    print(f"seeds = {seeds}")
    print(f"baseline_input = {baseline_input}")
    print(f"amap_input = {amap_input}")
    print(f"output_root = {output_root}")
    print(
        "calibration = "
        f"distance_unit_divisor={args.distance_unit_divisor}, "
        f"assignment_distance_divisor={args.assignment_distance_divisor}, "
        f"build_cost_scale={args.build_cost_scale}, "
        f"capacity_penalty_per_unit={args.capacity_penalty_per_unit}, "
        f"time_window_penalty_per_h={args.time_window_penalty_per_h}"
    )
    print("=" * 60)

    summary_rows: List[Dict[str, Any]] = []
    total_start = time.perf_counter()

    for method in methods:
        for seed in seeds:
            print(f"[RUN] method={method}, seed={seed}")
            row = run_single_experiment(
                method=method,
                seed=seed,
                args=args,
                baseline_input=baseline_input,
                amap_input=amap_input,
                output_root=output_root,
            )
            summary_rows.append(row)
            print(
                f"[DONE] method={method}, seed={seed}, "
                f"objective={row['objective']}, runtime={row['runtime_s']}s"
            )

    total_elapsed = time.perf_counter() - total_start

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["method", "seed"]).reset_index(drop=True)

    summary_csv = output_root / "summary_all.csv"
    summary_xlsx = output_root / "summary_all.xlsx"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    build_summary_excel(summary_df, summary_xlsx)

    meta = {
        "methods": methods,
        "seeds": seeds,
        "baseline_input": str(baseline_input),
        "amap_input": str(amap_input),
        "output_root": str(output_root),
        "total_elapsed_s": round(total_elapsed, 3),
        "distance_unit_divisor": args.distance_unit_divisor,
        "assignment_distance_divisor": args.assignment_distance_divisor,
        "build_cost_scale": args.build_cost_scale,
        "capacity_penalty_per_unit": args.capacity_penalty_per_unit,
        "time_window_penalty_per_h": args.time_window_penalty_per_h,
    }
    (output_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print("批量实验完成")
    print(f"summary_csv = {summary_csv}")
    print(f"summary_xlsx = {summary_xlsx}")
    print(f"总耗时 = {round(total_elapsed, 3)} 秒")
    print("=" * 60)


if __name__ == "__main__":
    main()
