from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    from src.exporter import export_results
    from src.main import resolve_path
    from src.solution_encoder import ACOParams
else:
    from .aco_assignment import run_assignment_aco
    from .data_loader import load_problem_data
    from .evaluator import build_result_frames
    from .exporter import export_results
    from .main import PROJECT_ROOT, resolve_path
    from .solution_encoder import ACOParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACO 重复实验脚本（支持并行，默认 5 次 × 80 轮）")
    parser.add_argument("--input", type=str, default=str(PROJECT_ROOT / "data" / "整理后数据.xlsx"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "output" / "实验结果_5次80轮"))
    parser.add_argument("--runs", type=int, default=5, help="重复实验次数，默认 5")
    parser.add_argument("--base-seed", type=int, default=42, help="第 1 次实验随机种子")

    parser.add_argument("--assign-ants", type=int, default=12)
    parser.add_argument("--assign-iters", type=int, default=80, help="外层分配 ACO 迭代轮数，默认 80")
    parser.add_argument("--assign-alpha", type=float, default=1.0)
    parser.add_argument("--assign-beta", type=float, default=4.0)
    parser.add_argument("--assign-rho", type=float, default=0.20)
    parser.add_argument("--assign-q", type=float, default=100.0)
    parser.add_argument("--lambda-build", type=float, default=2.0)

    parser.add_argument("--route-ants", type=int, default=8)
    parser.add_argument("--route-iters", type=int, default=80, help="路径 ACO 迭代轮数，默认 80")
    parser.add_argument("--route-alpha", type=float, default=1.0)
    parser.add_argument("--route-beta", type=float, default=4.0)
    parser.add_argument("--route-rho", type=float, default=0.20)
    parser.add_argument("--route-q", type=float, default=100.0)

    parser.add_argument("--speed", type=float, default=30.0)
    parser.add_argument("--service-time-per-point", type=float, default=0.20)
    parser.add_argument("--unload-time", type=float, default=0.40)
    parser.add_argument("--time-tolerance", type=float, default=0.05)

    parser.add_argument("--parallel", action="store_true", help="启用并行运行多次实验")
    parser.add_argument("--max-workers", type=int, default=4, help="并行进程数，默认 4")
    return parser.parse_args()


def build_params(args_dict: Dict[str, Any], seed: int) -> ACOParams:
    return ACOParams(
        assign_ants=args_dict["assign_ants"],
        assign_iters=args_dict["assign_iters"],
        assign_alpha=args_dict["assign_alpha"],
        assign_beta=args_dict["assign_beta"],
        assign_rho=args_dict["assign_rho"],
        assign_q=args_dict["assign_q"],
        lambda_build=args_dict["lambda_build"],
        route_ants=args_dict["route_ants"],
        route_iters=args_dict["route_iters"],
        route_alpha=args_dict["route_alpha"],
        route_beta=args_dict["route_beta"],
        route_rho=args_dict["route_rho"],
        route_q=args_dict["route_q"],
        speed=args_dict["speed"],
        service_time_per_point=args_dict["service_time_per_point"],
        unload_time=args_dict["unload_time"],
        time_tolerance=args_dict["time_tolerance"],
        seed=seed,
    )


def metric_value(metrics_df: pd.DataFrame, name: str) -> Any:
    row = metrics_df.loc[metrics_df["指标"] == name, "数值"]
    return row.iloc[0] if not row.empty else None


def run_single_experiment(run_idx: int, args_dict: Dict[str, Any], input_path_str: str, output_dir_str: str) -> Dict[str, Any]:
    input_path = Path(input_path_str)
    output_dir = Path(output_dir_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = args_dict["base_seed"] + run_idx - 1
    params = build_params(args_dict, seed)

    start = time.perf_counter()
    data = load_problem_data(input_path)
    best_solution, iteration_df = run_assignment_aco(data, params)
    result_frames = build_result_frames(data, params, best_solution, iteration_df)

    run_file = output_dir / f"第{run_idx}次_种子{seed}.xlsx"
    export_results(result_frames, run_file)

    elapsed = time.perf_counter() - start
    metrics_df = result_frames["ACO_总指标"]

    return {
        "实验次数": run_idx,
        "随机种子": seed,
        "综合目标值": metric_value(metrics_df, "综合目标值"),
        "启用中转站数量": metric_value(metrics_df, "启用中转站数量"),
        "启用中转站集合": metric_value(metrics_df, "启用中转站集合"),
        "总建设成本": metric_value(metrics_df, "总建设成本"),
        "总运输距离": metric_value(metrics_df, "总运输距离"),
        "总运输成本": metric_value(metrics_df, "总运输成本"),
        "总碳排放": metric_value(metrics_df, "总碳排放"),
        "总任务数": metric_value(metrics_df, "总任务数"),
        "时间窗违规任务数": metric_value(metrics_df, "时间窗违规任务数"),
        "惩罚项": metric_value(metrics_df, "惩罚项"),
        "最优解出现迭代": metric_value(metrics_df, "最优解出现迭代"),
        "单次运行时间(秒)": round(elapsed, 3),
        "结果文件": run_file.name,
    }


def build_stats_df(summary_df: pd.DataFrame, total_elapsed: float) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame([{"统计项": "提示", "数值": "暂无实验结果"}])

    best_obj = pd.to_numeric(summary_df["综合目标值"], errors="coerce")
    run_time = pd.to_numeric(summary_df["单次运行时间(秒)"], errors="coerce")

    return pd.DataFrame(
        [
            {"统计项": "实验次数", "数值": len(summary_df)},
            {"统计项": "最优目标值", "数值": float(best_obj.min())},
            {"统计项": "平均目标值", "数值": float(best_obj.mean())},
            {"统计项": "最差目标值", "数值": float(best_obj.max())},
            {"统计项": "目标值标准差", "数值": float(best_obj.std(ddof=1)) if len(best_obj) > 1 else 0.0},
            {
                "统计项": "结果偏差率(%)",
                "数值": float((best_obj.max() - best_obj.min()) / best_obj.min() * 100.0) if float(best_obj.min()) > 0 else 0.0,
            },
            {"统计项": "平均单次运行时间(秒)", "数值": float(run_time.mean())},
            {"统计项": "最快单次运行时间(秒)", "数值": float(run_time.min())},
            {"统计项": "最慢单次运行时间(秒)", "数值": float(run_time.max())},
            {"统计项": "总实验耗时(秒)", "数值": round(total_elapsed, 3)},
        ]
    )


def build_param_df(args: argparse.Namespace, actual_workers: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("runs", args.runs),
            ("base_seed", args.base_seed),
            ("parallel", args.parallel),
            ("max_workers", actual_workers),
            ("assign_ants", args.assign_ants),
            ("assign_iters", args.assign_iters),
            ("assign_alpha", args.assign_alpha),
            ("assign_beta", args.assign_beta),
            ("assign_rho", args.assign_rho),
            ("assign_q", args.assign_q),
            ("lambda_build", args.lambda_build),
            ("route_ants", args.route_ants),
            ("route_iters", args.route_iters),
            ("route_alpha", args.route_alpha),
            ("route_beta", args.route_beta),
            ("route_rho", args.route_rho),
            ("route_q", args.route_q),
            ("speed", args.speed),
            ("service_time_per_point", args.service_time_per_point),
            ("unload_time", args.unload_time),
            ("time_tolerance", args.time_tolerance),
        ],
        columns=["参数名", "参数值"],
    )


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input, PROJECT_ROOT)
    output_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {input_path}")

    args_dict = vars(args).copy()
    summary_rows: List[Dict[str, Any]] = []

    cpu_count = os.cpu_count() or 1
    actual_workers = min(max(1, args.max_workers), args.runs, cpu_count)
    total_start = time.perf_counter()

    if args.parallel and args.runs > 1:
        print(f"[并行模式] runs={args.runs}, workers={actual_workers}")
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            futures = {
                executor.submit(run_single_experiment, run_idx, args_dict, str(input_path), str(output_dir)): run_idx
                for run_idx in range(1, args.runs + 1)
            }
            for future in as_completed(futures):
                row = future.result()
                summary_rows.append(row)
                print(f"[实验 {row['实验次数']}/{args.runs}] 已完成 -> {row['结果文件']} | 用时={row['单次运行时间(秒)']}秒")
    else:
        actual_workers = 1
        print(f"[串行模式] runs={args.runs}")
        for run_idx in range(1, args.runs + 1):
            row = run_single_experiment(run_idx, args_dict, str(input_path), str(output_dir))
            summary_rows.append(row)
            print(f"[实验 {row['实验次数']}/{args.runs}] 已完成 -> {row['结果文件']} | 用时={row['单次运行时间(秒)']}秒")

    total_elapsed = time.perf_counter() - total_start
    summary_df = pd.DataFrame(summary_rows).sort_values("实验次数").reset_index(drop=True)
    stats_df = build_stats_df(summary_df, total_elapsed)
    param_df = build_param_df(args, actual_workers)

    summary_file = output_dir / "实验汇总.xlsx"
    with pd.ExcelWriter(summary_file, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="重复实验汇总", index=False)
        stats_df.to_excel(writer, sheet_name="统计指标", index=False)
        param_df.to_excel(writer, sheet_name="实验参数", index=False)

    print("=" * 60)
    print("重复实验完成")
    print(f"输入文件: {input_path}")
    print(f"输出目录: {output_dir}")
    print(f"汇总文件: {summary_file}")
    print(f"总实验耗时: {round(total_elapsed, 3)} 秒")
    print("=" * 60)


if __name__ == "__main__":
    main()
