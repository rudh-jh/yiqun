# 城市垃圾分类运输 ACO 模块化项目

## 目录结构

```text
project/
├─ data/
│  └─ 整理后数据.xlsx
├─ src/
│  ├─ __init__.py
│  ├─ data_loader.py
│  ├─ distance_utils.py
│  ├─ solution_encoder.py
│  ├─ aco_assignment.py
│  ├─ aco_routing.py
│  ├─ decoder.py
│  ├─ evaluator.py
│  ├─ scheduler.py
│  ├─ exporter.py
│  └─ main.py
└─ output/
```

## 每个模块负责什么

- `data_loader.py`：读取整理后的 Excel，并做字段校验
- `distance_utils.py`：计算点到站、点到点欧式距离矩阵
- `solution_encoder.py`：放参数配置、公共常量、问题数据结构
- `aco_assignment.py`：外层蚁群算法，完成“收集点 -> 中转站”的分配，并隐式决定启用哪些中转站
- `aco_routing.py`：内层蚁群算法，完成“站内 + 某类垃圾”的访问顺序优化
- `decoder.py`：按车辆载重把访问顺序拆成多趟任务
- `scheduler.py`：估算任务时长、检查时间窗、汇总最少车辆需求
- `evaluator.py`：计算目标值、成本、碳排放、惩罚项，并生成结果表
- `exporter.py`：把结果导出为 Excel
- `main.py`：主程序入口，负责串联全部流程

## 运行方式

在 `project/` 目录下执行：

```bash
python -m src.main
```

如果你要修改参数，可以这样运行：

```bash
python -m src.main --assign-iters 20 --route-iters 30 --seed 123
```

## 默认输入输出

- 输入：`data/整理后数据.xlsx`
- 输出：`output/垃圾分类运输_ACO_模块化结果.xlsx`

## 当前实现逻辑

1. 读取整理后的数据表
2. 计算点到站、点到点距离矩阵
3. 用 ACO 完成点站分配，并隐式决定启用哪些中转站
4. 对每个“中转站 + 垃圾类型”子问题，用 ACO 优化访问顺序
5. 按载重把访问顺序拆成多趟运输任务
6. 计算总建设成本、总运输成本、总碳排放、时间窗约束和最少车辆需求
7. 导出结果 Excel
