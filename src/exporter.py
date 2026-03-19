from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def export_results(result_frames: Dict[str, pd.DataFrame], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in result_frames.items():
            if df is None or df.empty:
                pd.DataFrame([{"提示": "该表暂无数据"}]).to_excel(writer, sheet_name=sheet_name, index=False)
            else:
                df.to_excel(writer, sheet_name=sheet_name, index=False)
