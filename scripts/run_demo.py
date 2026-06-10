from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 命令行脚本也需要找到 src/minepatrol 包。
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minepatrol.agent.pipeline import PatrolPipeline
from minepatrol.config import load_settings
from minepatrol.schemas import PatrolInput


def main() -> None:
    """运行一条固定样例，快速验证完整 pipeline 是否正常。"""

    pipeline = PatrolPipeline(load_settings())

    # 这条样例模拟“矿区道路 + 积水 + 矿卡占道 + 扬尘”的中风险场景。
    patrol_input = PatrolInput(
        task="巡检 haul road 主运输道路，检查 water puddle、truck 占道和扬尘风险",
        location="东采区 2 号运输道路",
        image_path="data/samples/haul_road_water_truck.jpg",
        notes="雨后道路存在积水，前方矿卡临时停靠，局部扬尘影响视野。",
    )

    # pipeline.run 会依次执行：场景理解、RAG 检索、风险评估、报告生成。
    result = pipeline.run(patrol_input)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    print("\n报告已生成:", result.report_path)


if __name__ == "__main__":
    main()
