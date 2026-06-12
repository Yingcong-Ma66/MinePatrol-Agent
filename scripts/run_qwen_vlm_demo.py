from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minepatrol.agent.pipeline import PatrolPipeline
from minepatrol.config import load_settings
from minepatrol.schemas import PatrolInput


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a real Qwen-VL patrol demo.")
    parser.add_argument(
        "--image",
        default=str(PROJECT_ROOT / "data" / "samples" / "mine_road_rockfall.jpg"),
        help="Local patrol image path.",
    )
    parser.add_argument(
        "--task",
        default="巡检矿区运输道路，检查道路积水、边坡落石、车辆占道和人员闯入风险",
        help="Patrol task description.",
    )
    parser.add_argument("--location", default="东采区运输道路", help="Patrol location.")
    parser.add_argument("--notes", default="使用阿里云百炼 Qwen-VL API 做真实图片场景理解。", help="Extra notes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    settings = replace(load_settings(), provider="qwen")
    pipeline = PatrolPipeline(settings)
    result = pipeline.run(
        PatrolInput(
            task=args.task,
            location=args.location,
            image_path=str(image_path),
            notes=args.notes,
        )
    )

    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    print("\n--- Vision Observation ---")
    print(json.dumps({
        "scene_summary": result.observation.scene_summary,
        "scene_type": result.observation.scene_type,
        "detected_objects": result.observation.detected_objects,
        "hazards": result.observation.hazards,
        "evidence": result.observation.evidence,
        "raw": result.observation.raw,
    }, ensure_ascii=False, indent=2))
    if result.report_path:
        print(f"\n报告已生成: {result.report_path}")


if __name__ == "__main__":
    main()
