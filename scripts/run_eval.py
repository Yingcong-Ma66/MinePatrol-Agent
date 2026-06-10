from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 让脚本能够 import src/minepatrol 下的项目代码。
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minepatrol.agent.pipeline import PatrolPipeline
from minepatrol.config import load_settings
from minepatrol.schemas import PatrolInput


def main() -> None:
    """批量运行评测集，统计风险等级、隐患命中和引用情况。

    评测集不是为了证明系统“完美”，而是为了让项目有可复现的验证方式。
    后续接真实 VLM 后，也可以复用同一个脚本比较不同模型效果。
    """

    cases_path = PROJECT_ROOT / "eval" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8-sig"))
    pipeline = PatrolPipeline(load_settings())

    level_hits = 0
    hazard_hits = 0
    citation_hits = 0
    expected_level_counter: Counter[str] = Counter()
    predicted_level_counter: Counter[str] = Counter()
    hazard_counter: Counter[str] = Counter()
    level_hits_by_class: defaultdict[str, int] = defaultdict(int)
    level_total_by_class: defaultdict[str, int] = defaultdict(int)
    results = []

    for case in cases:
        # 每条 case 都模拟一次巡检任务，expected_* 是人工标注的期望结果。
        result = pipeline.run(
            PatrolInput(
                task=case["task"],
                location=case["location"],
                image_path=case.get("image_path"),
                notes=case.get("notes", ""),
            ),
            save=False,
        )
        predicted_hazards = set(result.assessment.hazards)
        expected_hazards = set(case["expected_hazards"])

        # risk level 必须完全一致；hazard 只要命中一个期望隐患就记为命中。
        level_ok = result.assessment.risk_level == case["expected_level"]
        hazard_ok = bool(predicted_hazards & expected_hazards)
        citation_ok = len(result.assessment.citations) > 0
        level_hits += int(level_ok)
        hazard_hits += int(hazard_ok)
        citation_hits += int(citation_ok)
        expected_level_counter[case["expected_level"]] += 1
        predicted_level_counter[result.assessment.risk_level] += 1
        for hazard in result.assessment.hazards:
            hazard_counter[hazard] += 1
        level_total_by_class[case["expected_level"]] += 1
        level_hits_by_class[case["expected_level"]] += int(level_ok)
        results.append({
            "task": case["task"],
            "expected_level": case["expected_level"],
            "predicted_level": result.assessment.risk_level,
            "level_ok": level_ok,
            "expected_hazards": case["expected_hazards"],
            "predicted_hazards": result.assessment.hazards,
            "hazard_ok": hazard_ok,
            "citations": result.assessment.citations,
        })

    total = len(cases)
    summary = {
        "total": total,
        "risk_level_accuracy": round(level_hits / total, 3),
        "hazard_hit_rate": round(hazard_hits / total, 3),
        "citation_rate": round(citation_hits / total, 3),
        "expected_level_distribution": dict(expected_level_counter),
        "predicted_level_distribution": dict(predicted_level_counter),
        "risk_level_accuracy_by_class": {
            level: round(level_hits_by_class[level] / count, 3)
            for level, count in level_total_by_class.items()
        },
        "predicted_hazard_distribution": dict(hazard_counter),
        "results": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
