from __future__ import annotations

from datetime import datetime
from pathlib import Path

from minepatrol.schemas import PatrolResult


def generate_report(result: PatrolResult) -> str:
    """把结构化巡检结果转换成 Markdown 报告。

    JSON 更适合机器读取，Markdown 更适合调度员、老师或面试官阅读。
    """

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    docs = "\n".join(
        f"- {doc.title}，score={doc.score:.3f}，source={doc.source}"
        for doc in result.retrieved_docs
    ) or "- 未检索到相关规程。"
    hazards = "\n".join(f"- {hazard}" for hazard in result.assessment.hazards)
    evidence = "\n".join(f"- {item}" for item in result.observation.evidence)
    return f"""# 智能矿区巡检报告

生成时间：{now}

## 巡检任务

- 任务：{result.patrol_input.task}
- 位置：{result.patrol_input.location}
- 图片：{result.patrol_input.image_path or '未提供'}

## 场景理解

{result.observation.scene_summary}

检测对象：{', '.join(result.observation.detected_objects)}

## 风险识别

风险等级：**{result.assessment.risk_level}**

隐患列表：
{hazards}

证据：
{evidence}

## 处置建议

{result.assessment.recommended_action}

## 推理过程

{result.assessment.reasoning}

## 知识库引用

{docs}
"""


def save_report(markdown: str, outputs_dir: Path, prefix: str = "patrol_report") -> Path:
    """将 Markdown 报告保存到 outputs/ 目录。"""

    outputs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = outputs_dir / f"{prefix}_{stamp}.md"
    path.write_text(markdown, encoding="utf-8")
    return path
