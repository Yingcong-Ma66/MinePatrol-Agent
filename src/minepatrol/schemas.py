from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PatrolInput:
    """一次巡检任务的标准输入。

    Web 页面、命令行 demo、评测脚本都会先把用户输入整理成这个对象，
    再传给 PatrolPipeline.run()。
    """

    task: str
    location: str = "unknown"
    image_path: str | None = None
    notes: str = ""


@dataclass
class VisionObservation:
    """场景理解模块的输出。

    可以来自离线规则模拟，也可以来自真实 VLM。后续模块不关心来源，
    只关心它是否给出了场景类型、检测对象和隐患候选。
    """

    scene_summary: str
    scene_type: str
    detected_objects: list[str]
    hazards: list[str]
    evidence: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedDoc:
    """RAG 检索返回的一条知识库文档。

    title/source/content 用于引用和报告，score 表示与当前 query 的相关性。
    """

    title: str
    source: str
    content: str
    score: float


@dataclass
class RiskAssessment:
    """风险评估 Agent 的结构化输出。

    这部分是最终给用户、调度系统或报告生成器使用的核心结论。
    """

    risk_level: str
    hazards: list[str]
    recommended_action: str
    reasoning: str
    citations: list[str]


@dataclass
class PatrolResult:
    """一次完整巡检分析的最终结果。

    它把输入、视觉观察、RAG 文档、风险评估和报告内容放在一起，
    方便 Web 展示、下载报告和评测脚本统一使用。
    """

    patrol_input: PatrolInput
    observation: VisionObservation
    retrieved_docs: list[RetrievedDoc]
    assessment: RiskAssessment
    report_markdown: str
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 展示的字典。

        Streamlit 页面中的 st.json(result.to_dict()) 就依赖这个方法。
        """

        return {
            "task": self.patrol_input.task,
            "location": self.patrol_input.location,
            "scene_summary": self.observation.scene_summary,
            "scene_type": self.observation.scene_type,
            "detected_objects": self.observation.detected_objects,
            "risk_level": self.assessment.risk_level,
            "hazards": self.assessment.hazards,
            "recommended_action": self.assessment.recommended_action,
            "reasoning": self.assessment.reasoning,
            "citations": self.assessment.citations,
            "retrieved_docs": [
                {"title": d.title, "source": d.source, "score": round(d.score, 4)}
                for d in self.retrieved_docs
            ],
            "report_path": self.report_path,
        }
