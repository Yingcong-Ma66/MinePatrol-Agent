from __future__ import annotations

import re
from pathlib import Path

from minepatrol.config import Settings
from minepatrol.schemas import PatrolInput, VisionObservation
from minepatrol.vision.providers import OllamaVisionProvider, OpenAIVisionProvider, QwenVisionProvider, VisionProvider


HAZARD_KEYWORDS = {
    # 离线模式的“风险词典”。
    # 真实项目中这一步应该由 VLM/目标检测模型完成；这里用于快速复现和无模型演示。
    "water": ("道路积水", ["water", "puddle", "积水", "泥水", "淤泥"]),
    "rockfall": ("落石/边坡滚石", ["rock", "stone", "落石", "滚石", "碎石", "边坡"]),
    "person": ("人员闯入", ["person", "worker", "行人", "人员", "工人", "闯入"]),
    "vehicle": ("车辆占道/会车风险", ["truck", "vehicle", "矿卡", "车辆", "会车", "占道"]),
    "belt": ("皮带机异常", ["belt", "conveyor", "皮带", "输送机", "跑偏", "撒料"]),
    "dust": ("扬尘影响视野", ["dust", "fog", "扬尘", "粉尘", "能见度"]),
    "night": ("夜间/低照度", ["night", "dark", "夜间", "低照度", "照明"]),
    "fire": ("烟雾/火情", ["fire", "smoke", "烟", "火", "冒烟", "过热"]),
}

NEGATION_PATTERNS = {
    # 处理简单否定语义，避免把“未发现人员”“照明正常”误判成风险。
    # 这是关键词基线常见的误报来源，也是面试中可以讲的一个工程迭代点。
    "person": ["未发现人员", "未发现车辆或人员", "无人员", "没有人员", "人员正常", "无行人"],
    "vehicle": ["未发现车辆", "未发现车辆或人员", "无车辆", "没有车辆", "未见车辆", "车辆正常"],
    "night": ["照明正常", "光照正常", "视野良好"],
    "water": ["排水沟畅通", "无积水", "未见积水", "没有积水"],
    "rockfall": ["无落石", "未见落石", "无碎石", "边坡正常"],
    "belt": ["皮带正常", "运行正常", "无撒料", "未见撒料"],
    "dust": ["视野良好", "无扬尘", "未见扬尘", "能见度良好"],
    "fire": ["无烟", "未见烟雾", "无火情", "未见火情"],
}

NORMAL_PATTERNS = ["状态正常", "道路清洁", "无明显障碍物", "未发现明显隐患", "未见障碍物", "通行状态正常"]

SCENE_KEYWORDS = {

    # 场景类型会影响后续默认对象和检索 query。
    # 1. 帮助生成更准确的场景摘要。
    # 2. 加入RAG query，提高相关规程检索命中率。
    # 例如conveyor 场景会更容易检索到皮带机巡检规范。
    "haul_road": ["road", "道路", "矿道", "运输路", "haul"],
    "conveyor": ["belt", "conveyor", "皮带", "输送机"],
    "slope": ["slope", "边坡", "台阶", "坡面"],
    "workshop": ["workshop", "泵房", "配电", "机房", "维修间"],
}


class VisionAnalyzer:
    """A pluggable vision layer.

    The offline implementation extracts signals from task text, file names and notes. It gives
    a deterministic demo path while leaving a clean interface for real VLM providers.
    """

    # 这里的 provider 决定使用哪种模式：openai/qwen/ollama/offline
    def __init__(self, provider: str = "offline", settings: Settings | None = None) -> None:
        self.provider = provider
        self.settings = settings

    def analyze(self, patrol_input: PatrolInput) -> VisionObservation:
        """根据配置选择场景理解方式。

        - offline：规则模拟，保证项目无外部依赖也能跑。
        - openai：调用 OpenAI 视觉模型。
        - qwen：调用阿里云百炼 Qwen-VL 视觉模型。
        - ollama：调用本地 Ollama 多模态模型。

        如果真实模型调用失败，会回退到 offline，避免 Web Demo 中断。
        """

        if self.provider == "openai" and self.settings:
            return self._provider_analyze(OpenAIVisionProvider(self.settings), patrol_input)
        if self.provider == "qwen" and self.settings:
            return self._provider_analyze(QwenVisionProvider(self.settings), patrol_input)
        if self.provider == "ollama" and self.settings:
            return self._provider_analyze(OllamaVisionProvider(self.settings), patrol_input)
        if self.provider != "offline":
            return self._offline_analyze(patrol_input, provider_hint=self.provider)
        return self._offline_analyze(patrol_input)

    def _provider_analyze(self, provider: VisionProvider, patrol_input: PatrolInput) -> VisionObservation:
        """调用真实 VLM，并把模型 JSON 输出转换成统一的 VisionObservation。

        后面的 RAG 和 Agent 不直接依赖某个模型厂商，只依赖 VisionObservation。
        这就是做适配层的意义。
        """

        try:
            data = provider.analyze(patrol_input)  # type: ignore[attr-defined]
            return VisionObservation(
                scene_summary=str(data.get("scene_summary", "真实 VLM 已返回场景分析。")),
                scene_type=str(data.get("scene_type", "general_mining_area")),
                detected_objects=_as_str_list(data.get("detected_objects")) or ["矿区巡检场景"],
                hazards=_as_str_list(data.get("hazards")) or ["未发现显著风险"],
                evidence=_as_str_list(data.get("evidence")) or ["真实 VLM 输出未提供证据字段。"],
                raw={"provider": self.provider, "model_output": data},
            )
        except Exception as exc:
            observation = self._offline_analyze(patrol_input, provider_hint=self.provider)
            observation.evidence.insert(0, f"真实模型调用失败，已回退离线分析: {exc}")
            observation.raw["fallback_error"] = str(exc)
            return observation

    def _offline_analyze(self, patrol_input: PatrolInput, provider_hint: str | None = None) -> VisionObservation:
        """离线场景理解。
        它会从巡检任务、位置、备注和图片文件名中提取关键词。
        """

        image_name = Path(patrol_input.image_path).name if patrol_input.image_path else ""
        text = " ".join([patrol_input.task, patrol_input.location, patrol_input.notes, image_name]).lower()

        hazards: list[str] = []
        evidence: list[str] = []
        objects = ["巡检车辆", "矿区道路"]

        for _, (hazard_name, keywords) in HAZARD_KEYWORDS.items():
            if self._is_negated(_, text):
                continue
            matched = [kw for kw in keywords if kw.lower() in text]
            if matched:
                hazards.append(hazard_name)
                evidence.append(f"命中关键词: {', '.join(matched[:3])}")

        scene_type = "general_mining_area"
        for candidate, keywords in SCENE_KEYWORDS.items():
            if any(kw.lower() in text for kw in keywords):
                scene_type = candidate
                break

        if scene_type == "conveyor":
            objects.extend(["皮带机", "托辊", "落料点"])
        elif scene_type == "slope":
            objects.extend(["边坡", "排水沟", "防护网"])
        elif scene_type == "workshop":
            objects.extend(["设备间", "配电柜", "消防器材"])
        else:
            objects.extend(["矿卡", "路面", "排水沟"])

        if not hazards or (any(pattern in text for pattern in NORMAL_PATTERNS) and len(hazards) <= 1):
            # 没有命中风险，或文本明确描述为正常场景时，输出低风险候选。
            hazards = ["未发现显著风险"]
            evidence.append("离线模拟未命中高风险关键词，建议接入真实 VLM 复核图像。")

        provider_note = f"当前使用 {provider_hint} 配置，但未启用真实模型适配器，回退到离线分析。" if provider_hint else "当前使用离线规则化视觉分析。"
        scene_summary = f"{provider_note} 巡检位置为 {patrol_input.location}，场景类型判断为 {scene_type}，发现 {', '.join(hazards)}。"
        return VisionObservation(
            scene_summary=scene_summary,
            scene_type=scene_type,
            detected_objects=sorted(set(objects)),
            hazards=hazards,
            evidence=evidence,
            raw={"provider": self.provider, "image_path": patrol_input.image_path},
        )

    @staticmethod
    def _is_negated(key: str, text: str) -> bool:
        return any(pattern in text for pattern in NEGATION_PATTERNS.get(key, []))


def _as_str_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []
