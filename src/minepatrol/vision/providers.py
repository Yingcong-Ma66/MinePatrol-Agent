from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Protocol

import requests

from minepatrol.config import Settings
from minepatrol.schemas import PatrolInput


STANDARD_HAZARDS = {
    "道路积水",
    "车辆占道/会车风险",
    "人员闯入",
    "落石/边坡滚石",
    "皮带机异常",
    "扬尘影响视野",
    "夜间/低照度",
    "烟雾/火情",
    "未发现显著风险",
}

HAZARD_ALIASES = {
    "道路积水": ["道路积水", "积水", "泥水", "water", "puddle", "mud", "flood"],
    "车辆占道/会车风险": ["车辆占道", "会车", "车辆", "矿卡", "truck", "vehicle", "car"],
    "人员闯入": ["人员闯入", "人员", "工人", "行人", "person", "people", "worker"],
    "落石/边坡滚石": ["落石", "滚石", "边坡", "碎石", "rockfall", "rock", "stone", "slope"],
    "皮带机异常": ["皮带机异常", "皮带", "输送机", "跑偏", "撒料", "belt", "conveyor"],
    "扬尘影响视野": ["扬尘", "粉尘", "烟尘", "能见度", "dust", "fog", "haze"],
    "烟雾/火情": ["烟雾", "火情", "冒烟", "过热", "fire", "flame", "smoke"],
    "夜间/低照度": ["夜间", "低照度", "照明不足", "night", "dark", "low light"],
    "未发现显著风险": ["未发现显著风险", "无明显风险", "正常", "safe", "normal"],
}

SCENE_ALIASES = {
    "haul_road": ["haul_road", "road", "street", "道路", "矿道", "运输道路", "truck"],
    "conveyor": ["conveyor", "belt", "皮带", "输送机"],
    "slope": ["slope", "rock", "stone", "边坡", "落石", "滚石"],
    "workshop": ["workshop", "配电", "机房", "维修间", "设备间"],
    "general_mining_area": ["general_mining_area", "mining", "矿区", "general"],
}


class VisionProvider(Protocol):
    """视觉模型 Provider 的统一接口。

    OpenAI、Ollama 或后续 Qwen2.5-VL/InternVL/LLaVA 只要实现 analyze()，
    就可以被 VisionAnalyzer 接入，后续 Pipeline/RAG/Agent 不需要关心模型来源。
    """

    def analyze(self, patrol_input: PatrolInput) -> dict[str, Any]:
        ...


VISION_PROMPT = """你是一个智能矿区无人巡检系统的多模态场景分析模块。

请根据巡检任务、位置、现场备注和图片内容，识别矿区巡检风险。
只输出 JSON，不要输出 Markdown，不要解释 JSON 外的文字。

JSON 格式：
{
  "scene_summary": "一句话概括场景",
  "scene_type": "haul_road | conveyor | slope | workshop | general_mining_area",
  "detected_objects": ["对象1", "对象2"],
  "hazards": ["道路积水", "车辆占道/会车风险", "人员闯入", "落石/边坡滚石", "皮带机异常", "扬尘影响视野", "夜间/低照度", "烟雾/火情"],
  "evidence": ["图像或任务中的证据"]
}

如果没有明显风险，hazards 输出 ["未发现显著风险"]。
"""


def build_user_prompt(patrol_input: PatrolInput) -> str:
    """把巡检输入整理成 VLM 能理解的文字提示词。"""

    return (
        f"巡检任务：{patrol_input.task}\n"
        f"巡检位置：{patrol_input.location}\n"
        f"现场备注：{patrol_input.notes or '无'}\n"
        "请结合图片内容输出结构化巡检风险分析。"
    )


def image_to_data_url(image_path: str | None) -> str | None:
    """把本地图片转成 OpenAI Responses API 可用的 data URL。"""

    if not image_path:
        return None
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def image_to_base64(image_path: str | None) -> str | None:
    """把本地图片转成 Ollama chat 接口需要的 base64 字符串。"""

    if not image_path:
        return None
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def extract_json(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON。

    兼容三类常见输出：
    1. 纯 JSON。
    2. ```json 代码块包裹的 JSON。
    3. JSON 前后带少量解释文字。
    """

    cleaned = text.strip()
    if not cleaned:
        raise json.JSONDecodeError("empty model output", text, 0)

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, char in enumerate(cleaned):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(cleaned[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        raise


def normalize_vision_json(data: dict[str, Any], raw_text: str = "") -> dict[str, Any]:
    """把模型 JSON 输出归一化为项目统一字段和值。

    VLM 可能输出英文 hazard、单个字符串、缺字段或字段名略有差异。
    这里统一转换为 scene_summary/scene_type/detected_objects/hazards/evidence。
    """

    summary = str(
        data.get("scene_summary")
        or data.get("summary")
        or data.get("description")
        or raw_text
        or "视觉模型已返回场景分析。"
    ).strip()
    scene_type = normalize_scene_type(str(data.get("scene_type") or data.get("scene") or ""), summary)
    detected_objects = as_str_list(data.get("detected_objects") or data.get("objects") or data.get("object"))
    hazards = normalize_hazards(data.get("hazards") or data.get("risks") or data.get("risk") or [], summary)
    evidence = as_str_list(data.get("evidence") or data.get("reasoning") or data.get("evidences"))
    if not evidence:
        evidence = ["视觉模型输出已完成结构化解析。"]

    return {
        "scene_summary": summary,
        "scene_type": scene_type,
        "detected_objects": detected_objects or infer_objects_from_text(summary),
        "hazards": hazards,
        "evidence": evidence,
    }


def text_to_vision_json(text: str) -> dict[str, Any]:
    """轻量 VLM 返回普通文本时的兜底解析器。"""

    summary = text.strip() or "轻量视觉模型返回了空描述。"
    return {
        "scene_summary": summary,
        "scene_type": normalize_scene_type("", summary),
        "detected_objects": infer_objects_from_text(summary),
        "hazards": normalize_hazards([], summary),
        "evidence": ["轻量 VLM 返回非 JSON 文本，系统根据描述关键词做结构化解析。"],
    }


def parse_vision_output(text: str) -> dict[str, Any]:
    """统一解析 VLM 输出：优先 JSON，失败后回退到普通文本解析。"""

    try:
        return normalize_vision_json(extract_json(text), raw_text=text)
    except json.JSONDecodeError:
        return text_to_vision_json(text)


def as_str_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def normalize_hazards(value: object, context: str = "") -> list[str]:
    candidates = as_str_list(value)
    search_text = " ".join(candidates + [context]).lower()
    hazards: list[str] = []
    for hazard, aliases in HAZARD_ALIASES.items():
        if any(alias.lower() in search_text for alias in aliases):
            hazards.append(hazard)
    if "未发现显著风险" in hazards and len(hazards) > 1:
        hazards.remove("未发现显著风险")
    return hazards or ["未发现显著风险"]


def normalize_scene_type(value: str, context: str = "") -> str:
    search_text = f"{value} {context}".lower()
    for scene_type, aliases in SCENE_ALIASES.items():
        if any(alias.lower() in search_text for alias in aliases):
            return scene_type
    return "general_mining_area"


def infer_objects_from_text(text: str) -> list[str]:
    lowered = text.lower()
    objects: list[str] = []
    object_aliases = {
        "矿区道路": ["road", "street", "道路", "矿道"],
        "矿卡/车辆": ["truck", "vehicle", "car", "矿卡", "车辆"],
        "边坡/岩石": ["slope", "rock", "stone", "边坡", "落石", "岩石"],
        "皮带机": ["belt", "conveyor", "皮带", "输送机"],
        "人员": ["person", "people", "worker", "人员", "工人"],
        "烟雾/火源": ["smoke", "fire", "flame", "烟", "火"],
        "积水/泥水": ["water", "puddle", "mud", "积水", "泥水"],
    }
    for name, aliases in object_aliases.items():
        if any(alias.lower() in lowered for alias in aliases):
            objects.append(name)
    return objects or ["矿区巡检场景"]


class OpenAIVisionProvider:
    """OpenAI 多模态模型适配器。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    def analyze(self, patrol_input: PatrolInput) -> dict[str, Any]:
        """调用 OpenAI 视觉模型分析巡检图片。"""

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is empty")
        image_url = image_to_data_url(patrol_input.image_path)
        if not image_url:
            raise RuntimeError("image_path does not exist; OpenAI vision requires a real local image")

        payload = {
            "model": self.settings.openai_vlm_model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": VISION_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": build_user_prompt(patrol_input)},
                        {"type": "input_image", "image_url": image_url, "detail": "auto"},
                    ],
                },
            ],
            "temperature": 0.1,
        }
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"OpenAI API {response.status_code}: {response.text[:1000]}")
        data = response.json()
        output_text = data.get("output_text", "") or _collect_response_text(data)
        return parse_vision_output(output_text)


class QwenVisionProvider:
    """阿里云百炼 Qwen-VL 视觉模型适配器。

    使用 DashScope OpenAI-compatible chat/completions 接口。
    API Key 优先读取 DASHSCOPE_API_KEY；为了兼容用户本机配置，也支持 OPENAI_API_KEY。
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY", "")

    def analyze(self, patrol_input: PatrolInput) -> dict[str, Any]:
        """调用 Qwen-VL 分析巡检图片，并统一解析为项目标准视觉结果。"""

        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY or OPENAI_API_KEY is empty")
        image_url = image_to_data_url(patrol_input.image_path)
        if not image_url:
            raise RuntimeError("image_path does not exist; Qwen vision requires a real local image")

        payload = {
            "model": self.settings.qwen_vlm_model,
            "messages": [
                {"role": "system", "content": VISION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_user_prompt(patrol_input)},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
            "temperature": 0.1,
        }
        url = self.settings.qwen_base_url.rstrip("/") + "/chat/completions"
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Qwen API {response.status_code}: {response.text[:1000]}")
        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return parse_vision_output(content)


class OllamaVisionProvider:
    """Ollama 本地多模态模型适配器。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def analyze(self, patrol_input: PatrolInput) -> dict[str, Any]:
        """调用本地 Ollama /api/chat 多模态接口。"""

        image_b64 = image_to_base64(patrol_input.image_path)
        if not image_b64:
            raise RuntimeError("image_path does not exist; Ollama vision requires a real local image")

        payload = {
            "model": self.settings.ollama_vlm_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": VISION_PROMPT},
                {
                    "role": "user",
                    "content": build_user_prompt(patrol_input),
                    "images": [image_b64],
                },
            ],
            "options": {"temperature": 0.1},
        }
        url = self.settings.ollama_base_url.rstrip("/") + "/api/chat"
        response = requests.post(url, json=payload, timeout=120)
        if response.status_code >= 400:
            raise RuntimeError(f"Ollama API {response.status_code}: {response.text[:1000]}")
        data = response.json()
        content = data.get("message", {}).get("content", "")
        return parse_vision_output(content)


def _collect_response_text(data: dict[str, Any]) -> str:
    """兼容 OpenAI Responses API 的不同文本返回结构。"""

    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                parts.append(content.get("text", ""))
    return "\n".join(parts).strip()
