from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any

import requests

from minepatrol.config import Settings
from minepatrol.schemas import PatrolInput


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

    大模型有时会包一层 ```json 代码块，或在 JSON 前后加解释文字。
    这里做一个容错提取，保证后续 pipeline 尽量拿到结构化结果。
    """

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def text_to_vision_json(text: str) -> dict[str, Any]:
    """Fallback parser for lightweight VLMs that return plain text instead of JSON."""

    lowered = text.lower()
    hazards: list[str] = []
    if any(word in lowered for word in ["water", "puddle", "mud", "flood", "积水", "泥水"]):
        hazards.append("道路积水")
    if any(word in lowered for word in ["rock", "stone", "slope", "落石", "边坡", "碎石"]):
        hazards.append("落石/边坡滚石")
    if any(word in lowered for word in ["person", "people", "worker", "人员", "工人"]):
        hazards.append("人员闯入")
    if any(word in lowered for word in ["truck", "vehicle", "car", "矿卡", "车辆"]):
        hazards.append("车辆占道/会车风险")
    if any(word in lowered for word in ["belt", "conveyor", "皮带", "输送机"]):
        hazards.append("皮带机异常")
    if any(word in lowered for word in ["dust", "fog", "smoke", "haze", "扬尘", "烟"]):
        hazards.append("扬尘影响视野")
    if any(word in lowered for word in ["fire", "flame", "火"]):
        hazards.append("烟雾/火情")
    if not hazards:
        hazards.append("未发现显著风险")

    scene_type = "general_mining_area"
    if any(word in lowered for word in ["road", "street", "道路", "矿道"]):
        scene_type = "haul_road"
    elif any(word in lowered for word in ["belt", "conveyor", "皮带", "输送机"]):
        scene_type = "conveyor"
    elif any(word in lowered for word in ["slope", "rock", "stone", "边坡", "落石"]):
        scene_type = "slope"

    return {
        "scene_summary": text.strip() or "轻量视觉模型返回了空描述。",
        "scene_type": scene_type,
        "detected_objects": [],
        "hazards": hazards,
        "evidence": ["轻量 VLM 返回非 JSON 文本，系统根据描述关键词做结构化解析。"],
    }


class OpenAIVisionProvider:
    """OpenAI 多模态模型适配器。

    这里使用 Responses API 的 input_image 输入格式。
    它只负责把图片和提示词发给模型，并返回结构化 JSON。
    """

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
        output_text = data.get("output_text", "")
        if not output_text:
            output_text = _collect_response_text(data)
        return extract_json(output_text)


class OllamaVisionProvider:
    """Ollama 本地多模态模型适配器。

    适合后续用 Qwen2.5-VL、InternVL 等本地模型做演示。
    """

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
        try:
            return extract_json(content)
        except json.JSONDecodeError:
            return text_to_vision_json(content)


def _collect_response_text(data: dict[str, Any]) -> str:
    """兼容 OpenAI Responses API 的不同文本返回结构。"""

    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                parts.append(content.get("text", ""))
    return "\n".join(parts).strip()
