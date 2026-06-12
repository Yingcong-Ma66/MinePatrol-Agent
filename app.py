#app.py是streamlit Web层，负责收集巡检任务、位置、备注和图片，调用PatrolPipeline.run()，再把Agent输出的JSON和巡检报告展示出来。
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

# Streamlit 入口文件在项目根目录，业务代码放在 src/ 下。
# 这里把 src 加到 Python 搜索路径中，才能 import minepatrol 包。
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minepatrol.agent.pipeline import PatrolPipeline  #PatrolPipeline：整个Agent/RAG流程的总入口
from minepatrol.config import load_settings        #load_settings：读取配置，比如用offline/openai/ollama。
from minepatrol.schemas import PatrolInput       #PatrolInput：把用户输入封装成标准数据结构。

# Web Demo 层：只负责收集用户输入、调用后端 pipeline、展示结果。
# 真正的 RAG、Agent、报告生成逻辑都在 src/minepatrol/ 里。
st.set_page_config(page_title="MinePatrol-Agent", page_icon="MP", layout="wide")

st.title("MinePatrol-Agent")
st.caption("面向智能矿区巡检的多模态 RAG-Agent 系统")

# 加载运行配置。页面中可以临时覆盖 provider，便于演示 offline/qwen/ollama 等模式。
settings = load_settings()


with st.sidebar:
    st.header("运行配置")
    provider_options = ["offline", "qwen", "ollama", "openai"]
    selected_provider = st.selectbox(
        "模型提供方",
        provider_options,
        index=provider_options.index(settings.provider) if settings.provider in provider_options else 0,
    )
    settings = replace(settings, provider=selected_provider)
    st.write(f"知识库目录：`{settings.knowledge_dir}`")
    st.write(f"Top-K：`{settings.top_k}`")
    st.write(f"RAG 后端：`{settings.rag_backend}`")
    if settings.provider == "qwen":
        st.write(f"Qwen-VL：`{settings.qwen_vlm_model}`")
    elif settings.provider == "ollama":
        st.write(f"Ollama VLM：`{settings.ollama_vlm_model}`")

# PatrolPipeline 是整个后端流程的总入口：
# 场景理解 -> RAG 检索 -> 风险评估 -> 报告生成。
pipeline = PatrolPipeline(settings)

# 网页左侧放输入区，右侧放Agent分析结果。页面比例左：右=42：58
col_left, col_right = st.columns([0.42, 0.58])
# 用户输入会被封装成PatrolInput（巡逻输入），传给后端pipeline。
with col_left:
    #巡检任务输入框
    task = st.text_area(
        "巡检任务",
        value="巡检 haul road 主运输道路，检查 water puddle、truck 占道和扬尘风险",
        height=110,
    )
    # 巡检位置输入框
    location = st.text_input("巡检位置", value="东采区 2 号运输道路")
    # 现场备注输入框
    notes = st.text_area("现场备注", value="雨后道路存在积水，前方矿卡临时停靠，局部扬尘影响视野。", height=90)
    # 上传巡检图片
    uploaded = st.file_uploader("上传巡检图片", type=["jpg", "jpeg", "png", "webp"])
    image_path = None
    if uploaded is not None:
        # Streamlit 上传的图片先保存到 data/samples/。
        # 当前 offline 模式主要使用任务、备注和图片文件名模拟视觉分析；
        # 切换到 openai/ollama 后，会把真实图片交给 VLM 分析。
        sample_dir = PROJECT_ROOT / "data" / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        image_path = sample_dir / uploaded.name
        #uploaded.getvalue()获取文件的字节流。
        #再把用户上传到内存里的图片数据（字节流）真正地写入到硬盘上的文件中
        image_path.write_bytes(uploaded.getvalue())
        st.image(str(image_path), caption="巡检图片", use_container_width=True)
    else:
        default_image = PROJECT_ROOT / "data" / "samples" / "mine_road_rockfall.jpg"
        image_path = default_image if default_image.exists() else None
        if image_path:
            st.image(str(image_path), caption="默认样例图片", use_container_width=True)
        else:
            st.warning("未找到默认样例图片。真实 VLM 模式需要上传图片。")
    run = st.button("开始分析", type="primary")

with col_right:
    if run:
        # 点击按钮后，Web层把输入整理成标准数据结构 PatrolInput。
        # pipeline.run()会执行完整的RAG-Agent巡检分析流程。
        result = pipeline.run(PatrolInput(task=task, location=location, image_path=str(image_path) if image_path else None, notes=notes))
        st.subheader("视觉理解")
        st.write(result.observation.scene_summary)
        st.write(f"场景类型：`{result.observation.scene_type}`")
        st.write("检测对象：", result.observation.detected_objects)
        st.write("隐患候选：", result.observation.hazards)
        if result.observation.evidence:
            st.markdown("**图像/模型证据**")
            for evidence in result.observation.evidence:
                st.markdown(f"- {evidence}")

        st.subheader("RAG 检索依据")
        st.table([
            {
                "title": doc.title,
                "score": round(doc.score, 4),
                "source": doc.source,
            }
            for doc in result.retrieved_docs
        ])

        st.subheader("结构化风险结果")

        # 输出JSON格式适合给调度系统、机器人高层决策模块或评测脚本使用
        with st.expander("查看完整 JSON"):
            st.json(result.to_dict())
        st.subheader("巡检报告")

        # Markdown 报告适合给人阅读、下载和归档。
        st.markdown(result.report_markdown)
        st.download_button(
            "下载 Markdown 报告",
            data=result.report_markdown.encode("utf-8"),
            file_name=Path(result.report_path or "patrol_report.md").name,
            mime="text/markdown",
        )
    else:
        st.info("填写巡检任务并点击开始分析。当前版本无API Key也能跑通，适合快速演示。")
