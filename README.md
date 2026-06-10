# MinePatrol-Agent

面向智能矿区巡检的多模态 RAG-Agent 系统。项目参考 DriveLM 的“视觉场景理解 + 语言推理 + 行为决策”思想，但将场景迁移到智能矿区巡检：系统能够对矿区道路、皮带机、边坡、积水、落石、人员闯入、车辆占道等风险进行结构化分析，并结合矿区安全规程知识库生成带引用的处置建议和巡检报告。

> 当前版本定位为 2026 实习投递作品集项目：可运行、可演示、可评测，并可扩展到真实多模态模型和无人巡检系统。

## 项目定位

在真实无人巡检系统中，大模型不适合直接接管底层车辆控制。本项目将大模型放在更合理的高层认知与决策解释层：

```text
ROS2 / Nav2 / Autoware 负责定位、规划、避障、控制
MinePatrol-Agent 负责场景理解、规程检索、风险判断、报告生成
```

这个设计适合智能矿区、工业园区、封闭道路巡检等低速无人车场景。

## 项目亮点

- 多模态巡检入口：支持上传巡检图片并输入巡检任务。
- 离线可运行：无 API Key 时使用规则化视觉模拟器，便于比赛、简历和面试展示。
- 可扩展 VLM/LLM：预留 OpenAI、Ollama、本地模型接口。
- RAG 增强：检索矿区安全规程、设备巡检规范、应急处置流程。
- Agent 编排：按“场景理解 -> 知识检索 -> 风险评估 -> 报告生成”组织流程。
- 结构化输出：风险等级、隐患类别、处置建议、引用来源、巡检报告。
- 简易评测：内置样例和评测脚本，便于形成可复现实验结果。

## 核心流程

```text
巡检任务/图片/备注
  -> 多模态场景理解
  -> 识别隐患候选
  -> RAG 检索矿区安全规程
  -> Agent 风险评估
  -> 结构化 JSON + Markdown 巡检报告
```

详细架构见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 快速开始

```powershell
cd D:\AIproject\MinePatrol-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\run_demo.py
streamlit run app.py
```

如果只是先验证核心逻辑，可以不安装 Streamlit，直接运行：

```powershell
python scripts\run_demo.py
python scripts\run_eval.py
```

## 接入真实多模态模型

默认配置为 `offline`，即无 API Key 也可以跑完整流程。若要接入真实 VLM，复制 `.env.example` 为 `.env`，并设置：

```env
# offline | openai | ollama
MINEPATROL_MODEL_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_VLM_MODEL=gpt-4o-mini
```

或使用本地 Ollama 多模态模型：

```env
MINEPATROL_MODEL_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_VLM_MODEL=qwen2.5vl:7b
```

如果真实模型调用失败，系统会自动回退到离线分析，并在报告证据中记录失败原因，保证 Demo 不会中断。

## 项目结构

```text
MinePatrol-Agent/
  app.py                         # Streamlit Web Demo
  src/minepatrol/
    config.py                    # 配置
    schemas.py                   # 数据结构
    agent/pipeline.py            # Agent 主流程
    vision/analyzer.py           # 图片/场景理解，可接真实 VLM
    rag/retriever.py             # 轻量 RAG 检索
    report/generator.py          # 巡检报告生成
  data/knowledge/                # 矿区规程与设备知识库
  data/samples/                  # 样例任务
  eval/cases.json                # 评测样例
  scripts/run_demo.py            # 命令行演示
  scripts/run_eval.py            # 简易评测
  outputs/                       # 运行生成报告
```

## 当前评测结果

运行：

```powershell
python scripts\run_eval.py
```

当前 30 条内置样例结果：

```text
risk_level_accuracy: 1.0
hazard_hit_rate: 1.0
citation_rate: 1.0
expected_level_distribution: high=10, medium=17, low=3
```

评测集覆盖道路积水、车辆占道、边坡落石、皮带机异常、人员闯入、低照度、扬尘、烟雾火情和正常巡检等场景。

## Demo 输出示例

```json
{
  "scene_summary": "巡检任务指向 haul_road 场景，发现道路积水、车辆占道等风险。",
  "risk_level": "medium",
  "hazards": ["道路积水", "车辆占道"],
  "recommended_action": "降低车速，保持安全距离，必要时绕行并上报调度中心。",
  "citations": ["矿区道路巡检规范", "露天矿区车辆会车安全规范"],
  "report_path": "outputs/patrol_report_xxx.md"
}
```

## 改进方向

1. 接入真实 VLM：Qwen2.5-VL、InternVL、GPT-4o-mini 或本地 Ollama 多模态模型。
2. 增加图像标注：在巡检图片上标出风险区域，并输出可视化证据。
3. 引入 LangGraph：将当前顺序 pipeline 升级为可回溯、有状态 Agent 图。
4. 接入 Qdrant：替换当前轻量 TF-IDF/BM25 检索，实现向量检索与混合检索。
5. 扩展评测集：构造 50-100 条矿区图片/文本任务，评估风险识别和引用命中率。
6. 加入 ROS2/Nav2 接口：把 Agent 输出映射为停车、绕行、上报、人工接管等高层行为。

## 文档

- [系统架构](docs/ARCHITECTURE.md)
- [Demo 演示脚本](docs/DEMO_SCRIPT.md)
- [GitHub 发布清单](docs/GITHUB_CHECKLIST.md)
- [截图指南](docs/SCREENSHOT_GUIDE.md)
- [6 月 20 日前落地计划](PROJECT_PLAN.md)
- [简历与面试材料](RESUME_NOTES.md)

## 简历写法

智能矿区巡检多模态 RAG-Agent 系统

- 参考 DriveLM 自动驾驶语言推理范式，设计面向矿区无人巡检的多模态 Agent 系统，支持巡检图像理解、隐患识别、规程检索与报告生成。
- 构建矿区安全规程 RAG 知识库，将道路巡检、皮带机巡检、边坡安全、车辆会车、应急处置等规范结构化入库，实现带引用来源的风险判断。
- 设计“场景理解-知识检索-风险评估-报告生成”Agent 流程，输出风险等级、隐患类别、处置建议和巡检报告，提升系统可解释性。
- 构建 30 条矿区巡检评测样例并实现自动评测脚本，对风险识别、隐患命中、知识引用和报告完整性进行验证。
