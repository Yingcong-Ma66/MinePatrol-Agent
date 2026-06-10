# 开发记录

## 2026-06-08 MVP

完成内容：

- 搭建 Python + Streamlit 项目骨架。
- 实现离线视觉分析器，用于无模型环境下演示矿区隐患识别。
- 实现轻量 RAG 检索器，支持中文字符片段匹配。
- 实现风险评估 Agent，输出风险等级、隐患类别、处置建议和引用来源。
- 实现 Markdown 巡检报告生成。
- 构造 5 条初始评测样例，当前风险等级准确率、隐患命中率、引用率均为 1.0。

## 2026-06-08 VLM Adapter

完成内容：

- 新增 `OpenAIVisionProvider`，支持 OpenAI Responses API 图像输入。
- 新增 `OllamaVisionProvider`，支持本地 Ollama 多模态模型接口。
- 保留离线 fallback：真实模型调用失败时不中断系统，而是回退到离线规则分析。
- README 增加真实 VLM 配置说明。

下一步：

- 准备真实矿区/工程车辆/皮带机图片样例。
- 实测 OpenAI 或 Ollama 多模态模型输出。
- 增加 30-50 条评测样例。
- 将当前顺序 pipeline 升级为 LangGraph 节点图。

## 2026-06-08 Evaluation Expansion

完成内容：

- 将 `eval/cases.json` 从 5 条扩展到 30 条矿区巡检样例。
- 场景覆盖道路积水、车辆占道、边坡落石、皮带机异常、人员闯入、低照度、扬尘、烟雾火情和正常巡检。
- 评测脚本新增风险等级分布、按类别准确率和隐患类别分布。
- 针对“未发现车辆或人员”“照明正常”等否定语义加入轻量规则，降低关键词基线误报。

当前评测结果：

```text
total: 30
risk_level_accuracy: 1.0
hazard_hit_rate: 1.0
citation_rate: 1.0
expected_level_distribution: high=10, medium=17, low=3
```
