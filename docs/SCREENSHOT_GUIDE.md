# 截图指南

建议在 README 中放 3-4 张图即可，不要太多。

## 截图 1：Web Demo 输入区

展示内容：

- 项目标题 MinePatrol-Agent
- 巡检任务输入框
- 位置和备注
- 开始分析按钮

说明文字：

```text
Streamlit demo for entering mining patrol tasks and optional inspection images.
```

## 截图 2：结构化风险输出

展示内容：

- `risk_level`
- `hazards`
- `recommended_action`
- `citations`

说明文字：

```text
Structured risk assessment result with hazard categories, recommended action and safety-rule citations.
```

## 截图 3：巡检报告

展示内容：

- 风险等级
- 隐患列表
- 处置建议
- 知识库引用

说明文字：

```text
Automatically generated patrol report for dispatch review and audit tracing.
```

## 截图 4：评测结果

命令：

```powershell
python scripts\run_eval.py
```

说明文字：

```text
Evaluation over patrol scenarios: risk level accuracy, hazard hit rate and citation rate.
```

## 文件命名建议

```text
docs/images/streamlit_input.png
docs/images/risk_json.png
docs/images/report.png
docs/images/eval_result.png
```
