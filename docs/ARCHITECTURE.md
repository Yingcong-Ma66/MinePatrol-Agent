# 系统架构

MinePatrol-Agent 采用“底层无人巡检系统 + 高层多模态 RAG-Agent”的工程思路。当前项目聚焦高层认知、知识检索、风险判断和报告生成。

## 总体架构

```mermaid
flowchart LR
    A[巡检任务/图片/现场备注] --> B[多模态场景理解 Vision Analyzer]
    B --> C[隐患候选: 积水/落石/人员/车辆/皮带机/烟雾]
    C --> D[知识库检索 RAG Retriever]
    E[矿区安全规程/设备手册/应急流程] --> D
    D --> F[风险评估 Agent]
    C --> F
    F --> G[结构化 JSON 输出]
    F --> H[巡检报告生成]
    G --> I[Web Demo 展示]
    H --> I
```

## Agent 流程

```mermaid
sequenceDiagram
    participant U as 用户/调度员
    participant UI as Streamlit Demo
    participant V as Vision Analyzer
    participant R as RAG Retriever
    participant A as Risk Agent
    participant P as Report Generator

    U->>UI: 上传巡检图片并输入任务
    UI->>V: 请求场景理解
    V-->>UI: 场景摘要、对象、隐患候选
    UI->>R: 根据任务和隐患检索规程
    R-->>UI: 返回相关安全条款
    UI->>A: 综合隐患与规程进行风险判断
    A-->>UI: 风险等级、处置建议、引用来源
    UI->>P: 生成 Markdown 巡检报告
    P-->>UI: 报告文件和下载内容
```

## 工程边界

本项目不让大模型直接控制车辆，而是将大模型放在高层认知和决策解释层。实际无人巡检系统中：

- ROS2/Nav2/Autoware：负责定位、建图、路径规划、避障和底层控制。
- 感知模型：负责目标检测、语义分割、深度估计、点云处理。
- MinePatrol-Agent：负责场景理解、规程检索、风险解释、报告生成和人机协同。

这种设计更安全，也更容易通过工程评审和面试追问。
