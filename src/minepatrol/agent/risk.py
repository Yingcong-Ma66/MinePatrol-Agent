#根据场景理解得到的隐患候选，以及RAG检索到的安全规程，判断风险等级并生成处置建议。
from __future__ import annotations

from minepatrol.schemas import PatrolInput, RetrievedDoc, RiskAssessment, VisionObservation

RISK_WEIGHTS = {
    # 隐患权重越高，最终风险等级越高。
    # 这里相当于一个可解释的规则型Agent决策表，后续可替换为LLM judge或策略模型。
    "烟雾/火情": 4,
    "人员闯入": 4,
    "落石/边坡滚石": 3,
    "车辆占道/会车风险": 3,
    "皮带机异常": 3,
    "道路积水": 2,
    "扬尘影响视野": 2,
    "夜间/低照度": 2,
    "未发现显著风险": 0,
}

ACTION_LIBRARY = {
    # 不同风险等级对应不同处置建议。
    # 未来接 ROS2/Nav2 时，也可以把这些建议映射成 STOP/SLOW_DOWN/REROUTE/REPORT 等动作。
    "high": "立即停车或低速避险，设置安全距离，上报调度中心，并请求人工复核或接管。",
    "medium": "降低车速，保持安全距离，必要时绕行；同步记录图片证据并上报调度中心。",
    "low": "继续巡检并保持观察，记录现场状态，按计划复查。",
}


class RiskAgent:
    def assess(
        self,
        patrol_input: PatrolInput,
        observation: VisionObservation,
        retrieved_docs: list[RetrievedDoc],
    ) -> RiskAssessment:
        """综合场景隐患和RAG引用，输出风险评估。

        本项目中的 Agent 不是“聊天机器人”，而是一个有明确任务的决策流程：
        1. 接收 VisionAnalyzer 的隐患候选。
        2. 接收 RAG 检索到的安全规程。
        3. 根据风险权重判断 high/medium/low。
        4. 输出处置建议、推理过程和引用来源。
        """
        # 根据风险权重判断风险等级。系统按最高风险处理
        max_weight = max((RISK_WEIGHTS.get(h, 1) for h in observation.hazards), default=0)
        if max_weight >= 4:
            risk_level = "high"
        elif max_weight >= 2:
            risk_level = "medium"
        else:
            risk_level = "low"
        # citations 取 RAG 检索结果的前 3 个不同文档标题，作为引用来源。
        # 向量检索按 chunk 返回结果，同一篇规程可能命中多个 chunk，因此这里要去重。
        citations = []
        for doc in retrieved_docs:
            if doc.title not in citations:
                citations.append(doc.title)
            if len(citations) >= 3:
                break

        reasoning_parts = [
            f"巡检任务: {patrol_input.task}",
            f"场景类型: {observation.scene_type}",
            f"主要风险: {', '.join(observation.hazards)}",
        ]
        if citations:
            reasoning_parts.append(f"参考规程: {', '.join(citations)}")

        return RiskAssessment(
            #风险等级
            risk_level=risk_level,
            #隐患列表
            hazards=observation.hazards,
            #处置建议
            recommended_action=ACTION_LIBRARY[risk_level],
            #推理过程
            reasoning="；".join(reasoning_parts),
            #引用来源
            citations=citations,
        )
