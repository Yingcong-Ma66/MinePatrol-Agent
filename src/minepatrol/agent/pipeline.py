#PatrolPipeline把“场景理解、RAG检索、风险评估、报告生成”串成一次完整的智能矿区巡检分析流程。

from __future__ import annotations

from minepatrol.agent.risk import RiskAgent
from minepatrol.config import Settings
from minepatrol.rag.retriever import KnowledgeRetriever
from minepatrol.rag.vector_retriever import VectorKnowledgeRetriever, build_embedding_provider
from minepatrol.report.generator import generate_report, save_report
from minepatrol.schemas import PatrolInput, PatrolResult
from minepatrol.vision.analyzer import VisionAnalyzer

#PatrolPipeline类是该项目的核心巡检流程编排器，它负责将矿区巡检的完整业务流程串联起来。
class PatrolPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        # 1. VisionAnalyzer：分析巡检图片、识别场景类型
        # 当前默认是offline规则模拟；也可以通过配置切换到OpenAI/Ollama VLM。
        self.vision = VisionAnalyzer(provider=settings.provider, settings=settings)

        # 2. Retriever：RAG检索。
        # keyword 模式是早期轻量检索；vector 模式会构建 embedding + 本地向量索引。
        self.retriever = self._build_retriever(settings)

        # 3. RiskAgent：把场景隐患和知识库依据综合起来，判断风险等级和处置建议。
        self.risk_agent = RiskAgent()

    def _build_retriever(self, settings: Settings):
        """根据配置创建知识检索器。

        - keyword：轻量 BM25/TF-IDF 风格检索，适合最小依赖演示。
        - vector：Embedding 向量化 + 本地向量索引，更贴近完整版 RAG。
        """

        if settings.rag_backend == "vector":
            embedding_provider = build_embedding_provider(
                provider=settings.embedding_provider,
                ollama_base_url=settings.ollama_base_url,
                ollama_embedding_model=settings.ollama_embedding_model,
                dimension=settings.embedding_dimension,
            )
            return VectorKnowledgeRetriever(
                knowledge_dir=settings.knowledge_dir,
                store_path=settings.vector_store_path,
                embedding_provider=embedding_provider,
                top_k=settings.top_k,
            )
        return KnowledgeRetriever(settings.knowledge_dir, top_k=settings.top_k)

    def run(self, patrol_input: PatrolInput, save: bool = True) -> PatrolResult:
        # Step 1: 多模态/场景理解observation。
        # 输入是巡检任务、位置、备注、图片路径；输出是场景类型、检测对象和隐患候选。
        observation = self.vision.analyze(patrol_input)

        # Step 2:这里把用户任务、位置、场景类型、隐患候选和备注拼在一起，
        # 用于从矿区安全规程知识库中检索相关依据。
        query = " ".join([
            patrol_input.task,
            patrol_input.location,
            observation.scene_type,
            " ".join(observation.hazards),
            patrol_input.notes,
        ])

        # Step 3: RAG检索。
        # docs 是与当前巡检风险最相关的安全规程片段，后续会作为citations返回。
        docs = self.retriever.retrieve(query)

        # Step 4: Agent 风险评估。
        # RiskAgent 根据隐患权重和检索到的规程，输出 high/medium/low 风险等级。
        assessment = self.risk_agent.assess(patrol_input, observation, docs)

        # Step 5: 统一封装结果，方便Web页面、评测脚本和报告生成共用。
        result = PatrolResult(
            patrol_input=patrol_input,
            observation=observation,
            retrieved_docs=docs,
            assessment=assessment,
            report_markdown="",
        )

        # Step 6: 生成 Markdown 巡检报告。
        result.report_markdown = generate_report(result)
        if save:
            # Web Demo 和命令行 demo 默认会把报告保存到 outputs/。
            # 评测脚本 save=False，避免生成大量临时报告。
            result.report_path = str(save_report(result.report_markdown, self.settings.outputs_dir))
        return result
