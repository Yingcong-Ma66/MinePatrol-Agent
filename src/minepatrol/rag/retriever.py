#从矿区安全规程知识库中，根据当前巡检任务检索最相关的Top-K文档，提供给后面的风险Agent作为判断依据。
from __future__ import annotations

import math
import re
from pathlib import Path

from minepatrol.schemas import RetrievedDoc

TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
CJK_RE = re.compile(r"[\u4e00-\u9fff]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """把中英文文本切成可检索 token。

    当前项目没有引入重型分词器，为了让中文规程也能命中，
    这里同时加入中文连续片段和中文二元片段。
    例如“道路积水”会生成“道路”“路积”“积水”等片段。
    """

    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    for segment in CJK_RE.findall(text):
        tokens.extend(segment)
        tokens.extend(segment[i : i + 2] for i in range(max(len(segment) - 1, 0)))
    return tokens


class KnowledgeRetriever:
    """Lightweight BM25-style retriever over Markdown files.

    It is intentionally dependency-light so the project can run immediately. Qdrant/Chroma can
    replace this module without touching the agent contract.
    """

    def __init__(self, knowledge_dir: Path, top_k: int = 4) -> None:
        self.knowledge_dir = knowledge_dir
        self.top_k = top_k

        # RAG 的第一步：加载读取知识库文档。
        # 当前知识库是 data/knowledge/ 下的 Markdown 文件。
        self.docs = self._load_docs()

        # 将每篇文档切成token，用于后续相关性打分。
        self.doc_tokens = [tokenize(d.content + " " + d.title) for d in self.docs]

        # 计算IDF：越少见的词，区分度越高。计算每个词的重要性
        self.idf = self._compute_idf(self.doc_tokens)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """根据query检索最相关的知识库文档。

        这是本项目RAG的核心入口：
        - 输入：巡检任务 + 场景类型 + 隐患候选
        - 输出：Top-K 相关规程文档，作为风险判断和报告引用依据
        """

        query_tokens = tokenize(query)
        scored: list[RetrievedDoc] = []
        for doc, tokens in zip(self.docs, self.doc_tokens):
            score = self._score(query_tokens, tokens)
            if score > 0:
                scored.append(RetrievedDoc(title=doc.title, source=doc.source, content=doc.content, score=score))
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[: top_k or self.top_k]

    def _load_docs(self) -> list[RetrievedDoc]:
        """读取 data/knowledge/ 下所有 Markdown 规程文档。"""

        docs: list[RetrievedDoc] = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            title = self._extract_title(content, path.stem)
            docs.append(RetrievedDoc(title=title, source=str(path), content=content, score=0.0))
        return docs

    @staticmethod
    def _extract_title(content: str, fallback: str) -> str:
        """从 Markdown 一级标题中提取文档标题。"""

        for line in content.splitlines():
            line = line.lstrip("\ufeff")
            if line.startswith("# "):
                return line[2:].strip()
        return fallback

    @staticmethod
    def _compute_idf(tokenized_docs: list[list[str]]) -> dict[str, float]:
        """计算每个 token 的 IDF 权重。

        IDF 越高，说明这个词在知识库中越少见，匹配时越能说明相关性。
        """

        doc_count = max(len(tokenized_docs), 1)
        df: dict[str, int] = {}
        for tokens in tokenized_docs:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        return {token: math.log((doc_count + 1) / (freq + 0.5)) + 1 for token, freq in df.items()}

    def _score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        """计算 query 与单篇文档的轻量 BM25/TF-IDF 风格相关性分数。"""

        if not query_tokens or not doc_tokens:
            return 0.0
        tf: dict[str, int] = {}
        for token in doc_tokens:
            tf[token] = tf.get(token, 0) + 1
        score = 0.0
        for token in query_tokens:
            score += (tf.get(token, 0) / (len(doc_tokens) ** 0.5)) * self.idf.get(token, 0.0)
        return score
