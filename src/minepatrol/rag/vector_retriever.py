from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import requests

from minepatrol.schemas import RetrievedDoc

# 识别英文、数字、中文连续片段。
TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)

# 专门识别中文片段，用于补充中文二元片段。
CJK_RE = re.compile(r"[\u4e00-\u9fff]+", re.UNICODE)


def tokenize_for_embedding(text: str) -> list[str]:
    """把文本切成 token，给本地 lightweight embedding 使用。

    中文没有天然空格，所以这里会把连续中文片段拆成二元片段。
    例如“道路积水”会补充“道路”“路积”“积水”，提升本地检索匹配能力。
    如果配置为 Ollama embedding，则真实向量由 Ollama 模型生成。
    """

    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    for segment in CJK_RE.findall(text):
        tokens.extend(segment[i : i + 2] for i in range(max(len(segment) - 1, 0)))
    return tokens


def normalize(vector: list[float]) -> list[float]:
    """向量归一化，让相似度比较更关注方向而不是文本长短。"""

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """计算余弦相似度，分数越高表示两个文本向量越接近。"""

    return sum(a * b for a, b in zip(left, right))


class EmbeddingProvider(Protocol):
    """Embedding provider 接口，方便在 local/Ollama/其他模型之间切换。"""

    name: str
    model: str

    def embed(self, text: str) -> list[float]:
        ...


class LocalHashEmbeddingProvider:
    """无模型依赖的本地 embedding provider。

    它把 token 哈希到固定维度向量中，适合离线演示和 CI 验证。
    面试时要说明：这是轻量本地实现，真实语义检索可切换到 Ollama/BGE 等 embedding 模型。
    """

    name = "local"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model = f"hashing-{dimension}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize_for_embedding(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return normalize(vector)


class OllamaEmbeddingProvider:
    """调用 Ollama embedding API 的 provider。

    推荐模型：nomic-embed-text 或 mxbai-embed-large。
    需要先执行：ollama pull nomic-embed-text
    """

    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed(self, text: str) -> list[float]:
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": text},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if embeddings:
            return normalize([float(v) for v in embeddings[0]])

        # 兼容旧版 Ollama /api/embeddings 返回格式。
        embedding = payload.get("embedding")
        if embedding:
            return normalize([float(v) for v in embedding])
        raise ValueError(f"Ollama embedding response has no embedding field: {payload}")


@dataclass
class VectorChunk:
    """向量库里的记录：规程标题、来源、内容和该文本对应的向量。"""

    title: str
    source: str
    content: str
    vector: list[float]


class VectorKnowledgeRetriever:
    """基于 embedding + 本地向量索引的 RAG 检索器。

    运行时会把 Markdown 知识库切分为 chunk，生成 embedding 并持久化到 JSON。
    这相当于一个轻量本地向量数据库，后续可替换为 Chroma/Qdrant/Milvus。
    """

    def __init__(
        self,
        knowledge_dir: Path,
        store_path: Path,
        embedding_provider: EmbeddingProvider,
        top_k: int = 4,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.store_path = store_path
        self.embedding_provider = embedding_provider
        self.top_k = top_k
        self.chunks = self._load_or_build_store()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """向量 RAG 的核心入口：query 向量化后召回 Top-K 规程 chunk。"""

        query_vector = self.embedding_provider.embed(query)
        scored: list[RetrievedDoc] = []
        for chunk in self.chunks:
            score = cosine_similarity(query_vector, chunk.vector)
            scored.append(
                RetrievedDoc(
                    title=chunk.title,
                    source=chunk.source,
                    content=chunk.content,
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: top_k or self.top_k]

    def _load_or_build_store(self) -> list[VectorChunk]:
        """加载已有向量索引；知识库或 embedding 模型变化时自动重建。"""

        fingerprint = self._knowledge_fingerprint()
        if self.store_path.exists():
            payload = json.loads(self.store_path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") == fingerprint and payload.get("provider") == self.embedding_provider.name:
                if payload.get("model") == self.embedding_provider.model:
                    return [VectorChunk(**item) for item in payload["chunks"]]

        chunks = self._build_chunks()
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": fingerprint,
            "provider": self.embedding_provider.name,
            "model": self.embedding_provider.model,
            "chunks": [asdict(chunk) for chunk in chunks],
        }
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return chunks

    def _build_chunks(self) -> list[VectorChunk]:
        """从 Markdown 知识库构建向量索引。"""

        chunks: list[VectorChunk] = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            title = self._extract_title(content, path.stem)
            for index, chunk_text in enumerate(self._split_markdown(content), start=1):
                source = f"{path}#chunk-{index}"
                vector = self.embedding_provider.embed(f"{title}\n{chunk_text}")
                chunks.append(VectorChunk(title=title, source=source, content=chunk_text, vector=vector))
        return chunks

    def _knowledge_fingerprint(self) -> str:
        """根据知识库文件名、大小和修改时间生成指纹。"""

        digest = hashlib.sha256()
        for path in sorted(self.knowledge_dir.glob("*.md")):
            stat = path.stat()
            digest.update(str(path.name).encode("utf-8"))
            digest.update(str(stat.st_size).encode("utf-8"))
            digest.update(str(int(stat.st_mtime)).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _extract_title(content: str, fallback: str) -> str:
        for line in content.splitlines():
            line = line.lstrip("\ufeff")
            if line.startswith("# "):
                return line[2:].strip()
        return fallback

    @staticmethod
    def _split_markdown(content: str, max_chars: int = 800) -> list[str]:
        """把一篇 Markdown 文档拆成多个 chunk，提高检索粒度。"""

        sections: list[str] = []
        current: list[str] = []
        for line in content.splitlines():
            if line.startswith("## ") and current:
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current).strip())

        chunks: list[str] = []
        for section in sections:
            if len(section) <= max_chars:
                chunks.append(section)
                continue
            for start in range(0, len(section), max_chars):
                chunks.append(section[start : start + max_chars])
        return [chunk for chunk in chunks if chunk]


def build_embedding_provider(
    provider: str,
    ollama_base_url: str,
    ollama_embedding_model: str,
    dimension: int,
) -> EmbeddingProvider:
    if provider == "ollama":
        return OllamaEmbeddingProvider(ollama_base_url, ollama_embedding_model)
    return LocalHashEmbeddingProvider(dimension=dimension)
