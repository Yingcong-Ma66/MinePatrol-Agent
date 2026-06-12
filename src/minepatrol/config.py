from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(path: Path) -> None:
        """Minimal .env fallback when python-dotenv is not installed.

        It supports simple KEY=VALUE lines, which is enough for this project demo.
        Installing python-dotenv is still recommended for full .env compatibility.
        """

        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    """项目运行配置。

    这些配置会传给 Web、Vision、RAG、Agent 等模块，避免在各个文件里写死路径和模型名。
    frozen=True 表示配置对象创建后不再随意修改，减少调试时的不确定性。
    """

    project_root: Path
    knowledge_dir: Path
    outputs_dir: Path
    provider: str = "offline"
    top_k: int = 4
    rag_backend: str = "keyword"
    vector_store_path: Path | None = None
    embedding_provider: str = "local"
    embedding_dimension: int = 384
    ollama_base_url: str = "http://localhost:11434"
    ollama_vlm_model: str = "qwen2.5vl:7b"
    ollama_text_model: str = "qwen2.5:7b"
    ollama_embedding_model: str = "nomic-embed-text"
    openai_vlm_model: str = "qwen-vl-plus"
    openai_text_model: str = "qwen-plus"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_vlm_model: str = "qwen-vl-plus"


def load_settings() -> Settings:
    """从环境变量和项目路径加载配置。

    当前默认 provider 是 offline，因此无 API Key 也可以运行。
    后续接 OpenAI 或 Ollama 时，只需要改 .env/环境变量，不需要改业务代码。
    """

    project_root = Path(__file__).resolve().parents[2]

    # 读取项目根目录下的 .env。本地真实 API Key 写在 .env 中，
    # GitHub 只上传 .env.example，避免泄露敏感配置。
    load_dotenv(project_root / ".env")

    vector_store_path = Path(os.getenv(
        "MINEPATROL_VECTOR_STORE_PATH",
        str(project_root / "data" / "vector_store" / "knowledge_vectors.json"),
    ))
    if not vector_store_path.is_absolute():
        vector_store_path = project_root / vector_store_path

    return Settings(
        project_root=project_root,
        knowledge_dir=project_root / "data" / "knowledge",
        outputs_dir=project_root / "outputs",
        provider=os.getenv("MINEPATROL_MODEL_PROVIDER", "offline").lower(),
        top_k=int(os.getenv("MINEPATROL_TOP_K", "4")),
        rag_backend=os.getenv("MINEPATROL_RAG_BACKEND", "keyword").lower(),
        vector_store_path=vector_store_path,
        embedding_provider=os.getenv("MINEPATROL_EMBEDDING_PROVIDER", "local").lower(),
        embedding_dimension=int(os.getenv("MINEPATROL_EMBEDDING_DIMENSION", "384")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_vlm_model=os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:7b"),
        ollama_text_model=os.getenv("OLLAMA_TEXT_MODEL", "qwen2.5:7b"),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        openai_vlm_model=os.getenv("OPENAI_VLM_MODEL", "qwen-vl-plus"),
        openai_text_model=os.getenv("OPENAI_TEXT_MODEL", "qwen-plus"),
        qwen_base_url=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        qwen_vlm_model=os.getenv("QWEN_VLM_MODEL", "qwen-vl-plus"),
    )
