# Changelog

All notable changes to MinePatrol-Agent are documented in this file.

## [v0.5.1] - 2026-06-12

### Added

- Added Streamlit provider selector for `offline`, `qwen`, `ollama`, and `openai`.
- Added visual understanding panel with scene summary, scene type, detected objects, hazards, and image/model evidence.
- Added RAG retrieval evidence table with document title, score, and source.
- Added default sample image display for quick Web Demo testing.

### Changed

- Moved full structured JSON output into an expandable panel to keep the Web Demo easier to read.

### Verified

- `python -m py_compile app.py`
- Web Demo can select Qwen provider and display VLM evidence + RAG retrieval sources.

## [v0.5.0] - 2026-06-12

### Added

- Added Qwen-VL provider for Alibaba Cloud Model Studio / DashScope OpenAI-compatible API.
- Added Qwen configuration: `QWEN_BASE_URL` and `QWEN_VLM_MODEL`.
- Added `scripts/run_qwen_vlm_demo.py` for real image VLM testing.
- Added `.env.example` Qwen-first configuration for domestic model deployment.

### Changed

- Updated model defaults away from GPT models and toward Qwen-compatible model names.
- Updated `VisionAnalyzer` to support `MINEPATROL_MODEL_PROVIDER=qwen`.
- Updated README to document Qwen-VL API usage and the real-image demo workflow.

### Verified

- `python scripts\run_qwen_vlm_demo.py`
- Real image -> Qwen-VL scene understanding -> Vector RAG -> RiskAgent -> report generation.
- Example Qwen-VL output identified rockfall blocking a mining haul road and generated evidence-based hazards.

## [v0.4.0] - 2026-06-12

### Added

- Added explicit `VisionProvider` protocol for OpenAI/Ollama/future VLM adapters.
- Added unified `parse_vision_output()` entry for VLM output parsing.
- Added robust JSON extraction for plain JSON, Markdown JSON code blocks, and JSON with surrounding text.
- Added VLM output normalization for `scene_summary`, `scene_type`, `detected_objects`, `hazards`, and `evidence`.
- Added alias mapping from English/lightweight VLM outputs such as `water puddle`, `truck`, `rock`, `belt`, and `smoke` to project-standard Chinese hazard labels.
- Added plain-text fallback parsing for lightweight VLM descriptions.

### Changed

- Updated OpenAI and Ollama vision providers to return normalized VLM output through the same parsing path.
- Updated `VisionAnalyzer` to depend on the `VisionProvider` protocol instead of a generic object.

### Verified

- Simulated VLM output parsing for Markdown JSON, non-standard JSON fields, and plain-text image descriptions.
- `python -m compileall src\minepatrol\vision`
- `python scripts\run_demo.py`
- 30-case evaluation: `risk_level_accuracy=1.0`, `hazard_hit_rate=1.0`, `citation_rate=1.0`.

## [v0.3.1] - 2026-06-11

### Added

- Documented Ollama `nomic-embed-text` verification in README and GitHub Release notes.
- Added quick test commands and 30-case evaluation results to the latest Release.

## [v0.3.0] - 2026-06-11

### Added

- Added vector RAG backend with Markdown chunking, embedding generation, local vector index persistence, and cosine similarity Top-K retrieval.
- Added configurable embedding providers: local lightweight embedding and Ollama embedding API.
- Added RAG backend configuration: `MINEPATROL_RAG_BACKEND=keyword|vector`.
- Added vector store configuration through `MINEPATROL_VECTOR_STORE_PATH`.
- Documented vector RAG usage in README.
- Verified real local Embedding with Ollama `nomic-embed-text`.

### Changed

- Updated `PatrolPipeline` to choose retriever backend from settings.
- Deduplicated retrieved citations when multiple chunks from the same document are returned.

### Verified

- `python scripts\run_demo.py`
- `MINEPATROL_RAG_BACKEND=vector` with local embedding demo run.
- `MINEPATROL_RAG_BACKEND=vector` with Ollama `nomic-embed-text` demo run.
- 30-case evaluation in Ollama Embedding vector mode: `risk_level_accuracy=1.0`, `hazard_hit_rate=1.0`, `citation_rate=1.0`.

## [v0.2.1] - 2026-06-11

### Added

- Added README screenshots for the Streamlit demo, structured risk result, patrol report, and evaluation result.
- Added CHANGELOG and README version history.
- Improved GitHub project presentation with visual evidence of the running workflow.

## [v0.2.0] - 2026-06-11

### Added

- Added Ollama local VLM provider support.
- Verified lightweight `moondream` image description integration.
- Added non-JSON text parsing in the provider layer and converted model descriptions into `VisionObservation`.
- Kept automatic fallback to offline analysis when real model calls fail.

### Changed

- Updated model configuration loading and environment variable handling.
- Documented local VLM setup in README.

## [v0.1.0] - 2026-06-10

### Added

- Built the offline MinePatrol RAG-Agent MVP.
- Implemented the main patrol pipeline: scene understanding -> knowledge retrieval -> risk assessment -> report generation.
- Added Streamlit Web Demo.
- Added offline rule-based vision analyzer for stable no-API demonstrations.
- Added mining safety knowledge base and lightweight retrieval.
- Added interpretable risk assessment with hazards, risk level, recommended action, reasoning, and citations.
- Added evaluation script and 30 patrol evaluation cases.
- Added project documentation, demo script, screenshot guide, and GitHub checklist.
