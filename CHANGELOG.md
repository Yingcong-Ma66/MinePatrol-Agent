# Changelog

All notable changes to MinePatrol-Agent are documented in this file.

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
