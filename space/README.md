---
title: biomed-proof — Open-Source Biomedical Manuscript & Grant Auditor
emoji: 🔬
colorFrom: teal
colorTo: slate
sdk: gradio
sdk_version: 5.20.0
app_file: space/app.py
hf_oauth: true
hf_oauth_scopes:
  - inference-api
suggested_hardware: zero-a10g
license: mit
short_description: Open-source biomedical manuscript, proof & grant auditor with 2-col line numbers, figure crops & Word comments
---

# `biomed-proof` — Open-Source Biomedical Manuscript, Proof & Grant Auditor

Upload a biomedical **PDF** or **Word (`.docx`)** manuscript, journal proof, or grant proposal for a thorough, transparent pre-submission audit.

### Key Features
- **Two-Column Reading Order & Line Numbering:** Preserves existing journal proof margin line numbers (or stamps a downloadable `line_numbered.pdf`), strips outer-margin `AQ#` markers into metadata, and detects red copyeditor edits.
- **High-Resolution Figure Cropping:** Crops every figure at 250 DPI into overlapping tiles and links cross-page legends (`"See next page for legend."`) automatically.
- **Both Open-Source HF Backends Selectable (Any Model Substitutable):**
  1. **ZeroGPU (On-Space, No 3rd-Party API):** `Qwen/Qwen3.5-27B`, `google/gemma-4-31b-it`, `google/gemma-4-26b-a4b-it`, or any custom HF VLM.
  2. **HF Inference Providers (OAuth):** Sign in with Hugging Face to run `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3.5-397B-A17B`, or `zai-org/GLM-5.3` on your own HF account credits.
  3. **Instant Deterministic + PubMed/CrossRef Mode:** Zero-LLM pre-flight + metadata-only bibliographic verification.
- **Native Word Margin Comments Export (`.docx`):** Open the reviewed `.docx` directly in Microsoft Word and click through every finding as a native comment.
