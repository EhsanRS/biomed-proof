# Running `biomed-proof` Locally or on a Lab Server

If you need a **100% offline guarantee** — for strictly embargoed, clinical/patient-sensitive, or patent-pending manuscripts — you can run `biomed-proof` entirely on your own computer or university GPU cluster so nothing ever leaves your network.

> **Note:** Hardware setup and institutional server administration are outside the scope of this project's support, so this page is a concise starting point to share with a computational colleague or university IT.

---

## 1. Hardware Requirements

Running modern open-weight multimodal models locally requires a **powerful workstation or GPU server**:

| Setup | Recommended Hardware | Example Models |
| :--- | :--- | :--- |
| **Good (single lab workstation / Mac Studio)** | Apple Silicon Mac with **32–64 GB unified memory**, or NVIDIA GPU with **24 GB VRAM** (e.g., RTX 4090 / A5000) | `qwen3.5:9b`, `qwen3-vl:8b`, `gemma4:26b` (4-bit) |
| **Very good (shared lab / HPC GPU node)** | NVIDIA GPU with **48–80 GB VRAM** (e.g., RTX 6000 Ada, L40S, A100, H100) | `qwen3.5:27b`, `thinkingmachines/Inkling-2-Mini`, `gemma4:31b` |
| **No GPU (CPU only)** | Any standard laptop | **Quick checks only (`--backend none`)** — deterministic checks, line numbers, figure cropping, and optional PubMed/CrossRef lookup without running a local LLM |

---

## 2. Option A: Single Workstation via Ollama (Easiest)

1. Install **Ollama** from [ollama.com](https://ollama.com).
2. Pull an open-weight multimodal model (e.g. Qwen 3.5 or Gemma 4):
   ```bash
   ollama pull qwen3.5:27b
   # or for 24 GB / 32 GB machines:
   ollama pull qwen3.5:9b
   ```
3. Install and run `biomed-proof` pointing at your local Ollama server:
   ```bash
   pip install git+https://github.com/EhsanRS/biomed-proof.git
   biomed-proof audit manuscript.pdf --backend ollama --model qwen3.5:27b --out ./audit_out
   ```
   Or launch the web UI locally (`python space/app.py`), choose **Custom / local lab server**, and point the URL to `http://localhost:11434/v1`.

---

## 3. Option B: Shared Lab / Institutional Server via vLLM or Docker

For an entire research group sharing one Linux GPU server:

- See our ready-to-adapt [`docker-compose.local.yml`](../docker-compose.local.yml) in this repository.
- Official serving guides:
  - **vLLM** (high-throughput OpenAI-compatible GPU server): [docs.vllm.ai](https://docs.vllm.ai)
  - **Ollama** (single-machine local runner): [ollama.com/library](https://ollama.com/library)
  - **Hugging Face Transformers** (Python library for local weights): [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)

Once your lab server exposes an OpenAI-compatible `/v1` endpoint, any lab member can connect to it via the CLI (`--backend vllm --base-url http://<lab-server>:8000/v1`) or by running the `biomed-proof` web UI locally and selecting **Custom / local lab server**.
