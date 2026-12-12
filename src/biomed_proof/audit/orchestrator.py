"""Pluggable, model-agnostic multi-pass VLM audit orchestrator.

Any open-source or API model can be substituted via `ModelConfig`:
  - `hf-inference` : Hugging Face Inference Providers (`https://router.huggingface.co/v1`),
                     e.g. `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3.5-397B-A17B`, `zai-org/GLM-5.3`
  - `zerogpu`      : In-process Hugging Face `transformers` multimodal inference (for ZeroGPU Spaces),
                     e.g. `Qwen/Qwen3.5-27B`, `google/gemma-4-31b-it`, `google/gemma-4-26b-a4b-it`
  - `ollama`       : Local Ollama server (`http://localhost:11434/v1`)
  - `vllm`         : Local/institutional vLLM or SGLang OpenAI-compatible server
  - `openai-compat`: Any OpenAI-compatible API endpoint
  - `none`         : Deterministic + optional PubMed/CrossRef mode (no LLM calls)
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from biomed_proof.audit.prompts import (
    SYSTEM_AUDITOR,
    build_citation_semantic_prompt,
    build_cross_section_prompt,
    build_figure_audit_prompt,
    build_section_audit_prompt,
)
from biomed_proof.checks.citations_api import verify_references_online
from biomed_proof.checks.deterministic import run_deterministic_findings
from biomed_proof.checks.verifier import verify_and_deduplicate_findings
from biomed_proof.models import (
    AuditReport,
    CitationVerification,
    DocumentBundle,
    Finding,
    FindingCategory,
    ModelConfig,
    Severity,
    VerificationStatus,
)

# Default presets users can pick or freely override with any model ID
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "zerogpu:qwen3-vl-8b": {
        "backend": "zerogpu",
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "supports_vision": True,
        "notes": "Recommended default for 48GB ZeroGPU (large): non-thinking native BF16 (~16GB VRAM), top dense figure/chart VLM.",
    },
    "zerogpu:qwen3.5-9b": {
        "backend": "zerogpu",
        "model_id": "Qwen/Qwen3.5-9B",
        "supports_vision": True,
        "notes": "Native BF16 (~18GB VRAM) early-fusion VLM with 262K context on 48GB ZeroGPU.",
    },
    "zerogpu:inkling-2-mini": {
        "backend": "zerogpu",
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "supports_vision": True,
        "notes": "26.4B total / 3.4B active MoE with 1M context & native vision — fast looped transformer on 48GB ZeroGPU.",
    },
    "zerogpu:gemma-4-26b-a4b": {
        "backend": "zerogpu",
        "model_id": "google/gemma-4-26b-a4b-it",
        "supports_vision": True,
        "notes": "26B / 4B active MoE natively multimodal model (auto 4-bit NF4 on 48GB ZeroGPU).",
    },
    "zerogpu:qwen3.5-27b": {
        "backend": "zerogpu",
        "model_id": "Qwen/Qwen3.5-27B",
        "supports_vision": True,
        "notes": "Larger 27B natively multimodal model (auto 4-bit NF4 on 48GB ZeroGPU).",
    },
    "zerogpu:internvl3.5-8b": {
        "backend": "zerogpu",
        "model_id": "OpenGVLab/InternVL3_5-8B",
        "supports_vision": True,
        "notes": "Apache 2.0 VLM with Visual Resolution Router & Cascade RL for dense charts/figures.",
    },
    "zerogpu:gemma-4-31b": {
        "backend": "zerogpu",
        "model_id": "google/gemma-4-31b-it",
        "supports_vision": True,
        "notes": "31B dense natively multimodal model (auto 4-bit NF4 on 48GB ZeroGPU).",
    },
    "hf:inkling-2-small": {
        "backend": "hf-inference",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "provider": "nebius",
        "supports_vision": True,
        "notes": "594B-A17B native multimodal MoE pinned to Nebius (EU, zero data retention).",
    },
    "hf:glm-5.3-flash": {
        "backend": "hf-inference",
        "model_id": "zai-org/GLM-5.3-Flash",
        "provider": "nebius",
        "supports_vision": True,
        "notes": "320B-A18B natively multimodal MoE pinned to Nebius (EU, zero data retention).",
    },
    "hf:qwen3.5-397b": {
        "backend": "hf-inference",
        "model_id": "Qwen/Qwen3.5-397B-A17B",
        "supports_vision": True,
        "notes": "Frontier open-weight natively multimodal MoE via Hugging Face Inference Providers.",
    },
    "hf:qwen3-vl-235b": {
        "backend": "hf-inference",
        "model_id": "Qwen/Qwen3-VL-235B-A22B-Instruct",
        "supports_vision": True,
        "notes": "Top open VLM for dense scientific figures, multi-panel charts, and tiny gene labels.",
    },
    "hf:internvl3.5-241b": {
        "backend": "hf-inference",
        "model_id": "OpenGVLab/InternVL3_5-241B-A28B",
        "supports_vision": True,
        "notes": "Apache 2.0 frontier chart/document VLM with Visual Resolution Router.",
    },
    "hf:glm-5.3": {
        "backend": "hf-inference",
        "model_id": "zai-org/GLM-5.3",
        "vision_model_id": "Qwen/Qwen3-VL-235B-A22B-Instruct",
        "supports_vision": False,
        "notes": "753B-A40B flagship text MoE paired with Qwen3-VL-235B for figure vision passes.",
    },
    "ollama:qwen3.5-27b": {
        "backend": "ollama",
        "model_id": "qwen3.5:27b",
        "base_url": "http://localhost:11434/v1",
        "supports_vision": True,
        "notes": "100% local privacy via Ollama.",
    },
    "ollama:gemma4-26b": {
        "backend": "ollama",
        "model_id": "gemma4:26b",
        "base_url": "http://localhost:11434/v1",
        "supports_vision": True,
        "notes": "100% local privacy via Ollama.",
    },
}


def _encode_image_data_url(image_path: str | Path) -> str:
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON from an LLM response (stripping <think> blocks and code fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    # Extract fenced json block if present
    m_fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.S | re.I)
    if m_fence:
        cleaned = m_fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"findings": []}
    except json.JSONDecodeError:
        # Salvage any complete finding objects if a model hit max_tokens mid-JSON array
        salvaged: list[dict[str, Any]] = []
        for m_obj in re.finditer(r"\{[^{}]*\"issue\"\s*:[^{}]*\}", cleaned, flags=re.S):
            try:
                obj = json.loads(m_obj.group(0))
                if isinstance(obj, dict) and obj.get("issue"):
                    salvaged.append(obj)
            except json.JSONDecodeError:
                continue
        return {"findings": salvaged}


def _parse_findings_from_json(payload: dict[str, Any], source_pass: str) -> list[Finding]:
    raw_list = payload.get("findings")
    if not isinstance(raw_list, list):
        return []

    cat_lookup = {c.value.lower(): c for c in FindingCategory}
    sev_lookup = {s.value.lower(): s for s in Severity}
    out: list[Finding] = []
    for item in raw_list:
        if not isinstance(item, dict) or not item.get("issue"):
            continue
        raw_cat = str(item.get("category", "Small text fixes")).strip().lower()
        cat = cat_lookup.get(raw_cat)
        if cat is None:
            if "inaccur" in raw_cat or "fact" in raw_cat:
                cat = FindingCategory.INACCURATE
            elif "fig" in raw_cat:
                cat = FindingCategory.FIGURES
            elif "err" in raw_cat:
                cat = FindingCategory.LIKELY_ERRORS
            elif "ref" in raw_cat or "cit" in raw_cat:
                cat = FindingCategory.REFERENCES
            elif "consist" in raw_cat:
                cat = FindingCategory.CONSISTENCY
            elif "quer" in raw_cat or "aq" in raw_cat:
                cat = FindingCategory.AUTHOR_QUERIES
            else:
                cat = FindingCategory.SMALL_TEXT_FIXES

        raw_sev = str(item.get("severity", "medium")).strip().lower()
        sev = sev_lookup.get(raw_sev, Severity.MEDIUM)

        def _to_int(v: Any) -> int | None:
            if v is None:
                return None
            if isinstance(v, int):
                return v
            m = re.search(r"\d+", str(v))
            return int(m.group(0)) if m else None

        out.append(
            Finding(
                category=cat,
                severity=sev,
                line_start=_to_int(item.get("line_start")),
                line_end=_to_int(item.get("line_end")),
                figure_ref=str(item["figure_ref"]) if item.get("figure_ref") else None,
                exact_quote=str(item.get("exact_quote") or ""),
                issue=str(item["issue"]).strip(),
                suggested_fix=str(item.get("suggested_fix") or "").strip(),
                verification_status=VerificationStatus.UNVERIFIED,
                source_pass=source_pass,
            )
        )
    return out


class OpenAICompatRunner:
    """Calls any OpenAI-compatible endpoint (HF Inference Providers, Ollama, vLLM, OpenRouter, etc.)."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        if config.backend == "hf-inference":
            base_url = config.base_url or "https://router.huggingface.co/v1"
            api_key = config.api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN") or ""
        elif config.backend == "ollama":
            base_url = config.base_url or "http://localhost:11434/v1"
            api_key = config.api_key or "ollama"
        else:
            base_url = config.base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:8000/v1"
            api_key = config.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"

        if not api_key and config.backend == "hf-inference":
            raise RuntimeError(
                "Hugging Face Inference Providers require an HF token. "
                "Set HF_TOKEN, pass --api-key, or sign in via the Hugging Face Space OAuth button."
            )
        extra_headers: dict[str, str] = {}
        if config.backend == "hf-inference":
            bill_to = (config.bill_to or os.environ.get("HF_BILL_TO") or "").strip()
            if bill_to:
                extra_headers["X-HF-Bill-To"] = bill_to
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
            default_headers=extra_headers or None,
        )

    def _effective_model(self, use_vision: bool) -> str:
        base_model = (
            self.config.vision_model_id
            if (use_vision and self.config.vision_model_id)
            else self.config.model_id
        )
        if self.config.backend == "hf-inference" and self.config.provider and ":" not in base_model:
            suffix = self.config.provider if self.config.provider.startswith(":") else f":{self.config.provider}"
            return f"{base_model}{suffix}"
        return base_model

    def generate(self, prompt: str, image_paths: list[str] | None = None) -> str:
        use_images = bool(image_paths) and (self.config.supports_vision or bool(self.config.vision_model_id))
        model_name = self._effective_model(use_vision=use_images)

        if use_images and image_paths:
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img_p in image_paths[:4]:
                if Path(img_p).exists():
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": _encode_image_data_url(img_p)},
                        }
                    )
            user_msg: dict[str, Any] = {"role": "user", "content": content}
        else:
            user_msg = {"role": "user", "content": prompt}

        req_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_AUDITOR},
                user_msg,
            ],
            "temperature": self.config.temperature,
            "max_tokens": max(self.config.max_tokens, 8192),
        }

        # Reasoning models (e.g. Inkling-2 defaults to effort=0.9) can burn 4096+ tokens in
        # reasoning_content and return empty content unless reasoning effort is bounded and max_tokens is generous.
        low_name = model_name.lower()
        is_reasoning_model = any(k in low_name for k in ("inkling", "glm-5", "qwen3.5", "thinking", "deepseek-r1"))
        if is_reasoning_model:
            req_kwargs["reasoning_effort"] = "low"

        try:
            resp = self.client.chat.completions.create(**req_kwargs)
        except Exception as err:
            # Some OpenAI-compatible providers reject `reasoning_effort`; retry cleanly without it
            if "reasoning_effort" in req_kwargs and ("reasoning_effort" in str(err).lower() or "400" in str(err) or "422" in str(err)):
                req_kwargs.pop("reasoning_effort", None)
                resp = self.client.chat.completions.create(**req_kwargs)
            else:
                raise

        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        # If reasoning tokens still exhausted max_tokens before emitting JSON, retry once with 24K budget
        if not text and getattr(choice, "finish_reason", None) == "length" and req_kwargs["max_tokens"] < 24576:
            req_kwargs["max_tokens"] = 24576
            try:
                resp = self.client.chat.completions.create(**req_kwargs)
                text = (resp.choices[0].message.content or "").strip()
            except Exception:
                pass
        return text


class ZeroGPUTransformersRunner:
    """In-process Hugging Face `transformers` multimodal runner designed for ZeroGPU Spaces.

    Lazy-loads any Hugging Face VLM (e.g., `Qwen/Qwen3.5-27B`, `google/gemma-4-31b-it`)
    so model choice can be substituted dynamically without code changes.
    """

    _cache: dict[str, tuple[Any, Any]] = {}

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def _load(self) -> tuple[Any, Any]:
        model_id = self.config.model_id
        if model_id in self._cache:
            return self._cache[model_id]
        import torch
        import transformers
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        # Auto-select 4-bit NF4 quantization only when native BF16 weights would exceed ~65% of VRAM
        # (so e.g. Qwen3.5-9B / InternVL3.5-8B run at full BF16 speed on 48GB ZeroGPU, while 26B-31B fit cleanly in NF4).
        use_4bit = False
        if torch.cuda.is_available():
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                m_params = re.search(r"(\d+(?:\.\d+)?)b\b", model_id, re.I)
                if m_params:
                    est_bf16_gb = float(m_params.group(1)) * 2.1
                elif "inkling-2-mini" in model_id.lower():
                    est_bf16_gb = 55.0  # 26.4B total params
                else:
                    est_bf16_gb = 40.0
                if est_bf16_gb > (vram_gb * 0.65):
                    use_4bit = True
            except Exception:
                use_4bit = True

        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except Exception:
                load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16

        # Support both AutoModelForMultimodalLM (Inkling 2, newer transformers 5.x) and AutoModelForImageTextToText
        model_cls_candidates = []
        if "inkling" in model_id.lower() and hasattr(transformers, "AutoModelForMultimodalLM"):
            model_cls_candidates.append(transformers.AutoModelForMultimodalLM)
        if hasattr(transformers, "AutoModelForImageTextToText"):
            model_cls_candidates.append(transformers.AutoModelForImageTextToText)
        if hasattr(transformers, "AutoModelForMultimodalLM") and transformers.AutoModelForMultimodalLM not in model_cls_candidates:
            model_cls_candidates.append(transformers.AutoModelForMultimodalLM)

        last_err: Exception | None = None
        model = None
        for cls in model_cls_candidates:
            try:
                model = cls.from_pretrained(model_id, **load_kwargs)
                break
            except Exception as err:
                last_err = err
        if model is None:
            raise last_err or RuntimeError(f"Unable to load multimodal model {model_id}")

        self._cache[model_id] = (processor, model)
        return processor, model

    def generate(self, prompt: str, image_paths: list[str] | None = None) -> str:
        from PIL import Image
        import torch

        processor, model = self._load()
        images: list[Any] = []
        for p in (image_paths or [])[:4]:
            if Path(p).exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((1280, 1280))
                images.append(im)

        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": SYSTEM_AUDITOR},
            {"role": "user", "content": content if images else prompt},
        ]
        try:
            rendered = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        # Force Qwen3/Qwen3.5 models to skip <think> tokens and emit JSON immediately on ZeroGPU
        prefixed_brace = False
        if "qwen3" in self.config.model_id.lower():
            if "</think>" not in rendered[-40:]:
                rendered += "<think>\n\n</think>\n{"
            else:
                rendered += "{"
            prefixed_brace = True

        inputs = processor(
            text=[rendered],
            images=images if images else None,
            return_tensors="pt",
            padding=True,
        ).to(model.device)

        do_sample = self.config.temperature > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": min(self.config.max_tokens, 650),
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.config.temperature

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return ("{" + decoded) if prefixed_brace else decoded


def _chunk_section_lines(
    bundle: DocumentBundle,
    max_lines_per_chunk: int = 160,
    merge_small_sections: bool = False,
) -> list[tuple[str, str]]:
    """Group non-reference lines by section and split oversized sections with small overlap."""
    grouped: list[tuple[str, list[str]]] = []
    for ln in bundle.lines:
        # Skip bibliography (audited in Pass 4) and pre-article Author Queries cover sheets
        # (extracted deterministically; feeding them into Pass 1 wastes tokens parroting AQs!)
        if ln.section in {"References", "Author Queries"} or ln.line_no <= 0:
            continue
        formatted_tags = [ln.line_id, f"P{ln.page}"]
        if ln.inline_aq_markers:
            formatted_tags.append(",".join(ln.inline_aq_markers))
        if ln.has_copyedit_red:
            formatted_tags.append("RED_COPYEDIT")
        formatted = f"[{'|'.join(formatted_tags)}] {ln.text}"
        if grouped and grouped[-1][0] == ln.section:
            grouped[-1][1].append(formatted)
        else:
            grouped.append((ln.section, [formatted]))

    raw_chunks: list[tuple[str, list[str]]] = []
    for sec_name, sec_lines in grouped:
        if len(sec_lines) <= max_lines_per_chunk:
            raw_chunks.append((sec_name, sec_lines))
        else:
            step = max_lines_per_chunk - 12
            part = 1
            for start in range(0, len(sec_lines), step):
                sub = sec_lines[start : start + max_lines_per_chunk]
                raw_chunks.append((f"{sec_name} (part {part})", sub))
                part += 1

    if merge_small_sections:
        merged: list[tuple[str, list[str]]] = []
        for label, lines_list in raw_chunks:
            if merged and (len(merged[-1][1]) + len(lines_list)) <= max_lines_per_chunk:
                prev_label, prev_lines = merged[-1]
                new_label = prev_label if label in prev_label else f"{prev_label} + {label}"
                merged[-1] = (new_label, prev_lines + lines_list)
            else:
                merged.append((label, list(lines_list)))
        return [(lbl, "\n".join(ls)) for lbl, ls in merged]

    return [(lbl, "\n".join(ls)) for lbl, ls in raw_chunks]


def run_llm_passes(
    bundle: DocumentBundle,
    model_config: ModelConfig,
    citation_verifications: list[CitationVerification],
    runner: Any,
    progress_cb: Callable[[str], None] | None = None,
    max_seconds: float | None = None,
) -> list[Finding]:
    """Run Passes 1-4 (text sections, figure tiles, cross-section, citation semantics) on the LLM/VLM."""
    def _log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    t_start = time.monotonic()

    # Pre-warm ZeroGPU model weights BEFORE splitting the per-phase inference time budget
    # so model loading never eats the text_budget and starves Results, Methods, and Figures!
    if hasattr(runner, "_load"):
        runner._load()

    t_infer = time.monotonic()
    hard_deadline = (t_start + max_seconds) if max_seconds is not None else None
    remaining_for_infer = max(12.0, (hard_deadline - t_infer)) if hard_deadline is not None else None

    def _out_of_budget() -> bool:
        return hard_deadline is not None and time.monotonic() >= hard_deadline

    findings: list[Finding] = []
    is_zerogpu = model_config.backend == "zerogpu"
    # Merge small sections into ~520-line batches on ZeroGPU so 20+ page papers take ~4 text passes instead of 12
    chunks = _chunk_section_lines(
        bundle,
        max_lines_per_chunk=520 if is_zerogpu else 160,
        merge_small_sections=is_zerogpu,
    )

    # Reserve post-load GPU inference time across phases so Pass 1 never starves Figures or Cross-section checks
    has_figs = bool(bundle.figures)
    text_deadline = (t_infer + remaining_for_infer * (0.48 if has_figs else 0.72)) if remaining_for_infer is not None else None
    fig_deadline = (t_infer + remaining_for_infer * 0.84) if remaining_for_infer is not None else None

    for idx, (sec_name, chunk_txt) in enumerate(chunks, start=1):
        if _out_of_budget() or (text_deadline is not None and idx > 1 and time.monotonic() >= text_deadline):
            break
        _log(f"Pass 1/5: Auditing text section {idx}/{len(chunks)} ({sec_name})...")
        prompt = build_section_audit_prompt(sec_name, chunk_txt, bundle)
        raw = runner.generate(prompt)
        findings.extend(_parse_findings_from_json(_extract_json_payload(raw), f"section:{sec_name}"))

    for f_i, fig in enumerate(bundle.figures, start=1):
        if _out_of_budget() or (fig_deadline is not None and f_i > 1 and time.monotonic() >= fig_deadline):
            break
        _log(f"Pass 2/5: Inspecting {fig.label} ({len(fig.tiles)} high-res tile(s), {f_i}/{len(bundle.figures)})...")
        tile_paths = [t.image_path for t in fig.tiles]
        if not is_zerogpu and len(tile_paths) >= 4:
            # Split 4-quadrant figures into 2 focused 2-tile calls (top half & bottom half)
            # so API providers don't downscale tiny 5pt gene symbols and legend keys!
            sub_batches = [
                ("top half (upper-left & upper-right panels)", tile_paths[:2]),
                ("bottom half (lower-left & lower-right panels)", tile_paths[2:4]),
            ]
            for region_desc, batch_paths in sub_batches:
                prompt = build_figure_audit_prompt(fig, bundle, tile_region_note=region_desc)
                raw = runner.generate(prompt, image_paths=batch_paths)
                findings.extend(_parse_findings_from_json(_extract_json_payload(raw), f"figure:{fig.label}:{region_desc[:6]}"))
        elif is_zerogpu and len(tile_paths) >= 4:
            # On ZeroGPU, stitch top-pair and bottom-pair into 2 half-figure images so 100% of every figure is seen!
            try:
                from PIL import Image

                def _stitch_h(p_left: str, p_right: str, out_path: Path) -> str:
                    with Image.open(p_left) as a, Image.open(p_right) as b:
                        h = max(a.height, b.height)
                        canvas = Image.new("RGB", (a.width + b.width, h), (255, 255, 255))
                        canvas.paste(a, (0, 0))
                        canvas.paste(b, (a.width, 0))
                        canvas.save(out_path)
                    return str(out_path)

                base_dir = Path(tile_paths[0]).parent
                top_strip = _stitch_h(tile_paths[0], tile_paths[1], base_dir / f"{fig.figure_id}_top_strip.png")
                bot_strip = _stitch_h(tile_paths[2], tile_paths[3], base_dir / f"{fig.figure_id}_bot_strip.png")
                prompt = build_figure_audit_prompt(fig, bundle, tile_region_note="full figure (top & bottom halves)")
                raw = runner.generate(prompt, image_paths=[top_strip, bot_strip])
            except Exception:
                prompt = build_figure_audit_prompt(fig, bundle)
                raw = runner.generate(prompt, image_paths=tile_paths[:2])
            findings.extend(_parse_findings_from_json(_extract_json_payload(raw), f"figure:{fig.label}"))
        else:
            prompt = build_figure_audit_prompt(fig, bundle)
            raw = runner.generate(prompt, image_paths=tile_paths)
            findings.extend(_parse_findings_from_json(_extract_json_payload(raw), f"figure:{fig.label}"))

    if not _out_of_budget():
        _log("Pass 3/5: Cross-checking Abstract, Results, Methods, Tables, and biological claims...")
        raw_cross = runner.generate(build_cross_section_prompt(bundle))
        findings.extend(_parse_findings_from_json(_extract_json_payload(raw_cross), "cross_section"))

    if bundle.references and not _out_of_budget():
        _log("Pass 4/5: Checking in-text citations against reference titles and metadata...")
        raw_cit = runner.generate(build_citation_semantic_prompt(bundle, citation_verifications))
        findings.extend(_parse_findings_from_json(_extract_json_payload(raw_cit), "citation_semantic"))

    return findings


def finalize_audit_report(
    bundle: DocumentBundle,
    model_config: ModelConfig,
    all_findings: list[Finding],
    citation_verifications: list[CitationVerification],
    verify_citations_online: bool = False,
) -> AuditReport:
    """Run Pass 5 (anti-hallucination quote/line grounding & dedup) and assemble the AuditReport."""
    verified_findings = verify_and_deduplicate_findings(all_findings, bundle, drop_author_marked=True)

    counts_by_cat: dict[str, int] = {}
    for f in verified_findings:
        counts_by_cat[f.category.value] = counts_by_cat.get(f.category.value, 0) + 1

    summary = (
        f"Audited {bundle.page_count} page(s), {len(bundle.lines)} reading-order lines, "
        f"and {len(bundle.figures)} figure(s) ({sum(len(f.tiles) for f in bundle.figures)} zoomed tile(s)). "
        f"Skipped {len(bundle.author_marks)} existing author mark(s). "
        f"Reported {len(verified_findings)} finding(s)."
    )

    return AuditReport(
        source_file=Path(bundle.source_path).name,
        mode=bundle.mode,
        model_used=model_config.model_id if model_config.backend != "none" else "deterministic-only",
        backend_used=model_config.backend,
        online_ref_check_enabled=verify_citations_online,
        has_existing_line_numbers=bundle.has_existing_line_numbers,
        summary=summary,
        findings=verified_findings,
        citation_verifications=citation_verifications,
        stats={
            "pages": bundle.page_count,
            "lines": len(bundle.lines),
            "figures": len(bundle.figures),
            "figure_tiles": sum(len(f.tiles) for f in bundle.figures),
            "author_marks_skipped": len(bundle.author_marks),
            "references_parsed": len(bundle.references),
            "references_verified_online": len(citation_verifications),
            "counts_by_category": counts_by_cat,
        },
    )


def run_full_audit(
    bundle: DocumentBundle,
    model_config: ModelConfig,
    verify_citations_online: bool = False,
    max_refs_online: int = 140,
    progress_cb: Callable[[str], None] | None = None,
    custom_runner: Any | None = None,
) -> AuditReport:
    """Execute the full hybrid deterministic + PubMed/CrossRef + multi-pass VLM audit."""
    def _log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    all_findings: list[Finding] = []
    citation_verifications: list[CitationVerification] = []

    # Pass 0: Deterministic checks
    _log("Pass 0/5: Running deterministic consistency, reagent, table, and AQ checks...")
    all_findings.extend(run_deterministic_findings(bundle))

    # Optional online metadata-only PubMed + CrossRef verification
    if verify_citations_online and bundle.references:
        _log(f"Verifying up to {min(len(bundle.references), max_refs_online)} references against CrossRef & PubMed...")
        citation_verifications, api_findings = verify_references_online(
            bundle.references, max_refs=max_refs_online
        )
        all_findings.extend(api_findings)

    # Select pluggable runner (or skip LLM passes when backend == "none")
    runner = custom_runner
    if runner is None and model_config.backend != "none":
        if model_config.backend == "zerogpu":
            runner = ZeroGPUTransformersRunner(model_config)
        else:
            runner = OpenAICompatRunner(model_config)

    if runner is not None:
        all_findings.extend(
            run_llm_passes(
                bundle,
                model_config,
                citation_verifications,
                runner,
                progress_cb=progress_cb,
            )
        )

    # Pass 5: Anti-hallucination quote/line verification & deduplication
    _log("Pass 5/5: Grounding line numbers, filtering author-marked edits, and deduplicating...")
    return finalize_audit_report(
        bundle,
        model_config,
        all_findings,
        citation_verifications,
        verify_citations_online=verify_citations_online,
    )
