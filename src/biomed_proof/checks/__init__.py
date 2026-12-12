"""Deterministic pre-flight checks, PubMed/CrossRef reference verification, and grounding gate."""

from .citations_api import verify_references_online
from .deterministic import build_preflight_index, run_deterministic_findings
from .verifier import verify_and_deduplicate_findings

__all__ = [
    "build_preflight_index",
    "run_deterministic_findings",
    "verify_references_online",
    "verify_and_deduplicate_findings",
]
