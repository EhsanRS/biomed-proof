"""Command-line interface for biomed-proof (standalone auditor + Agent Skill helper + skill installer)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.table import Table

from biomed_proof import __version__

from biomed_proof.audit.orchestrator import MODEL_PRESETS, run_full_audit
from biomed_proof.audit.reporter import (
    export_annotated_docx,
    export_annotated_pdf,
    export_csv,
    export_markdown,
)
from biomed_proof.checks.citations_api import verify_references_online
from biomed_proof.checks.deterministic import run_deterministic_findings
from biomed_proof.checks.verifier import verify_and_deduplicate_findings
from biomed_proof.ingest.pipeline import prepare_document
from biomed_proof.models import (
    AuditReport,
    CitationVerification,
    DocumentBundle,
    DocumentMode,
    Finding,
    ModelConfig,
)

app = typer.Typer(
    name="biomed-proof",
    help="Open-source biomedical manuscript, journal proof, and grant proposal auditor.",
    no_args_is_help=True,
)
console = Console()


_REPO_GIT_URL = "git+https://github.com/EhsanRS/biomed-proof.git"
_REMOTE_PYPROJECT_URL = "https://raw.githubusercontent.com/EhsanRS/biomed-proof/main/pyproject.toml"
_UPDATE_CACHE_TTL_SECONDS = 24 * 3600


def _parse_version_tuple(v: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", v or "")]
    return tuple(nums) if nums else (0,)


def _check_latest_version(force: bool = False) -> str | None:
    """Return latest GitHub version string if reachable (24h cached, offline-safe, metadata-only)."""
    if not force and os.environ.get("BIOMED_PROOF_NO_UPDATE_CHECK", "").strip() in {"1", "true", "yes"}:
        return None
    cache_path = Path.home() / ".cache" / "biomed-proof" / "version_check.json"
    now = time.time()
    if not force and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if now - float(cached.get("checked_at", 0)) < _UPDATE_CACHE_TTL_SECONDS:
                return str(cached.get("latest_version") or "") or None
        except Exception:
            pass
    try:
        resp = httpx.get(_REMOTE_PYPROJECT_URL, timeout=1.5, follow_redirects=True)
        if resp.status_code != 200:
            return None
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', resp.text)
        latest = m.group(1).strip() if m else None
        if latest:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps({"checked_at": now, "latest_version": latest}),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return latest
    except Exception:
        return None


def _maybe_notify_update() -> None:
    latest = _check_latest_version(force=False)
    if latest and _parse_version_tuple(latest) > _parse_version_tuple(__version__):
        console.print(
            f"[yellow]Update available:[/yellow] biomed-proof [bold]{latest}[/bold] "
            f"(installed: {__version__}). Run [cyan]biomed-proof update[/cyan] to upgrade CLI & agent skill."
        )


def _locate_bundled_skill_dir() -> Path:
    """Locate the packaged `skill/` folder (works in editable repo installs and wheel installs)."""
    # 1. Editable / repo checkout: <repo>/skill
    repo_candidate = Path(__file__).resolve().parents[2] / "skill"
    if (repo_candidate / "SKILL.md").exists():
        return repo_candidate
    # 2. Wheel shared-data install: <sys.prefix>/share/biomed-proof/skill
    prefix_candidate = Path(sys.prefix) / "share" / "biomed-proof" / "skill"
    if (prefix_candidate / "SKILL.md").exists():
        return prefix_candidate
    raise FileNotFoundError(
        "Could not locate bundled `skill/SKILL.md`. Ensure biomed-proof is installed cleanly or run from the repo root."
    )


@app.command("prepare")
def cmd_prepare(
    input_file: Path = typer.Argument(..., exists=True, help="Input .pdf or .docx manuscript/proof/grant."),
    out_dir: Path = typer.Option(Path("./audit_bundle"), "--out", "-o", help="Output directory for prepared bundle."),
    mode: DocumentMode = typer.Option(DocumentMode.MANUSCRIPT, "--mode", "-m", help="manuscript | proof | grant"),
    dpi: int = typer.Option(300, "--dpi", help="DPI for high-resolution figure rendering & tiling."),
    stamp_pdf: bool = typer.Option(True, "--stamp-pdf/--no-stamp-pdf", help="Generate line_numbered.pdf reference."),
) -> None:
    """Parse PDF/DOCX, detect two-column layout & line numbers, crop high-res figure tiles, and run deterministic checks."""
    _maybe_notify_update()
    console.print(f"[bold blue]Preparing[/bold blue] {input_file.name} ({mode.value}) -> {out_dir}")
    bundle = prepare_document(input_file, out_dir, mode=mode, dpi=dpi, stamp_pdf=stamp_pdf)
    det_findings = run_deterministic_findings(bundle)
    (out_dir / "deterministic_findings.json").write_text(
        json.dumps([f.model_dump() for f in det_findings], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    console.print(
        f"[green]Done![/green] {bundle.page_count} page(s), {len(bundle.lines)} lines "
        f"(existing margin numbers: {bundle.has_existing_line_numbers}), "
        f"{len(bundle.figures)} figure(s) ({sum(len(f.tiles) for f in bundle.figures)} tiles), "
        f"{len(bundle.author_marks)} author mark(s), {len(bundle.references)} reference(s), "
        f"{len(det_findings)} deterministic pre-flight finding(s)."
    )
    if bundle.line_numbered_pdf_path:
        console.print(f"Reference PDF: [cyan]{bundle.line_numbered_pdf_path}[/cyan]")


@app.command("verify-refs")
def cmd_verify_refs(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Prepared audit_bundle directory."),
    max_refs: int = typer.Option(140, "--max-refs", help="Maximum references to verify via CrossRef & PubMed."),
) -> None:
    """Verify parsed bibliography entries (metadata-only) against CrossRef and PubMed."""
    bundle = DocumentBundle.model_validate_json((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    if not bundle.references:
        console.print("[yellow]No references section was parsed in this bundle.[/yellow]")
        raise typer.Exit(0)

    console.print(
        f"[bold blue]Verifying[/bold blue] {min(len(bundle.references), max_refs)} references "
        f"against CrossRef & PubMed (metadata-only; manuscript text is NOT sent)..."
    )
    verifications, api_findings = verify_references_online(bundle.references, max_refs=max_refs)
    (bundle_dir / "citation_verifications.json").write_text(
        json.dumps([v.model_dump() for v in verifications], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (bundle_dir / "citation_api_findings.json").write_text(
        json.dumps([f.model_dump() for f in api_findings], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    matched = sum(1 for v in verifications if v.status == "matched")
    disc = sum(1 for v in verifications if v.status == "discrepancy")
    console.print(f"[green]Complete:[/green] {matched} matched, {disc} with discrepancies, {len(verifications) - matched - disc} not found.")


@app.command("verify-report")
def cmd_verify_report(
    bundle_dir: Path = typer.Argument(..., exists=True, help="Prepared audit_bundle directory."),
    findings_json: Path = typer.Argument(..., exists=True, help="JSON file of LLM/agent findings ({'findings': [...] } or [...])."),
    out_dir: Optional[Path] = typer.Option(None, "--out", "-o", help="Directory for rendered report & exports (defaults to bundle_dir)."),
    model_name: str = typer.Option("agent-skill", "--model-name", help="Model label to display in report header."),
    export_pdf: bool = typer.Option(True, "--export-pdf/--no-export-pdf", help="Export annotated .pdf with native highlights and margin comments."),
    export_docx: bool = typer.Option(True, "--export-docx/--no-export-docx", help="Export annotated .docx with native Word margin comments."),
    export_csv_flag: bool = typer.Option(True, "--export-csv/--no-export-csv", help="Export findings CSV."),
) -> None:
    """Ground agent-generated findings against exact lines/figures, merge deterministic & API checks, and export reports."""
    out = out_dir or bundle_dir
    out.mkdir(parents=True, exist_ok=True)
    bundle = DocumentBundle.model_validate_json((bundle_dir / "bundle.json").read_text(encoding="utf-8"))

    raw = json.loads(findings_json.read_text(encoding="utf-8"))
    raw_items = raw.get("findings", []) if isinstance(raw, dict) else raw
    combined: list[Finding] = [Finding.model_validate(item) for item in raw_items]

    # Merge deterministic and online citation findings if present in bundle_dir
    det_file = bundle_dir / "deterministic_findings.json"
    if det_file.exists():
        combined.extend(Finding.model_validate(x) for x in json.loads(det_file.read_text(encoding="utf-8")))

    api_file = bundle_dir / "citation_api_findings.json"
    ver_file = bundle_dir / "citation_verifications.json"
    verifications: list[CitationVerification] = []
    if api_file.exists():
        combined.extend(Finding.model_validate(x) for x in json.loads(api_file.read_text(encoding="utf-8")))
    if ver_file.exists():
        verifications = [CitationVerification.model_validate(x) for x in json.loads(ver_file.read_text(encoding="utf-8"))]

    verified = verify_and_deduplicate_findings(combined, bundle, drop_author_marked=True)

    report = AuditReport(
        source_file=Path(bundle.source_path).name,
        mode=bundle.mode,
        model_used=model_name,
        backend_used="agent-skill",
        online_ref_check_enabled=bool(verifications),
        has_existing_line_numbers=bundle.has_existing_line_numbers,
        summary=(
            f"Audited {bundle.page_count} page(s), {len(bundle.lines)} lines, "
            f"and {len(bundle.figures)} figure(s). Reported {len(verified)} verified finding(s)."
        ),
        findings=verified,
        citation_verifications=verifications,
    )

    md_path = out / "audit_report.md"
    export_markdown(report, md_path)
    (out / "audit_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Markdown report:[/green] {md_path}")

    if export_csv_flag:
        csv_path = export_csv(report, out / "audit_report.csv")
        console.print(f"[green]CSV report:[/green] {csv_path}")

    if export_pdf:
        ann_pdf = export_annotated_pdf(bundle, report, out / f"{Path(bundle.source_path).stem}_annotated.pdf")
        if ann_pdf:
            console.print(f"[green]Annotated PDF (highlights & comments):[/green] {ann_pdf}")

    if export_docx:
        docx_path = export_annotated_docx(bundle, report, out / f"{Path(bundle.source_path).stem}_annotated.docx")
        console.print(f"[green]Annotated Word (.docx):[/green] {docx_path}")


@app.command("audit")
def cmd_audit(
    input_file: Path = typer.Argument(..., exists=True, help="Input .pdf or .docx manuscript/proof/grant."),
    out_dir: Path = typer.Option(Path("./audit_output"), "--out", "-o", help="Output directory."),
    mode: DocumentMode = typer.Option(DocumentMode.MANUSCRIPT, "--mode", "-m", help="manuscript | proof | grant"),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Named preset (see `biomed-proof list-presets`)."),
    backend: str = typer.Option("hf-inference", "--backend", "-b", help="hf-inference | zerogpu | ollama | vllm | openai-compat | none"),
    model: str = typer.Option("thinkingmachines/Inkling-2-Small", "--model", help="Any substitutable model ID."),
    vision_model: Optional[str] = typer.Option(None, "--vision-model", help="Optional separate VLM for figures if primary model is text-only."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Custom OpenAI-compatible base URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key or HF token (falls back to HF_TOKEN / OPENAI_API_KEY)."),
    provider: Optional[str] = typer.Option(None, "--provider", help="HF Inference Provider suffix (e.g. nebius, fireworks-ai, deepinfra, together; defaults to 'nebius' for Inkling-2-Small)."),
    bill_to: Optional[str] = typer.Option(None, "--bill-to", help="Optional HF Organization slug for X-HF-Bill-To billing (falls back to HF_BILL_TO)."),
    verify_refs: bool = typer.Option(False, "--verify-refs/--no-verify-refs", help="Toggle online PubMed & CrossRef metadata verification."),
    dpi: int = typer.Option(300, "--dpi", help="DPI for figure cropping."),
    export_pdf: bool = typer.Option(True, "--export-pdf/--no-export-pdf", help="Export annotated .pdf with native highlights and margin comments."),
    export_docx: bool = typer.Option(True, "--export-docx/--no-export-docx", help="Export annotated .docx with native Word comments."),
    export_csv_flag: bool = typer.Option(True, "--export-csv/--no-export-csv", help="Export CSV report."),
) -> None:
    """Run the full end-to-end automated biomedical audit using any open-source or API model."""
    _maybe_notify_update()
    if preset:
        if preset not in MODEL_PRESETS:
            console.print(f"[red]Unknown preset '{preset}'. Run `biomed-proof list-presets`.[/red]")
            raise typer.Exit(1)
        p_cfg = MODEL_PRESETS[preset]
        cfg = ModelConfig(
            backend=p_cfg["backend"],
            model_id=p_cfg["model_id"],
            vision_model_id=vision_model or p_cfg.get("vision_model_id"),
            base_url=base_url or p_cfg.get("base_url"),
            api_key=api_key,
            provider=provider if provider is not None else p_cfg.get("provider"),
            bill_to=bill_to,
            supports_vision=p_cfg.get("supports_vision", True),
        )
    else:
        effective_provider = provider
        if effective_provider is None and backend == "hf-inference" and ":" not in model and model == "thinkingmachines/Inkling-2-Small":
            effective_provider = "nebius"
        cfg = ModelConfig(
            backend=backend,  # type: ignore[arg-type]
            model_id=model,
            vision_model_id=vision_model,
            base_url=base_url,
            api_key=api_key,
            provider=effective_provider,
            bill_to=bill_to,
            supports_vision=True,
        )

    bundle = prepare_document(input_file, out_dir, mode=mode, dpi=dpi, stamp_pdf=True)
    report = run_full_audit(
        bundle,
        model_config=cfg,
        verify_citations_online=verify_refs,
        progress_cb=lambda m: console.print(f"[cyan]{m}[/cyan]"),
    )

    md_path = out_dir / "audit_report.md"
    export_markdown(report, md_path)
    (out_dir / "audit_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Audit complete![/bold green] {len(report.findings)} finding(s).")
    console.print(f"  Markdown report : [cyan]{md_path}[/cyan]")
    if bundle.line_numbered_pdf_path:
        console.print(f"  Line-numbered PDF: [cyan]{bundle.line_numbered_pdf_path}[/cyan]")
    if export_csv_flag:
        csv_path = export_csv(report, out_dir / "audit_report.csv")
        console.print(f"  CSV spreadsheet : [cyan]{csv_path}[/cyan]")
    if export_pdf:
        ann_pdf = export_annotated_pdf(bundle, report, out_dir / f"{input_file.stem}_annotated.pdf")
        if ann_pdf:
            console.print(f"  Annotated PDF   : [cyan]{ann_pdf}[/cyan]")
    if export_docx:
        docx_path = export_annotated_docx(bundle, report, out_dir / f"{input_file.stem}_annotated.docx")
        console.print(f"  Annotated DOCX  : [cyan]{docx_path}[/cyan]")


@app.command("list-presets")
def cmd_list_presets() -> None:
    """List built-in open-source model presets (any custom model ID can also be passed via --model)."""
    tbl = Table(title="biomed-proof Open-Source Model Presets", expand=False)
    tbl.add_column("Preset", style="cyan", no_wrap=True)
    tbl.add_column("Backend", style="magenta", no_wrap=True)
    tbl.add_column("Model ID", style="green", no_wrap=True)
    tbl.add_column("Notes")
    for name, cfg in MODEL_PRESETS.items():
        tbl.add_row(name, cfg["backend"], cfg["model_id"], cfg["notes"])
    console.print(tbl)


@app.command("install-skill")
def cmd_install_skill(
    target: str = typer.Option(
        "all",
        "--target",
        "-t",
        help="Target agent: claude | gemini | antigravity | codex | all",
    ),
    custom_dir: Optional[Path] = typer.Option(
        None,
        "--dir",
        help="Install into a custom skills parent directory instead of default agent locations.",
    ),
) -> None:
    """Install the biomed-proof Agent Skill (SKILL.md + checklists) into Claude, Gemini/Antigravity, or Codex."""
    src_skill = _locate_bundled_skill_dir()
    home = Path.home()

    targets_map = {
        "claude": home / ".claude" / "skills" / "biomed-proof",
        "gemini": home / ".gemini" / "skills" / "biomed-proof",
        "antigravity": home / ".gemini" / "antigravity" / "skills" / "biomed-proof",
        "codex": home / ".codex" / "skills" / "biomed-proof",
    }

    if custom_dir is not None:
        destinations = [custom_dir / "biomed-proof"]
    elif target == "all":
        destinations = list(targets_map.values())
    elif target in targets_map:
        destinations = [targets_map[target]]
    else:
        console.print(f"[red]Unknown target '{target}'. Choose claude | gemini | antigravity | codex | all.[/red]")
        raise typer.Exit(1)

    for dest in destinations:
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_skill, dest)
        console.print(f"[green]Installed biomed-proof skill ->[/green] {dest}")


@app.command("check-update")
def cmd_check_update() -> None:
    """Check GitHub for a newer version of biomed-proof (no manuscript data is sent)."""
    latest = _check_latest_version(force=True)
    if not latest:
        console.print(f"[yellow]Could not reach GitHub to check for updates (installed: {__version__}).[/yellow]")
        raise typer.Exit(0)
    if _parse_version_tuple(latest) > _parse_version_tuple(__version__):
        console.print(
            f"[yellow]Update available:[/yellow] biomed-proof [bold]{latest}[/bold] "
            f"(installed: {__version__}). Run [cyan]biomed-proof update[/cyan] to upgrade."
        )
    else:
        console.print(f"[green]Up to date:[/green] biomed-proof {__version__} (latest on GitHub: {latest}).")


@app.command("update")
def cmd_update(
    refresh_skills: bool = typer.Option(
        True,
        "--refresh-skills/--no-refresh-skills",
        help="Also refresh SKILL.md and checklists in any agent folders where biomed-proof is already installed.",
    ),
) -> None:
    """Upgrade the biomed-proof CLI from GitHub and refresh installed agent skills."""
    console.print(f"[bold blue]Upgrading biomed-proof[/bold blue] from {_REPO_GIT_URL} (current: {__version__})...")

    exe_str = str(Path(sys.executable).resolve()).lower()
    in_uv_tool = ("uv" in exe_str and "tools" in exe_str) and shutil.which("uv") is not None

    if in_uv_tool:
        cmd = ["uv", "tool", "install", "--force", "--reinstall", _REPO_GIT_URL]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", _REPO_GIT_URL]

    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        console.print("[red]Package upgrade failed.[/red] Try running manually: pip install -U " + _REPO_GIT_URL)
        raise typer.Exit(proc.returncode)

    if refresh_skills:
        home = Path.home()
        targets_map = {
            "claude": home / ".claude" / "skills" / "biomed-proof",
            "gemini": home / ".gemini" / "skills" / "biomed-proof",
            "antigravity": home / ".gemini" / "antigravity" / "skills" / "biomed-proof",
            "codex": home / ".codex" / "skills" / "biomed-proof",
        }
        installed_targets = [name for name, path in targets_map.items() if path.exists()]
        if not installed_targets:
            installed_targets = ["all"]
        cli_bin = shutil.which("biomed-proof")
        for t in installed_targets:
            if cli_bin:
                subprocess.run([cli_bin, "install-skill", "--target", t], check=False)
            else:
                subprocess.run([sys.executable, "-m", "biomed_proof.cli", "install-skill", "--target", t], check=False)

    console.print("[bold green]biomed-proof CLI and agent skill(s) updated successfully.[/bold green]")


if __name__ == "__main__":
    app()
