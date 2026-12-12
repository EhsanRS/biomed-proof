# Installing the `biomed-proof` Agent Skill

> **Instructions for AI Agents (Claude Code, Claude Desktop, Gemini / Antigravity, ChatGPT / Codex):**
> Follow the steps below to install `biomed-proof` (the open-source biomedical manuscript, journal proof, and grant proposal auditor) into the user's environment and register its `SKILL.md`.

## Step 1 — Install the `biomed-proof` Python Package

Choose the command matching the user's environment (Python 3.10+ required):

```bash
# Option A: Using uv (recommended)
uv tool install git+https://github.com/EhsanRS/biomed-proof.git
# Or from a local checkout:
# uv pip install -e .

# Option B: Using pip
pip install git+https://github.com/EhsanRS/biomed-proof.git
```

Verify installation:
```bash
biomed-proof --help
```

## Step 2 — Register the Skill in the User's Agent

Run the built-in skill installer for the user's coding agent:

```bash
# Install into Claude Code, Gemini / Antigravity, and Codex at once:
biomed-proof install-skill --target all

# Or target a single agent:
# biomed-proof install-skill --target claude
# biomed-proof install-skill --target gemini
# biomed-proof install-skill --target antigravity
# biomed-proof install-skill --target codex
```

This copies `SKILL.md` and the domain checklists (`references/biomedical_checklist.md`, `references/grant_checklist.md`) into:
- Claude: `~/.claude/skills/biomed-proof/`
- Gemini CLI: `~/.gemini/skills/biomed-proof/`
- Antigravity: `~/.gemini/antigravity/skills/biomed-proof/`
- Codex: `~/.codex/skills/biomed-proof/`

## Step 3 — Verify Usage

Once installed, whenever the user asks to proofread or audit a biomedical `.pdf` or `.docx` manuscript, journal proof, or grant proposal:
1. Run `biomed-proof prepare "<FILE>" --out ./audit_bundle --mode manuscript|proof|grant`
2. Optionally run `biomed-proof verify-refs ./audit_bundle` (metadata-only CrossRef & PubMed verification)
3. Follow `SKILL.md` to inspect `numbered_text.txt`, `author_marks.json`, `preflight_index.json`, and all 300-DPI cropped figure tiles in `./audit_bundle/figures/`
4. Save findings to `agent_findings.json` and run `biomed-proof verify-report ./audit_bundle agent_findings.json --export-pdf --export-docx --export-csv` to ground quotes/line numbers and export `<name>_annotated.pdf` (native PDF highlights & comments for journal proofs), `<name>_annotated.docx` (native Word margin comments), `line_numbered.pdf`, `audit_report.md`, and `audit_report.csv`.

## Step 4 — Staying Up to Date

`biomed-proof prepare` runs a lightweight 24-hour cached version check against GitHub (offline-safe, sends zero manuscript data; opt out with `BIOMED_PROOF_NO_UPDATE_CHECK=1`). Whenever a newer release is available, update both the CLI and installed agent skill files in one command:

```bash
biomed-proof check-update
biomed-proof update
```
