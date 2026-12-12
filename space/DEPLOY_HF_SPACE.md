# Deploying `biomed-proof` to Hugging Face Spaces

This repository is ready to deploy directly as a **Gradio + ZeroGPU + OAuth Hugging Face Space** (where visitors can choose between **ZeroGPU on-Space** and **Sign in with Hugging Face Inference Providers**, or duplicate the Space privately!).

## 1. Create the Space on Hugging Face
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Name it (e.g. `biomed-proof`), select **Gradio** SDK, **MIT** license, and choose **ZeroGPU** hardware (available with your Hugging Face Pro subscription) or **CPU basic** (if you only want HF Inference Providers + Deterministic mode).

## 2. Prepare Root Files for HF Space Push
Hugging Face Spaces reads `README.md` (with YAML frontmatter), `requirements.txt`, and `packages.txt` from the **Space repository root**. Copy the three Space config files from `space/` to your Space repo root when pushing:

```bash
# Example: stage a clean Space push folder
mkdir -p ../biomed-proof-hf-space
cp -r src skill space pyproject.toml LICENSE ../biomed-proof-hf-space/
cp space/README.md ../biomed-proof-hf-space/README.md
cp space/requirements.txt ../biomed-proof-hf-space/requirements.txt
cp space/packages.txt ../biomed-proof-hf-space/packages.txt

cd ../biomed-proof-hf-space
git init
git remote add space https://huggingface.co/spaces/EhsanRS/biomed-proof
git add .
git commit -m "Initial biomed-proof Hugging Face Space"
git push --force space main
```

> **Note:** `space/README.md` already sets `app_file: space/app.py`, `hf_oauth: true`, `hf_oauth_scopes: [inference-api]`, and `suggested_hardware: zero-a10g`. `packages.txt` automatically installs `libreoffice-writer` and `poppler-utils` inside the Space container so `.docx` manuscripts render with exact visual line numbers.

## 3. Preview Locally Before Pushing
```bash
pip install -e ".[space]"
python space/app.py
# Open http://localhost:7860
```
