# CIS Docker Benchmark Security Analyzer

Automated pipeline that extracts Key Data Elements (KDEs) and security requirements from two CIS Docker Benchmark PDFs using **Gemma-3-1B** (`google/gemma-3-1b-it`), compares the extracted YAML specifications, maps Dockerfile-related differences to **Hadolint** rules, scans `dockerfiles.zip`, and exports a CSV report.

## Team Members

| Name | Banner ID | University Email |
| :--- | :--- | :--- |
| [Student Name 1] | [Banner ID 1] | [email1@university.edu] |
| [Student Name 2] | [Banner ID 2] | [email2@university.edu] |
| [Student Name 3] | [Banner ID 3] | [email3@university.edu] |

## LLM Used (Task-1)

- **Model**: `Gemma-3-1B` (`google/gemma-3-1b-it` via HuggingFace `transformers`)
- **Prompts**: Zero-shot, Few-shot, and Chain-of-Thought (documented in `PROMPT.md`)

## Project Structure

- `src/extractor.py` — Task-1 (6 functions: PDF validation/loading, 3 prompt constructors, Gemma-3-1B extraction to YAML, LLM output text dump)
- `src/comparator.py` — Task-2 (3 functions: YAML loader, KDE name diffing, KDE requirement diffing)
- `src/executor.py` — Task-3 (4 functions: diff loader, CIS-to-Hadolint mapping, Hadolint scan on `dockerfiles.zip`, CSV report generation)
- `tests/` — 13 unit tests (1 per function across Task-1, Task-2, and Task-3)
- `main.py` — End-to-end CLI entrypoint
- `install.py` — Dependency installer and PyInstaller binary builder
- `PROMPT.md` — Zero-shot, few-shot, and chain-of-thought prompt templates
- `.github/workflows/ci.yml` — GitHub Actions workflow running all 13 unit tests

## Setup & Execution

1. Create and activate a Python virtual environment:
   ```bash
   python3 -m venv comp5700-venv
   source comp5700-venv/bin/activate   # On Windows: comp5700-venv\Scripts\activate
   ```
2. Install base ML packages and build the PyInstaller binary:
   ```bash
   pip install transformers datasets evaluate accelerate torch
   python3 install.py
   ```
3. Ensure `hadolint` is installed on your `PATH`, and set your HuggingFace token (`HF_TOKEN`) after accepting the Gemma-3-1B license on HuggingFace.
4. Run the binary with two CIS PDFs and `dockerfiles.zip`:
   ```bash
   ./dist/cis-docker-analyzer docker-cis-v0.pdf docker-cis-v1.pdf dockerfiles.zip
   ```
5. Run all 13 unit tests:
   ```bash
   pytest -v
   ```
