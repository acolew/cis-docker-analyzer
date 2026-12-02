"""Task-1: Extractor module for loading CIS Docker PDFs, prompting Gemma-3-1B, and exporting YAML/TXT outputs."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Optional

import yaml
from pypdf import PdfReader

from src.comparator import _normalize_kde_structure

DEFAULT_MODEL_ID = "google/gemma-3-1b-it"
MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB safety limit
MAX_CONTEXT_CHARS = 12000


def _read_pdf_text(pdf_path: Path) -> str:
    """Extract normalized text from all pages of a PDF file."""
    reader = PdfReader(str(pdf_path))
    if not reader.pages:
        raise ValueError(f"PDF has no pages: {pdf_path}")

    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())

    combined = "\n".join(pages_text).strip()
    if not combined:
        raise ValueError(f"No extractable text found in PDF: {pdf_path}")
    return combined


def _extract_relevant_sections(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Focus on Section 4 (Container Images and Build File Configuration) when present."""
    for match in re.finditer(r"4\s+Container Images and Build File[^\n]*", text, re.IGNORECASE):
        # skip the table of contents entry (the one with the ..... dots)
        if "...." not in match.group(0):
            return text[match.start():][:max_chars]
    return text[:max_chars]


def validate_and_load_documents(doc1_path: str, doc2_path: str) -> tuple[dict, dict]:
    """Validate two PDF paths and load their extracted text and metadata.

    Args:
        doc1_path: Path to the first CIS Docker Benchmark PDF.
        doc2_path: Path to the second CIS Docker Benchmark PDF.

    Returns:
        A tuple of two dictionaries containing ``name``, ``path``, and ``text``.
    """
    loaded: list[dict] = []
    for raw_path in (doc1_path, doc2_path):
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Document path must be a non-empty string.")

        resolved = Path(raw_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Document does not exist: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"Document path is not a file: {resolved}")
        if resolved.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file extension '{resolved.suffix}'; expected '.pdf'.")

        size = resolved.stat().st_size
        if size == 0:
            raise ValueError(f"PDF file is empty: {resolved}")
        if size > MAX_PDF_BYTES:
            raise ValueError(f"PDF file exceeds {MAX_PDF_BYTES} bytes limit: {resolved}")

        full_text = _read_pdf_text(resolved)
        loaded.append(
            {
                "name": resolved.stem,
                "filename": resolved.name,
                "path": str(resolved),
                "text": _extract_relevant_sections(full_text),
            }
        )

    return loaded[0], loaded[1]


def construct_zero_shot_prompt(document_text: str, document_name: str = "document") -> str:
    """Construct a zero-shot prompt to extract Key Data Elements (KDEs) and requirements."""
    if not isinstance(document_text, str) or not document_text.strip():
        raise ValueError("document_text must be a non-empty string.")

    return (
        "You are a container security compliance analyst.\n"
        f"Analyze the following security requirements document ({document_name}) and extract all "
        "Key Data Elements (KDEs) related to Dockerfiles and container image build configuration, "
        "along with their mapped security requirements.\n\n"
        "Return ONLY valid YAML using this exact nested structure:\n"
        "- element1:\n"
        "  - name: <KDE name>\n"
        "  - requirements:\n"
        "    - <requirement 1>\n"
        "    - <requirement 2>\n\n"
        "Document Content:\n"
        f"{document_text}\n"
    )


def construct_few_shot_prompt(document_text: str, document_name: str = "document") -> str:
    """Construct a few-shot prompt with examples to extract KDEs and requirements."""
    if not isinstance(document_text, str) or not document_text.strip():
        raise ValueError("document_text must be a non-empty string.")

    return (
        "You are a container security compliance analyst.\n"
        "Extract Key Data Elements (KDEs) and their mapped requirements from the security document.\n\n"
        "Example Input:\n"
        "4.1 Ensure that a user for the container has been created. Containers should not run as root.\n"
        "4.9 Ensure that COPY is used instead of ADD in Dockerfiles.\n\n"
        "Example Output:\n"
        "- element1:\n"
        "  - name: Container User\n"
        "  - requirements:\n"
        "    - 4.1 Ensure that a user for the container has been created\n"
        "    - Containers should not run as root\n"
        "- element2:\n"
        "  - name: Dockerfile Copy Instruction\n"
        "  - requirements:\n"
        "    - 4.9 Ensure that COPY is used instead of ADD in Dockerfiles\n\n"
        f"Now extract all KDEs and requirements from {document_name} using ONLY the YAML format above.\n\n"
        "Document Content:\n"
        f"{document_text}\n"
    )


def construct_chain_of_thought_prompt(document_text: str, document_name: str = "document") -> str:
    """Construct a chain-of-thought prompt to reason step-by-step before outputting KDE YAML."""
    if not isinstance(document_text, str) or not document_text.strip():
        raise ValueError("document_text must be a non-empty string.")

    return (
        "You are a container security compliance analyst.\n"
        f"Analyze the document ({document_name}) step by step:\n"
        "Step 1: Identify every security control or benchmark rule (especially Dockerfile and image build rules).\n"
        "Step 2: Group related controls under concise Key Data Element (KDE) names (e.g., Container User, Base Image Trust, Package Verification, Secrets Management, Healthcheck).\n"
        "Step 3: Map each KDE to its specific requirements from the text.\n"
        "Step 4: Output ONLY the final result as valid YAML in this exact structure:\n"
        "- element1:\n"
        "  - name: <KDE name>\n"
        "  - requirements:\n"
        "    - <requirement 1>\n"
        "    - <requirement 2>\n\n"
        "Document Content:\n"
        f"{document_text}\n"
    )


_MODEL_CACHE: dict[str, tuple[object, object]] = {}


def _default_gemma_runner(prompt: str, model_id: str = DEFAULT_MODEL_ID) -> str:
    """Run inference using HuggingFace Gemma-3-1B (google/gemma-3-1b-it), caching the model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in _MODEL_CACHE:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=token,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        _MODEL_CACHE[model_id] = (tokenizer, model)
    else:
        tokenizer, model = _MODEL_CACHE[model_id]

    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted = prompt

    inputs = tokenizer(formatted, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[-1]
    generated_ids = outputs[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _parse_yaml_kdes(raw_output: str) -> list[dict]:
    """Parse LLM YAML output into the required nested element list structure."""
    cleaned = raw_output.strip()
    fence_match = re.search(r"```(?:yaml|yml)?\s*(.*?)(?:```|$)", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    # gemma sometimes bolds the names and starts with a sentence before the list
    cleaned = cleaned.replace("**", "")
    lines = cleaned.splitlines()
    list_start = next((i for i, line in enumerate(lines) if line.startswith("- ")), 0)
    cleaned = "\n".join(lines[list_start:])

    try:
        parsed = yaml.safe_load(cleaned)
        if isinstance(parsed, list) and parsed:
            return parsed
        if isinstance(parsed, dict):
            return [{k: v} for k, v in parsed.items()]
    except yaml.YAMLError:
        pass

    # Fallback: extract numbered CIS rules if LLM output was unstructured prose.
    elements: list[dict] = []
    rule_matches = re.findall(r"(4\.\d+\s+Ensure[^\n]+)", raw_output)
    for idx, rule in enumerate(rule_matches, start=1):
        elements.append(
            {
                f"element{idx}": [
                    {"name": f"CIS Rule {rule.split()[0]}"},
                    {"requirements": [rule.strip()]},
                ]
            }
        )
    # nothing usable, the other two prompts still count
    return elements


def extract_kdes_with_llm(
    doc1_data: dict,
    doc2_data: dict,
    output_dir: str = "outputs",
    model_id: str = DEFAULT_MODEL_ID,
    llm_runner: Optional[Callable[[str, str], str]] = None,
) -> tuple[str, str, list[dict]]:
    """Run zero-shot, few-shot, and chain-of-thought prompts via Gemma-3-1B on two documents.

    Saves one YAML file per document (named with the document stem) and returns their paths
    along with collected LLM output logs.
    """
    runner = llm_runner or _default_gemma_runner
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prompt_builders = [
        ("zero-shot", construct_zero_shot_prompt),
        ("few-shot", construct_few_shot_prompt),
        ("chain-of-thought", construct_chain_of_thought_prompt),
    ]

    llm_logs: list[dict] = []
    yaml_paths: list[str] = []

    for idx, doc in enumerate((doc1_data, doc2_data), start=1):
        doc_name = doc["name"]
        doc_text = doc["text"]
        merged: dict[str, list[str]] = {}

        for prompt_type, builder in prompt_builders:
            print(f"[Task-1] Running {prompt_type} prompt on {doc_name}...", flush=True)
            prompt_str = builder(doc_text, doc_name)
            raw_response = runner(prompt_str, model_id)
            llm_logs.append(
                {
                    "llm_name": model_id,
                    "prompt_used": prompt_str,
                    "prompt_type": prompt_type,
                    "llm_output": raw_response,
                    "document_name": doc_name,
                }
            )
            # keep the KDEs from all three prompts, not just chain-of-thought
            parsed = _normalize_kde_structure(_parse_yaml_kdes(raw_response))
            for name, reqs in parsed.items():
                merged.setdefault(name, [])
                merged[name] += [r for r in reqs if r not in merged[name]]

        selected_kdes = [
            {f"element{i}": [{"name": name}, {"requirements": reqs}]}
            for i, (name, reqs) in enumerate(merged.items(), start=1)
        ]
        suffix = f"-{idx}" if doc1_data["name"] == doc2_data["name"] else ""
        yaml_file = out_path / f"{doc_name}{suffix}-kdes.yaml"
        with yaml_file.open("w", encoding="utf-8") as f:
            yaml.safe_dump(selected_kdes, f, sort_keys=False, allow_unicode=True)
        yaml_paths.append(str(yaml_file))

    return yaml_paths[0], yaml_paths[1], llm_logs


def dump_llm_outputs(llm_logs: list[dict], output_path: str = "outputs/llm_outputs.txt") -> str:
    """Dump all collected LLM outputs to a formatted TEXT file."""
    if not isinstance(llm_logs, list) or not llm_logs:
        raise ValueError("llm_logs must be a non-empty list of log dictionaries.")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for entry in llm_logs:
        block = (
            "*LLM Name*\n"
            f"{entry.get('llm_name', DEFAULT_MODEL_ID)}\n"
            "*Prompt Used*\n"
            f"{entry.get('prompt_used', '')}\n"
            "*Prompt Type*\n"
            f"{entry.get('prompt_type', '')}\n"
            "*LLM Output*\n"
            f"{entry.get('llm_output', '')}\n"
        )
        blocks.append(block)

    out_file.write_text("\n---\n".join(blocks), encoding="utf-8")
    return str(out_file)
