"""Unit tests for Task-1 Extractor (6 tests, 1 per function)."""

from pathlib import Path
import pytest
import yaml

from src.extractor import (
    construct_chain_of_thought_prompt,
    construct_few_shot_prompt,
    construct_zero_shot_prompt,
    dump_llm_outputs,
    extract_kdes_with_llm,
    validate_and_load_documents,
)


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Write a minimal valid single-page PDF containing extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    path.write_bytes(bytes(pdf))


def test_validate_and_load_documents(tmp_path: Path) -> None:
    pdf1 = tmp_path / "docker-cis-v0.pdf"
    pdf2 = tmp_path / "docker-cis-v1.pdf"
    _write_minimal_pdf(pdf1, "4.1 Ensure that a user for the container has been created")
    _write_minimal_pdf(pdf2, "4.9 Ensure that COPY is used instead of ADD in Dockerfiles")

    d1, d2 = validate_and_load_documents(str(pdf1), str(pdf2))
    assert d1["name"] == "docker-cis-v0"
    assert "4.1 Ensure" in d1["text"]
    assert d2["name"] == "docker-cis-v1"
    assert "4.9 Ensure" in d2["text"]

    bad_file = tmp_path / "not_a_pdf.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_and_load_documents(str(bad_file), str(pdf2))


def test_construct_zero_shot_prompt() -> None:
    prompt = construct_zero_shot_prompt("4.1 Ensure non-root user", "docker-cis-v0")
    assert isinstance(prompt, str)
    assert "docker-cis-v0" in prompt
    assert "4.1 Ensure non-root user" in prompt
    assert "requirements" in prompt


def test_construct_few_shot_prompt() -> None:
    prompt = construct_few_shot_prompt("4.2 Ensure trusted base images", "docker-cis-v1")
    assert isinstance(prompt, str)
    assert "Example Output:" in prompt
    assert "Container User" in prompt
    assert "4.2 Ensure trusted base images" in prompt


def test_construct_chain_of_thought_prompt() -> None:
    prompt = construct_chain_of_thought_prompt("4.9 Use COPY instead of ADD", "docker-cis-v2")
    assert isinstance(prompt, str)
    assert "Step 1:" in prompt
    assert "Step 4:" in prompt
    assert "4.9 Use COPY instead of ADD" in prompt


def test_extract_kdes_with_llm(tmp_path: Path) -> None:
    sample_yaml = (
        "- element1:\n"
        "  - name: Container User\n"
        "  - requirements:\n"
        "    - 4.1 Ensure that a user for the container has been created\n"
    )

    def fake_runner(prompt: str, model_id: str) -> str:
        return sample_yaml

    doc1 = {"name": "docker-cis-v0", "text": "4.1 Ensure user created"}
    doc2 = {"name": "docker-cis-v1", "text": "4.1 Ensure user created"}

    yaml1, yaml2, logs = extract_kdes_with_llm(
        doc1, doc2, output_dir=str(tmp_path), llm_runner=fake_runner
    )
    assert Path(yaml1).exists() and "docker-cis-v0" in Path(yaml1).name
    assert Path(yaml2).exists() and "docker-cis-v1" in Path(yaml2).name
    assert len(logs) == 6  # 2 docs x 3 prompt types

    parsed = yaml.safe_load(Path(yaml1).read_text(encoding="utf-8"))
    assert isinstance(parsed, list)
    assert "element1" in parsed[0]


def test_dump_llm_outputs(tmp_path: Path) -> None:
    logs = [
        {
            "llm_name": "google/gemma-3-1b-it",
            "prompt_used": "Sample prompt",
            "prompt_type": "zero-shot",
            "llm_output": "Sample output",
        }
    ]
    out_txt = dump_llm_outputs(logs, output_path=str(tmp_path / "llm_outputs.txt"))
    content = Path(out_txt).read_text(encoding="utf-8")
    assert "*LLM Name*" in content
    assert "*Prompt Used*" in content
    assert "*Prompt Type*" in content
    assert "*LLM Output*" in content
    assert "google/gemma-3-1b-it" in content
