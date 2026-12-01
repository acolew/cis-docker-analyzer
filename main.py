"""CLI entry point orchestrating Task-1 (Extractor), Task-2 (Comparator), and Task-3 (Executor)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.comparator import (
    compare_element_names,
    compare_element_requirements,
    load_yaml_files,
)
from src.executor import (
    generate_csv_report,
    load_diff_files,
    map_differences_to_hadolint_rules,
    run_hadolint_on_zip,
)
from src.extractor import (
    DEFAULT_MODEL_ID,
    dump_llm_outputs,
    extract_kdes_with_llm,
    validate_and_load_documents,
)


def run_pipeline(
    doc1_path: str,
    doc2_path: str,
    dockerfiles_zip_path: str,
    output_dir: str = "outputs",
    model_id: str = DEFAULT_MODEL_ID,
) -> dict[str, str]:
    """Execute the full Task-1 -> Task-2 -> Task-3 security analysis pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Task-1: Extractor
    doc1_data, doc2_data = validate_and_load_documents(doc1_path, doc2_path)
    yaml1_path, yaml2_path, llm_logs = extract_kdes_with_llm(
        doc1_data, doc2_data, output_dir=str(out_dir), model_id=model_id
    )
    llm_log_path = dump_llm_outputs(llm_logs, output_path=str(out_dir / "llm_outputs.txt"))

    # Task-2: Comparator
    kdes1, kdes2 = load_yaml_files(yaml1_path, yaml2_path)
    names_diff_path = compare_element_names(
        kdes1, kdes2, output_path=str(out_dir / "diff_element_names.txt")
    )
    reqs_diff_path = compare_element_requirements(
        kdes1, kdes2, output_path=str(out_dir / "diff_element_requirements.txt")
    )

    # Task-3: Executor
    name_diffs, req_diffs = load_diff_files(names_diff_path, reqs_diff_path)
    rules_path = map_differences_to_hadolint_rules(
        name_diffs, req_diffs, output_path=str(out_dir / "hadolint_rules.txt")
    )
    df = run_hadolint_on_zip(rules_path, dockerfiles_zip_path)
    csv_path = generate_csv_report(df, output_path=str(out_dir / "hadolint_report.csv"))

    return {
        "yaml1": yaml1_path,
        "yaml2": yaml2_path,
        "llm_outputs": llm_log_path,
        "diff_names": names_diff_path,
        "diff_requirements": reqs_diff_path,
        "hadolint_rules": rules_path,
        "csv_report": csv_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze differences between two CIS Docker PDFs and run Hadolint on dockerfiles.zip."
    )
    parser.add_argument("doc1", help="Path to first CIS Docker Benchmark PDF (e.g., docker-cis-v0.pdf)")
    parser.add_argument("doc2", help="Path to second CIS Docker Benchmark PDF (e.g., docker-cis-v1.pdf)")
    parser.add_argument(
        "dockerfiles_zip",
        nargs="?",
        default="dockerfiles.zip",
        help="Path to dockerfiles.zip archive (default: dockerfiles.zip)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where YAML, TXT, and CSV deliverables will be written (default: outputs)",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"HuggingFace model ID to use (default: {DEFAULT_MODEL_ID})",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    artifacts = run_pipeline(
        doc1_path=args.doc1,
        doc2_path=args.doc2,
        dockerfiles_zip_path=args.dockerfiles_zip,
        output_dir=args.output_dir,
        model_id=args.model_id,
    )
    print("Pipeline completed successfully. Generated artifacts:")
    for key, path in artifacts.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
