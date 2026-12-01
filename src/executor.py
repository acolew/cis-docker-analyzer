"""Task-3: Executor module for mapping CIS differences to Hadolint rules and scanning dockerfiles.zip."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src.comparator import NO_NAME_DIFF_MSG, NO_REQ_DIFF_MSG

NO_DIFFERENCES_FOUND = "NO DIFFERENCES FOUND"
NO_MAPPING_FOUND = "NO MAPPING FOUND"

# Mapping of Dockerfile-related CIS Docker Benchmark rules/keywords to Hadolint rule IDs.
CIS_TO_HADOLINT_RULES: list[tuple[tuple[str, ...], list[str]]] = [
    (("4.1", "user for the container", "container user", "non-root", "root user"), ["DL3002"]),
    (("4.2", "trusted base image", "base image", "tag", "latest"), ["DL3006", "DL3007"]),
    (("4.3", "unnecessary packages", "no-install-recommends", "clean"), ["DL3009", "DL3015"]),
    (("4.4", "security patches", "pinning", "pinned version", "package version"), ["DL3008", "DL3018", "DL3033"]),
    (("4.7", "update instructions", "apt-get update", "apk update"), ["DL3009", "DL3014", "DL3017"]),
    (("4.9", "copy is used instead of add", "copy instead of add", "copy instruction"), ["DL3020"]),
    (("4.10", "secrets", "credentials", "password", "ssh"), ["DL3001", "DL3028"]),
    (("4.11", "verified packages", "package verification", "gpg"), ["DL3008", "DL3018", "DL3019", "DL3033"]),
]

CSV_COLUMNS = ["FilePath", "DefaultSeverity", "RULEID", "COUNT"]


def load_diff_files(names_diff_path: str, reqs_diff_path: str) -> tuple[list[str], list[str]]:
    """Load the two TEXT diff files produced by Task-2."""
    loaded: list[list[str]] = []
    for raw_path in (names_diff_path, reqs_diff_path):
        path = Path(raw_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Diff file not found: {path}")
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        loaded.append(lines)
    return loaded[0], loaded[1]


def map_differences_to_hadolint_rules(
    name_diffs: list[str],
    req_diffs: list[str],
    output_path: str = "outputs/hadolint_rules.txt",
) -> str:
    """Map Dockerfile-related CIS differences to Hadolint rule IDs and write to a TEXT file."""
    has_no_name_diff = not name_diffs or name_diffs == [NO_NAME_DIFF_MSG]
    has_no_req_diff = not req_diffs or req_diffs == [NO_REQ_DIFF_MSG]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if has_no_name_diff and has_no_req_diff:
        out_file.write_text(NO_DIFFERENCES_FOUND + "\n", encoding="utf-8")
        return str(out_file)

    combined_lines = []
    if not has_no_name_diff:
        combined_lines.extend(name_diffs)
    if not has_no_req_diff:
        combined_lines.extend(req_diffs)

    combined_text = "\n".join(combined_lines).lower()
    mapped_rules: list[str] = []
    for keywords, rules in CIS_TO_HADOLINT_RULES:
        if any(kw in combined_text for kw in keywords):
            for rule in rules:
                if rule not in mapped_rules:
                    mapped_rules.append(rule)

    if not mapped_rules:
        out_file.write_text(NO_MAPPING_FOUND + "\n", encoding="utf-8")
    else:
        out_file.write_text("\n".join(mapped_rules) + "\n", encoding="utf-8")

    return str(out_file)


def _default_hadolint_runner(cmd: list[str]) -> subprocess.CompletedProcess:
    """Execute hadolint via subprocess."""
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _discover_dockerfiles(extract_dir: Path) -> list[Path]:
    """Find Dockerfile targets inside an extracted zip directory."""
    candidates = [
        p for p in extract_dir.rglob("*")
        if p.is_file() and ("dockerfile" in p.name.lower())
    ]
    if not candidates:
        candidates = [p for p in extract_dir.rglob("*") if p.is_file()]
    return sorted(candidates)


def run_hadolint_on_zip(
    rules_file_path: str,
    dockerfiles_zip_path: str,
    command_runner: Optional[Callable[[list[str]], subprocess.CompletedProcess]] = None,
) -> pd.DataFrame:
    """Run Hadolint on all Dockerfiles inside dockerfiles.zip and return results as a DataFrame."""
    rules_path = Path(rules_file_path).expanduser().resolve()
    zip_path = Path(dockerfiles_zip_path).expanduser().resolve()

    if not rules_path.exists():
        raise FileNotFoundError(f"Rules file not found: {rules_path}")
    if not zip_path.exists():
        raise FileNotFoundError(f"Dockerfiles zip not found: {zip_path}")

    rules_lines = [
        line.strip() for line in rules_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    run_all_rules = (
        not rules_lines
        or rules_lines == [NO_DIFFERENCES_FOUND]
        or rules_lines == [NO_MAPPING_FOUND]
    )
    allowed_rules = set() if run_all_rules else set(rules_lines)

    runner = command_runner or _default_hadolint_runner
    aggregated: Counter[tuple[str, str, str]] = Counter()

    def _is_macos_metadata(entry_name: str) -> bool:
        parts = entry_name.replace("\\", "/").split("/")
        return any(p.lower() == "__macosx" or p.startswith("._") for p in parts)

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_infos = [
            info for info in zf.infolist()
            if not info.is_dir() and not _is_macos_metadata(info.filename)
        ]
        dockerfile_infos = [
            info for info in all_infos if "dockerfile" in Path(info.filename).name.lower()
        ]
        target_infos = dockerfile_infos if dockerfile_infos else all_infos

    total_files = len(target_infos)
    batch_size = 100
    batches = [target_infos[i : i + batch_size] for i in range(0, total_files, batch_size)]
    max_workers = 1 if command_runner is not None else min(8, os.cpu_count() or 4)

    print(
        f"[Task-3] Scanning {total_files} Dockerfile(s) in {len(batches)} batch(es) "
        f"(workers={max_workers})...",
        flush=True,
    )

    def _scan_batch(batch_infos: list[zipfile.ZipInfo]) -> Counter[tuple[str, str, str]]:
        local_counts: Counter[tuple[str, str, str]] = Counter()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            resolved_tmp = tmp_path.resolve()
            extracted_files: list[Path] = []
            with zipfile.ZipFile(zip_path, "r") as zf:
                for info in batch_infos:
                    out = Path(zf.extract(info, tmp_path))
                    if out.is_file():
                        extracted_files.append(out)

            if not extracted_files:
                return local_counts

            cmd = ["hadolint", "--format", "json", *[str(p) for p in extracted_files]]
            proc = runner(cmd)
            stdout = (proc.stdout or "").strip()
            if not stdout:
                return local_counts

            try:
                findings = json.loads(stdout)
            except json.JSONDecodeError:
                return local_counts

            if not isinstance(findings, list):
                return local_counts

            default_rel = extracted_files[0].relative_to(tmp_path).as_posix()
            for finding in findings:
                rule_id = str(finding.get("code", "")).strip()
                severity = str(finding.get("level", "info")).strip()
                if not rule_id:
                    continue
                if not run_all_rules and rule_id not in allowed_rules:
                    continue

                raw_file = finding.get("file")
                if raw_file:
                    try:
                        rel_path = Path(raw_file).resolve().relative_to(resolved_tmp).as_posix()
                    except ValueError:
                        rel_path = str(raw_file)
                else:
                    rel_path = default_rel

                local_counts[(rel_path, severity, rule_id)] += 1
        return local_counts

    completed_files = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_scan_batch, b): len(b) for b in batches}
        for idx, future in enumerate(as_completed(futures), start=1):
            aggregated.update(future.result())
            completed_files += futures[future]
            if idx % 25 == 0 or idx == len(batches):
                print(
                    f"[Task-3] Progress: {completed_files}/{total_files} Dockerfile(s) scanned",
                    flush=True,
                )

    rows = [
        {
            "FilePath": file_path,
            "DefaultSeverity": severity,
            "RULEID": rule_id,
            "COUNT": count,
        }
        for (file_path, severity, rule_id), count in sorted(aggregated.items())
    ]

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def generate_csv_report(
    df: pd.DataFrame, output_path: str = "outputs/hadolint_report.csv"
) -> str:
    """Write the Hadolint scan DataFrame to a CSV file with required headers."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ordered = df.reindex(columns=CSV_COLUMNS)
    ordered.to_csv(out_file, index=False)
    return str(out_file)
