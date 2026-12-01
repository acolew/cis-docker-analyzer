"""Task-2: Comparator module for diffing Task-1 YAML KDE files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

NO_NAME_DIFF_MSG = "NO DIFFERENCES IN REGARDS TO ELEMENT NAMES"
NO_REQ_DIFF_MSG = "NO DIFFERENCES IN REGARDS TO ELEMENT REQUIREMENTS"


def _normalize_kde_structure(raw_data: Any) -> dict[str, list[str]]:
    """Normalize Task-1 YAML structure into a mapping of {element_name: [requirements]}."""
    normalized: dict[str, list[str]] = {}
    if not raw_data:
        return normalized

    items = raw_data if isinstance(raw_data, list) else [raw_data]
    for entry in items:
        if not isinstance(entry, dict):
            continue

        # Handle {- element1: [{name: ...}, {requirements: [...]}]} or {element1: {name: ..., requirements: [...]}}
        if "name" in entry or "requirements" in entry:
            name = str(entry.get("name", "")).strip()
            reqs = [str(r).strip() for r in (entry.get("requirements") or []) if str(r).strip()]
            if name:
                normalized.setdefault(name, []).extend(reqs)
            continue

        for key, payload in entry.items():
            name = ""
            reqs: list[str] = []
            if isinstance(payload, list):
                for sub in payload:
                    if isinstance(sub, dict):
                        if "name" in sub and sub["name"] is not None:
                            name = str(sub["name"]).strip()
                        if "requirements" in sub and isinstance(sub["requirements"], list):
                            reqs.extend(str(r).strip() for r in sub["requirements"] if str(r).strip())
                    elif sub is not None and str(sub).strip():
                        reqs.append(str(sub).strip())
                if not name:
                    name = str(key).strip()
            elif isinstance(payload, dict):
                if payload.get("name") is not None:
                    name = str(payload["name"]).strip()
                if isinstance(payload.get("requirements"), list):
                    reqs.extend(str(r).strip() for r in payload["requirements"] if str(r).strip())
                if not name:
                    name = str(key).strip()
            else:
                name = str(key).strip()
                if isinstance(payload, str) and payload.strip():
                    reqs.append(payload.strip())

            if name:
                normalized.setdefault(name, []).extend(reqs)

    return normalized


def load_yaml_files(
    yaml1_path: str, yaml2_path: str
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Load the two YAML files produced by Task-1 and return normalized KDE mappings."""
    results: list[dict[str, list[str]]] = []
    for raw_path in (yaml1_path, yaml2_path):
        path = Path(raw_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"YAML file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        results.append(_normalize_kde_structure(data))

    return results[0], results[1]


def compare_element_names(
    kdes1: dict[str, list[str]],
    kdes2: dict[str, list[str]],
    output_path: str = "outputs/diff_element_names.txt",
) -> str:
    """Identify differences in KDE names between two documents and write to a TEXT file."""
    names1 = set(kdes1.keys())
    names2 = set(kdes2.keys())
    diff_names = sorted(names1.symmetric_difference(names2))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not diff_names:
        out_file.write_text(NO_NAME_DIFF_MSG + "\n", encoding="utf-8")
    else:
        out_file.write_text("\n".join(diff_names) + "\n", encoding="utf-8")

    return str(out_file)


def compare_element_requirements(
    kdes1: dict[str, list[str]],
    kdes2: dict[str, list[str]],
    output_path: str = "outputs/diff_element_requirements.txt",
) -> str:
    """Identify differing KDE requirements and dump as ``NAME,REQU`` lines to a TEXT file."""
    all_names = sorted(set(kdes1.keys()) | set(kdes2.keys()))
    diff_lines: list[str] = []

    for name in all_names:
        reqs1 = set(kdes1.get(name, []))
        reqs2 = set(kdes2.get(name, []))
        diff_reqs = sorted(reqs1.symmetric_difference(reqs2))
        for req in diff_reqs:
            clean_name = name.replace("\n", " ").strip()
            clean_req = req.replace("\n", " ").strip()
            diff_lines.append(f"{clean_name},{clean_req}")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not diff_lines:
        out_file.write_text(NO_REQ_DIFF_MSG + "\n", encoding="utf-8")
    else:
        out_file.write_text("\n".join(diff_lines) + "\n", encoding="utf-8")

    return str(out_file)
