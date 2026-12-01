"""Unit tests for Task-2 Comparator (3 tests, 1 per function)."""

from pathlib import Path
import yaml

from src.comparator import (
    NO_NAME_DIFF_MSG,
    NO_REQ_DIFF_MSG,
    compare_element_names,
    compare_element_requirements,
    load_yaml_files,
)


def test_load_yaml_files(tmp_path: Path) -> None:
    y1 = tmp_path / "doc1-kdes.yaml"
    y2 = tmp_path / "doc2-kdes.yaml"
    y1.write_text(
        yaml.safe_dump(
            [{"element1": [{"name": "Container User"}, {"requirements": ["4.1 Non-root user"]}]}]
        ),
        encoding="utf-8",
    )
    y2.write_text(
        yaml.safe_dump(
            [{"element1": [{"name": "Base Image"}, {"requirements": ["4.2 Trusted base image"]}]}]
        ),
        encoding="utf-8",
    )

    k1, k2 = load_yaml_files(str(y1), str(y2))
    assert k1 == {"Container User": ["4.1 Non-root user"]}
    assert k2 == {"Base Image": ["4.2 Trusted base image"]}


def test_compare_element_names(tmp_path: Path) -> None:
    k1 = {"Container User": ["req1"], "Base Image": ["req2"]}
    k2 = {"Container User": ["req1"], "Secrets": ["req3"]}

    diff_file = compare_element_names(k1, k2, output_path=str(tmp_path / "names_diff.txt"))
    lines = Path(diff_file).read_text(encoding="utf-8").splitlines()
    assert lines == ["Base Image", "Secrets"]

    same_file = compare_element_names(k1, k1, output_path=str(tmp_path / "names_same.txt"))
    assert Path(same_file).read_text(encoding="utf-8").strip() == NO_NAME_DIFF_MSG


def test_compare_element_requirements(tmp_path: Path) -> None:
    k1 = {"Container User": ["4.1 Create user"]}
    k2 = {"Container User": ["4.1 Create user", "4.1 Do not run as root"]}

    diff_file = compare_element_requirements(k1, k2, output_path=str(tmp_path / "reqs_diff.txt"))
    lines = Path(diff_file).read_text(encoding="utf-8").splitlines()
    assert lines == ["Container User,4.1 Do not run as root"]

    same_file = compare_element_requirements(k1, k1, output_path=str(tmp_path / "reqs_same.txt"))
    assert Path(same_file).read_text(encoding="utf-8").strip() == NO_REQ_DIFF_MSG
