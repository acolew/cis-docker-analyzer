"""Unit tests for Task-3 Executor (4 tests, 1 per function)."""

import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from src.comparator import NO_NAME_DIFF_MSG, NO_REQ_DIFF_MSG
from src.executor import (
    NO_DIFFERENCES_FOUND,
    NO_MAPPING_FOUND,
    generate_csv_report,
    load_diff_files,
    map_differences_to_hadolint_rules,
    run_hadolint_on_zip,
)


def test_load_diff_files(tmp_path: Path) -> None:
    f1 = tmp_path / "names.txt"
    f2 = tmp_path / "reqs.txt"
    f1.write_text("Container User\n", encoding="utf-8")
    f2.write_text("Container User,4.1 Ensure non-root user\n", encoding="utf-8")

    names, reqs = load_diff_files(str(f1), str(f2))
    assert names == ["Container User"]
    assert reqs == ["Container User,4.1 Ensure non-root user"]


def test_map_differences_to_hadolint_rules(tmp_path: Path) -> None:
    mapped = map_differences_to_hadolint_rules(
        ["Container User"],
        ["Container User,4.1 Ensure that a user for the container has been created"],
        output_path=str(tmp_path / "rules_mapped.txt"),
    )
    assert "DL3002" in Path(mapped).read_text(encoding="utf-8")

    no_diff = map_differences_to_hadolint_rules(
        [NO_NAME_DIFF_MSG],
        [NO_REQ_DIFF_MSG],
        output_path=str(tmp_path / "rules_nodiff.txt"),
    )
    assert Path(no_diff).read_text(encoding="utf-8").strip() == NO_DIFFERENCES_FOUND

    no_map = map_differences_to_hadolint_rules(
        ["Daemon Auditd"],
        ["Daemon Auditd,Configure auditd for Docker socket"],
        output_path=str(tmp_path / "rules_nomap.txt"),
    )
    assert Path(no_map).read_text(encoding="utf-8").strip() == NO_MAPPING_FOUND


def test_run_hadolint_on_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "dockerfiles.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("app/Dockerfile", "FROM ubuntu:latest\nADD app.tar.gz /app\n")

    rules_file = tmp_path / "hadolint_rules.txt"
    rules_file.write_text("DL3020\n", encoding="utf-8")

    fake_findings = [
        {"code": "DL3007", "level": "warning", "message": "Using latest"},
        {"code": "DL3020", "level": "error", "message": "Use COPY instead of ADD"},
    ]

    def fake_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout=json.dumps(fake_findings), stderr=""
        )

    df = run_hadolint_on_zip(str(rules_file), str(zip_path), command_runner=fake_cmd)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["FilePath", "DefaultSeverity", "RULEID", "COUNT"]
    assert list(df["RULEID"]) == ["DL3020"]
    assert int(df.iloc[0]["COUNT"]) == 1


def test_generate_csv_report(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [{"FilePath": "app/Dockerfile", "DefaultSeverity": "error", "RULEID": "DL3020", "COUNT": 2}]
    )
    csv_path = generate_csv_report(df, output_path=str(tmp_path / "report.csv"))
    content = Path(csv_path).read_text(encoding="utf-8").splitlines()
    assert content[0] == "FilePath,DefaultSeverity,RULEID,COUNT"
    assert content[1] == "app/Dockerfile,error,DL3020,2"
