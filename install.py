"""Setup and PyInstaller build helper for demo and TA evaluation."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.check_call(cmd)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    requirements_file = project_root / "requirements.txt"

    if requirements_file.exists():
        run([sys.executable, "-m", "pip", "install", "-r", str(requirements_file)])

    # Build standalone executable using PyInstaller
    # onedir because torch is too big for --onefile, and transformers needs the metadata copied in
    metadata = ["transformers", "torch", "tokenizers", "safetensors", "huggingface-hub", "tqdm",
                "regex", "requests", "packaging", "filelock", "numpy", "pyyaml", "accelerate"]
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--onedir",
            "--name",
            "cis-docker-analyzer",
            "--collect-submodules",
            "transformers.models.gemma3",
            *[arg for pkg in metadata for arg in ("--copy-metadata", pkg)],
            str(project_root / "main.py"),
        ]
    )

    exe_name = "cis-docker-analyzer.exe" if platform.system() == "Windows" else "cis-docker-analyzer"
    binary_path = project_root / "dist" / "cis-docker-analyzer" / exe_name
    print("\nBuild complete!")
    print(f"Executable created at: {binary_path}")
    print("Run the binary with three inputs:")
    print(f"  {binary_path} <doc1.pdf> <doc2.pdf> <dockerfiles.zip>")


if __name__ == "__main__":
    main()
