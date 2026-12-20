# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Refresh PyPI CI locks with uv 0.14.0 (run from the repository root)."""

import subprocess
import tomllib
from pathlib import Path

LOCK_DIR = Path(".github/requirements")


def main():
    metadata = tomllib.loads(Path("pyproject.toml").read_text())
    project = metadata["project"]
    # The full onnx-light wheel is locked separately to exclude reduced wheels.
    backend = [
        req for req in metadata["build-system"]["requires"] if not req.startswith("onnx-light==")
    ]
    runtime = [req for req in project["dependencies"] if not req.startswith("onnx-light==")]
    runtime += ["numpy>=2.2", "ml-dtypes>=0.5.0", "openpyxl>=3.1"]
    native = ["cmake>=4.0", *backend]
    profiles = {
        "backend": backend,
        "cmake": ["cmake>=4.0"],
        "codespell": ["codespell==2.4.2"],
        "coverage": ["cmake>=4.0", "gcovr"],
        "dev": [*native, *runtime, *project["optional-dependencies"]["dev"]],
        "docs": [*native, *runtime, *project["optional-dependencies"]["docs"]],
        "release": [*native, *runtime, "build"],
        "ruff": ["ruff==0.15.20"],
        "source": [
            *native,
            *runtime,
            "scikit-build-core>=0.8",
            "nanobind>=3.0.1",
            "build",
            "setuptools",
            "pytest",
            "matplotlib",
            "onnxruntime",
            "pandas",
            "tqdm",
        ],
    }
    LOCK_DIR.mkdir(exist_ok=True)
    for profile, requirements in profiles.items():
        subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                "--universal",
                "--python-version=3.12",
                "--default-index=https://pypi.org/simple",
                "--only-binary=:all:",
                "--generate-hashes",
                "--no-annotate",
                "--custom-compile-command=python tools/lock_ci_requirements.py",
                "--output-file",
                str(LOCK_DIR / f"{profile}.txt"),
                "-",
            ],
            input="\n".join(requirements),
            text=True,
            check=True,
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    main()
