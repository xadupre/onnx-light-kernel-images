# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Read the pinned onnx-light release used by build and CI tooling."""

import argparse
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WHEEL_DIGESTS = _ROOT / ".github" / "requirements" / "onnx-light-wheels.toml"


def onnx_light_version(pyproject):
    with Path(pyproject).open("rb") as stream:
        metadata = tomllib.load(stream)
    versions = []
    for requirements in (
        metadata["project"]["dependencies"],
        metadata["build-system"]["requires"],
    ):
        pins = [
            requirement
            for requirement in requirements
            if re.match(r"onnx-light(?:[<>=!~\s;\[]|$)", requirement)
        ]
        if len(pins) != 1 or not re.fullmatch(r"onnx-light==[0-9]+(?:\.[0-9]+)+", pins[0]):
            raise ValueError("Expected one exact onnx-light release pin in each dependency list.")
        versions.append(pins[0].split("==")[1])
    if versions[0] != versions[1]:
        raise ValueError("Build and runtime onnx-light pins must match.")
    return versions[0]


def wheel_requirement(version, python_tag, platform, digests):
    if platform.startswith("macosx-"):
        wheel_platform = "macosx_13_0_universal2"
    elif platform in ("linux-x86_64", "linux-aarch64"):
        arch = platform.split("-", 1)[1]
        wheel_platform = f"manylinux_2_27_{arch}.manylinux_2_28_{arch}"
    else:
        wheel_platform = platform.replace("-", "_")
    tag = f"{python_tag}-{python_tag}-{wheel_platform}"
    digest = digests.get(version, {}).get(tag)
    if not digest or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError(f"No valid SHA-256 pin for the full onnx-light {version} wheel ({tag}).")
    url = f"https://github.com/xadupre/onnx-light/releases/download/{version}"
    return f"onnx-light @ {url}/onnx_light-{version}-{tag}.whl --hash=sha256:{digest}\n"


def install_wheel(version):
    if sys.implementation.name != "cpython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise ValueError("Full onnx-light wheels are pinned for standard CPython builds only.")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    with _WHEEL_DIGESTS.open("rb") as stream:
        requirement = wheel_requirement(
            version, tag, sysconfig.get_platform(), tomllib.load(stream)
        )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "onnx-light.txt"
        path.write_text(requirement, encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                "--require-hashes",
                "-r",
                str(path),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=_ROOT / "pyproject.toml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--github-env", action="store_true")
    mode.add_argument("--install-wheel", action="store_true")
    args = parser.parse_args()
    version = onnx_light_version(args.pyproject)
    if args.install_wheel:
        install_wheel(version)
    elif args.github_env:
        with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as stream:
            stream.write(f"ONNX_LIGHT_VERSION={version}\n")
            stream.write(
                "PIP_FIND_LINKS=https://github.com/xadupre/onnx-light/"
                f"releases/expanded_assets/{version}\n"
            )
    else:
        print(version)


if __name__ == "__main__":
    main()
