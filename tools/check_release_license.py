# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Verify that release archives contain the project's unmodified LICENSE."""

import argparse
import tarfile
import zipfile
from pathlib import Path

_CPP_LICENSE = "onnx-light-kernel-images-cpp/LICENSE"
_WHEEL_LICENSE = ".dist-info/licenses/LICENSE"


def read_license(artifact: Path) -> bytes:
    if artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact, "r:gz") as archive:
            member = archive.getmember(_CPP_LICENSE)
            if member.isfile() and (stream := archive.extractfile(member)) is not None:
                with stream:
                    return stream.read()
            raise ValueError(f"{_CPP_LICENSE} is not a regular file")
    if artifact.suffix in {".zip", ".whl"}:
        with zipfile.ZipFile(artifact) as archive:
            if artifact.suffix == ".zip":
                return archive.read(_CPP_LICENSE)
            paths = [
                name
                for name in archive.namelist()
                if name.count("/") == 2 and name.endswith(_WHEEL_LICENSE)
            ]
            if len(paths) != 1:
                raise ValueError(f"expected exactly one *{_WHEEL_LICENSE} file")
            return archive.read(paths[0])
    raise ValueError("expected a .tar.gz, .zip or .whl release artifact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    expected = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    for artifact in args.artifacts:
        try:
            if read_license(artifact) != expected:
                raise ValueError("embedded license does not match LICENSE")
        except (KeyError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
            parser.error(f"{artifact}: {exc}")
        print(f"{artifact}: LICENSE verified")


if __name__ == "__main__":
    main()
