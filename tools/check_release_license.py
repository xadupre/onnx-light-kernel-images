# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Verify that release archives contain their unmodified license files."""

import argparse
import tarfile
import zipfile
from pathlib import Path

_CPP_ROOT = "onnx-light-kernel-images-cpp"
_WHEEL_LICENSE_FILES = ("LICENSE", "LICENSES-NATIVE.txt")


def read_license(artifact: Path, filename: str) -> bytes:
    cpp_path = f"{_CPP_ROOT}/{filename}"
    if artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact, "r:gz") as archive:
            member = archive.getmember(cpp_path)
            if member.isfile() and (stream := archive.extractfile(member)) is not None:
                with stream:
                    return stream.read()
            raise ValueError(f"{cpp_path} is not a regular file")
    if artifact.suffix in {".zip", ".whl"}:
        with zipfile.ZipFile(artifact) as archive:
            if artifact.suffix == ".zip":
                return archive.read(cpp_path)
            suffix = f".dist-info/licenses/{filename}"
            paths = [
                name
                for name in archive.namelist()
                if name.count("/") == 2 and name.endswith(suffix)
            ]
            if len(paths) != 1:
                raise ValueError(f"expected exactly one *{suffix} file")
            return archive.read(paths[0])
    raise ValueError("expected a .tar.gz, .zip or .whl release artifact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for artifact in args.artifacts:
        filenames = _WHEEL_LICENSE_FILES if artifact.suffix == ".whl" else ("LICENSE",)
        try:
            for filename in filenames:
                if read_license(artifact, filename) != (root / filename).read_bytes():
                    raise ValueError(f"embedded license does not match {filename}")
        except (KeyError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
            parser.error(f"{artifact}: {exc}")
        print(f"{artifact}: {', '.join(filenames)} verified")


if __name__ == "__main__":
    main()
