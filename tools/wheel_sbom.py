# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Generate the wheel SBOM and validate built wheel artifacts."""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = (
    "https://raw.githubusercontent.com/CycloneDX/specification/1.7/schema/bom-1.7.schema.json"
)


def pypi_purl(name: str, version: str) -> str:
    normalized_name = re.sub(r"[-_.]+", "-", name).lower()
    return f"pkg:pypi/{normalized_name}@{quote(version, safe='')}"


def write_wheel_sbom(
    project_root: Path,
    output: Path,
    version: str,
    onnx_light: str,
    nanobind: str,
    *,
    bundled_onnx_light: str | None = None,
    openssl: str | None = None,
    openmp: str | None = None,
) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    bom = json.loads((project_root / "sbom.cdx.json").read_text(encoding="utf-8"))
    root = bom["metadata"]["component"]
    name = project["project"]["name"]
    version = str(Version(version))
    root.update(name=name, version=version, purl=pypi_purl(name, version))
    bundled = root["components"]
    binding = next(component for component in bundled if component["bom-ref"] == "nanobind")
    binding.update(version=nanobind, purl=pypi_purl("nanobind", nanobind))

    excluded = set()
    external = []
    for component in bom["components"]:
        ref = component["bom-ref"]
        if ref == "onnx-light":
            component["purl"] = "pkg:pypi/onnx-light"
            component.pop("version", None)
            if onnx_light:
                component.update(version=onnx_light, purl=pypi_purl("onnx-light", onnx_light))
            if bundled_onnx_light is not None:
                sdk = component.copy()
                sdk.update(
                    {
                        "bom-ref": "onnx-light-sdk",
                        "description": "onnx-light C++ SDK code linked into the wheel",
                        "purl": "pkg:pypi/onnx-light",
                    }
                )
                sdk.pop("version", None)
                if bundled_onnx_light:
                    sdk.update(
                        version=bundled_onnx_light,
                        purl=pypi_purl("onnx-light", bundled_onnx_light),
                    )
                bundled.append(sdk)
        elif ref == "openssl":
            if openssl is None:
                excluded.add(ref)
                continue
            if openssl:
                component["version"] = openssl
            component.pop("scope")
        elif ref == "openmp":
            if openmp is None:
                excluded.add(ref)
                continue
            if openmp:
                component["name"] = openmp
            component.pop("scope")
        external.append(component)
    bom["components"] = external
    for dependency in bom["dependencies"]:
        dependency["dependsOn"] = [ref for ref in dependency["dependsOn"] if ref not in excluded]
    if bundled_onnx_light is not None:
        root_dependency = next(d for d in bom["dependencies"] if d["ref"] == root["bom-ref"])
        root_dependency["dependsOn"].append("onnx-light-sdk")
        runtime_dependency = next(d for d in bom["dependencies"] if d["ref"] == "onnx-light")
        bom["dependencies"].append(
            {"ref": "onnx-light-sdk", "dependsOn": runtime_dependency["dependsOn"]}
        )
        runtime_dependency["dependsOn"] = []

    output.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")


def read_wheel_sbom(wheel: Path) -> bytes:
    """Verify the SBOM path and identity against the wheel's Core Metadata."""
    with ZipFile(wheel) as archive:
        paths = archive.namelist()
        metadata_paths = [
            path for path in paths if re.fullmatch(r"[^/]+\.dist-info/METADATA", path)
        ]
        if len(metadata_paths) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one .dist-info/METADATA")
        metadata_path = metadata_paths[0]
        sbom_path = f"{metadata_path.rsplit('/', 1)[0]}/sboms/sbom.cdx.json"
        if paths.count(sbom_path) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one {sbom_path}")
        metadata = BytesParser(policy=policy.default).parsebytes(archive.read(metadata_path))
        document = archive.read(sbom_path)

    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"{wheel.name}: METADATA lacks Name or Version")
    bom = json.loads(document)
    if bom["specVersion"] != "1.7":
        raise ValueError(f"{wheel.name}: expected CycloneDX 1.7")
    component = bom["metadata"]["component"]
    expected = name, version, pypi_purl(name, version)
    actual = component.get("name"), component.get("version"), component.get("purl")
    if actual != expected:
        raise ValueError(f"{wheel.name}: expected SBOM identity {expected!r}, got {actual!r}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("output", type=Path)
    generate.add_argument("version")
    generate.add_argument("onnx_light")
    generate.add_argument("nanobind")
    generate.add_argument("--bundled-onnx-light")
    generate.add_argument("--openssl")
    generate.add_argument("--openmp")
    check = commands.add_parser("check")
    check.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        write_wheel_sbom(
            ROOT,
            args.output,
            args.version,
            args.onnx_light,
            args.nanobind,
            bundled_onnx_light=args.bundled_onnx_light,
            openssl=args.openssl,
            openmp=args.openmp,
        )
    else:
        with TemporaryDirectory() as directory:
            sbom = Path(directory) / "sbom.cdx.json"
            for wheel in args.wheels:
                print(f"Checking {wheel.name}", flush=True)
                sbom.write_bytes(read_wheel_sbom(wheel))
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "check_jsonschema",
                        "--schemafile",
                        SCHEMA,
                        "--base-uri",
                        SCHEMA,
                        str(sbom),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
