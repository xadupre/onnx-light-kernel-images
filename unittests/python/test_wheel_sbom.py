# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools.onnx_light_version import onnx_light_version
from tools.wheel_sbom import ROOT, read_wheel_sbom, write_wheel_sbom


class TestWheelSBOM(unittest.TestCase):
    def test_inventory_tracks_runtime_pin(self):
        pin = onnx_light_version(ROOT / "pyproject.toml")
        bom = json.loads((ROOT / "sbom.cdx.json").read_bytes())
        runtime = next(c for c in bom["components"] if c["bom-ref"] == "onnx-light")
        self.assertEqual(
            (runtime["version"], runtime["purl"]), (pin, f"pkg:pypi/onnx-light@{pin}")
        )
        self.assertIn("onnx-light", bom["dependencies"][0]["dependsOn"])

    def test_generate_and_check_wheel_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "Example_Package"\n', encoding="utf-8"
            )
            (root / "sbom.cdx.json").write_bytes((ROOT / "sbom.cdx.json").read_bytes())
            output = root / "wheel.cdx.json"
            write_wheel_sbom(root, output, "1.02.3rc1+local", "2.0", "3.1.0")
            document = output.read_bytes()
            bom = json.loads(document)
            component = bom["metadata"]["component"]
            self.assertEqual(component["purl"], "pkg:pypi/example-package@1.2.3rc1%2Blocal")
            bundled = {c["bom-ref"]: c for c in component["components"]}
            self.assertEqual(bundled["nanobind"]["version"], "3.1.0")
            self.assertIn("robin-map", bundled)
            self.assertNotIn("onnx-light-sdk", bundled)
            external = {c["bom-ref"]: c for c in bom["components"]}
            self.assertEqual(external["onnx-light"]["version"], "2.0")
            self.assertNotIn("openssl", external)
            self.assertNotIn("openmp", external)
            self.assertFalse(
                next(d for d in bom["dependencies"] if d["ref"] == "onnx-light")["dependsOn"]
            )

            wheel = root / "example_package-1.2.3rc1+local-1-py3-none-any.whl"
            dist = "example_package-1.2.3rc1+local.dist-info"
            for name, version, location, error in (
                ("Example_Package", "1.2.3rc1+local", dist, None),
                ("other", "1.2.3rc1+local", dist, "expected SBOM identity"),
                ("Example_Package", "1.2.3rc1", dist, "expected SBOM identity"),
                ("Example_Package", "1.2.3rc1+local", "other.dist-info", "expected exactly one"),
            ):
                with self.subTest(name=name, version=version, location=location):
                    with ZipFile(wheel, "w") as archive:
                        archive.writestr(
                            f"{dist}/METADATA", f"Name: {name}\nVersion: {version}\n"
                        )
                        archive.writestr(f"{location}/sboms/sbom.cdx.json", document)
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            read_wheel_sbom(wheel)
                    else:
                        self.assertEqual(read_wheel_sbom(wheel), document)

    def test_sdk_linkage_adds_only_selected_components(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "wheel.cdx.json"
            write_wheel_sbom(
                ROOT,
                output,
                "1.0",
                "2.0",
                "3.1.0",
                bundled_onnx_light="2.1",
                openssl="3.5.0",
                openmp="gomp",
            )
            bom = json.loads(output.read_bytes())
            bundled = {c["bom-ref"]: c for c in bom["metadata"]["component"]["components"]}
            external = {c["bom-ref"]: c for c in bom["components"]}
            self.assertEqual(external["onnx-light"]["version"], "2.0")
            self.assertEqual(external["onnx-light"]["purl"], "pkg:pypi/onnx-light@2.0")
            self.assertEqual(bundled["onnx-light-sdk"]["version"], "2.1")
            self.assertEqual(bundled["onnx-light-sdk"]["purl"], "pkg:pypi/onnx-light@2.1")
            self.assertEqual(external["openssl"]["version"], "3.5.0")
            self.assertEqual(external["openmp"]["name"], "gomp")
            dependencies = {d["ref"]: d["dependsOn"] for d in bom["dependencies"]}
            self.assertIn("onnx-light", dependencies["onnx-light-kernel-images"])
            self.assertIn("onnx-light-sdk", dependencies["onnx-light-kernel-images"])
            self.assertEqual(dependencies["onnx-light"], [])
            self.assertEqual(dependencies["onnx-light-sdk"], ["openssl", "openmp"])

    def test_sdk_linkage_without_version_or_native_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "wheel.cdx.json"
            write_wheel_sbom(ROOT, output, "1.0", "2.0", "3.1.0", bundled_onnx_light="")
            bom = json.loads(output.read_bytes())
            bundled = {c["bom-ref"]: c for c in bom["metadata"]["component"]["components"]}
            external = {c["bom-ref"]: c for c in bom["components"]}
            self.assertEqual(external["onnx-light"]["version"], "2.0")
            self.assertNotIn("version", bundled["onnx-light-sdk"])
            self.assertEqual(bundled["onnx-light-sdk"]["purl"], "pkg:pypi/onnx-light")
            self.assertEqual(
                next(d for d in bom["dependencies"] if d["ref"] == "onnx-light-sdk")["dependsOn"],
                [],
            )
