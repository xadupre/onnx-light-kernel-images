# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise release asset validation and upload steps."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestReleaseArtifactLicense(unittest.TestCase):
    def test_license_checked_in_each_archive_format(self):
        license_text = (_REPO_ROOT / "LICENSE").read_bytes()
        cpp_member = "onnx-light-kernel-images-cpp/LICENSE"
        for filename, member in (
            ("sdk.tar.gz", cpp_member),
            ("sdk.zip", cpp_member),
            ("package.whl", "onnx_light_kernel_images-0.2.13.dist-info/licenses/LICENSE"),
        ):
            for case, payload in (
                ("valid", license_text),
                ("missing", None),
                ("modified", b"wrong license"),
            ):
                with (
                    self.subTest(filename=filename, case=case),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    artifact = Path(directory) / filename
                    if filename.endswith(".tar.gz"):
                        with tarfile.open(artifact, "w:gz") as archive:
                            if payload is not None:
                                entry = tarfile.TarInfo(member)
                                entry.size = len(payload)
                                archive.addfile(entry, io.BytesIO(payload))
                    else:
                        with zipfile.ZipFile(artifact, "w") as archive:
                            if payload is not None:
                                archive.writestr(member, payload)
                            if filename.endswith(".whl"):
                                archive.writestr(
                                    member.removesuffix("LICENSE") + "LICENSES-NATIVE.txt",
                                    (_REPO_ROOT / "LICENSES-NATIVE.txt").read_bytes(),
                                )
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(_REPO_ROOT / "tools" / "check_release_license.py"),
                            str(artifact),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if payload == license_text:
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(filename, result.stderr)

    def test_wheel_requires_the_native_license_notices(self):
        prefix = "onnx_light_kernel_images-0.2.13.dist-info/licenses/"
        for native_notice in (None, b"wrong notice"):
            with self.subTest(native_notice=native_notice), tempfile.TemporaryDirectory() as tmp:
                wheel = Path(tmp) / "package.whl"
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr(prefix + "LICENSE", (_REPO_ROOT / "LICENSE").read_bytes())
                    if native_notice is not None:
                        archive.writestr(prefix + "LICENSES-NATIVE.txt", native_notice)
                result = subprocess.run(
                    [
                        sys.executable,
                        str(_REPO_ROOT / "tools" / "check_release_license.py"),
                        str(wheel),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("LICENSES-NATIVE.txt", result.stderr)


@unittest.skipUnless(
    os.name == "posix" and shutil.which("bash"), "a POSIX shell is required for the CLI double"
)
class TestReleaseWorkflows(unittest.TestCase):
    def test_manylinux_release_wheels(self):
        workflow = (_REPO_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text()
        for arch in ("x86_64", "aarch64"):
            with self.subTest(arch=arch):
                self.assertRegex(
                    workflow,
                    rf"- artifact_suffix: linux-{arch}\n\s+runs-on: [^\n]+\n"
                    rf"\s+manylinux_image: quay\.io/pypa/manylinux_2_28_{arch}"
                    r"@sha256:[a-f0-9]{64}\n",
                )
        manylinux, upload = workflow.split("- name: Build and verify manylinux wheel", 1)[
            1
        ].split("- name: Upload artifact", 1)
        steps = (
            "python tools/onnx_light_version.py --install-wheel",
            "python -m build --no-isolation --wheel --outdir /tmp/unrepaired",
            'auditwheel repair --plat "${AUDITWHEEL_PLAT}" --only-plat',
            "python tools/check_release_license.py",
            "python tools/wheel_sbom.py check",
            "python -m pip install --no-deps --no-index",
            "register_image_kernels()",
        )
        positions = [manylinux.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("--exclude=liblib_onnx_{core,kernels,proto,threads}.so", manylinux)
        self.assertIn("--wheel-dir wheelhouse /tmp/unrepaired/*.whl", manylinux)
        self.assertIn("path: ./wheelhouse/*.whl", upload)

    def test_macos_universal_wheels(self):
        workflow = (_REPO_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text()
        self.assertIn("macos-universal2", workflow.split("python-version:", 1)[0])
        self.assertIn(
            "- artifact_suffix: macos-universal2\n"
            "            runs-on: macos-latest\n"
            "            archflags: -arch arm64 -arch x86_64\n"
            '            deployment_target: "13.0"',
            workflow,
        )
        self.assertIn("ARCHFLAGS: ${{ matrix.archflags }}", workflow)
        self.assertIn("MACOSX_DEPLOYMENT_TARGET: ${{ matrix.deployment_target }}", workflow)
        self.assertIn("python -m build --no-isolation --wheel --outdir wheelhouse", workflow)
        self.assertLess(
            workflow.index("name: Build wheel"),
            workflow.index("python tools/wheel_sbom.py check wheelhouse/*.whl"),
        )
        self.assertLess(
            workflow.index("python tools/wheel_sbom.py check wheelhouse/*.whl"),
            workflow.index("name: Upload artifact"),
        )
        self.assertIn("python -m pip install --no-deps --no-index wheelhouse/*.whl", workflow)
        self.assertIn('cd "${RUNNER_TEMP}"', workflow)
        self.assertIn(
            "from onnx_light_kernel_images.onnx_py._imgpykernels "
            "import register_image_kernels; register_image_kernels()",
            workflow,
        )

    def test_extension_runtime_paths(self):
        cmake = (_REPO_ROOT / "CMakeLists.txt").read_text()
        runtime_paths = cmake.split("  # Set RPATH", 1)[1].split(
            "  install(TARGETS _imgpykernels", 1
        )[0]
        linux_wheel_rpath = "$ORIGIN;$ORIGIN/../../onnx_light/onnx_py"
        image_paths = cmake.split("    set(_img_install_rpath", 1)[1].split(
            "    set_target_properties", 1
        )[0]
        for apple, runtime_dir, expected in (
            ("TRUE", "", "@loader_path;@loader_path/../../onnx_light/onnx_py"),
            ("FALSE", "", "$ORIGIN"),
            ("FALSE", "/build/runtime", linux_wheel_rpath),
        ):
            with (
                self.subTest(apple=apple, runtime_dir=runtime_dir),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                (root / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 3.15)\n"
                    "project(runtime_paths NONE)\n"
                    "add_library(_imgpykernels INTERFACE)\n"
                    f"set(APPLE {apple})\n"
                    "set(UNIX TRUE)\n"
                    f'set(_onnx_light_runtime_dir "{runtime_dir}")\n'
                    f"set(_img_install_rpath{image_paths}"
                    f"# Set RPATH{runtime_paths}\n"
                    "get_target_property(rpath _imgpykernels INSTALL_RPATH)\n"
                    'file(WRITE "${CMAKE_BINARY_DIR}/rpath.txt" "${rpath}")\n'
                )
                result = subprocess.run(
                    ["cmake", "-S", str(root), "-B", str(root / "build")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((root / "build" / "rpath.txt").read_text(), expected)

    def test_release_notes_and_uploads(self):
        for workflow, assets in (
            (
                "build_release_cpp.yml",
                [
                    "cpp-linux-x86_64/onnx-light-kernel-images-cpp-linux-x86_64.tar.gz",
                    "cpp-windows-AMD64/onnx-light-kernel-images-cpp-windows-AMD64.zip",
                ],
            ),
            (
                "build_release_wheel.yml",
                [
                    "wheel-linux-x86_64-py3.12/images-cp312-cp312-manylinux_2_28_x86_64.whl",
                    "wheel-linux-aarch64-py3.13/images-cp313-cp313-manylinux_2_28_aarch64.whl",
                    "wheel-windows-AMD64-py3.13/images-cp313-cp313-win_amd64.whl",
                ],
            ),
        ):
            path = _REPO_ROOT / ".github" / "workflows" / workflow
            script = textwrap.dedent(path.read_text().rsplit("        run: |\n", 1)[1])
            for state, input_tag in (
                ("missing", ""),
                ("existing", "refs/tags/0.1.0"),
                ("concurrent", "0.1.0"),
                ("failure", ""),
                ("single-artifact", ""),
                ("no-artifacts", ""),
            ):
                with (
                    self.subTest(workflow=workflow, state=state),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    if state == "no-artifacts":
                        paths = []
                    elif state == "single-artifact":
                        paths = [f"release-artifacts/{Path(assets[0]).name}"]
                    else:
                        paths = [f"release-artifacts/{asset}" for asset in assets]
                    for relative in paths:
                        artifact = root / relative
                        artifact.parent.mkdir(parents=True)
                        artifact.touch()
                    gh = root / "gh"
                    gh.write_text(
                        f"#!{sys.executable}\n"
                        "import json, os, sys\n"
                        "from pathlib import Path\n"
                        "log = Path(os.environ['GH_TEST_LOG'])\n"
                        "calls = log.read_text().splitlines() if log.exists() else []\n"
                        "with log.open('a') as stream:\n"
                        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                        "state = os.environ['GH_TEST_STATE']\n"
                        "command = sys.argv[2]\n"
                        "if command == 'view':\n"
                        "    sys.exit(0 if state == 'existing' or "
                        "(state == 'concurrent' and calls) else 1)\n"
                        "if command == 'create':\n"
                        "    sys.exit(1 if state in ('concurrent', 'failure') else 0)\n"
                    )
                    gh.chmod(0o755)
                    log = root / "calls.jsonl"
                    result = subprocess.run(
                        ["bash", "-e", "-c", script],
                        cwd=root,
                        env={
                            **os.environ,
                            "PATH": directory + os.pathsep + os.environ["PATH"],
                            "GH_TEST_LOG": str(log),
                            "GH_TEST_STATE": state,
                            "INPUT_TAG": input_tag,
                            "GITHUB_REF_NAME": "0.1.0",
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    calls = (
                        [json.loads(line) for line in log.read_text().splitlines()]
                        if log.exists()
                        else []
                    )
                    if state == "no-artifacts":
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("were downloaded", result.stdout)
                        self.assertEqual(calls, [])
                        continue
                    if state == "failure":
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse(any(call[1] == "upload" for call in calls))
                        continue
                    self.assertEqual(
                        result.returncode,
                        0,
                        f"stderr:\n{result.stderr}\n\nstdout:\n{result.stdout}",
                    )
                    self.assertTrue(all(call[2] == "0.1.0" for call in calls))
                    if state == "existing":
                        self.assertFalse(any(call[1] == "create" for call in calls))
                    else:
                        create = next(call for call in calls if call[1] == "create")
                        self.assertIn("--generate-notes", create)
                        self.assertIn("--verify-tag", create)
                    self.assertEqual(calls[-1][:3], ["release", "upload", "0.1.0"])
                    self.assertCountEqual(calls[-1][3:], [*paths, "--clobber"])


if __name__ == "__main__":
    unittest.main()
