# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check release metadata and the matching onnx-light runtime dependency."""

import os
import runpy
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from onnx_light_kernel_images import __version__

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestPackageMetadata(unittest.TestCase):
    def test_documentation_version(self):
        config = runpy.run_path(str(_REPO_ROOT / "docs" / "conf.py"))
        self.assertEqual(config["release"], __version__)
        self.assertIn(
            "Version: |release|",
            (_REPO_ROOT / "docs" / "index.rst").read_text(),
        )

    def test_release_version(self):
        self.assertEqual(__version__, "0.2.16")
        for filename, declaration in (
            ("CHANGELOGS.md", f"## [{__version__}]"),
            ("pyproject.toml", f'version = "{__version__}"'),
            ("setup.py", f'version="{__version__}"'),
            (
                "CMakeLists.txt",
                f"project(onnx_light_kernel_images VERSION {__version__} LANGUAGES CXX)",
            ),
        ):
            with self.subTest(filename=filename):
                self.assertIn(declaration, (_REPO_ROOT / filename).read_text())

    def test_onnx_light_dependency(self):
        metadata = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())
        self.assertIn("onnx-light==0.2.16", metadata["project"]["dependencies"])
        self.assertIn("onnx-light==0.2.16", metadata["build-system"]["requires"])
        for filename in (
            "cq_asan_ubsan.yml",
            "cq_pixi.yml",
        ):
            with self.subTest(workflow=filename):
                self.assertIn(
                    'pip install "onnx-light==${ONNX_LIGHT_VERSION}"',
                    (_REPO_ROOT / ".github" / "workflows" / filename).read_text(),
                )
        self.assertIn(
            "Install onnx-light==${ONNX_LIGHT_VERSION} before building the Python extension.",
            (_REPO_ROOT / "cmake" / "OnnxLightPython.cmake").read_text(),
        )

    def test_core_ci_uses_full_runtime_without_build_isolation(self):
        workflow = (_REPO_ROOT / ".github" / "workflows" / "ci_core.yml").read_text()
        for wheel in (
            "onnx_light-${ONNX_LIGHT_VERSION}-cp313-cp313-win_amd64.whl",
            (
                "onnx_light-${ONNX_LIGHT_VERSION}-cp313-cp313-"
                "manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
            ),
        ):
            with self.subTest(wheel=wheel):
                self.assertIn(wheel, workflow)
        self.assertIn("releases/download/${ONNX_LIGHT_VERSION}/", workflow)
        self.assertIn("Install Python build dependencies", workflow)
        self.assertEqual(workflow.count("pip install --no-build-isolation"), 2)

    def test_hardening_ci_uses_full_runtime_without_build_isolation(self):
        workflow = (_REPO_ROOT / ".github" / "workflows" / "cq_hardening.yml").read_text()
        runtime = workflow.index("- name: Install onnx-light Python runtime")
        dependencies = workflow.index("- name: Install Python build dependencies")
        build = workflow.index("- name: Build and install package")
        self.assertLess(runtime, dependencies)
        self.assertLess(dependencies, build)
        self.assertIn(
            "https://github.com/xadupre/onnx-light/releases/download/${ONNX_LIGHT_VERSION}/"
            "onnx_light-${ONNX_LIGHT_VERSION}-cp313-cp313-"
            "manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            workflow[runtime:dependencies],
        )
        for requirement in ('"cmake>=4.0"', '"scikit-build-core>=0.3.3"', '"nanobind>=1.3.2"'):
            self.assertIn(requirement, workflow[dependencies:build])
        self.assertIn("pip install --no-build-isolation", workflow[build:])
        self.assertIn("cmake.define.ONNX_HARDENING=ON", workflow[build:])

    def test_release_wheel_discovery(self):
        for filename in (
            "ci_core.yml",
            "docs.yml",
            "build_release_wheel.yml",
            "cq_hardening.yml",
            "cq_asan_ubsan.yml",
            "cq_pixi.yml",
        ):
            with self.subTest(workflow=filename):
                workflow = (_REPO_ROOT / ".github" / "workflows" / filename).read_text()
                read_version = "python tools/onnx_light_version.py --github-env"
                self.assertIn(read_version, workflow)
                self.assertNotIn("0.2.13", workflow)
                self.assertNotIn("0.2.15", workflow)
                self.assertNotIn("0.2.16", workflow)
                install = (
                    "python -m pip install --upgrade pip build"
                    if filename == "build_release_wheel.yml"
                    else "- name: Install onnx-light Python runtime"
                )
                self.assertLess(workflow.index(read_version), workflow.index(install))

    def test_acq_runtime_library_paths(self):
        for filename in ("cq_hardening.yml", "cq_asan_ubsan.yml"):
            with self.subTest(workflow=filename):
                workflow = (_REPO_ROOT / ".github" / "workflows" / filename).read_text()
                setup, build = workflow.split("      - name: Build and install package", 1)
                self.assertIn('Path(get_cpp_build_info()["library_dir"])', setup)
                self.assertIn('library_dir.parent.parent / "onnx_light.libs"', setup)
                self.assertIn('env.write(f"LD_LIBRARY_PATH={os.pathsep.join(paths)}\\n")', setup)
                self.assertIn("cmake.define.ONNX_LIGHT_KERNEL_IMAGES_BUILD_TESTS=ON", build)

    def test_pixi_runtime_setup(self):
        workflow = (_REPO_ROOT / ".github" / "workflows" / "cq_pixi.yml").read_text()
        install = 'pixi run --environment default pip install "onnx-light==${ONNX_LIGHT_VERSION}"'
        configure = "pixi run --environment default python - <<'PY'"
        test = "pixi run --environment default test-python"
        self.assertLess(workflow.index(install), workflow.index(configure))
        self.assertLess(workflow.index(configure), workflow.index(test))
        self.assertIn('Path(get_cpp_build_info()["library_dir"])', workflow)
        self.assertIn('library_dir.parent.parent / "onnx_light.libs"', workflow)
        self.assertIn('os.environ.get("LD_LIBRARY_PATH", "")', workflow)
        self.assertIn('open(os.environ["GITHUB_ENV"], "a"', workflow)
        self.assertIn('env.write(f"LD_LIBRARY_PATH={os.pathsep.join(paths)}\\n")', workflow)

    def test_cpp_release_archive(self):
        self.assertIn(
            "https://github.com/xadupre/onnx-light/releases/download/${ONNX_LIGHT_VERSION}/"
            "${_onnx_light_archive}",
            (_REPO_ROOT / "CMakeLists.txt").read_text(),
        )

    def test_onnx_light_version_extraction(self):
        tool = _REPO_ROOT / "tools" / "onnx_light_version.py"
        cmake_module = _REPO_ROOT / "cmake" / "OnnxLightVersion.cmake"
        metadata = (_REPO_ROOT / "pyproject.toml").read_text()
        for version in ("0.2.16", "9.8.7", "0.2.4.1"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                pyproject = root / "pyproject.toml"
                pyproject.write_text(
                    metadata.replace("onnx-light==0.2.16", f"onnx-light=={version}")
                )
                (root / "cmake").mkdir()
                module = root / "cmake" / cmake_module.name
                module.write_text(cmake_module.read_text())
                script = root / "probe.cmake"
                script.write_text(
                    f'include("{module.as_posix()}")\n'
                    'message(STATUS "Detected release: ${ONNX_LIGHT_VERSION}")\n'
                )
                result = subprocess.run(
                    ["cmake", "-P", str(script)], capture_output=True, text=True, check=False
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"Detected release: {version}", result.stdout)
                result = subprocess.run(
                    [sys.executable, str(tool), "--pyproject", str(pyproject)],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), version)
                env_file = root / "github.env"
                env_file.write_text("EXISTING=value\n")
                subprocess.run(
                    [sys.executable, str(tool), "--pyproject", str(pyproject), "--github-env"],
                    env={**os.environ, "GITHUB_ENV": str(env_file)},
                    check=True,
                )
                self.assertEqual(
                    env_file.read_text(),
                    f"EXISTING=value\nONNX_LIGHT_VERSION={version}\n"
                    "PIP_FIND_LINKS=https://github.com/xadupre/onnx-light/"
                    f"releases/expanded_assets/{version}\n",
                )
                runtime_module = root / "cmake" / "OnnxLightPython.cmake"
                runtime_module.write_text(
                    (_REPO_ROOT / "cmake" / runtime_module.name).read_text()
                )
                (root / "onnx_light.py").write_text(
                    f"__version__ = {version!r}\n"
                    "def get_cpp_build_info():\n"
                    "    return dict(include_dir='/runtime/onnx_light', "
                    "core_library='/runtime/core.so', proto_library='/runtime/proto.so', "
                    "library_dir='/runtime')\n"
                )
                script.write_text(
                    f'set(Python_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
                    "set(WIN32 FALSE)\n"
                    f'include("{runtime_module.as_posix()}")\n'
                )
                result = subprocess.run(
                    ["cmake", "-P", str(script)],
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_onnx_light_invalid_pins(self):
        tool = _REPO_ROOT / "tools" / "onnx_light_version.py"
        module = _REPO_ROOT / "cmake" / "OnnxLightVersion.cmake"
        for runtime, build in (
            ("onnx-light==0.2.13", "onnx-light==0.2.14"),
            ("onnx-light>=0.2.13", "onnx-light==0.2.13"),
            ("onnx-light==0.2.13", "onnx-light"),
            ("numpy>=2.1", "onnx-light==0.2.13"),
        ):
            with (
                self.subTest(runtime=runtime, build=build),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                pyproject = root / "pyproject.toml"
                pyproject.write_text(
                    f'[project]\ndependencies = ["{runtime}"]\n'
                    f'[build-system]\nrequires = ["{build}"]\n'
                )
                (root / "cmake").mkdir()
                copied_module = root / "cmake" / module.name
                copied_module.write_text(module.read_text())
                for command in (
                    [sys.executable, str(tool), "--pyproject", str(pyproject)],
                    ["cmake", "-P", str(copied_module)],
                ):
                    result = subprocess.run(command, capture_output=True, text=True, check=False)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("onnx-light", result.stderr)

    def test_python_runtime_version_check(self):
        module = _REPO_ROOT / "cmake" / "OnnxLightPython.cmake"
        for version in (
            "0.2.3",
            "0.2.4",
            "0.2.4.1",
            "0.2.4.2",
            "0.2.5",
            "0.2.5.dev0",
            "0.2.6",
            "0.2.7",
            "0.2.13",
            "0.2.15",
            "0.2.16",
        ):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "onnx_light.py").write_text(
                    f"__version__ = {version!r}\n"
                    "def get_cpp_build_info():\n"
                    "    if __version__ != '0.2.16':\n"
                    "        raise RuntimeError('Version must be checked before build info')\n"
                    "    return dict(include_dir='/runtime/onnx_light', "
                    "core_library='/runtime/core.so', proto_library='/runtime/proto.so', "
                    "library_dir='/runtime')\n",
                    encoding="utf-8",
                )
                script = root / "probe.cmake"
                script.write_text(
                    f'set(Python_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
                    "set(WIN32 FALSE)\n"
                    f'include("{module.as_posix()}")\n'
                    'message(STATUS "Detected runtime: ${_onnx_light_runtime_dir}")\n',
                    encoding="utf-8",
                )
                result = subprocess.run(
                    ["cmake", "-P", str(script)],
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if version == "0.2.16":
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("Detected runtime: /runtime", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Expected onnx-light==0.2.16, found {version}", result.stderr)
                    self.assertIn(
                        "Install onnx-light==0.2.16 before building the Python extension.",
                        " ".join(result.stderr.split()),
                    )
                    self.assertNotIn("Version must be checked before build info", result.stderr)

    def test_cmake_minimum_version(self):
        metadata = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())
        self.assertNotIn("cmake>=4.0", metadata["build-system"]["requires"])
        self.assertIn(
            "cmake_minimum_required(VERSION 4.0)",
            (_REPO_ROOT / "CMakeLists.txt").read_text(),
        )
        pixi = tomllib.loads((_REPO_ROOT / "pixi.toml").read_text())
        self.assertEqual(pixi["dependencies"]["cmake"], ">=4.0")
        core_workflow = (_REPO_ROOT / ".github" / "workflows" / "ci_core.yml").read_text()
        cmake_setup = 'python -m pip install "cmake>=4.0"'
        build = core_workflow.index("pip install --no-build-isolation -C build-dir=build")
        self.assertLess(core_workflow.index(cmake_setup), build)
        for filename in (
            "build_release_cpp.yml",
            "ci_core.yml",
            "cpp_coverage_weekly.yml",
            "cq_fuzz.yml",
        ):
            with self.subTest(workflow=filename):
                self.assertIn(
                    '"cmake>=4.0"',
                    (_REPO_ROOT / ".github" / "workflows" / filename).read_text(),
                )

    def test_supported_python_versions(self):
        project = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["requires-python"], ">=3.12")
        self.assertIn(
            'python-version: ["3.12", "3.13"]',
            (_REPO_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text(),
        )

    def test_python_binding_abi_requires_explicit_metadata_or_override(self):
        abi_module = _REPO_ROOT / "cmake" / "OnnxLightPythonABI.cmake"
        cases = (
            ({}, "", None),
            ({"python_stable_abi": "unknown"}, "", None),
            ({"python_stable_abi": "ON"}, "", "ON"),
            ({"python_stable_abi": "OFF"}, "", "OFF"),
            ({"python_stable_abi": " on "}, "", "ON"),
            ({}, "ON", "ON"),
            ({}, "OFF", "OFF"),
        )
        for metadata, override, expected in cases:
            with (
                self.subTest(metadata=metadata, override=override),
                tempfile.TemporaryDirectory() as d,
            ):
                root = Path(d)
                (root / "onnx_light.py").write_text(
                    f"def get_cpp_build_info():\n    return {metadata!r}\n",
                    encoding="utf-8",
                )
                script = root / "probe.cmake"
                script.write_text(
                    f'set(Python_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
                    f'set(ONNX_LIGHT_KERNEL_IMAGES_PYTHON_STABLE_ABI "{override}")\n'
                    f'include("{abi_module.as_posix()}")\n'
                    'message(STATUS "Detected ABI: ${_onnx_light_stable_abi}")\n',
                    encoding="utf-8",
                )
                result = subprocess.run(
                    ["cmake", "-P", str(script)],
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "Set ONNX_LIGHT_KERNEL_IMAGES_PYTHON_STABLE_ABI to ON or OFF.",
                        " ".join(result.stderr.split()),
                    )
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn(f"Detected ABI: {expected}", result.stdout)


if __name__ == "__main__":
    unittest.main()
