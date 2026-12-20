# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check Pixi CI runtime selection."""

import tomllib
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


class TestPixiWorkflow(unittest.TestCase):
    def test_pixi_ci_uses_locked_environment_and_full_runtime(self):
        workflow = (_ROOT / ".github" / "workflows" / "cq_pixi.yml").read_text()
        runtime = workflow.index("python tools/onnx_light_version.py --install-wheel")
        build = workflow.index("pip install --no-build-isolation --no-deps --no-index")
        self.assertLess(runtime, build)
        self.assertLess(build, workflow.index("pytest --durations=10 unittests/python"))
        self.assertIn("activate-environment: ci-pixi", workflow[:runtime])
        self.assertIn("locked: true", workflow[:runtime])
        self.assertIn('Path(get_cpp_build_info()["library_dir"])', workflow[runtime:build])
        self.assertIn('library_dir.parent.parent / "onnx_light.libs"', workflow[runtime:build])
        self.assertIn('env.write(f"LD_LIBRARY_PATH={os.pathsep.join(paths)}\\n")', workflow)

    def test_windows_arm64_fallback_preserves_native_release_versions(self):
        manifest = tomllib.loads((_ROOT / "pixi.toml").read_text())
        wheel = (_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text()
        self.assertIn("win-arm64", manifest["workspace"]["platforms"])
        for minor in (12, 13):
            with self.subTest(minor=minor):
                feature = f"py3{minor}"
                env = manifest["environments"][f"ci-release-3-{minor}"]
                self.assertIn(feature, env["features"])
                self.assertNotIn("win-arm64", manifest["feature"][feature]["platforms"])
                self.assertIn(f'python-version: "3.{minor}"', wheel)
        fallback = wheel.split("- name: Install locked Python dependencies (Windows ARM64)", 1)[1]
        step = fallback.split("- name:", 1)[0]
        self.assertIn("if: matrix.artifact_suffix == 'windows-ARM64'", step)
        self.assertIn("--require-hashes", step)
        self.assertIn("matrix.artifact_suffix == 'windows-ARM64' && 'ci-cmake'", wheel)


if __name__ == "__main__":
    unittest.main()
