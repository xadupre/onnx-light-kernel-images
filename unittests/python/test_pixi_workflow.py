# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check Pixi lockfile coverage and CI runtime selection."""

import re
import tomllib
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / ".github" / "workflows" / "cq_pixi.yml"


class TestPixiLock(unittest.TestCase):
    def test_lockfile_covers_manifest(self):
        manifest = tomllib.loads((_ROOT / "pixi.toml").read_text())
        platforms = set(manifest["workspace"]["platforms"])
        header, environments = (_ROOT / "pixi.lock").read_text().split("\nenvironments:\n", 1)
        self.assertEqual(set(re.findall(r"^- name: ([\w-]+)$", header, re.MULTILINE)), platforms)

        environments = environments.split("\npackages:\n", 1)[0]
        sections = re.split(r"^  ([\w-]+):\n", environments, flags=re.MULTILINE)[1:]
        locked = dict(zip(sections[::2], sections[1::2], strict=True))
        self.assertEqual(set(locked), set(manifest["environments"]))
        for name, section in locked.items():
            with self.subTest(environment=name):
                packages = section.split("    packages:\n", 1)[1]
                config = manifest["environments"][name]
                expected = platforms.intersection(config.get("platforms", platforms))
                for feature in config["features"]:
                    expected.intersection_update(
                        manifest["feature"][feature].get("platforms", platforms)
                    )
                self.assertEqual(
                    set(re.findall(r"^      ([\w-]+):\n      - ", packages, re.MULTILINE)),
                    expected,
                )
                # The full onnx-light wheel is installed separately using the pyproject pin.
                self.assertNotRegex(
                    packages, r"(?im)^      - (?:conda|pypi): .*/onnx[-_.]light[-=]"
                )


class TestPixiWorkflow(unittest.TestCase):
    def test_pixi_ci_uses_locked_environment_and_full_runtime(self):
        workflow = _WORKFLOW.read_text()
        runtime = workflow.index("python tools/onnx_light_version.py --install-wheel")
        build = workflow.index("pip install --no-build-isolation --no-deps --no-index")
        self.assertLess(runtime, build)
        self.assertLess(build, workflow.index("pytest --durations=10 unittests/python"))
        self.assertIn("activate-environment: ci-pixi", workflow[:runtime])
        self.assertIn("locked: true", workflow[:runtime])
        self.assertIn('Path(get_cpp_build_info()["library_dir"])', workflow[runtime:build])
        self.assertIn('library_dir.parent.parent / "onnx_light.libs"', workflow[runtime:build])
        self.assertIn('env.write(f"LD_LIBRARY_PATH={os.pathsep.join(paths)}\\n")', workflow)

    def test_windows_arm64_release_uses_locked_python_314_only(self):
        manifest = tomllib.loads((_ROOT / "pixi.toml").read_text())
        wheel = (_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text()
        matrix = wheel.split("      matrix:\n", 1)[1].split("\n    steps:", 1)[0]
        axes, includes = matrix.split("        include:\n", 1)
        self.assertNotIn("windows-ARM64", axes)
        self.assertIn('python-version: ["3.12", "3.13"]', axes)
        self.assertEqual(includes.count("artifact_suffix: windows-ARM64"), 1)
        self.assertIn(
            "- artifact_suffix: windows-ARM64\n"
            "            runs-on: windows-11-arm\n"
            '            python-version: "3.14"\n'
            "            pixi-environment: ci-release-3-14",
            includes,
        )
        self.assertIn("activate-environment: ${{ matrix.pixi-environment }}", wheel)
        self.assertNotIn("actions/setup-python@", wheel)
        env = manifest["environments"]["ci-release-3-14"]
        self.assertIn("py314", env["features"])
        self.assertEqual(manifest["feature"]["py314"]["platforms"], ["win-arm64"])
        self.assertEqual(
            manifest["feature"]["py314"]["dependencies"]["python"]["version"], "3.14.*"
        )


if __name__ == "__main__":
    unittest.main()
