# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check Pixi lockfile coverage and CI runtime selection."""

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / ".github" / "workflows" / "cq_pixi.yml"


class TestPixiLock(unittest.TestCase):
    def test_locked_install(self):
        setup = _WORKFLOW.read_text().split("      - name: Set up Pixi\n", 1)[1]
        self.assertIn("          locked: true\n", setup.split("      - name:", 1)[0])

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
                self.assertEqual(
                    set(re.findall(r"^      ([\w-]+):\n      - ", packages, re.MULTILINE)),
                    platforms,
                )
                # The full onnx-light wheel is installed separately using the pyproject pin.
                self.assertNotRegex(
                    packages, r"(?im)^      - (?:conda|pypi): .*/onnx[-_.]light[-=]"
                )


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "a POSIX shell is required")
class TestPixiWorkflow(unittest.TestCase):
    def test_full_runtime_for_pixi_python(self):
        workflow = _WORKFLOW.read_text()
        read_version = workflow.split(
            "      - name: Read onnx-light version from pyproject.toml\n", 1
        )[1]
        command = shlex.split(read_version.splitlines()[0].removeprefix("        run: "))
        self.assertEqual(command[:4], ["pixi", "run", "--environment", "default"])
        self.assertEqual(command[4], "python")
        with tempfile.TemporaryDirectory() as directory:
            github_env = Path(directory) / "github-env"
            subprocess.run(
                [sys.executable, *command[5:]],
                env={**os.environ, "GITHUB_ENV": str(github_env)},
                cwd=_ROOT,
                check=True,
            )
            version = dict(line.split("=", 1) for line in github_env.read_text().splitlines())[
                "ONNX_LIGHT_VERSION"
            ]
        metadata = tomllib.loads((_ROOT / "pyproject.toml").read_text())
        self.assertIn(f"onnx-light=={version}", metadata["project"]["dependencies"])
        self.assertIn(f"onnx-light=={version}", metadata["build-system"]["requires"])

        install = workflow.split("      - name: Install onnx-light Python runtime\n", 1)[1]
        install = install.split("          pixi run --environment default python - <<'PY'", 1)[0]
        commands = "\n".join(line[10:] for line in install.splitlines()[1:])
        for tag in ("cp312", "cp313", "cp314"):
            with self.subTest(tag=tag):
                result = subprocess.run(
                    [
                        "bash",
                        "-e",
                        "-c",
                        'pixi() { if [ "$4" = python ]; then echo "$TAG"; '
                        'else printf "%s\\n" "$*"; fi; }\n' + commands,
                    ],
                    env={**os.environ, "TAG": tag, "ONNX_LIGHT_VERSION": version},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.splitlines(),
                    [
                        "run --environment default pip install --force-reinstall --no-deps "
                        f"https://github.com/xadupre/onnx-light/releases/download/{version}/"
                        f"onnx_light-{version}-{tag}-{tag}-"
                        "manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                        f"run --environment default pip install onnx-light=={version}",
                    ],
                )
        self.assertIn("pip install --no-build-isolation", (_ROOT / "pixi.toml").read_text())


if __name__ == "__main__":
    unittest.main()
