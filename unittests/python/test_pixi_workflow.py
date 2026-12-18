# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Check Pixi CI runtime selection."""

import os
import shutil
import subprocess
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "a POSIX shell is required")
class TestPixiWorkflow(unittest.TestCase):
    def test_full_runtime_for_pixi_python(self):
        workflow = (_ROOT / ".github" / "workflows" / "cq_pixi.yml").read_text()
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
                    env={**os.environ, "TAG": tag, "ONNX_LIGHT_VERSION": "0.2.16"},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.splitlines(),
                    [
                        "run --environment default pip install --force-reinstall --no-deps "
                        "https://github.com/xadupre/onnx-light/releases/download/0.2.16/"
                        f"onnx_light-0.2.16-{tag}-{tag}-"
                        "manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                        "run --environment default pip install onnx-light==0.2.16",
                    ],
                )
        self.assertIn("pip install --no-build-isolation", (_ROOT / "pixi.toml").read_text())


if __name__ == "__main__":
    unittest.main()
