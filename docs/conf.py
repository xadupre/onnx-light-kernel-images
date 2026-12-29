# Configuration file for the Sphinx documentation builder.

import os
import subprocess
import sys

from onnx_light_kernel_images import __version__

sys.path.insert(0, os.path.abspath("_ext"))

project = "onnx-light-kernel-images"
release = __version__
copyright = "2025, xadupre"
author = "xadupre"

extensions = [
    "breathe",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
    "onnx_kernels",
]

_docs_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_docs_dir)
_doxygen_output_dir = os.path.join(_repo_root, "dist", "doxygen")
_doxygen_xml_dir = os.path.join(_doxygen_output_dir, "xml")

breathe_projects = {"onnx_light_kernel_images": _doxygen_xml_dir}
breathe_default_project = "onnx_light_kernel_images"

templates_path = ["_templates"]
exclude_patterns = ["_build"]

sphinx_gallery_conf = {
    "examples_dirs": "examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
}

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"


def _run_doxygen(app):
    os.makedirs(_doxygen_output_dir, exist_ok=True)
    header = os.path.join(_repo_root, "onnx_light_kernel_images", "register_image_kernels.h")
    config = "\n".join(
        [
            f'INPUT = "{header}"',
            f'OUTPUT_DIRECTORY = "{_doxygen_output_dir}"',
            "GENERATE_XML = YES",
            "GENERATE_HTML = NO",
            "GENERATE_LATEX = NO",
            "QUIET = YES",
            "WARN_IF_UNDOCUMENTED = NO",
        ]
    )
    subprocess.run(["doxygen", "-"], input=config.encode(), check=True)


def setup(app):
    app.connect("builder-inited", _run_doxygen)
