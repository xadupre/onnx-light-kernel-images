# Changelog

All notable changes to this project are documented in this file.

## [0.3.1] – Unreleased

### Changed

- Bump the package version to 0.3.1 (still requires the released onnx-light 0.3.0).

### Fixed

- Documentation builds with `-W`: the C++ API page now runs Doxygen through Breathe, and README links are absolute.

## [0.3.0] – Unreleased

### Changed

- Migrated kernels and tests to the slot-based `RuntimeContext` API of onnx-light main ([xadupre/onnx-light#6306](https://github.com/xadupre/onnx-light/pull/6306)): inputs are read with `GetInput(node, i, rt)` instead of `rt.tensors()`.

## [0.2.16] – Unreleased

### Dependencies

- Require onnx-light 0.2.16 for the runtime, C++ release archives, and Python wheels.

### Packaging

- Publish manylinux_2_28 Python wheels for x86-64 and AArch64.

## [0.2.15] – Unreleased

### Dependencies

- Require onnx-light 0.2.15 for the runtime, C++ release archives, and Python wheels.

## [0.2.13] – Unreleased

### Dependencies

- Require onnx-light 0.2.13 for the runtime, C++ release archives, and Python wheels.
- Build Linux packages and CI with GCC 15.

## [0.2.8] – Unreleased

### Dependencies

- Require onnx-light 0.2.8 for the runtime, C++ release archives, and Python wheels.

## [0.2.5] – Unreleased

### Dependencies

- Require onnx-light 0.2.5 for the runtime, C++ release archives, and Python wheels.
- Read the onnx-light release version from `pyproject.toml` in CMake and CI.

## [0.2.4] – Unreleased

### Dependencies

- Require onnx-light 0.2.4.1 for the runtime, C++ release archives, and Python wheels,
  and verify the Python runtime version before building the extension.

## [0.2.1] – Unreleased

### Dependencies

- Keep the required onnx-light runtime, C++ release archives, and Python wheels
  at the published 0.2.0 release.

## [0.2.0]

### New Features

- ONNX `ImageDecoder` kernel for onnx-light, supporting BMP, TIFF, JPEG,
  JPEG2000, PNG, WebP, and PNM images.
- C++ and Python APIs for registering the image kernels.

### Documentation & CI

- Documentation with a supported-kernels reference and image-format examples.
- Tag-triggered GitHub Releases with generated release notes, C++ archives, and
  Python wheels for Linux and Windows on x86-64 and ARM64.
- Build against the onnx-light 0.2.0 C++ runtime
  ([#67](https://github.com/xadupre/onnx-light-kernel-images/pull/67)).
- Pin the Python runtime dependency to `onnx-light==0.2.0`.
