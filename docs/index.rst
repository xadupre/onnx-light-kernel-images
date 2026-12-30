onnx-light-kernel-images
========================

.. image:: https://codecov.io/gh/xadupre/onnx-light-kernel-images/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/xadupre/onnx-light-kernel-images
   :alt: Coverage

Version |release|. Last generated on |today|.

ImageDecoder kernel extension for
`onnx-light <https://github.com/xadupre/onnx-light>`_.

The extension registers the ONNX ``ImageDecoder`` operator (``ai.onnx``,
since opset 20) with onnx-light's kernel dispatch table. It decodes encoded
images into ``(H, W, C)`` tensors of type ``uint8``.

See :doc:`getting_started` to install the extension and register the kernel
from C++ or Python, :doc:`kernels` for supported image formats,
:doc:`auto_examples/index` for runnable examples, and :doc:`api` for
registration options.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   getting_started
   kernels
   auto_examples/index
   api
