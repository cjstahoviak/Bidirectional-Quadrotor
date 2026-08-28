"""Test-suite configuration.

**CPU by default.** Every test here is a correctness check, and none benefits
from the GPU: the workloads are small, so per-compile overhead dominates, and
the float64 below is emulated at a small fraction of float32 throughput on
consumer NVIDIA cards. Pinning CPU makes the suite fast and identical on every
machine. Override deliberately with ``JAX_PLATFORMS=cuda python -m pytest``
to exercise the GPU path.

**float64.** The port-validation tests compare against a float64 numpy
implementation at tolerances near machine epsilon, which float32 cannot meet.
Training runs in float32; this affects tests only.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
