"""Enable float64 for the whole test suite.

The port-validation tests compare against a float64 numpy implementation at
tolerances near machine epsilon, which JAX's default float32 cannot meet.
Training runs in float32; this affects tests only.
"""

import jax

jax.config.update("jax_enable_x64", True)
