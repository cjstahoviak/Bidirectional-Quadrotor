"""Vendored reference implementation, used only to validate the JAX port.

``quaternions_numpy.py`` and ``quad_gym_quat.py`` are the original numpy
quadrotor environment, copied verbatim except that the renderer import is
stubbed out (rendering is not vendored). They are the ground truth for
``test_quaternion.py`` and ``test_port_dynamics.py``.

These files are *not* part of the package and are not imported by ``bdquad``.
Once the port gate has held through Phase 1 they can be deleted, along with the
tests that depend on them.
"""
