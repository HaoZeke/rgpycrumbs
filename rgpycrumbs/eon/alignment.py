"""Rigid alignment for eOn structures.

Use the same in-place ASE operation as the band alignment code.
"""

from ase.build import minimize_rotation_and_translation

__all__ = ["minimize_rotation_and_translation"]
