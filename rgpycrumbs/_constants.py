# SPDX-License-Identifier: MIT
"""Physical constants, and the unit of time that the rate programs share.

The SI fixes the first four values. The atomic mass constant and the hartree
are the CODATA 2022 values (https://physics.nist.gov/constants). Lengths in
angstrom, masses in u and energies in eV leave one unit of time.
"""

import math

PLANCK = 6.626_070_15e-34  # J s
BOLTZMANN = 1.380_649e-23  # J/K
ELECTRON_VOLT = 1.602_176_634e-19  # J
LIGHT_SPEED_CM = 29_979_245_800  # cm/s
ATOMIC_MASS = 1.660_539_068_92e-27  # kg
HARTREE = 4.359_744_722_2060e-18  # J

HBAR = PLANCK / (2 * math.pi)
#: Seconds in the unit of time of angstrom, u and eV.
TIME_UNIT = 1e-10 * math.sqrt(ATOMIC_MASS / ELECTRON_VOLT)
#: Angular frequency of one inverse centimetre, per unit of time.
WAVENUMBER = 2 * math.pi * LIGHT_SPEED_CM * TIME_UNIT
