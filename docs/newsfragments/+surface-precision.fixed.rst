Preserve double-precision coordinates when JAX enables them. Surface fits
use the same precision for the kernel length, covariance and query sites,
whether the length is a command argument or a NumPy scalar.
