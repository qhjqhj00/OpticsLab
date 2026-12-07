"""Static import manifest so Nuitka bundles only the exact NumPy/SciPy modules used by T1-T20."""
import numpy  # noqa: F401
import scipy.interpolate  # noqa: F401
import scipy.ndimage  # noqa: F401
import scipy.optimize  # noqa: F401
import scipy.signal  # noqa: F401
import scipy.spatial  # noqa: F401
import scipy.special  # noqa: F401
