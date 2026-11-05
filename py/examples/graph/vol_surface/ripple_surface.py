import math
import pandas as pd

def ripple_surface(x: float, y: float) -> float:
    """
    A damped radial ripple plus crossed sine–cosine waves.
    """
    r = math.hypot(x, y) + 1e-6
    base = math.sin(r) / r                         # radial ripple
    cross = 0.3 * math.sin(2.0 * x) * math.cos(2.0 * y)
    return base + cross

def handle(length: int) -> pd.Series:
    """
    A sample surface for 3D charts: a damped radial ripple, sin(r) / r, plus crossed waves,
    0.3 * sin(2x) * cos(2y), sampled on a square grid centred on the origin.

    :param length: The number of grid points along each axis; x and y take the values
        -length / 2, -length / 2 + 1, ..., length / 2 - 1.
    :return: The surface height z, indexed by (x, y), with length * length rows.
    """
    x = [v - length / 2 for v in range(length)]
    y = [v - length / 2 for v in range(length)]
    z = [ripple_surface(xv, yv) for xv in x for yv in y]

    index = pd.MultiIndex.from_product([x, y], names=["x", "y"])
    s = pd.Series(z, index=index)
    return s

input_fixtures = {"length": 30}
