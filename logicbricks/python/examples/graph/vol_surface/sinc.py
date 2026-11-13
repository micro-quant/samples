import math
import pandas as pd

def sinc(x: float, y: float) -> float:
    # Compute the radius and avoid div/0
    r = math.hypot(x, y) + 1e-6
    return math.sin(r) / r

def handle(length: int) -> pd.Series:
    """
    A sample surface for 3D charts: the radial sinc function, sin(r) / r where r is the
    distance from the origin, sampled on a square grid centred on the origin.

    :param length: The number of grid points along each axis; x and y take the values
        -length / 2, -length / 2 + 1, ..., length / 2 - 1.
    :return: The surface height z, indexed by (x, y), with length * length rows.
    """
    x = [v - length / 2 for v in range(length)]
    y = [v - length / 2 for v in range(length)]
    z = [sinc(xv, yv) for xv in x for yv in y]

    index = pd.MultiIndex.from_product([x, y], names=["x", "y"])
    s = pd.Series(z, index=index)
    return s

input_fixtures = {"length": 30}
