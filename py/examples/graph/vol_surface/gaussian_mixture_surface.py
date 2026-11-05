import math
import pandas as pd

def gaussian_mixture_surface(x: float, y: float) -> float:
    """
    A sum of three Gaussian “market shocks” at different centers.
    """
    bumps = [
        (  5,  5, 10.0, 20.0),   # (x0, y0, amplitude, spread)
        ( -5, -3,  6.0, 15.0),
        (  0, 10,  8.0, 10.0),
    ]
    val = 0.0
    for x0, y0, amp, spread in bumps:
        dx, dy = x - x0, y - y0
        val += amp * math.exp(-(dx*dx + dy*dy) / (2 * spread**2))
    return val

def handle(length: int) -> pd.Series:
    """
    A sample surface for 3D charts: the sum of three Gaussian bumps ("market shocks")
    centred at (5, 5), (-5, -3) and (0, 10), sampled on a square grid.

    :param length: The number of grid points along each axis; x and y take the values
        0, 1, ..., length - 1.
    :return: The surface height z, indexed by (x, y), with length * length rows.
    """
    x = [v for v in range(length)]
    y = [v for v in range(length)]
    z = [gaussian_mixture_surface(xv, yv) for xv in x for yv in y]

    index = pd.MultiIndex.from_product([x, y], names=["x", "y"])
    s = pd.Series(z, index=index)
    return s

input_fixtures = {"length": 30}
