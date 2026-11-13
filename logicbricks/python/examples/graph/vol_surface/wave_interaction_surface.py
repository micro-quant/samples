import math
import pandas as pd

def wave_interaction_surface(x: float, y: float) -> float:
    """
    Interfering sine waves plus a mild saddle for curvature.
    """
    term1 = math.sin(x * 0.4) * math.sin(y * 0.4)
    term2 = 0.2 * math.sin((x * y) / 25.0)
    saddle = (x**2) / 100.0 - (y**2) / 150.0
    return term1 + term2 + saddle

def handle(length: int) -> pd.Series:
    """
    A sample surface for 3D charts: interfering sine waves, sin(0.4x) * sin(0.4y) +
    0.2 * sin(xy / 25), plus a mild saddle, x² / 100 - y² / 150, sampled on a square grid
    centred on the origin.

    :param length: The number of grid points along each axis; x and y take the values
        -length / 2, -length / 2 + 1, ..., length / 2 - 1.
    :return: The surface height z, indexed by (x, y), with length * length rows.
    """
    x = [v - length / 2 for v in range(length)]
    y = [v - length / 2 for v in range(length)]
    z = [wave_interaction_surface(xv, yv) for xv in x for yv in y]

    index = pd.MultiIndex.from_product([x, y], names=["x", "y"])
    s = pd.Series(z, index=index)
    return s

input_fixtures = {"length": 30}
