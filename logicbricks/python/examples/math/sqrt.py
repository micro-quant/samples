import examples.math.power as pow

def handle(x:float) -> float:
    '''
    Returns the square root of a number.

    :param x: A number that is zero or more.
    :return: The square root of `x`.
    :raises ValueError: when `x` is negative, because its square root isn't a real number.
    '''
    if x < 0:
        raise ValueError(f"sqrt: the square root of a negative number ({x}) is not a real number")
    return pow.handle(x, 1/2)

input_fixtures = dict(x=16)
