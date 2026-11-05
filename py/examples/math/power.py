def handle(x:float, exponent:float=2) -> float:
    '''
    Raises a number to a power.

    :param x: The base.
    :param exponent: The power to raise `x` to (2 by default).
    :return: x ** exponent.
    :raises ValueError: when `x` is negative and `exponent` isn't a whole number, because the
        result isn't a real number.
    '''
    if x < 0 and not float(exponent).is_integer():
        raise ValueError(f"power: {x} ** {exponent} is not a real number (a negative base needs a whole-number exponent)")
    return x**exponent

input_fixtures = dict(x=3, exponent=2)
