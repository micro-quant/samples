def handle(a: float, b: float) -> float:
    '''
    Divides two numbers.

    :param a: The dividend.
    :param b: The divisor.
    :return: a / b.
    :raises ValueError: When the divisor is zero.
    '''
    if b == 0:
        raise ValueError("divide: the divisor can't be zero")
    return a / b


input_fixtures = dict(a=5, b=2)
