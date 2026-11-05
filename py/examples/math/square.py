import examples.math.power as pow

def handle(x:float) -> float:
    '''
    Returns the square of a number.

    :param x: Any number.
    :return: x ** 2.
    '''
    return pow.handle(x, 2)

input_fixtures = dict(x=3)
