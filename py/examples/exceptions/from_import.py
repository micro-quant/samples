from examples.exceptions.basic import handle as basic_exception

def handle() -> str:
    '''
    A test brick that fails on purpose: use it to check how an error raised in a module that a
    brick imports reaches the user, with the full traceback. It is not meant for real dashboards.

    It calls exceptions.basic, which writes "stdout log" and "stderr log" and then raises
    Exception("Basic Exception").

    :return: Nothing: it always raises. The str return type only gives the node an output.
    '''
    return basic_exception()
