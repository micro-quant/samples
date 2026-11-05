import sys

def handle() -> str:
    '''
    A test brick that fails on purpose: use it to check how a dagboard, the worker and the
    studio handle a brick that raises an error. It is not meant for real dashboards.

    It writes "stdout log" to stdout and "stderr log" to stderr, so that you can also check
    that what a failed brick prints comes back with the error, and then raises
    Exception("Basic Exception").

    :return: Nothing: it always raises. The str return type only gives the node an output.
    '''
    print("stdout log")
    print("stderr log", file=sys.stderr)
    raise Exception("Basic Exception")

if __name__ == "__main__":
    handle()
