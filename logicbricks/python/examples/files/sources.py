import os

# Where the file bricks and the file databases' bricks find a file: a File input's bytes, a sample
# file of the examples package by name, or a workspace data file under data/. Apart from client.py,
# so that the SQLite bricks, which read files too, don't import the Excel and Parquet readers,
# which the single-user app would load with them.

# The sample files that ship with the examples package, which the bricks read by name
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
# Where the single-user app puts the workspace's data files a brick reads
WORKSPACE_DATA = 'data'
MAX_BYTES = 200 * 2 ** 20  # the largest file a brick reads, so a wrong link can't fill the worker's memory


def file_bytes(file):
    '''The bytes of a File input, and its MIME type: the wire Any that bricks get, or bytes.'''
    if file is None:
        return None, ''
    if isinstance(file, (bytes, bytearray, memoryview)):
        return bytes(file), ''
    value = getattr(file, 'value', None)
    if value is None:
        raise TypeError(f"file should be a file a File input gives, not a {type(file).__name__}.")
    return bytes(value), (getattr(file, 'type_ref', '') or '').split(';')[0].strip().lower()


def local_bytes(path):
    '''The bytes of a sample file, by name, or of a workspace data file, by its path under data/.'''
    full = local_path(path)
    if os.path.getsize(full) > MAX_BYTES:
        raise ValueError(f"'{path}' is larger than {MAX_BYTES // 2 ** 20} MB, the most a brick reads.")
    with open(full, 'rb') as f:
        return f.read()


def local_path(path):
    '''Where a sample file is, by name, or a workspace data file, by its path under data/.'''
    path = (path or '').strip()
    if not path:
        raise ValueError("Give a file, a path under data/ such as data/sales.csv, or a sample file's name, such as "
                         f"positions.csv. The sample files are {sample_files()}.")
    parts = path.replace('\\', '/').split('/')
    if parts[0] == '.':
        parts = parts[1:]
    if os.path.isabs(path) or any(part in ('', '.', '..') for part in parts):
        raise ValueError(f"'{path}' isn't a path a brick may read: give one under data/, such as data/sales.csv, "
                         "with no '..' in it.")
    if len(parts) == 1:
        full = os.path.join(DATA_DIR, parts[0])
        if not os.path.isfile(full):
            raise FileNotFoundError(f"There is no sample file named '{path}'. The sample files are {sample_files()}; "
                                    "a workspace's own files are under data/, such as data/sales.csv.")
    elif parts[0] == WORKSPACE_DATA:
        full = os.path.join(WORKSPACE_DATA, *parts[1:])
        if not os.path.isfile(full):
            raise FileNotFoundError(f"There is no file at '{path}' in the workspace's data folder. The multi-user "
                                    "edition gives bricks no workspace files: use a File input or a link there.")
    else:
        raise ValueError(f"'{path}' isn't under data/: a brick reads the workspace's files under data/, such as "
                         "data/sales.csv, and the sample files by name.")
    return full


def sample_files():
    return ', '.join(sorted(name for name in os.listdir(DATA_DIR) if not name.startswith('.')))
