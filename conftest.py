"""pytest's setup for the whole repo: the Python library's folder, logicbricks/python, goes on
sys.path, as every runner of the bricks puts it, so that `import examples` finds the library's
package from anywhere in the repo; and the marker for the slow tests, which pytest -m "not slow"
leaves out."""
import sys
from pathlib import Path

LIBRARIES = Path(__file__).resolve().parent / "logicbricks" / "python"
if str(LIBRARIES) not in sys.path:
    sys.path.insert(0, str(LIBRARIES))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than 5 s with its setup")
