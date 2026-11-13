"""pyenv.json declares what the Python library needs of the dagboard.ai app's managed Python
environment, and requirements.in what CPython's worker images install, compiled into
requirements.txt, and what the release's wheel depends on. The two agree: each package pyenv.json
declares is in requirements.in with the same floor, and requirements.in's others are marked so that
a browser never installs them. Every module a browser can't run is in browserExclude, and
pyenv.json declares what the others import beyond the environment's base."""
import ast
import importlib.metadata
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "settings.json").read_text())
PYENV = json.loads((ROOT / "pyenv.json").read_text())
PACKAGE = SETTINGS["library"]["python"]
FOLDER = ROOT / "logicbricks" / "python" / PACKAGE
# The managed Python environment's base, which every brick may import
BASE = {"numpy", "pandas", "protobuf"}
# The marker of a package that only CPython installs
CPYTHON_ONLY = "sys_platform != 'emscripten'"


def package_name(requirement):
    # The normalized name of a requirement such as "pandas>=2.3.1" (PEP 503)
    name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement).group(1)
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements_in():
    """requirements.in's packages, {name: (floor, marker)}: the floor as pyenv.json writes one,
    >=X or *, and the marker, or None."""
    found = {}
    for line in (ROOT / "requirements.in").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        requirement, _, marker = line.partition(";")
        floor = re.search(r">=\s*([^,\s]+)", requirement)
        found[package_name(requirement)] = (f">={floor.group(1)}" if floor else "*", marker.strip() or None)
    return found


class TestPyenv(unittest.TestCase):

    def test_is_format_4(self):
        self.assertEqual((PYENV["format"], SETTINGS["format"]), (4, 4))
        self.assertTrue((FOLDER / "__init__.py").is_file(), FOLDER)

    def test_declares_its_packages_with_requirements_in_s_floors(self):
        required = requirements_in()
        for name, floor in PYENV["packages"].items():
            self.assertIn(name, required, f"pyenv.json declares {name}, which requirements.in doesn't list")
            self.assertEqual(required[name][0], floor, f"{name}'s floor")

    def test_requirements_in_marks_the_packages_a_browser_never_gets(self):
        for name, (_, marker) in requirements_in().items():
            if name not in PYENV["packages"]:
                self.assertEqual(marker, CPYTHON_ONLY, f"{name}, which pyenv.json doesn't declare, should be marked {CPYTHON_ONLY}")

    def test_each_browser_exclude_names_a_module(self):
        excluded = PYENV["browserExclude"]
        self.assertIn("feeds.yfinance", excluded)
        for prefix in excluded:
            path = FOLDER / Path(*prefix.split("."))
            self.assertTrue(path.with_suffix(".py").is_file() or (path / "__init__.py").is_file(), prefix)

    def test_declares_what_its_browser_modules_import(self):
        declared = set(PYENV["packages"])
        excluded = [Path(*prefix.split(".")) for prefix in PYENV["browserExclude"]]
        distributions = importlib.metadata.packages_distributions()
        for path in sorted(FOLDER.rglob("*.py")):
            module = path.relative_to(FOLDER)
            if "tests" in module.parts or module.name.endswith("_test.py") or any(
                    module.with_suffix("") == prefix or prefix in module.parents for prefix in excluded):
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    names = [node.module]
                else:
                    continue
                for top in {name.partition(".")[0] for name in names} - {PACKAGE, *sys.stdlib_module_names}:
                    packages = {package_name(d) for d in distributions.get(top, [top])}
                    self.assertTrue(packages & (declared | BASE), f"{module} imports {top}, which pyenv.json's packages don't declare")


if __name__ == '__main__':
    unittest.main()
