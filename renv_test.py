"""The R library is an R package, for R's own tools, in logicbricks/r/<library.r>/, and renv.json
declares what it needs of the dagboard.ai app's webR environment, which is what the app reads. Its
DESCRIPTION agrees with the workspace's files, as the app checks them: its Package is
settings.json's library.r, its Version is settings.json's version, its Depends' R floor is
renv.json's r, and the packages its Depends and Imports name beyond R's base ones are renv.json's
packages, each with its >= floor or *."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "settings.json").read_text())
RENV = json.loads((ROOT / "renv.json").read_text())
LIBRARY = SETTINGS["library"]["r"]
FOLDER = ROOT / "logicbricks" / "r" / LIBRARY
# R's base packages, which every R has, so a library needn't declare them
R_BASE = {"base", "compiler", "datasets", "grDevices", "graphics", "grid", "methods", "parallel", "splines", "stats", "stats4", "tcltk",
          "tools", "translations", "utils"}


def read_description(text):
    """A DESCRIPTION's fields, with their continuation lines joined."""
    fields, last = {}, None
    for line in text.splitlines():
        field = re.match(r"^([A-Za-z0-9/@._-]+):\s*(.*)$", line)
        if field:
            last = field.group(1)
            fields[last] = field.group(2).strip()
        elif last is not None and re.match(r"^\s+\S", line):
            fields[last] += " " + line.strip()
    return fields


def requirements(fields):
    """What Depends and Imports require, {name: floor}: >=X for a >= version, else *."""
    found = {}
    for entry in ",".join(fields.get(key, "") for key in ("Depends", "Imports")).split(","):
        entry = entry.strip()
        if entry:
            name, version = re.match(r"^([^\s(]+)\s*(?:\((.*)\))?$", entry).groups()
            floor = re.match(r"^\s*>=\s*(\S+)\s*$", version or "")
            found.setdefault(name, f">={floor.group(1)}" if floor else "*")
    return found


class TestRenv(unittest.TestCase):

    def setUp(self):
        self.description = read_description((FOLDER / "DESCRIPTION").read_text())
        self.required = requirements(self.description)

    def test_is_format_4(self):
        self.assertEqual(RENV["format"], 4)

    def test_the_package_is_the_library_settings_json_names(self):
        self.assertEqual(self.description["Package"], LIBRARY)

    def test_the_package_carries_settings_json_s_version(self):
        self.assertEqual(self.description["Version"], SETTINGS["version"])

    def test_depends_requires_renv_json_s_r(self):
        self.assertEqual(self.required.get("R"), RENV["r"])

    def test_depends_and_imports_name_renv_json_s_packages(self):
        packages = {name: floor for name, floor in self.required.items() if name != "R" and name not in R_BASE}
        self.assertEqual(packages, RENV["packages"])


if __name__ == '__main__':
    unittest.main()
