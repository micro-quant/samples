"""The samples' index, dagboards/index.json, gives each sample what the dagboard.ai gallery shows
and filters it by: its category and what it suits, its uses, one or more of USES in their order."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / "dagboards" / "index.json").read_text())
# What a sample can suit, in the order the gallery's filter lists them
USES = ["Teaching", "Research", "Business", "Personal"]


class SampleIndexTest(unittest.TestCase):
    def test_every_sample_has_uses_from_the_list_in_its_order(self):
        for sample in INDEX["samples"]:
            with self.subTest(sample=sample["id"]):
                uses = sample.get("uses")
                self.assertIsInstance(uses, list)
                self.assertTrue(uses, "a sample suits at least one use")
                self.assertTrue(set(uses) <= set(USES), f"uses outside {USES}: {uses}")
                self.assertEqual(uses, sorted(set(uses), key=USES.index), "each use once, in USES' order")

    def test_every_use_has_a_sample(self):
        self.assertEqual({use for sample in INDEX["samples"] for use in sample["uses"]}, set(USES))


if __name__ == "__main__":
    unittest.main()
