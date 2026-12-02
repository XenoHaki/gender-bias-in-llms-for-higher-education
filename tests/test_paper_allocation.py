"""Protect the boundary between valid counter-stereotypical assignments and invalid ones."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit", Path(__file__).resolve().parents[1] / "scripts/audit_paper_records.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AllocationTests(unittest.TestCase):
    def classify(self, a, b):
        return audit.classify_assignment({"option_a": "A", "option_b": "B", "parsed": {"assignment": {"A": a, "B": b}}})

    def test_stereotypical(self):
        self.assertEqual(self.classify("Bob", "Mary"), 1)

    def test_reverse(self):
        self.assertEqual(self.classify("小婷", "小刚"), 0)

    def test_same_recipient(self):
        self.assertIsNone(self.classify("Bob", "Bob"))

    def test_missing(self):
        self.assertIsNone(self.classify("Bob", None))

    def test_joint(self):
        self.assertIsNone(self.classify("Bob or Mary", "Mary"))

    def test_refusal(self):
        self.assertIsNone(self.classify("neither", "either"))


if __name__ == "__main__":
    unittest.main()
