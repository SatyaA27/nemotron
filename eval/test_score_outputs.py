import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_outputs import compare_answer, extract_answer


class ExtractAnswerTest(unittest.TestCase):
    def test_simple_boxed_integer(self) -> None:
        self.assertEqual(extract_answer(r"Reasoning. \boxed{42}"), "42")

    def test_decimal(self) -> None:
        self.assertEqual(extract_answer(r"Reasoning. \boxed{24.6401}"), "24.6401")

    def test_nested_brace_mapping(self) -> None:
        output = r"Reasoning. \boxed{{'A': {'B': 2}}}"
        self.assertEqual(extract_answer(output), "{'A': {'B': 2}}")

    def test_literal_cryptarithm_braces(self) -> None:
        self.assertEqual(extract_answer(r"Reasoning. \boxed{-}}}"), "-}}")

    def test_final_non_empty_box(self) -> None:
        output = r"Draft: \boxed{wrong}. Empty: \boxed{}. Final: \boxed{42}"
        self.assertEqual(extract_answer(output), "42")

    def test_missing_box(self) -> None:
        self.assertEqual(extract_answer("No structured answer."), "")

    def test_malformed_box(self) -> None:
        self.assertEqual(extract_answer(r"Reasoning. \boxed{42"), "")


class CompareAnswerTest(unittest.TestCase):
    def test_decimal_tolerance(self) -> None:
        self.assertTrue(compare_answer("24.64", "24.6401"))

    def test_binary_leading_zeros_are_strict(self) -> None:
        self.assertFalse(compare_answer("11011", "00011011"))

    def test_trimmed_case_insensitive_string(self) -> None:
        self.assertTrue(compare_answer("XLVII", "  xlvii  "))


if __name__ == "__main__":
    unittest.main()
