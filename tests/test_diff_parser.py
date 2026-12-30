"""Unit tests for open_terminal.utils.diff_parser.

Run from the repo root:  python3 -m unittest discover -s tests -v
"""

import unittest

from open_terminal.utils.diff_parser import apply_diff, parse_unified_diff


def apply(orig, diff):
    return apply_diff(orig, parse_unified_diff(diff))


class TestApplyDiff(unittest.TestCase):
    def test_basic_replace(self):
        self.assertEqual(
            apply("a\nb\nc\n", "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"),
            "a\nB\nc\n",
        )

    def test_blank_context_line(self):
        self.assertEqual(
            apply("a\n\nc\n", "@@ -1,3 +1,3 @@\n a\n \n-c\n+C\n"),
            "a\n\nC\n",
        )

    def test_no_newline_at_eof(self):
        self.assertEqual(
            apply("a\nb", "@@ -1,2 +1,2 @@\n a\n-b\n+B\n\\ No newline at end of file\n"),
            "a\nB",
        )

    def test_two_hunks(self):
        self.assertEqual(
            apply(
                "1\n2\n3\n4\n5\n",
                "@@ -1,1 +1,1 @@\n-1\n+ONE\n@@ -5,1 +5,1 @@\n-5\n+FIVE\n",
            ),
            "ONE\n2\n3\n4\nFIVE\n",
        )

    def test_mismatch_raises(self):
        with self.assertRaises(ValueError):
            apply("a\nb\n", "@@ -1,2 +1,2 @@\n a\n-X\n+Y\n")

    def test_out_of_bounds_raises(self):
        with self.assertRaises(ValueError):
            apply("a\n", "@@ -5,1 +5,1 @@\n-a\n+A\n")


class TestZeroCountHunks(unittest.TestCase):
    """@@ -N,0 means 'insert after line N' (N=0 prepends)."""

    def test_prepend(self):
        self.assertEqual(
            apply("b\nc\n", "@@ -0,0 +1,1 @@\n+a\n"),
            "a\nb\nc\n",
        )

    def test_append_after_line_2(self):
        self.assertEqual(
            apply("a\nb\n", "@@ -2,0 +3,1 @@\n+c\n"),
            "a\nb\nc\n",
        )

    def test_insert_in_middle(self):
        self.assertEqual(
            apply("a\nc\n", "@@ -1,0 +2,1 @@\n+b\n"),
            "a\nb\nc\n",
        )


class TestCRLF(unittest.TestCase):
    """Hunks verify and insert using the file's dominant terminator."""

    def test_crlf_replace(self):
        self.assertEqual(
            apply("a\r\nb\r\nc\r\n", "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"),
            "a\r\nB\r\nc\r\n",
        )

    def test_crlf_insert_uses_crlf(self):
        self.assertEqual(
            apply("a\r\nb\r\n", "@@ -1,0 +2,1 @@\n+X\r\n"),
            "a\r\nX\r\nb\r\n",
        )


if __name__ == "__main__":
    unittest.main()
