"""Handler-level tests for the expect_hash drift guard (upstream port).

Verifies that a hash issued by read_file / compute_hash always verifies in
the edit handlers — including CRLF files, which previously mismatched
because text-mode reads translated \\r\\n to \\n before hashing.

Upstream shapes kept: nested ReplacementChunk/ReplaceRequest,
range-based ReplaceLinesRequest (start_line/end_line), created/patch
returns. read_file streams a JSON temp file; its "hash" key is read back
from that file here.

Run from the repo root:  python3 -m unittest discover -s tests -v
"""

import asyncio
import hashlib
import json
import os
import tempfile
import unittest

from fastapi import HTTPException

from open_terminal.main import (
    ComputeHashRequest,
    DiffApplyRequest,
    ReplaceLinesRequest,
    ReplaceRequest,
    ReplacementChunk,
    WriteRequest,
    apply_diff_endpoint,
    compute_hash,
    read_file,
    replace_file_content,
    replace_lines,
    write_file,
)
from open_terminal.utils.fs import UserFS


class FakeRequest:
    """Minimal stand-in for starlette.requests.Request (headers only)."""

    def __init__(self, headers=None):
        self.headers = headers or {}


def run(coro):
    return asyncio.run(coro)


def read_hash(response) -> str:
    """read_file returns a TemporaryFileResponse; pull "hash" from its JSON."""
    with open(response.path, encoding="utf-8") as fh:
        payload = json.load(fh)
    os.unlink(response.path)
    return payload["hash"]


class TestDriftGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fs = UserFS(home=self.tmp.name)

    def write_bytes(self, name, data: bytes) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def read_bytes(self, path) -> bytes:
        with open(path, "rb") as fh:
            return fh.read()

    # -- hash consistency -------------------------------------------------

    def test_read_file_hash_matches_raw_bytes_lf_and_crlf(self):
        for name, data in [("lf.txt", b"a\nb\n"), ("crlf.txt", b"a\r\nb\r\n")]:
            path = self.write_bytes(name, data)
            result = run(read_file(FakeRequest(), path=path, start_line=None, end_line=None, fs=self.fs))
            self.assertEqual(read_hash(result), hashlib.sha256(data).hexdigest(), name)

    def test_compute_hash_uses_session_resolution(self):
        path = self.write_bytes("x.txt", b"hello\n")
        result = run(compute_hash(FakeRequest(), ComputeHashRequest(path="x.txt"), self.fs))
        self.assertEqual(result["hash"], hashlib.sha256(b"hello\n").hexdigest())

    def test_compute_hash_missing_file_404(self):
        with self.assertRaises(HTTPException) as ctx:
            run(compute_hash(FakeRequest(), ComputeHashRequest(path="nope.txt"), self.fs))
        self.assertEqual(ctx.exception.status_code, 404)

    # -- replace_file_content ----------------------------------------------

    def test_replace_crlf_preserves_line_endings_and_chains(self):
        path = self.write_bytes("crlf.txt", b"a\r\nb\r\n")
        read_result = run(read_file(FakeRequest(), path=path, start_line=None, end_line=None, fs=self.fs))
        result = run(
            replace_file_content(
                FakeRequest(),
                ReplaceRequest(
                    path=path,
                    replacements=[ReplacementChunk(target="b", replacement="B")],
                    expect_hash=read_hash(read_result),
                ),
                self.fs,
            )
        )
        self.assertEqual(self.read_bytes(path), b"a\r\nB\r\n")
        # The returned hash must verify the next edit without a re-read.
        run(
            replace_file_content(
                FakeRequest(),
                ReplaceRequest(
                    path=path,
                    replacements=[ReplacementChunk(target="a", replacement="A")],
                    expect_hash=result["hash"],
                ),
                self.fs,
            )
        )
        self.assertEqual(self.read_bytes(path), b"A\r\nB\r\n")

    def test_replace_stale_hash_409_and_file_untouched(self):
        path = self.write_bytes("f.txt", b"a\nb\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                replace_file_content(
                    FakeRequest(),
                    ReplaceRequest(
                        path=path,
                        replacements=[ReplacementChunk(target="a", replacement="A")],
                        expect_hash="0" * 64,
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(self.read_bytes(path), b"a\nb\n")

    def test_replace_empty_target_rejected(self):
        path = self.write_bytes("f.txt", b"a\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                replace_file_content(
                    FakeRequest(),
                    ReplaceRequest(
                        path=path,
                        replacements=[ReplacementChunk(target="", replacement="X")],
                        expect_hash=hashlib.sha256(b"a\n").hexdigest(),
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_replace_legacy_aliases_still_work(self):
        path = self.write_bytes("f.txt", b"a\nb\n")
        result = run(
            replace_file_content(
                FakeRequest(),
                ReplaceRequest.model_validate({
                    "path": path,
                    "replacements": [{"old_text": "b", "new_text": "B"}],
                    "expect_hash": hashlib.sha256(b"a\nb\n").hexdigest(),
                }),
                self.fs,
            )
        )
        self.assertEqual(self.read_bytes(path), b"a\nB\n")
        self.assertEqual(result["hash"], hashlib.sha256(b"a\nB\n").hexdigest())
        # edit_patch returns None for tiny files (diff header exceeds the
        # file size) — upstream behavior, preserved on purpose.

    # -- replace_lines ------------------------------------------------------

    def test_replace_lines_crlf_keeps_terminator(self):
        path = self.write_bytes("crlf.txt", b"a\r\nb\r\n")
        read_result = run(read_file(FakeRequest(), path=path, start_line=None, end_line=None, fs=self.fs))
        run(
            replace_lines(
                FakeRequest(),
                ReplaceLinesRequest(
                    path=path, start_line=2, end_line=2, new_content="B",
                    expect_hash=read_hash(read_result),
                ),
                self.fs,
            )
        )
        self.assertEqual(self.read_bytes(path), b"a\r\nB\r\n")

    def test_replace_lines_stale_hash_409_and_file_untouched(self):
        path = self.write_bytes("f.txt", b"a\nb\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                replace_lines(
                    FakeRequest(),
                    ReplaceLinesRequest(
                        path=path, start_line=1, end_line=1, new_content="A",
                        expect_hash="0" * 64,
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(self.read_bytes(path), b"a\nb\n")

    # -- write_file / apply_diff -------------------------------------------

    def test_write_file_returns_verifiable_hash(self):
        result = run(
            write_file(FakeRequest(), WriteRequest(path="new.txt", content="x\ny\n"), self.fs)
        )
        path = os.path.join(self.tmp.name, "new.txt")
        self.assertEqual(result["hash"], hashlib.sha256(b"x\ny\n").hexdigest())
        self.assertEqual(result["content"], "x\ny\n")
        self.assertEqual(self.read_bytes(path), b"x\ny\n")

    def test_apply_diff_crlf_and_chains(self):
        path = self.write_bytes("crlf.txt", b"a\r\nb\r\n")
        read_result = run(read_file(FakeRequest(), path=path, start_line=None, end_line=None, fs=self.fs))
        result = run(
            apply_diff_endpoint(
                FakeRequest(),
                DiffApplyRequest(
                    path=path,
                    diff_text="@@ -1,2 +1,2 @@\n a\n-b\n+B\n",
                    expect_hash=read_hash(read_result),
                ),
                self.fs,
            )
        )
        self.assertEqual(self.read_bytes(path), b"a\r\nB\r\n")
        self.assertEqual(result["hash"], hashlib.sha256(b"a\r\nB\r\n").hexdigest())

    # -- pre-write syntax check -------------------------------------------
    # A 400 from the syntax check must leave the on-disk file untouched:
    # the candidate is checked before any write, not after.

    def test_write_file_bad_python_400_and_file_untouched(self):
        path = self.write_bytes("good.py", b"x = 1\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                write_file(
                    FakeRequest(),
                    WriteRequest(path=path, content="def broken(:\n"),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.read_bytes(path), b"x = 1\n")

    def test_write_file_good_python_writes(self):
        path = self.write_bytes("good.py", b"x = 1\n")
        result = run(
            write_file(FakeRequest(), WriteRequest(path=path, content="x = 2\n"), self.fs)
        )
        self.assertEqual(result["content"], "x = 2\n")
        self.assertEqual(self.read_bytes(path), b"x = 2\n")

    def test_write_file_bad_python_new_file_not_created(self):
        path = os.path.join(self.tmp.name, "new.py")
        with self.assertRaises(HTTPException) as ctx:
            run(
                write_file(
                    FakeRequest(),
                    WriteRequest(path=path, content="def broken(:\n"),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertFalse(os.path.exists(path))

    def test_replace_bad_python_400_and_file_untouched(self):
        path = self.write_bytes("mod.py", b"x = 1\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                replace_file_content(
                    FakeRequest(),
                    ReplaceRequest(
                        path=path,
                        replacements=[
                            ReplacementChunk(target="x = 1", replacement="def broken(:")
                        ],
                        expect_hash=hashlib.sha256(b"x = 1\n").hexdigest(),
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.read_bytes(path), b"x = 1\n")

    def test_apply_diff_bad_python_400_and_file_untouched(self):
        path = self.write_bytes("mod.py", b"x = 1\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                apply_diff_endpoint(
                    FakeRequest(),
                    DiffApplyRequest(
                        path=path,
                        diff_text="@@ -1 +1 @@\n-x = 1\n+def broken(:",
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.read_bytes(path), b"x = 1\n")

    def test_apply_diff_stale_hash_409_and_file_untouched(self):
        path = self.write_bytes("f.txt", b"a\nb\n")
        with self.assertRaises(HTTPException) as ctx:
            run(
                apply_diff_endpoint(
                    FakeRequest(),
                    DiffApplyRequest(
                        path=path,
                        diff_text="@@ -1,2 +1,2 @@\n a\n-b\n+B\n",
                        expect_hash="0" * 64,
                    ),
                    self.fs,
                )
            )
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(self.read_bytes(path), b"a\nb\n")


if __name__ == "__main__":
    unittest.main()
