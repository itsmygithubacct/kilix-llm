"""The shipped documentation helper bundle and the `kilix-llm helper` command."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from kilix_llm import helper
from kilix_llm.cli import main

SHIPPED_WEIGHTS = "b9f8f7c0c6f807255381ddd63c1b9c3c90735ad8a0fd4b5872d45c816959b9e9"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class ShippedBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.manifest = helper.load()

    def test_default_bundle_is_the_evaluated_weights(self) -> None:
        self.assertEqual(helper.DEFAULT_MODEL, "llama-3-help-r5b")
        with open(os.path.join(helper.BUNDLE_DIR, "llama-3-help-r5b", "weights.json"), "rb") as handle:
            self.assertEqual(hashlib.sha256(handle.read()).hexdigest(), SHIPPED_WEIGHTS)
        self.assertEqual(self.manifest["weights_sha256"], SHIPPED_WEIGHTS)
        self.assertFalse(self.manifest["pretrained_weights"])

    def test_answers_cite_the_pinned_readme(self) -> None:
        result = self.model.answer("How do I rename a page?")
        self.assertEqual(result["status"], "answered")
        self.assertIn("F2", result["answer"])
        self.assertEqual(result["sources"][0]["revision"], "3437103a3b4f7a174aba3f884d821889bd85efad")

    def test_unrelated_request_is_declined(self) -> None:
        self.assertTrue(self.model.answer("Who won the 1998 football world cup final?")["refused"])


class Command(unittest.TestCase):
    def test_ask_prints_the_answer_and_its_source(self) -> None:
        code, out, err = run("helper", "ask", "How do I rename a page?")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("F2", out)
        self.assertIn("Source: kilix@3437103a3b4f README.md:", out)

    def test_ask_json_and_inspect(self) -> None:
        code, out, _ = run("helper", "ask", "--json", "How do I rename a page?")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "answered")
        code, out, _ = run("helper", "inspect")
        self.assertEqual(json.loads(out)["weights_sha256"], SHIPPED_WEIGHTS)

    def test_tampered_or_missing_bundle_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            copy = os.path.join(root, "llama-3-help-r5b")
            shutil.copytree(os.path.join(helper.BUNDLE_DIR, "llama-3-help-r5b"), copy)
            self.assertEqual(run("helper", "ask", "--bundle-root", root, "How do I rename a page?")[0], 0)
            with open(os.path.join(copy, "weights.json"), "r+b") as handle:
                handle.seek(-2, os.SEEK_END)
                handle.write(b" }")
            code, out, err = run("helper", "ask", "--bundle-root", root, "How do I rename a page?")
            self.assertEqual((code, out), (2, ""))
            self.assertIn("do not match", err)
            code, _, err = run("helper", "ask", "--bundle-root", root, "--model", "absent", "x")
            self.assertEqual(code, 2)
            self.assertIn("no helper bundle 'absent'", err)
            self.assertEqual(run("helper", "ask", "--model", "../llama-3-help-r5b", "x")[0], 2)


if __name__ == "__main__":
    unittest.main()
