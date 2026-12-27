import json
from pathlib import Path
import subprocess
import sys
import unittest

from pool import POOL, build_messages, format_prompt


class PreviewTest(unittest.TestCase):
    def preview(self, *args, text=""):
        return subprocess.run(
            [sys.executable, "-S", str(Path(__file__).with_name("preview.py")), *args],
            input=text, text=True, capture_output=True,
        )

    def test_pool(self):
        result = self.preview("--list", "--json")
        rows = json.loads(result.stdout)
        self.assertEqual([r["prompt"] for r in rows], POOL)
        for prompt in POOL:
            messages = build_messages(format_prompt(prompt, "x?"))
            self.assertEqual(messages, [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt + "\nx?"},
            ])

    def test_order_and_multiline(self):
        result = self.preview("--ids", "4", "2", "--stdin", "--json", text="一加一\n等於？\n")
        rows = json.loads(result.stdout)
        self.assertEqual([r["id"] for r in rows], [4, 2])
        self.assertEqual([r["messages"][1]["content"] for r in rows],
                         ["Break this down.\n一加一\n等於？", "Answer Directly.\n一加一\n等於？"])

    def test_invalid(self):
        for ids in [["0"], ["3", "3"], [str(len(POOL) + 1)]]:
            result = self.preview("--ids", *ids, "--question", "x?")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
