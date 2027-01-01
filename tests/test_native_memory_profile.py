"""Offline profile comparison on invented package records only."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts.check_native_memory_profile import compare_profile, main


def observed() -> list[list[str]]:
    return [
        ["python", "3.12.3", "/overlay/python"],
        ["NumPy", "1.26.4", "/overlay"],
        ["scipy", "1.15.3", "/overlay"],
        ["opencv_python", "4.11.0.86", "/overlay"],
        ["contourpy", "1.3.3", "/overlay"],
        ["mani_skill", "3.0.1", "/sdk"],
        ["sapien", "3.0.3", "/sdk"],
        ["gymnasium", "1.2.3", "/sdk"],
        ["torch", "2.14.0+cpu", "/sdk"],
    ]


def command(body: bytes) -> tuple[int, str]:
    stdout, stderr = StringIO(), StringIO()
    with (
        patch.object(Path, "open", return_value=BytesIO(body)) as opened,
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        try:
            code = main(["synthetic.json"])
        except SystemExit as error:
            if error.code != 2:
                raise
            code = 2
        opened.assert_called_once_with("rb")
    return code, stdout.getvalue() + stderr.getvalue()


class TestNativeMemoryProfile(TestCase):
    def test_literal_cpu_versions_in_two_prefixes_with_unrelated_packages(self):
        rows = observed() + [["unrelated", "0", "/sdk"]]
        code, message = command(json.dumps(rows).encode().ljust(64 * 1024))
        self.assertEqual(code, 0)
        self.assertIn("Native compatibility remains unverified", message)
        self.assertEqual(compare_profile(rows[::-1]), [])

    def test_report_all_gaps_and_preserve_the_cpu_build_suffix(self):
        rows = observed()
        rows[0][1] = "3.11.0"
        rows[1][1] = "2.4.6"
        rows[-1][1] = "2.14.0"
        del rows[5:7]
        code, message = command(json.dumps(rows).encode())
        self.assertEqual(code, 1)
        self.assertEqual(
            message.splitlines(),
            [
                "python: expected 3.12.3, found 3.11.0 at /overlay/python",
                "numpy: expected 1.26.4, found 2.4.6 at /overlay",
                "mani-skill: missing from inventory (expected 3.0.1)",
                "sapien: missing from inventory (expected 3.0.3)",
                "torch: expected 2.14.0+cpu, found 2.14.0 at /sdk",
            ],
        )

    def test_first_match_cannot_hide_a_second_origin_even_at_the_same_version(self):
        rows = observed() + [["Mani.Skill", "3.0.1", "/different"], ["numpy", "2.4.6", "/sdk"]]
        expected = [
            "numpy: multiple entries (expected 1.26.4): 1.26.4 at /overlay, 2.4.6 at /sdk",
            "mani-skill: multiple entries (expected 3.0.1): 3.0.1 at /different, 3.0.1 at /sdk",
        ]
        self.assertEqual(compare_profile(rows), expected)
        self.assertEqual(compare_profile(rows[::-1]), expected)

    def test_unavailable_receipt_stops_without_falling_back_to_installed_packages(self):
        stderr = StringIO()
        with (
            patch.object(Path, "open", side_effect=PermissionError("denied")) as opened,
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as refused,
        ):
            main(["synthetic.json"])
        opened.assert_called_once_with("rb")
        self.assertEqual(refused.exception.code, 2)
        self.assertIn("denied", stderr.getvalue())

    def test_bad_inventory_cannot_be_read_as_a_clean_profile(self):
        for body in (
            b"not JSON",
            b"\xff",
            b"{}",
            b'[["numpy","1.26.4"]]',
            b'[["torch", false, "/sdk"]]',
            b'[["sapien", "3.0.3", " "]]',
            b'[["sapien", "3.0.3", "x\\ny"]]',
            b" " * 65537,
        ):
            with self.subTest(prefix=body[:40]):
                code, message = command(body)
                self.assertEqual(code, 2)
                self.assertNotIn("versions match", message)
