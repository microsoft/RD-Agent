import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from rdagent.components.coder.factor_coder.evaluators import remove_warning_diagnostics


def run_command(code: str) -> str:
    """Run ``code`` with ``python -c`` and return its combined stdout/stderr."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return proc.stdout


def run_script(source: str, *args: str) -> str:
    """Run ``source`` in a real Python subprocess and return its combined stdout/stderr."""
    with TemporaryDirectory() as tmp:
        script = Path(tmp) / "factor.py"
        script.write_text(textwrap.dedent(source))
        proc = subprocess.run(
            [sys.executable, str(script), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return proc.stdout.replace(str(script.parent), "/path/to")


@pytest.mark.offline
class RemoveWarningDiagnosticsTest(unittest.TestCase):
    def test_key_error_containing_warning_is_preserved(self):
        flag = run_script(
            """
            import sys
            data = {"warning_level": 1}
            print(data[sys.argv[1]])
            """,
            "warning_flag",
        )
        level = run_script(
            """
            import sys
            data = {"warning_flag": 1}
            print(data[sys.argv[1]])
            """,
            "warning_level",
        )
        self.assertIn("KeyError: 'warning_flag'", flag)
        self.assertIn("KeyError: 'warning_level'", level)

        filtered_flag = remove_warning_diagnostics(flag)
        filtered_level = remove_warning_diagnostics(level)
        self.assertEqual(filtered_flag, flag)
        self.assertEqual(filtered_level, level)
        self.assertIn("KeyError: 'warning_flag'", filtered_flag)
        self.assertIn("Traceback (most recent call last):", filtered_flag)
        # Distinct failures must stay distinguishable.
        self.assertNotEqual(filtered_flag, filtered_level)

    def test_promoted_runtime_warning_is_preserved(self):
        output = run_script(
            """
            import warnings

            warnings.simplefilter("error")
            warnings.warn("divide by zero encountered", RuntimeWarning)
            """,
        )
        self.assertIn("RuntimeWarning: divide by zero encountered", output)

        filtered = remove_warning_diagnostics(output)
        self.assertEqual(filtered, output)
        self.assertIn("Traceback (most recent call last):", filtered)
        self.assertIn("RuntimeWarning: divide by zero encountered", filtered)

    def test_ordinary_warning_is_removed_but_exception_is_kept(self):
        output = run_script(
            """
            import warnings

            warnings.warn("deprecated factor helper", FutureWarning)
            raise ValueError("invalid warning category")
            """,
        )
        self.assertIn("FutureWarning: deprecated factor helper", output)

        filtered = remove_warning_diagnostics(output)
        self.assertNotIn("FutureWarning", filtered)
        self.assertNotIn("warnings.warn", filtered)
        self.assertEqual(
            filtered,
            "Traceback (most recent call last):\n"
            '  File "/path/to/factor.py", line 5, in <module>\n'
            '    raise ValueError("invalid warning category")\n'
            "ValueError: invalid warning category\n",
        )

    def test_multiline_warning_message_is_removed(self):
        output = run_script(
            """
            import warnings

            warnings.warn("first line\\nsecond line")
            print("factor computed")
            """,
        )
        self.assertIn("second line", output)
        self.assertEqual(remove_warning_diagnostics(output), "factor computed\n")

    def test_warning_without_source_line_keeps_following_failure_output(self):
        # ``python -c`` reports warnings as ``<string>:...``, which has no source line to echo.
        for reason in ("missing factor", "invalid shape"):
            with self.subTest(reason=reason):
                output = run_command(
                    "import warnings, sys; warnings.warn('old API'); "
                    f"sys.exit('Validation failed: {reason}\\n  expected 2 columns')"
                )
                self.assertIn("<string>:1: UserWarning: old API", output)

                filtered = remove_warning_diagnostics(output)
                self.assertNotIn("UserWarning", filtered)
                self.assertEqual(filtered, f"Validation failed: {reason}\n  expected 2 columns\n")

    def test_warning_without_source_line_keeps_immediately_indented_output(self):
        feedback = "<string>:1: UserWarning: old API\n  expected 2 columns\n"
        self.assertEqual(remove_warning_diagnostics(feedback), "  expected 2 columns\n")

        feedback = "<stdin>:2: UserWarning: stdin warn\nValidation failed\n  detail\n"
        self.assertEqual(remove_warning_diagnostics(feedback), "Validation failed\n  detail\n")

        feedback = (
            "WARNING:py.warnings:<string>:1: UserWarning: cap\n\n"
            "Validation failed: missing factor\n  expected 2 columns\n"
        )
        self.assertEqual(
            remove_warning_diagnostics(feedback),
            "\nValidation failed: missing factor\n  expected 2 columns\n",
        )

    def test_warning_without_source_line_followed_by_traceback_or_at_end(self):
        output = run_command("import warnings; warnings.warn('old API'); raise ValueError('boom')")
        self.assertIn("<string>:1: UserWarning: old API", output)
        filtered = remove_warning_diagnostics(output)
        self.assertNotIn("UserWarning", filtered)
        self.assertIn("Traceback (most recent call last):", filtered)
        self.assertIn("ValueError: boom", filtered)

        output = run_command("import warnings; warnings.warn('old API')")
        self.assertIn("UserWarning: old API", output)
        self.assertEqual(remove_warning_diagnostics(output), "")

    def test_ordinary_warning_and_its_source_line_are_removed(self):
        feedback = "/path/to/factor.py:3: UserWarning: ordinary\n" '  warnings.warn("ordinary")\n' "done\n"
        self.assertEqual(remove_warning_diagnostics(feedback), "done\n")

    def test_feedback_without_warnings_is_unchanged(self):
        feedback = "Execution succeeded without error.\nExpected output file found.\n"
        self.assertEqual(remove_warning_diagnostics(feedback), feedback)
        self.assertEqual(remove_warning_diagnostics(""), "")


if __name__ == "__main__":
    unittest.main()
