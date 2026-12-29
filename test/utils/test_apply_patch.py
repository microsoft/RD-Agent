from pathlib import Path

import pytest

from rdagent.utils.agent.apply_patch import (
    DiffError,
    apply_patch_from_text,
    text_to_patch,
)

pytestmark = pytest.mark.offline


def model_code(reset: str = "pass", fit: str = "pass") -> str:
    return f"""class Base:
    def fit(self):
        pass

class Model:
    def reset(self):
        {reset}

    def fit(self):
        {fit}
"""


@pytest.mark.parametrize("class_header", ["class Model:", "class Model"])
def test_stacked_context_selects_the_requested_method(tmp_path: Path, class_header: str) -> None:
    target = tmp_path / "model.py"
    target.write_text(model_code())
    patch = f"""*** Begin Patch
*** Update File: model.py
@@ {class_header}
@@     def fit(self):
-        pass
+        train()
*** End Patch"""

    edits = apply_patch_from_text(patch, prefix=tmp_path)

    assert edits == {str(target): model_code(fit="train()")}


def test_two_hunks_with_the_same_class_header(tmp_path: Path) -> None:
    target = tmp_path / "model.py"
    target.write_text(model_code())
    patch = """*** Begin Patch
*** Update File: model.py
@@ class Model:
@@     def reset(self):
-        pass
+        clear()

     def fit(self):
@@ class Model:
@@     def fit(self):
-        pass
+        train()
*** End Patch"""

    edits = apply_patch_from_text(patch, prefix=tmp_path)

    assert edits == {str(target): model_code(reset="clear()", fit="train()")}


@pytest.mark.parametrize(
    ("class_name", "method"),
    [("Missing", "fit"), ("Model", "missing"), ("Base", "reset"), ("Model", "reset")],
)
def test_missing_context_cannot_redirect_a_hunk(class_name: str, method: str) -> None:
    patch = f"""*** Begin Patch
*** Update File: model.py
@@ class {class_name}:
@@     def {method}(self):
-        pass
+        train()
*** End Patch"""
    with pytest.raises(DiffError, match="Invalid context"):
        text_to_patch(patch, {"model.py": model_code(reset="clear()")})
