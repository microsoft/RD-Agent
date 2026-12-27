from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from rdagent.components.coder.factor_coder import eva_utils
from rdagent.components.coder.factor_coder.eva_utils import (
    FactorEqualValueRatioEvaluator,
    FactorValueEvaluator,
)
from rdagent.core.experiment import Workspace


class _StubFactorWorkspace(Workspace):
    def __init__(self, df: pd.DataFrame | pd.Series | None) -> None:
        self._df = df
        self.target_task = None

    @property
    def all_codes(self) -> str:
        return ""

    def copy(self) -> _StubFactorWorkspace:
        return _StubFactorWorkspace(None if self._df is None else self._df.copy())

    def create_ws_ckp(self) -> None:
        return None

    def recover_ws_ckp(self) -> None:
        return None

    def execute(self) -> tuple[str, pd.DataFrame | pd.Series | None]:
        return "ok", self._df


def _daily_index(n: int) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [pd.date_range("2020-01-01", periods=n, freq="D"), [f"INST_{i}" for i in range(n)]],
        names=["datetime", "instrument"],
    )


def _eval_ratio(
    gen_df: pd.DataFrame | pd.Series | None,
    gt_df: pd.DataFrame | pd.Series | None,
) -> tuple[str, float]:
    evaluator = FactorEqualValueRatioEvaluator()
    msg, ratio = evaluator.evaluate(
        implementation=_StubFactorWorkspace(gen_df),
        gt_implementation=_StubFactorWorkspace(gt_df),
    )
    return msg, float(ratio)


@pytest.mark.offline
def test_equal_value_ratio_none_dataframe() -> None:
    gt = pd.DataFrame({"v": [1, 2]}, index=_daily_index(2), dtype="int64")
    msg, ratio = _eval_ratio(None, gt)
    assert "None" in msg
    assert ratio == -1.0


@pytest.mark.offline
@pytest.mark.parametrize(
    ("dtype", "gen_vals", "gt_vals", "expected_ratio"),
    [
        ("int64", [-(2**63)] * 4, [0] * 4, 0.0),
        ("int64", [0] * 4, [-(2**63)] * 4, 0.0),
        ("int64", [-(2**63)] * 4, [-(2**63)] * 4, 1.0),
        ("int64", [-(2**63) + 1] * 4, [0] * 4, 0.0),
        ("int64", [-(2**63), 2, 3, 4], [0, 2, 3, 4], 0.75),
        ("int64", [2**63 - 1] * 4, [-1] * 4, 0.0),
        ("int32", [-(2**31), 2**31 - 1], [0, -1], 0.0),
        ("int32", [-(2**30), 2**30], [2**30, -(2**30)], 0.0),
        ("int16", [-32768, 32767], [0, -1], 0.0),
        ("int16", [-16384, 16384], [16384, -16384], 0.0),
        ("int8", [-128, 127], [0, -1], 0.0),
        ("int8", [-64, 64, -64, 64], [64, -64, 64, -64], 0.0),
        ("int8", [-63, 63, -63, 63], [64, -64, 64, -64], 0.0),
    ],
)
def test_equal_value_ratio_signed_integer_overflow_boundaries(
    dtype: str,
    gen_vals: list[int],
    gt_vals: list[int],
    expected_ratio: float,
) -> None:
    idx = _daily_index(len(gen_vals))
    gen_df = pd.DataFrame({"v": gen_vals}, index=idx, dtype=dtype)
    gt_df = pd.DataFrame({"v": gt_vals}, index=idx, dtype=dtype)
    msg, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(expected_ratio)
    if expected_ratio == 1.0:
        assert "All values in the dataframes are equal" in msg
    else:
        assert "Some values differ" in msg


@pytest.mark.offline
@pytest.mark.parametrize(
    ("dtype", "gen_vals", "gt_vals", "expected_ratio"),
    [
        ("uint8", [0, 10, 255], [1, 10, 0], 1 / 3),
        ("uint16", [0, 65535], [65535, 65535], 0.5),
        ("uint32", [0, 2**32 - 1], [1, 2**32 - 2], 0.0),
        ("uint64", [0, 2**63, 2**64 - 1], [1, 2**63 + 1, 2**64 - 1], 1 / 3),
    ],
)
def test_equal_value_ratio_unsigned_integer_underflow(
    dtype: str,
    gen_vals: list[int],
    gt_vals: list[int],
    expected_ratio: float,
) -> None:
    idx = _daily_index(len(gen_vals))
    gen_df = pd.DataFrame({"v": gen_vals}, index=idx, dtype=dtype)
    gt_df = pd.DataFrame({"v": gt_vals}, index=idx, dtype=dtype)
    _, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(expected_ratio)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("gen_dtype", "gt_dtype", "gen_vals", "gt_vals", "expected_ratio"),
    [
        ("int64", "int64", [2**53, 2**62, 2**63 - 1], [2**53 + 1, 2**62 + 1, 2**63 - 2], 0.0),
        ("uint64", "uint64", [2**53, 2**63, 2**64 - 1], [2**53 + 1, 2**63 + 1, 2**64 - 2], 0.0),
        ("int64", "uint64", [2**62, -1, 2**62], [2**62 + 1, 2**64 - 1, 2**62], 1 / 3),
        ("Int64", "UInt64", [2**62 + 1, 2**62, pd.NA], [2**62, 2**62, pd.NA], 1 / 3),
    ],
)
def test_equal_value_ratio_large_64bit_integer_precision(
    gen_dtype: str,
    gt_dtype: str,
    gen_vals: list[object],
    gt_vals: list[object],
    expected_ratio: float,
) -> None:
    idx = _daily_index(len(gen_vals))
    gen_df = pd.DataFrame({"v": pd.Series(gen_vals, index=idx, dtype=gen_dtype)})
    gt_df = pd.DataFrame({"v": pd.Series(gt_vals, index=idx, dtype=gt_dtype)})
    _, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(expected_ratio)


@pytest.mark.offline
def test_equal_value_ratio_nullable_integers_with_na() -> None:
    idx = _daily_index(4)
    gen_df = pd.DataFrame({"v": pd.Series([-(2**63), 5, pd.NA, pd.NA], index=idx, dtype="Int64")})
    gt_df = pd.DataFrame({"v": pd.Series([0, 5, 5, pd.NA], index=idx, dtype="Int64")})
    msg, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(0.25)
    assert "Some values differ" in msg

    gen_u = pd.DataFrame({"v": pd.Series([0, 2**64 - 1, pd.NA], index=_daily_index(3), dtype="UInt64")})
    gt_u = pd.DataFrame({"v": pd.Series([2**64 - 1, 2**64 - 1, pd.NA], index=_daily_index(3), dtype="UInt64")})
    _, ratio_u = _eval_ratio(gen_u, gt_u)
    assert ratio_u == pytest.approx(1 / 3)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("gen_dtype", "gt_dtype", "gen_vals", "gt_vals", "expected_ratio"),
    [
        ("int64", "float64", [-(2**63)], [0.0], 0.0),
        ("int64", "float64", [-(2**63)], [float(-(2**63))], 1.0),
        ("int64", "float64", [-(2**63) + 1], [float(-(2**63))], 0.0),
        ("int64", "float64", [2**63 - 1], [float(2**63)], 0.0),
        ("int64", "float64", [2**60 + 1, 2**60], [float(2**60), float(2**60)], 0.5),
        ("float64", "int64", [float(2**60), 10.0 + 5e-7, 10.0 + 2e-6], [2**60 + 1, 10, 10], 1 / 3),
        ("uint64", "float64", [2**63 + 1, 2**63], [float(2**63), float(2**63)], 0.5),
        ("int64", "float64", [0, 0, 0], [np.nan, np.inf, -np.inf], 0.0),
        ("Int64", "Float64", [2**60 + 1, 10, pd.NA], [float(2**60), 10.0 + 5e-7, 10.0], 1 / 3),
    ],
)
def test_equal_value_ratio_mixed_integer_and_float_columns(
    gen_dtype: str,
    gt_dtype: str,
    gen_vals: list[object],
    gt_vals: list[object],
    expected_ratio: float,
) -> None:
    idx = _daily_index(len(gen_vals))
    gen_df = pd.DataFrame({"v": pd.Series(gen_vals, index=idx, dtype=gen_dtype)})
    gt_df = pd.DataFrame({"v": pd.Series(gt_vals, index=idx, dtype=gt_dtype)})
    _, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(expected_ratio)


@pytest.mark.offline
def test_equal_value_ratio_floats_nan_inf_and_narrow_floats() -> None:
    idx = _daily_index(4)
    gen_df = pd.DataFrame({"v": [1.0, 1.0, np.nan, np.inf]}, index=idx, dtype="float64")
    gt_df = pd.DataFrame({"v": [1.0 + 5e-7, 1.0 + 2e-6, np.nan, np.inf]}, index=idx, dtype="float64")
    msg, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(0.25)
    assert "Some values differ" in msg

    idx2 = _daily_index(2)
    gen_f16 = pd.DataFrame({"v": [30000.0, 1.0]}, index=idx2, dtype="float16")
    gt_f16 = pd.DataFrame({"v": [-30000.0, 1.0]}, index=idx2, dtype="float16")
    _, ratio_f16 = _eval_ratio(gen_f16, gt_f16)
    assert ratio_f16 == pytest.approx(0.5)

    gen_nullable_f = pd.DataFrame({"v": pd.Series([1.0, pd.NA], index=idx2, dtype="Float64")})
    gt_nullable_f = pd.DataFrame({"v": pd.Series([1.0 + 5e-7, pd.NA], index=idx2, dtype="Float64")})
    _, ratio_nf = _eval_ratio(gen_nullable_f, gt_nullable_f)
    assert ratio_nf == pytest.approx(0.5)


@pytest.mark.offline
def test_equal_value_ratio_mismatched_index_and_multicolumn() -> None:
    idx_all = _daily_index(3)
    gen_df = pd.DataFrame({"v": [2**62, 5]}, index=idx_all[:2], dtype="int64")
    gt_df = pd.DataFrame({"v": [2**62 + 1, 5]}, index=idx_all[[0, 2]], dtype="int64")
    msg, ratio = _eval_ratio(gen_df, gt_df)
    assert ratio == pytest.approx(0.0)
    assert "Some values differ" in msg

    idx2 = _daily_index(2)
    multi_gen = pd.DataFrame({"a": [1, 2], "b": [-64, 64]}, index=idx2)
    multi_gen["b"] = multi_gen["b"].astype("int8")
    multi_gt = pd.DataFrame({"a": [1, 2], "b": [64, -64]}, index=idx2)
    multi_gt["b"] = multi_gt["b"].astype("int8")
    msg_multi, ratio_multi = _eval_ratio(multi_gen, multi_gt)
    assert ratio_multi == pytest.approx(0.5)
    assert "Some values differ" in msg_multi


@pytest.mark.offline
def test_factor_value_evaluator_rejects_overflowing_int_implementations() -> None:
    class _FormatOKBackend:
        def build_messages_and_create_chat_completion(self, **_kwargs: object) -> str:
            return json.dumps({"output_format_feedback": "OK", "output_format_decision": True})

    index = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-02", periods=4, freq="D"), list("ABC")],
        names=["datetime", "instrument"],
    )
    gt_vals = [0, 0, 0, 0, 0, -1, 1, -1, 1, -1, 0, 1]
    gen_vals = [-(2**63)] * 5 + [-1, 1, -1, 1, -1, 0, 1]
    gt_ws = _StubFactorWorkspace(pd.DataFrame({"gt_factor": gt_vals}, index=index, dtype="int64"))
    gen_ws = _StubFactorWorkspace(pd.DataFrame({"gt_factor": gen_vals}, index=index, dtype="int64"))

    msg, ratio = FactorEqualValueRatioEvaluator().evaluate(gen_ws, gt_ws)
    assert float(ratio) == pytest.approx(7 / 12)
    assert "Some values differ" in msg

    with patch.object(eva_utils, "APIBackend", _FormatOKBackend):
        feedback, decision = FactorValueEvaluator().evaluate(gen_ws, gt_ws)

    assert decision is not True
    assert "All values in the dataframes are equal" not in feedback
