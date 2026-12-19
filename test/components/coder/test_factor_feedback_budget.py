from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rdagent.components.coder.factor_coder import eva_utils


@pytest.mark.offline
@pytest.mark.parametrize("evaluator", [eva_utils.FactorCodeEvaluator, eva_utils.FactorFinalDecisionEvaluator])
@pytest.mark.parametrize(("length", "expected"), [(2, 2), (1024, 2), (2048, 2), (4096, None)])
def test_factor_feedback_budget(
    monkeypatch: pytest.MonkeyPatch,
    evaluator: type[eva_utils.FactorCodeEvaluator] | type[eva_utils.FactorFinalDecisionEvaluator],
    length: int,
    expected: int | None,
) -> None:
    backend = Mock(chat_token_limit=2)
    # Count only feedback characters so both real templates have the same budget.
    backend.build_messages_and_calculate_token.side_effect = lambda **kwargs: kwargs["user_prompt"].count("~")
    complete = backend.build_messages_and_create_chat_completion
    complete.return_value = '{"final_decision": true, "final_feedback": "ok"}'
    monkeypatch.setattr(eva_utils, "APIBackend", lambda: backend)

    def evaluate() -> None:
        evaluator().evaluate(
            target_task=SimpleNamespace(get_task_information=lambda: "factor"),
            implementation=SimpleNamespace(all_codes="pass"),
            execution_feedback="~" * length,
            code_feedback="ok",
            value_feedback="ok",
        )

    if expected is None:
        with pytest.raises(ValueError, match="token limit"):
            evaluate()
        complete.assert_not_called()
    else:
        evaluate()
        complete.assert_called_once()
        assert complete.call_args.kwargs["user_prompt"].count("~") == expected
