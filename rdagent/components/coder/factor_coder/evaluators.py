import re

from rdagent.components.coder.CoSTEER.evaluators import (
    CoSTEEREvaluator,
    CoSTEERMultiFeedback,
    CoSTEERSingleFeedbackDeprecated,
)
from rdagent.components.coder.factor_coder.eva_utils import (
    FactorCodeEvaluator,
    FactorFinalDecisionEvaluator,
    FactorValueEvaluator,
)
from rdagent.components.coder.factor_coder.factor import FactorTask
from rdagent.core.evolving_framework import QueriedKnowledge
from rdagent.core.experiment import Workspace

FactorSingleFeedback = CoSTEERSingleFeedbackDeprecated


# First line of a warning as printed by the default warnings handler, e.g.
# ``/path/to/factor.py:12: FutureWarning: ...`` (optionally prefixed by the logging module's
# ``WARNING:py.warnings:`` when ``logging.captureWarnings`` is enabled).
_WARNING_HEADER_RE = re.compile(r"^(?:WARNING:py\.warnings:)?\S.*?:\d+: \w*Warning:(?: |$)")
# Warnings whose filename is a pseudo-file such as ``<string>`` (``python -c`` or ``exec``),
# ``<stdin>`` or ``<frozen ...>`` have no source to echo, so no source line follows them.
_NO_SOURCE_FILENAME_RE = re.compile(r"^(?:WARNING:py\.warnings:)?<[^<>]*>:\d+: ")
# Lines that start a new diagnostic block and therefore never belong to a preceding warning.
_DIAGNOSTIC_BOUNDARY_PREFIXES = (
    "Traceback (most recent call last):",
    "During handling of the above exception",
    "The above exception was the direct cause",
    "Exception Group Traceback",
    "  + Exception Group Traceback",
)
# ``tracemalloc`` output appended to a warning when allocation tracing is enabled.
_TRACEMALLOC_HEADER = "Object allocated at (most recent call last):"
_TRACEMALLOC_HINT_RE = re.compile(r"^\w*Warning: Enable tracemalloc to get the object allocation traceback$")
_TRACEMALLOC_FRAME_RE = re.compile(r'^  File ".*", lineno \d+$')


def _is_warning_source_line(line: str) -> bool:
    """The default warnings handler echoes the source line indented by exactly two spaces."""
    return line.startswith("  ") and not line.startswith("   ") and line.strip() != ""


def _consume_warning_block(lines: list[str], start: int) -> int | None:
    """Return the index just past the warning block starting at ``lines[start]``.

    A formatted warning is the header line, optional continuation lines of a multi-line
    message, and optionally the echoed source line (indented by two spaces). Returns
    ``None`` when ``lines[start]`` does not start a warning diagnostic.
    """
    if not _WARNING_HEADER_RE.match(lines[start]):
        return None
    n = len(lines)
    i = start + 1
    if _NO_SOURCE_FILENAME_RE.match(lines[start]):
        # No source line is echoed, so the following lines are unrelated output and must be
        # kept. Only an attached tracemalloc traceback (handled below) can belong to it.
        return _consume_tracemalloc_block(lines, i)
    # Continuation lines of a multi-line warning message precede the echoed source line.
    j = i
    while j < n and not _is_warning_source_line(lines[j]):
        candidate = lines[j]
        if (
            _WARNING_HEADER_RE.match(candidate)
            or candidate.startswith(_DIAGNOSTIC_BOUNDARY_PREFIXES)
            or candidate.startswith(('  File "', "    "))
        ):
            j = -1
            break
        j += 1
    if j != -1 and j < n:
        i = j + 1
    elif i < n and _is_warning_source_line(lines[i]):
        i += 1
    return _consume_tracemalloc_block(lines, i)


def _consume_tracemalloc_block(lines: list[str], i: int) -> int:
    """Skip the optional ``tracemalloc`` allocation traceback that belongs to a warning."""
    n = len(lines)
    if i < n and lines[i] == _TRACEMALLOC_HEADER:
        i += 1
        while i < n and (_TRACEMALLOC_FRAME_RE.match(lines[i]) or lines[i].startswith("    ")):
            i += 1
    elif i < n and _TRACEMALLOC_HINT_RE.match(lines[i]):
        i += 1
    return i


def remove_warning_diagnostics(execution_feedback: str) -> str:
    """Remove ordinary Python warning diagnostics from execution feedback.

    Only formatted warning records (``<file>:<lineno>: <Category>Warning: ...`` and the
    continuation lines that belong to them) are dropped. Traceback blocks and the
    terminating exception line are kept even when they contain the word "warning", e.g.
    ``KeyError: 'warning_flag'`` or a ``RuntimeWarning`` promoted to an exception.
    """
    lines = execution_feedback.split("\n")
    kept: list[str] = []
    i = 0
    while i < len(lines):
        end = _consume_warning_block(lines, i)
        if end is None:
            kept.append(lines[i])
            i += 1
        else:
            i = end
    return "\n".join(kept)


class FactorEvaluatorForCoder(CoSTEEREvaluator):
    """This class is the v1 version of evaluator for a single factor implementation.
    It calls several evaluators in share modules to evaluate the factor implementation.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.value_evaluator = FactorValueEvaluator(self.scen)
        self.code_evaluator = FactorCodeEvaluator(self.scen)
        self.final_decision_evaluator = FactorFinalDecisionEvaluator(self.scen)

    def evaluate(
        self,
        target_task: FactorTask,
        implementation: Workspace,
        gt_implementation: Workspace = None,
        queried_knowledge: QueriedKnowledge = None,
        **kwargs,
    ) -> FactorSingleFeedback:
        if implementation is None:
            return None

        target_task_information = target_task.get_task_information()
        if (
            queried_knowledge is not None
            and target_task_information in queried_knowledge.success_task_to_knowledge_dict
        ):
            return queried_knowledge.success_task_to_knowledge_dict[target_task_information].feedback
        elif queried_knowledge is not None and target_task_information in queried_knowledge.failed_task_info_set:
            return FactorSingleFeedback(
                execution_feedback="This task has failed too many times, skip implementation.",
                value_generated_flag=False,
                code_feedback="This task has failed too many times, skip code evaluation.",
                value_feedback="This task has failed too many times, skip value evaluation.",
                final_decision=False,
                final_feedback="This task has failed too many times, skip final decision evaluation.",
                final_decision_based_on_gt=False,
            )
        else:
            factor_feedback = FactorSingleFeedback()

            # 1. Get factor execution feedback to generated implementation and remove the long list of numbers in execution feedback
            (
                execution_feedback,
                gen_df,
            ) = implementation.execute()

            execution_feedback = re.sub(r"(?<=\D)(,\s+-?\d+\.\d+){50,}(?=\D)", ", ", execution_feedback)
            factor_feedback.execution_feedback = remove_warning_diagnostics(execution_feedback)

            # 2. Get factor value feedback
            if gen_df is None:
                factor_feedback.value_feedback = "No factor value generated, skip value evaluation."
                factor_feedback.value_generated_flag = False
                decision_from_value_check = None
            else:
                factor_feedback.value_generated_flag = True
                (
                    factor_feedback.value_feedback,
                    decision_from_value_check,
                ) = self.value_evaluator.evaluate(
                    implementation=implementation, gt_implementation=gt_implementation, version=target_task.version
                )

            factor_feedback.final_decision_based_on_gt = gt_implementation is not None

            if decision_from_value_check is not None and decision_from_value_check is True:
                # To avoid confusion, when same_value_or_high_correlation is True, we do not need code feedback
                factor_feedback.code_feedback = "Final decision is True and there are no code critics."
                factor_feedback.final_decision = decision_from_value_check
                factor_feedback.final_feedback = "Value evaluation passed, skip final decision evaluation."
            elif decision_from_value_check is not None and decision_from_value_check is False:
                factor_feedback.code_feedback, _ = self.code_evaluator.evaluate(
                    target_task=target_task,
                    implementation=implementation,
                    execution_feedback=factor_feedback.execution_feedback,
                    value_feedback=factor_feedback.value_feedback,
                    gt_implementation=gt_implementation,
                )
                factor_feedback.final_decision = decision_from_value_check
                factor_feedback.final_feedback = "Value evaluation failed, skip final decision evaluation."
            else:
                factor_feedback.code_feedback, _ = self.code_evaluator.evaluate(
                    target_task=target_task,
                    implementation=implementation,
                    execution_feedback=factor_feedback.execution_feedback,
                    value_feedback=factor_feedback.value_feedback,
                    gt_implementation=gt_implementation,
                )
                (
                    factor_feedback.final_decision,
                    factor_feedback.final_feedback,
                ) = self.final_decision_evaluator.evaluate(
                    target_task=target_task,
                    execution_feedback=factor_feedback.execution_feedback,
                    value_feedback=factor_feedback.value_feedback,
                    code_feedback=factor_feedback.code_feedback,
                )
            return factor_feedback


# TODO:
def shorten_prompt(tpl: str, render_kwargs: dict, shorten_key: str, max_trail: int = 10) -> str:
    """When the prompt is too long. We have to shorten it.
    But we should not truncate the prompt directly, so we should find the key we want to shorten and then shorten it.
    """
    # TODO: this should replace most of code in
    # - FactorFinalDecisionEvaluator.evaluate
    # - FactorCodeEvaluator.evaluate
