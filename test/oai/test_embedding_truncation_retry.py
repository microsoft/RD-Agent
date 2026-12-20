import pytest

from rdagent.oai.backend import base as backend_base

pytestmark = pytest.mark.offline


class TooLongError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class StubBackend(backend_base.APIBackend):
    def __init__(self, error_message: str) -> None:
        self.retry_wait_seconds = 0
        self.use_embedding_cache = False
        self.dump_embedding_cache = False
        self.error_message = error_message
        self.seen_inputs: list[list[str]] = []

    def supports_response_schema(self) -> bool:
        return False

    def _calculate_token_from_messages(self, messages) -> int:
        return 0

    def _create_embedding_inner_function(self, input_content_list: list[str]) -> list[list[float]]:
        self.seen_inputs.append(list(input_content_list))
        if input_content_list == ["short"]:
            return [[1.0]]
        raise TooLongError(self.error_message)

    def _create_chat_completion_inner_function(self, messages, response_format=None, *args, **kwargs):
        raise NotImplementedError


@pytest.mark.parametrize(
    "error_message",
    [
        "This model's maximum context length is 8192 tokens",
        "input must have less than 8192 tokens",
        "input (1885 tokens) is too large to process. "
        "increase the physical batch size (current batch size: 512)",
    ],
)
def test_embedding_too_long_error_truncates_and_retries(monkeypatch, error_message: str) -> None:
    monkeypatch.setattr(backend_base.LLM_SETTINGS, "max_retry", 3)
    monkeypatch.setattr(backend_base, "truncate_content_list", lambda content, model: ["short"])
    backend = StubBackend(error_message)

    result = backend._try_create_chat_completion_or_embedding(
        embedding=True,
        input_content_list=["a very long factor description"],
    )

    assert result == [[1.0]]
    assert backend.seen_inputs == [["a very long factor description"], ["short"]]


def test_unrelated_embedding_error_is_not_truncated(monkeypatch) -> None:
    monkeypatch.setattr(backend_base.LLM_SETTINGS, "max_retry", 2)
    truncate_calls = []
    monkeypatch.setattr(
        backend_base,
        "truncate_content_list",
        lambda content, model: truncate_calls.append(content) or ["short"],
    )
    monkeypatch.setattr(backend_base.RD_Agent_TIMER_wrapper, "api_fail_count", 0)
    monkeypatch.setattr(backend_base.RD_Agent_TIMER_wrapper, "latest_api_fail_time", None)
    backend = StubBackend("connection reset by peer")

    with pytest.raises(RuntimeError, match="Failed to create chat completion after 2 retries"):
        backend._try_create_chat_completion_or_embedding(
            embedding=True,
            input_content_list=["a very long factor description"],
        )

    assert truncate_calls == []
    assert backend.seen_inputs == [["a very long factor description"]] * 2


def test_embedding_still_too_long_after_truncation_raises_guidance(monkeypatch) -> None:
    monkeypatch.setattr(backend_base.LLM_SETTINGS, "max_retry", 3)
    monkeypatch.setattr(backend_base, "truncate_content_list", lambda content, model: ["still too long"])
    backend = StubBackend(
        "input (1885 tokens) is too large to process. "
        "increase the physical batch size (current batch size: 512)",
    )

    with pytest.raises(RuntimeError, match="Embedding failed even after truncation"):
        backend._try_create_chat_completion_or_embedding(
            embedding=True,
            input_content_list=["a very long factor description"],
        )

    assert backend.seen_inputs == [["a very long factor description"], ["still too long"]]
