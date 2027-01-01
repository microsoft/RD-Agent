from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import httpx
import litellm
import openai
import pytest
from pydantic import BaseModel

from rdagent.oai.backend.base import (
    APIBackend,
    _is_open_turn_rejection_error,
    is_open_turn_continuation_endpoint,
)
from rdagent.oai.backend.deprec import DeprecBackend  # type: ignore[attr-defined]
from rdagent.oai.backend.litellm import LITELLM_SETTINGS, LiteLLMAPIBackend
from rdagent.oai.llm_conf import LLM_SETTINGS

pytestmark = pytest.mark.offline


class _SampleSchema(BaseModel):
    answer: str


def _make_non_stream_response(content: str, finish_reason: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(total_tokens=10, prompt_tokens=5, completion_tokens=5),
    )


def _make_openai_status_error(
    status_code: int,
    message: str,
    body: dict[str, Any] | None = None,
) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
    response: Any = httpx.Response(status_code, request=request)
    if status_code == 400:
        return openai.BadRequestError(message, response=response, body=body)
    if status_code == 422:
        return openai.UnprocessableEntityError(message, response=response, body=body)
    return openai.InternalServerError(message, response=response, body=body)


@pytest.fixture
def isolated_oai_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    env_keys = (
        "HOSTED_VLLM_API_BASE",
        "VLLM_API_BASE",
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "LITELLM_PROXY_API_BASE",
    )
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(litellm, "api_base", None, raising=False)
    monkeypatch.setattr(LLM_SETTINGS, "use_chat_cache", False)
    monkeypatch.setattr(LLM_SETTINGS, "dump_chat_cache", False)
    monkeypatch.setattr(LLM_SETTINGS, "log_llm_chat_content", False)
    monkeypatch.setattr(LLM_SETTINGS, "chat_continue_final_message", None)
    monkeypatch.setattr(LLM_SETTINGS, "chat_stream", False)
    monkeypatch.setattr(LLM_SETTINGS, "chat_model_map", {})
    monkeypatch.setattr(LLM_SETTINGS, "use_llama2", False)
    monkeypatch.setattr(LLM_SETTINGS, "use_gcr_endpoint", False)
    monkeypatch.setattr(LLM_SETTINGS, "chat_use_azure_deepseek", False)
    monkeypatch.setattr(LLM_SETTINGS, "chat_use_azure", False)
    monkeypatch.setattr(LLM_SETTINGS, "chat_openai_base_url", None)

    monkeypatch.setattr(LITELLM_SETTINGS, "chat_stream", False)
    monkeypatch.setattr(LITELLM_SETTINGS, "log_llm_chat_content", False)
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_continue_final_message", None)
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_model_map", {})


class _RecordingBackend(APIBackend):
    """Minimal APIBackend subclass for verifying base auto-continue behavior."""

    def __init__(self, responses: list[Any], *, supports_open_turn: bool = True) -> None:
        super().__init__(
            use_chat_cache=False,
            dump_chat_cache=False,
            use_embedding_cache=False,
            dump_embedding_cache=False,
        )
        self._responses = list(responses)
        self._supports_flag = supports_open_turn
        self.calls: list[dict[str, Any]] = []

    def supports_response_schema(self) -> bool:
        return True

    def _calculate_token_from_messages(self, messages: list[dict[str, Any]]) -> int:
        return 0

    def _create_embedding_inner_function(self, input_content_list: list[str]) -> list[list[float]]:
        return [[0.0] for _ in input_content_list]

    def _supports_open_turn_continuation(
        self,
        response_format: Any = None,
        **kwargs: Any,
    ) -> bool:
        return self._supports_flag

    def _create_chat_completion_inner_function(
        self,
        messages: list[dict[str, Any]],
        response_format: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[str, str | None]:
        self.calls.append(
            {
                "messages": deepcopy(messages),
                "response_format": response_format,
                "kwargs": deepcopy(kwargs),
            }
        )
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return cast("tuple[str, str | None]", outcome)


@pytest.mark.parametrize(
    ("provider", "api_base", "opt_in", "expected"),
    [
        # Eligible self-hosted vLLM and local/private OpenAI-compatible endpoints
        ("hosted_vllm", "http://127.0.0.1:8000/v1", None, True),
        ("hosted_vllm", "http://10.0.1.5:8000/v1", None, True),
        ("hosted_vllm", None, None, True),
        ("vllm", "http://localhost:8000/v1", None, True),
        ("openai", "http://localhost:8000/v1", None, True),
        ("openai", "http://127.0.0.1:8080/v1", None, True),
        ("openai", "http://[::1]:30000/v1", None, True),
        ("openai", "http://10.20.30.40:8000/v1", None, True),
        ("openai", "http://192.168.1.50:8000/v1", None, True),
        ("openai", "http://172.16.0.10:8000/v1", None, True),
        ("openai", "http://100.64.0.12:8000/v1", None, True),
        ("openai", "http://vllm:8000/v1", None, True),
        ("openai", "http://sglang.internal:30000/v1", None, True),
        ("openai", "http://llama-server.local:8080/v1", None, True),
        # Commercial hosted APIs must always be excluded (even with opt_in=True)
        ("openai", None, None, False),
        ("openai", None, True, False),
        ("openai", "https://api.openai.com/v1", None, False),
        ("openai", "https://api.openai.com/v1", True, False),
        ("anthropic", None, None, False),
        ("anthropic", None, True, False),
        ("gemini", None, None, False),
        ("gemini", None, True, False),
        ("deepseek", "https://api.deepseek.com/v1", None, False),
        ("deepseek", "https://api.deepseek.com/v1", True, False),
        ("openai", "https://api.deepseek.com/v1", True, False),
        ("azure", "https://my-res.openai.azure.com", None, False),
        ("azure", "https://my-res.openai.azure.com", True, False),
        ("openai", "https://my-res.openai.azure.com/openai/v1", True, False),
        ("bedrock", None, None, False),
        ("bedrock", None, True, False),
        ("openrouter", "https://openrouter.ai/api/v1", None, False),
        ("openrouter", "https://openrouter.ai/api/v1", True, False),
        ("openai", "https://openrouter.ai/api/v1", True, False),
        ("hosted_vllm", "https://api.openai.com/v1", None, False),
        # Ollama must always be excluded (even with opt_in=True)
        ("ollama", "http://localhost:11434", None, False),
        ("ollama", "http://localhost:11434", True, False),
        ("ollama_chat", "http://localhost:11434", None, False),
        ("openai", "http://localhost:11434/v1", None, False),
        ("openai", "http://localhost:11434/v1", True, False),
        ("openai", "http://127.0.0.1:11434/v1", None, False),
        ("hosted_vllm", "http://127.0.0.1:11434/v1", None, False),
        ("openai", "http://ollama:8000/v1", True, False),
        ("openai", "http://localhost:8000/ollama/v1", True, False),
        # Arbitrary public remote URLs are excluded by default, allowed only with opt_in=True
        ("openai", "https://api.example.com/v1", None, False),
        ("openai", "https://vllm.example.com/v1", True, True),
        # Explicit opt-out disables even otherwise eligible endpoints
        ("hosted_vllm", "http://127.0.0.1:8000/v1", False, False),
        ("openai", "http://localhost:8000/v1", False, False),
    ],
)
def test_endpoint_gating_rules(
    provider: str | None,
    api_base: str | None,
    opt_in: bool | None,
    expected: bool,
) -> None:
    assert is_open_turn_continuation_endpoint(provider=provider, api_base=api_base, opt_in=opt_in) is expected


def test_multi_cutoff_coalesces_single_trailing_assistant_and_preserves_whitespace(
    isolated_oai_settings: None,
) -> None:
    chunk1 = "def compute():\n    total = 0\n    "
    chunk2 = "for i in range(3):\n        "
    chunk3 = "total += i\n    return total\n"
    backend = _RecordingBackend(
        responses=[
            (chunk1, "length"),
            (chunk2, "length"),
            (chunk3, "stop"),
        ],
        supports_open_turn=True,
    )
    initial_messages = [
        {"role": "system", "content": "You write Python."},
        {"role": "user", "content": "Write compute()."},
    ]

    result = backend._create_chat_completion_auto_continue(messages=initial_messages)

    assert result == chunk1 + chunk2 + chunk3
    assert len(backend.calls) == 3

    # Call 0: initial request must not carry open-turn flags or assistant message
    assert backend.calls[0]["messages"] == initial_messages
    assert "extra_body" not in backend.calls[0]["kwargs"]

    # Call 1: single trailing assistant message with chunk1 verbatim (trailing 4 spaces)
    assert backend.calls[1]["messages"] == [
        *initial_messages,
        {"role": "assistant", "content": chunk1},
    ]
    assert backend.calls[1]["kwargs"]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }

    # Call 2: single coalesced trailing assistant message with chunk1 + chunk2 verbatim (NOT two assistant turns)
    assert backend.calls[2]["messages"] == [
        *initial_messages,
        {"role": "assistant", "content": chunk1 + chunk2},
    ]
    assert sum(1 for m in backend.calls[2]["messages"] if m["role"] == "assistant") == 1
    assert backend.calls[2]["messages"][-1]["content"].endswith("        ")
    assert backend.calls[2]["kwargs"]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }


def test_no_flag_leakage_or_extra_body_mutation(isolated_oai_settings: None) -> None:
    backend = _RecordingBackend(
        responses=[
            ("part1 ", "length"),
            ("part2", "stop"),
            ("normal answer", "stop"),
        ],
        supports_open_turn=True,
    )
    caller_extra_body = {"top_k": 40}
    messages = [{"role": "user", "content": "Generate long text."}]

    first_result = backend._create_chat_completion_auto_continue(
        messages=messages,
        extra_body=caller_extra_body,
    )
    second_result = backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Short question."}],
        extra_body=caller_extra_body,
    )

    assert first_result == "part1 part2"
    assert second_result == "normal answer"
    assert caller_extra_body == {"top_k": 40}

    assert backend.calls[0]["kwargs"]["extra_body"] == {"top_k": 40}
    assert backend.calls[1]["kwargs"]["extra_body"] == {
        "top_k": 40,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    assert backend.calls[2]["kwargs"]["extra_body"] == {"top_k": 40}


@pytest.mark.parametrize("status_code", [400, 422])
def test_http_400_and_422_fallback_retries_once_and_disables_for_session(
    isolated_oai_settings: None,
    status_code: int,
) -> None:
    rejection = _make_openai_status_error(
        status_code,
        "Extra inputs are not permitted: continue_final_message",
    )
    backend = _RecordingBackend(
        responses=[
            ("prefix ", "length"),
            rejection,
            ("suffix", "stop"),
            ("second_prefix ", "length"),
            ("second_suffix", "stop"),
        ],
        supports_open_turn=True,
    )

    first = backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "First prompt"}])
    assert first == "prefix suffix"
    assert backend._open_turn_continuation_disabled is True

    # Call 0: initial; Call 1: open-turn prefill rejected; Call 2: fallback retry without flags
    assert "extra_body" not in backend.calls[0]["kwargs"]
    assert backend.calls[1]["kwargs"]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    assert "extra_body" not in backend.calls[2]["kwargs"]

    # Second length-truncated request on same instance must skip open-turn prefill
    second = backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Second prompt"}])
    assert second == "second_prefix second_suffix"
    assert len(backend.calls) == 5
    assert "extra_body" not in backend.calls[3]["kwargs"]
    assert "extra_body" not in backend.calls[4]["kwargs"]


@pytest.mark.parametrize(
    "overflow_error",
    [
        litellm.ContextWindowExceededError(
            "This model's maximum context length is 4096 tokens.",
            model="hosted_vllm/qwen",
            llm_provider="hosted_vllm",
        ),
        _make_openai_status_error(
            400,
            "This model's maximum context length is 8192 tokens. However, your request has 9000 input tokens.",
            body={"code": "context_length_exceeded"},
        ),
        _make_openai_status_error(
            400,
            "request (5000 tokens) exceeds the available context size (4096 tokens)",
        ),
        _make_openai_status_error(
            422,
            "Prompt is too long for max_model_len=4096",
        ),
    ],
)
def test_context_window_overflow_does_not_disable_open_turn_prefill(
    isolated_oai_settings: None,
    overflow_error: Exception,
) -> None:
    assert _is_open_turn_rejection_error(overflow_error) is False

    backend = _RecordingBackend(
        responses=[
            ("long prefix ", "length"),
            overflow_error,
            ("shorter prefix ", "length"),
            ("done", "stop"),
        ],
        supports_open_turn=True,
    )

    with pytest.raises(type(overflow_error)):
        backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Huge prompt"}])

    assert backend._open_turn_continuation_disabled is False
    assert len(backend.calls) == 2

    # Next call on the same instance still uses open-turn prefill
    res = backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Smaller prompt"}])
    assert res == "shorter prefix done"
    assert backend.calls[3]["kwargs"]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }


def test_server_500_error_does_not_disable_open_turn_prefill(isolated_oai_settings: None) -> None:
    server_err = _make_openai_status_error(500, "Internal server error")
    backend = _RecordingBackend(
        responses=[("prefix ", "length"), server_err],
        supports_open_turn=True,
    )
    with pytest.raises(openai.InternalServerError):
        backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Prompt"}])
    assert backend._open_turn_continuation_disabled is False


def test_json_mode_structured_output_and_tools_do_not_send_open_turn_flags(
    isolated_oai_settings: None,
) -> None:
    # JSON mode
    json_backend = _RecordingBackend(
        responses=[('{"answer": ', "length"), ('"ok"}', "stop")],
        supports_open_turn=True,
    )
    json_out = json_backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Return json"}],
        json_mode=True,
    )
    assert json_out == '{"answer": "ok"}'
    assert "extra_body" not in json_backend.calls[1]["kwargs"]

    # Pydantic response_format
    schema_backend = _RecordingBackend(
        responses=[('{"answer": ', "length"), ('"ok"}', "stop")],
        supports_open_turn=True,
    )
    schema_out = schema_backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Return schema"}],
        response_format=_SampleSchema,
    )
    assert schema_out == '{"answer": "ok"}'
    assert "extra_body" not in schema_backend.calls[1]["kwargs"]

    # Tool calling
    tool_backend = _RecordingBackend(
        responses=[("part1", "length"), ("part2", "stop")],
        supports_open_turn=True,
    )
    tool_out = tool_backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Use tool"}],
        tools=[{"type": "function", "function": {"name": "search"}}],
    )
    assert tool_out == "part1part2"
    assert "extra_body" not in tool_backend.calls[1]["kwargs"]


def test_unclosed_code_fence_stop_workaround_stays_without_open_turn_flags(
    isolated_oai_settings: None,
) -> None:
    # finish_reason="stop" with unclosed code fence keeps existing behavior (no open-turn prefill)
    stop_backend = _RecordingBackend(
        responses=[
            ("```python\ndef f():\n    return 1\n", "stop"),
            ("```\n", "stop"),
        ],
        supports_open_turn=True,
    )
    extracted_stop = stop_backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Write f"}],
        code_block_language="python",
    )
    assert extracted_stop == "def f():\n    return 1"
    assert len(stop_backend.calls) == 2
    assert "extra_body" not in stop_backend.calls[1]["kwargs"]

    # Genuine finish_reason="length" with code_block_language uses open-turn prefill cleanly
    length_backend = _RecordingBackend(
        responses=[
            ("```python\ndef f():\n    ", "length"),
            ("return 1\n```\n", "stop"),
        ],
        supports_open_turn=True,
    )
    extracted_length = length_backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Write f"}],
        code_block_language="python",
    )
    assert extracted_length == "def f():\n    return 1"
    assert length_backend.calls[1]["kwargs"]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }


def test_litellm_backend_hosted_vllm_sends_open_turn_flags_and_coalesces(
    isolated_oai_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_model", "hosted_vllm/Qwen/Qwen2.5-72B-Instruct")
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://127.0.0.1:8000/v1")

    recorded_calls: list[dict[str, Any]] = []
    fake_responses = [
        _make_non_stream_response("def add(a, b):\n    ", "length"),
        _make_non_stream_response("total = a + b\n    ", "length"),
        _make_non_stream_response("return total\n", "stop"),
    ]

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        recorded_calls.append(deepcopy(kwargs))
        return fake_responses.pop(0)

    backend = LiteLLMAPIBackend()
    with (
        patch("rdagent.oai.backend.litellm.completion", side_effect=fake_completion),
        patch("rdagent.oai.backend.litellm.completion_cost", return_value=0.0),
        patch("rdagent.oai.backend.litellm.token_counter", return_value=10),
    ):
        result = backend._create_chat_completion_auto_continue(
            messages=[{"role": "user", "content": "Write add(a, b)"}],
        )

    assert result == "def add(a, b):\n    total = a + b\n    return total\n"
    assert len(recorded_calls) == 3
    assert "extra_body" not in recorded_calls[0]
    assert recorded_calls[1]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    assert recorded_calls[1]["messages"] == [
        {"role": "user", "content": "Write add(a, b)"},
        {"role": "assistant", "content": "def add(a, b):\n    "},
    ]
    assert recorded_calls[2]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    assert recorded_calls[2]["messages"] == [
        {"role": "user", "content": "Write add(a, b)"},
        {"role": "assistant", "content": "def add(a, b):\n    total = a + b\n    "},
    ]


@pytest.mark.parametrize("error_kind", ["litellm_400", "litellm_422"])
def test_litellm_backend_400_and_422_fallback_disables_for_session(
    isolated_oai_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    error_kind: str,
) -> None:
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_model", "hosted_vllm/Qwen/Qwen2.5-72B-Instruct")
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://127.0.0.1:8000/v1")

    rejection: Exception
    if error_kind == "litellm_400":
        rejection = litellm.BadRequestError(
            "Unknown parameter: continue_final_message",
            model="hosted_vllm/Qwen/Qwen2.5-72B-Instruct",
            llm_provider="hosted_vllm",
        )
    else:
        req = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        resp = httpx.Response(422, request=req)
        rejection = litellm.UnprocessableEntityError(
            "Extra inputs are not permitted",
            model="hosted_vllm/Qwen/Qwen2.5-72B-Instruct",
            llm_provider="hosted_vllm",
            response=resp,
        )

    recorded_calls: list[dict[str, Any]] = []
    outcomes: list[Any] = [
        _make_non_stream_response("hello ", "length"),
        rejection,
        _make_non_stream_response("world", "stop"),
        _make_non_stream_response("again ", "length"),
        _make_non_stream_response("done", "stop"),
    ]

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        recorded_calls.append(deepcopy(kwargs))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return cast("SimpleNamespace", outcome)

    backend = LiteLLMAPIBackend()
    with (
        patch("rdagent.oai.backend.litellm.completion", side_effect=fake_completion),
        patch("rdagent.oai.backend.litellm.completion_cost", return_value=0.0),
        patch("rdagent.oai.backend.litellm.token_counter", return_value=10),
    ):
        first = backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Say hello"}])
        second = backend._create_chat_completion_auto_continue(messages=[{"role": "user", "content": "Say again"}])

    assert first == "hello world"
    assert second == "again done"
    assert len(recorded_calls) == 5
    assert recorded_calls[1]["extra_body"] == {
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    assert "extra_body" not in recorded_calls[2]
    assert "extra_body" not in recorded_calls[4]


@pytest.mark.parametrize(
    ("model", "env_vars", "opt_in", "expect_flags"),
    [
        ("hosted_vllm/Qwen/Qwen2.5-72B-Instruct", {"HOSTED_VLLM_API_BASE": "http://localhost:8000/v1"}, None, True),
        ("openai/Qwen/Qwen2.5-72B-Instruct", {"OPENAI_API_BASE": "http://127.0.0.1:8000/v1"}, None, True),
        ("openai/Qwen/Qwen2.5-72B-Instruct", {"OPENAI_BASE_URL": "http://10.0.1.9:30000/v1"}, None, True),
        ("openai/Qwen/Qwen2.5-72B-Instruct", {"OPENAI_API_BASE": "https://vllm.example.com/v1"}, True, True),
        # Excluded endpoints
        ("gpt-4o", {}, None, False),
        ("gpt-4o", {"OPENAI_API_BASE": "http://localhost:4000"}, None, False),
        ("openai/gpt-4o", {}, None, False),
        ("openai/gpt-4o", {"OPENAI_API_BASE": "https://api.openai.com/v1"}, True, False),
        ("openai/my-model", {"OPENAI_API_BASE": "https://api.example.com/v1"}, None, False),
        ("openai/llama3", {"OPENAI_API_BASE": "http://localhost:11434/v1"}, None, False),
        ("openai/llama3", {"OPENAI_API_BASE": "http://localhost:11434/v1"}, True, False),
        ("ollama/llama3", {}, None, False),
        ("ollama_chat/llama3", {}, True, False),
        ("anthropic/claude-3-5-sonnet-20241022", {}, True, False),
        ("gemini/gemini-2.0-flash", {}, True, False),
        ("deepseek/deepseek-chat", {}, True, False),
        ("azure/gpt-4o", {}, True, False),
        ("bedrock/anthropic.claude-3-5-sonnet", {}, True, False),
        ("openrouter/openai/gpt-4o", {}, True, False),
        ("hosted_vllm/Qwen/Qwen2.5-72B-Instruct", {"HOSTED_VLLM_API_BASE": "http://localhost:8000/v1"}, False, False),
    ],
)
def test_litellm_backend_endpoint_gating_integration(
    isolated_oai_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    env_vars: dict[str, str],
    opt_in: bool | None,
    expect_flags: bool,
) -> None:
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_model", model)
    monkeypatch.setattr(LITELLM_SETTINGS, "chat_continue_final_message", opt_in)
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)

    recorded_calls: list[dict[str, Any]] = []
    fake_responses = [
        _make_non_stream_response("part1 ", "length"),
        _make_non_stream_response("part2", "stop"),
    ]

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        recorded_calls.append(deepcopy(kwargs))
        return fake_responses.pop(0)

    backend = LiteLLMAPIBackend()
    with (
        patch("rdagent.oai.backend.litellm.completion", side_effect=fake_completion),
        patch("rdagent.oai.backend.litellm.completion_cost", return_value=0.0),
        patch("rdagent.oai.backend.litellm.token_counter", return_value=10),
    ):
        result = backend._create_chat_completion_auto_continue(
            messages=[{"role": "user", "content": "Continue this"}],
        )

    assert result == "part1 part2"
    assert len(recorded_calls) == 2
    assert "extra_body" not in recorded_calls[0]
    if expect_flags:
        assert recorded_calls[1]["extra_body"] == {
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    else:
        assert "extra_body" not in recorded_calls[1]


@pytest.mark.parametrize(
    ("base_url", "chat_use_azure", "opt_in", "expect_flags"),
    [
        ("http://localhost:8000/v1", False, None, True),
        ("http://127.0.0.1:8080/v1", False, None, True),
        ("http://10.1.2.3:30000/v1", False, None, True),
        ("https://vllm.example.com/v1", False, True, True),
        (None, False, None, False),
        ("https://api.openai.com/v1", False, True, False),
        ("https://api.example.com/v1", False, None, False),
        ("http://localhost:11434/v1", False, True, False),
        ("http://localhost:8000/v1", True, True, False),
        ("http://localhost:8000/v1", False, False, False),
    ],
)
def test_deprec_backend_open_turn_continuation(
    isolated_oai_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    base_url: str | None,
    chat_use_azure: bool,
    opt_in: bool | None,
    expect_flags: bool,
) -> None:
    monkeypatch.setattr(LLM_SETTINGS, "chat_continue_final_message", opt_in)
    monkeypatch.setattr(LLM_SETTINGS, "chat_model", "gpt-4o")

    backend = DeprecBackend.__new__(DeprecBackend)
    APIBackend.__init__(
        backend,
        use_chat_cache=False,
        dump_chat_cache=False,
        use_embedding_cache=False,
        dump_embedding_cache=False,
    )
    backend.use_llama2 = False
    backend.use_gcr_endpoint = False
    backend.chat_use_azure_deepseek = False
    backend.chat_use_azure = chat_use_azure
    backend.chat_openai_base_url = base_url
    backend.chat_model_map = {}
    backend.chat_stream = False
    backend.chat_seed = None

    recorded_calls: list[dict[str, Any]] = []
    fake_responses = [
        _make_non_stream_response("line 1\n    ", "length"),
        _make_non_stream_response("line 2\n", "stop"),
    ]

    def fake_create(**kwargs: Any) -> SimpleNamespace:
        recorded_calls.append(deepcopy(kwargs))
        return fake_responses.pop(0)

    mock_client = MagicMock()
    mock_client.base_url = base_url or "https://api.openai.com/v1/"
    mock_client.chat.completions.create.side_effect = fake_create
    backend.chat_client = mock_client

    result = backend._create_chat_completion_auto_continue(
        messages=[{"role": "user", "content": "Write two lines"}],
    )

    assert result == "line 1\n    line 2\n"
    assert len(recorded_calls) == 2
    assert "extra_body" not in recorded_calls[0]
    if expect_flags:
        assert recorded_calls[1]["extra_body"] == {
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        assert recorded_calls[1]["messages"][-1] == {"role": "assistant", "content": "line 1\n    "}
    else:
        assert "extra_body" not in recorded_calls[1]
