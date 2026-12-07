import json

import pytest

pytest.importorskip("litellm")

import httpx  # noqa: E402
from litellm.llms.custom_httpx.http_handler import HTTPHandler  # noqa: E402
from litellm.utils import ModelResponse  # noqa: E402

from lighteval.models import litellm_model  # noqa: E402
from lighteval.models.litellm_model import LiteLLMClient, _empty_model_response, _get_token_counts  # noqa: E402
from lighteval.models.model_input import GenerationParameters  # noqa: E402
from lighteval.tasks.requests import GreedyUntilRequest  # noqa: E402


def make_client(provider="hosted_vllm"):
    client = LiteLLMClient.__new__(LiteLLMClient)
    client.model = provider + "/test-model"
    client.provider, client.base_url, client.api_key = provider, "http://test.local/v1", "EMPTY"
    client.generation_parameters = GenerationParameters(temperature=0.6)
    client.reasoning_parser, client.http_client = None, None
    client.API_MAX_RETRY, client.API_RETRY_SLEEP, client.CONCURENT_CALLS = 1, 0, 20
    client.tok_encode = lambda text: [0]
    return client


@pytest.mark.parametrize("n", [1, 3])
def test_usage_is_not_divided_across_choices(n):
    response = ModelResponse(
        choices=[{"message": {"content": "short answer", "reasoning_content": "hidden reasoning"}} for _ in range(n)],
        usage={"prompt_tokens": 17, "completion_tokens": 101, "total_tokens": 118},
    )
    assert _get_token_counts(response) == ([17] * n, [101] if n == 1 else [None] * n)


def test_zero_counts_are_distinct_from_missing_counts():
    zero = ModelResponse(choices=[{"message": {"content": ""}, "token_ids": []}], prompt_token_ids=[])
    assert _get_token_counts(zero) == ([0], [0])
    assert _get_token_counts(_empty_model_response()) == ([None], [None])


@pytest.mark.parametrize("provider", ["hosted_vllm", "openai"])
def test_token_id_request_is_only_sent_to_hosted_vllm(monkeypatch, provider):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return ModelResponse(usage={"prompt_tokens": 4, "completion_tokens": 9})

    monkeypatch.setattr(litellm_model.litellm, "completion", completion)
    client = make_client(provider)
    client._LiteLLMClient__call_api([{"role": "user", "content": "question"}], False, 100, 1, [])
    assert len(calls) == 1
    assert calls[0].get("extra_body", {}).get("return_token_ids") == (True if provider == "hosted_vllm" else None)


def test_real_litellm_http_conversion_preserves_per_sample_counts():
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["return_token_ids"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        assert body["n"] == 2
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "prompt_token_ids": [99] * 17,
            "usage": {"prompt_tokens": 17, "completion_tokens": 7, "total_tokens": 24},
            "choices": [
                {"index": 0, "finish_reason": "stop", "token_ids": [1, 2],
                 "message": {"role": "assistant", "content": "1", "reasoning_content": "reasoning"}},
                {"index": 1, "finish_reason": "length", "token_ids": [1, 2, 3, 4, 5],
                 "message": {"role": "assistant", "content": "2", "reasoning_content": "longer reasoning"}},
            ],
        })

    client = make_client()
    client.generation_parameters.chat_template_kwargs = {"enable_thinking": True}
    with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
        client.http_client = HTTPHandler(client=http_client)
        request = GreedyUntilRequest(
            task_name="task", sample_index=0, request_index=0, metric_categories=[], stop_sequence=[],
            generation_size=100, num_samples=2, context=[{"role": "user", "content": "question"}],
        )
        response, = client.greedy_until([request])
    assert len(calls) == 1
    assert response.result == ["1", "2"]
    assert response.finish_reason == ["stop", "length"]
    assert response.input_token_count == [17, 17]
    assert response.output_token_count == [2, 5]
