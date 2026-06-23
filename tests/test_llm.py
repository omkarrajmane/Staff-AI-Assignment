"""TDD tests for app/llm/openrouter_client.py and app/llm/embeddings.py.

All network calls are monkeypatched — no real API calls, no keys required.
"""

import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import app.llm.openrouter_client as or_mod
import app.llm.embeddings as emb_mod
from app.llm.openrouter_client import (
    StructuredOutputError,
    build_vision_messages,
    chat,
    complete_with_repair,
    parse_json_response,
    vision,
)
from app.llm.embeddings import embed
from app.config import get_settings


# ---------------------------------------------------------------------------
# Helpers: fake OpenAI-SDK-shaped response objects
# ---------------------------------------------------------------------------

def _make_chat_response(content: str) -> SimpleNamespace:
    """Mirror openai.types.chat.ChatCompletion shape for .choices[0].message.content."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content))
        ]
    )


def _make_embed_response(embeddings: list[list[float]]) -> SimpleNamespace:
    """Mirror openai.types.CreateEmbeddingResponse shape for .data[i].embedding."""
    return SimpleNamespace(
        data=[SimpleNamespace(embedding=vec) for vec in embeddings]
    )


def _fake_openrouter_client(response_content: str) -> MagicMock:
    """Return a MagicMock that looks like an OpenAI client for chat/vision."""
    fake = MagicMock()
    fake.chat.completions.create.return_value = _make_chat_response(response_content)
    return fake


# ---------------------------------------------------------------------------
# chat() — model routing tests
# ---------------------------------------------------------------------------

class TestChat:
    def test_chat_cheap_uses_model_cheap(self, monkeypatch):
        """chat(smart=False) must call the SDK with settings.model_cheap."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("hello cheap")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        result = chat([{"role": "user", "content": "hi"}], smart=False)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == settings.model_cheap
        assert result == "hello cheap"

    def test_chat_smart_uses_model_smart(self, monkeypatch):
        """chat(smart=True) must call the SDK with settings.model_smart."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("hello smart")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        result = chat([{"role": "user", "content": "hi"}], smart=True)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == settings.model_smart
        assert result == "hello smart"

    def test_chat_passes_messages(self, monkeypatch):
        """chat() must forward the messages list to the SDK."""
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        messages = [{"role": "user", "content": "test message"}]
        chat(messages)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["messages"] == messages

    def test_chat_passes_through_kwargs(self, monkeypatch):
        """Extra kwargs (temperature, response_format) must be forwarded to the SDK."""
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        chat([{"role": "user", "content": "hi"}], temperature=0.5)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs.get("temperature") == 0.5

    def test_chat_sets_default_max_tokens(self, monkeypatch):
        """chat() must cap output with settings.model_max_tokens (prevents the
        OpenRouter 402 from pre-authorizing the model's full ~65k default)."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        chat([{"role": "user", "content": "hi"}])

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["max_tokens"] == settings.model_max_tokens

    def test_chat_explicit_max_tokens_overrides_default(self, monkeypatch):
        """An explicit max_tokens kwarg must win over the settings default."""
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        chat([{"role": "user", "content": "hi"}], max_tokens=128)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["max_tokens"] == 128


# ---------------------------------------------------------------------------
# vision() — model routing
# ---------------------------------------------------------------------------

class TestVision:
    def test_vision_uses_model_vision(self, monkeypatch):
        """vision() must call the SDK with settings.model_vision."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("vision result")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        messages = [{"role": "user", "content": "describe this image"}]
        result = vision(messages)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == settings.model_vision
        assert result == "vision result"

    def test_vision_passes_messages(self, monkeypatch):
        """vision() must forward the messages list to the SDK."""
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        vision(messages)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["messages"] == messages


# ---------------------------------------------------------------------------
# #9 — determinism (temperature=0) + client timeout
#
# The advisory LLM seams feed "typed evidence" into the deterministic engine, so
# they must be reproducible (temperature=0) and time-bounded (a hung provider must
# surface as an exception the worker/validator fail-closed paths already catch,
# never an indefinite hang). Both are config-driven (llm_temperature /
# llm_timeout_seconds) so they stay tunable.
# ---------------------------------------------------------------------------

class TestDeterminismAndTimeout:
    def test_chat_forwards_temperature_zero_by_default(self, monkeypatch):
        """chat() must default temperature to settings.llm_temperature (0.0)."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        chat([{"role": "user", "content": "hi"}])

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["temperature"] == settings.llm_temperature
        assert call_kwargs.kwargs["temperature"] == 0.0

    def test_vision_forwards_temperature_zero_by_default(self, monkeypatch):
        """vision() must default temperature to settings.llm_temperature (0.0)."""
        settings = get_settings()
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        vision([{"role": "user", "content": "describe"}])

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["temperature"] == settings.llm_temperature
        assert call_kwargs.kwargs["temperature"] == 0.0

    def test_chat_explicit_temperature_overrides_default(self, monkeypatch):
        """An explicit temperature kwarg must win over the settings default."""
        fake_client = _fake_openrouter_client("ok")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        chat([{"role": "user", "content": "hi"}], temperature=0.7)

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["temperature"] == 0.7

    def test_client_constructed_with_timeout(self, monkeypatch):
        """_client() must build the OpenAI client with settings.llm_timeout_seconds."""
        settings = get_settings()
        captured: dict = {}

        def fake_openai(**kwargs):
            captured.update(kwargs)
            return MagicMock()

        monkeypatch.setattr(or_mod, "OpenAI", fake_openai)

        or_mod._client()

        assert captured.get("timeout") == settings.llm_timeout_seconds
        assert captured["timeout"] == 30.0

    def test_chat_hung_provider_timeout_propagates(self, monkeypatch):
        """A provider timeout raised by the SDK must propagate out of chat() so the
        worker's fail-closed boundary (_adjudicate_with_retry) catches it — chat()
        must NOT swallow it or hang."""
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = TimeoutError("provider hung")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        with pytest.raises(TimeoutError):
            chat([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# build_vision_messages()
# ---------------------------------------------------------------------------

class TestBuildVisionMessages:
    def test_contains_image_url_part_with_base64_data_uri(self):
        """Must produce an image_url content part whose url is a base64 data URI."""
        image_bytes = b"\x89PNG\r\n\x1a\n"  # fake PNG bytes
        msgs = build_vision_messages("describe damage", image_bytes, mime="image/jpeg")

        # Find content parts
        user_msg = next(m for m in msgs if m["role"] == "user")
        content_parts = user_msg["content"]
        image_parts = [p for p in content_parts if p.get("type") == "image_url"]
        assert len(image_parts) == 1

        url = image_parts[0]["image_url"]["url"]
        expected_b64 = base64.b64encode(image_bytes).decode()
        assert url == f"data:image/jpeg;base64,{expected_b64}"

    def test_contains_text_part_with_prompt(self):
        """Must include a text content part with the prompt."""
        msgs = build_vision_messages("check this damage", b"imgdata")
        user_msg = next(m for m in msgs if m["role"] == "user")
        content_parts = user_msg["content"]
        text_parts = [p for p in content_parts if p.get("type") == "text"]
        assert any("check this damage" in p["text"] for p in text_parts)

    def test_system_message_included_when_provided(self):
        """When system is given, a system message must appear first."""
        msgs = build_vision_messages("prompt", b"img", system="You are an expert.")
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "You are an expert."

    def test_no_system_message_when_not_provided(self):
        """When system is None, no system message is added."""
        msgs = build_vision_messages("prompt", b"img")
        assert all(m["role"] != "system" for m in msgs)

    def test_default_mime_is_jpeg(self):
        """Default mime type must be image/jpeg."""
        msgs = build_vision_messages("prompt", b"imgdata")
        user_msg = next(m for m in msgs if m["role"] == "user")
        image_parts = [p for p in user_msg["content"] if p.get("type") == "image_url"]
        assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# parse_json_response()
# ---------------------------------------------------------------------------

class TestParseJsonResponse:
    def test_parses_plain_json(self):
        result = parse_json_response('{"key": "value"}')
        assert result == {"key": "value"}

    def test_strips_json_fences(self):
        text = '```json\n{"key": "value"}\n```'
        result = parse_json_response(text)
        assert result == {"key": "value"}

    def test_strips_bare_code_fences(self):
        text = '```\n{"key": "value"}\n```'
        result = parse_json_response(text)
        assert result == {"key": "value"}

    def test_raises_value_error_on_non_json(self):
        with pytest.raises(ValueError):
            parse_json_response("this is not json at all")

    def test_raises_value_error_on_empty(self):
        with pytest.raises(ValueError):
            parse_json_response("")

    def test_strips_surrounding_prose(self):
        """JSON embedded in prose should be extracted."""
        text = 'Here is the result:\n```json\n{"status": "ok"}\n```\nThat is all.'
        result = parse_json_response(text)
        assert result == {"status": "ok"}


# ---------------------------------------------------------------------------
# complete_with_repair()
# ---------------------------------------------------------------------------

class TestCompleteWithRepair:
    def test_validator_passes_first_try_returns_object_client_called_once(self, monkeypatch):
        """When validate() succeeds on first attempt, return the parsed object; client called once."""
        fake_client = _fake_openrouter_client('{"status": "ok"}')
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        def validate(text):
            return json.loads(text)

        result = complete_with_repair(
            [{"role": "user", "content": "go"}],
            validate,
            max_repairs=2,
        )

        assert result == {"status": "ok"}
        assert fake_client.chat.completions.create.call_count == 1

    def test_first_invalid_then_valid_repair_fired_once_client_called_twice(self, monkeypatch):
        """First response invalid, second valid → client called twice, repair message included error."""
        responses = [
            _make_chat_response("not valid json!!!"),
            _make_chat_response('{"status": "ok"}'),
        ]
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = responses
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        def validate(text):
            data = json.loads(text)  # raises ValueError on first attempt
            return data

        result = complete_with_repair(
            [{"role": "user", "content": "go"}],
            validate,
            max_repairs=2,
        )

        assert result == {"status": "ok"}
        assert fake_client.chat.completions.create.call_count == 2

        # The second call's messages must include a repair message quoting the error
        second_call_kwargs = fake_client.chat.completions.create.call_args_list[1]
        messages_sent = second_call_kwargs.kwargs["messages"]
        # repair message is the last assistant/user pair appended
        repair_msg_contents = " ".join(
            m["content"] for m in messages_sent if isinstance(m.get("content"), str)
        )
        # The error from json.loads should appear in the repair prompt
        assert any("repair" in m.get("content", "").lower() or
                   "error" in m.get("content", "").lower() or
                   "invalid" in m.get("content", "").lower()
                   for m in messages_sent)

    def test_all_responses_invalid_raises_structured_output_error(self, monkeypatch):
        """All responses invalid → StructuredOutputError raised after exactly 1+max_repairs calls."""
        max_repairs = 2
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = _make_chat_response("not json")
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        def validate(text):
            raise ValueError("always fails")

        with pytest.raises(StructuredOutputError):
            complete_with_repair(
                [{"role": "user", "content": "go"}],
                validate,
                max_repairs=max_repairs,
            )

        assert fake_client.chat.completions.create.call_count == 1 + max_repairs

    def test_repair_uses_vision_client_when_vision_true(self, monkeypatch):
        """vision=True means the vision() function is used instead of chat()."""
        settings = get_settings()
        fake_client = _fake_openrouter_client('{"ok": true}')
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        def validate(text):
            return json.loads(text)

        complete_with_repair(
            [{"role": "user", "content": "go"}],
            validate,
            vision=True,
        )

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == settings.model_vision

    def test_repair_uses_smart_model_when_smart_true(self, monkeypatch):
        """smart=True is forwarded to chat() → model_smart used."""
        settings = get_settings()
        fake_client = _fake_openrouter_client('{"ok": true}')
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        def validate(text):
            return json.loads(text)

        complete_with_repair(
            [{"role": "user", "content": "go"}],
            validate,
            smart=True,
        )

        call_kwargs = fake_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == settings.model_smart

    def test_repair_message_quotes_validation_error(self, monkeypatch):
        """The repair message must quote the precise validation error from ValueError."""
        error_msg = "field 'status' is required"
        responses = [
            _make_chat_response("bad"),
            _make_chat_response('{"status": "ok"}'),
        ]
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = responses
        monkeypatch.setattr(or_mod, "_client", lambda: fake_client)

        call_count = [0]

        def validate(text):
            call_count[0] += 1
            if call_count[0] == 1:
                raise ValueError(error_msg)
            return {"status": "ok"}

        complete_with_repair(
            [{"role": "user", "content": "go"}],
            validate,
            max_repairs=2,
        )

        second_call_kwargs = fake_client.chat.completions.create.call_args_list[1]
        messages_sent = second_call_kwargs.kwargs["messages"]
        all_content = " ".join(
            m["content"] for m in messages_sent
            if isinstance(m.get("content"), str)
        )
        assert error_msg in all_content


# ---------------------------------------------------------------------------
# embed() — batching tests
# ---------------------------------------------------------------------------

class TestEmbed:
    def _make_fake_embed_client(self, batch_size: int = 100) -> MagicMock:
        """Return a fake embeddings client that generates sequential float vectors."""
        call_count = [0]

        def fake_create(input, model):
            start = call_count[0] * batch_size
            embeddings = [[float(start + i), 0.0] for i in range(len(input))]
            call_count[0] += 1
            return _make_embed_response(embeddings)

        fake = MagicMock()
        fake.embeddings.create.side_effect = fake_create
        return fake

    def test_250_texts_calls_client_3_times(self, monkeypatch):
        """250 texts with batch_size=100 → client called exactly 3 times."""
        fake_client = self._make_fake_embed_client(batch_size=100)
        monkeypatch.setattr(emb_mod, "_client", lambda: fake_client)

        texts = [f"text {i}" for i in range(250)]
        result = embed(texts, batch_size=100)

        assert fake_client.embeddings.create.call_count == 3
        assert len(result) == 250

    def test_empty_input_returns_empty_list(self, monkeypatch):
        """embed([]) must return [] without calling the client."""
        fake_client = MagicMock()
        monkeypatch.setattr(emb_mod, "_client", lambda: fake_client)

        result = embed([])

        assert result == []
        fake_client.embeddings.create.assert_not_called()

    def test_output_order_preserved(self, monkeypatch):
        """Vectors must be in the same order as the input texts across batches."""
        # Use a client where each batch returns embeddings tagged by batch index
        responses = [
            _make_embed_response([[float(i)] for i in range(100)]),
            _make_embed_response([[float(i + 100)] for i in range(100)]),
            _make_embed_response([[float(i + 200)] for i in range(50)]),
        ]
        fake_client = MagicMock()
        fake_client.embeddings.create.side_effect = responses
        monkeypatch.setattr(emb_mod, "_client", lambda: fake_client)

        texts = [f"text {i}" for i in range(250)]
        result = embed(texts, batch_size=100)

        # First element of each embedding should be its index
        for i, vec in enumerate(result):
            assert vec[0] == float(i), f"Order wrong at index {i}: got {vec[0]}"

    def test_single_batch_no_extra_calls(self, monkeypatch):
        """10 texts with batch_size=100 → client called exactly once."""
        responses = [_make_embed_response([[float(i)] for i in range(10)])]
        fake_client = MagicMock()
        fake_client.embeddings.create.side_effect = responses
        monkeypatch.setattr(emb_mod, "_client", lambda: fake_client)

        result = embed([f"t{i}" for i in range(10)], batch_size=100)

        assert fake_client.embeddings.create.call_count == 1
        assert len(result) == 10

    def test_embedding_model_passed_to_client(self, monkeypatch):
        """embed() must use settings.embedding_model."""
        settings = get_settings()
        responses = [_make_embed_response([[1.0, 2.0]])]
        fake_client = MagicMock()
        fake_client.embeddings.create.side_effect = responses
        monkeypatch.setattr(emb_mod, "_client", lambda: fake_client)

        embed(["one text"], batch_size=100)

        call_kwargs = fake_client.embeddings.create.call_args
        assert call_kwargs.kwargs["model"] == settings.embedding_model
