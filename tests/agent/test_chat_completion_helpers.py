"""Tests for agent.chat_completion_helpers rate-control integration."""

from unittest.mock import MagicMock, patch

import pytest

from agent import chat_completion_helpers as cch


def _make_agent():
    """Return a MagicMock agent wired for chat_completions calls."""
    agent = MagicMock()
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    agent.verbose_logging = False
    agent._compute_non_stream_stale_timeout.return_value = 5.0
    agent._has_stream_consumers.return_value = False
    return agent


def _make_fake_client(response=None):
    """Return a fake OpenAI-compatible client whose create() returns *response*."""
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = response or {
        "choices": [{"message": {"content": "hi"}}]
    }
    return fake_client


def _make_mock_bucket():
    """Return a mock bucket that always allows the call."""
    bucket = MagicMock()
    bucket.wait_for_tokens.return_value = True
    return bucket


class TestRateControlIntegration:
    """Verify the main LLM call paths are gated by RateControlledClient."""

    def test_interruptible_api_call_wraps_client_with_rate_control(self):
        agent = _make_agent()
        fake_client = _make_fake_client()
        agent._create_request_openai_client.return_value = fake_client
        agent._close_request_openai_client = MagicMock()
        agent._abort_request_openai_client = MagicMock()

        with patch(
            "agent.chat_completion_helpers.get_global_bucket"
        ) as mock_get_bucket:
            mock_get_bucket.return_value = _make_mock_bucket()
            cch.interruptible_api_call(agent, {"model": "x", "messages": []})

        mock_get_bucket.assert_called_once()
        fake_client.chat.completions.create.assert_called_once()

    def test_interruptible_streaming_api_call_wraps_client_with_rate_control(self):
        agent = _make_agent()
        fake_client = _make_fake_client()
        agent._create_request_openai_client.return_value = fake_client
        agent._close_request_openai_client = MagicMock()
        agent._abort_request_openai_client = MagicMock()
        agent._stream_diag_init.return_value = MagicMock()

        # Provide a stream-like iterable so the helper can consume chunks.
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = "hi"
        chunk.choices[0].delta.tool_calls = None
        chunk.choices[0].finish_reason = "stop"
        chunk.choices[0].reasoning_content = None
        chunk.usage = None

        class _FakeStream:
            response = MagicMock()

            def __iter__(self):
                return iter([chunk])

        fake_client.chat.completions.create.return_value = _FakeStream()

        with patch(
            "agent.chat_completion_helpers.get_global_bucket"
        ) as mock_get_bucket:
            mock_get_bucket.return_value = _make_mock_bucket()
            cch.interruptible_streaming_api_call(
                agent, {"model": "x", "messages": []}
            )

        mock_get_bucket.assert_called_once()
        fake_client.chat.completions.create.assert_called_once()

    def test_rate_controlled_client_blocks_when_bucket_empty(self):
        agent = _make_agent()
        fake_client = _make_fake_client()
        agent._create_request_openai_client.return_value = fake_client
        agent._close_request_openai_client = MagicMock()
        agent._abort_request_openai_client = MagicMock()

        blocked_bucket = MagicMock()
        blocked_bucket.wait_for_tokens.return_value = False

        with patch(
            "agent.chat_completion_helpers.get_global_bucket"
        ) as mock_get_bucket:
            mock_get_bucket.return_value = blocked_bucket
            with pytest.raises(Exception) as exc_info:
                cch.interruptible_api_call(agent, {"model": "x", "messages": []})

        assert "Rate limit" in str(exc_info.value)
        fake_client.chat.completions.create.assert_not_called()

    def test_handle_max_iterations_wraps_summary_client(self):
        agent = _make_agent()
        fake_client = _make_fake_client()
        agent._ensure_primary_openai_client.return_value = fake_client
        agent.max_iterations = 1
        agent.max_tokens = None
        agent._max_tokens_param.return_value = {}
        agent.api_mode = "chat_completions"
        agent.provider = "openai"
        agent.model = "gpt-4"
        agent.reasoning_config = None

        transport = MagicMock()
        transport.normalize_response.return_value.content = "summary"
        agent._get_transport.return_value = transport

        with patch(
            "agent.chat_completion_helpers.get_global_bucket"
        ) as mock_get_bucket:
            mock_get_bucket.return_value = _make_mock_bucket()
            cch.handle_max_iterations(agent, [], api_call_count=1)

        mock_get_bucket.assert_called_once()
        fake_client.chat.completions.create.assert_called_once()

    def test_handle_max_iterations_retry_wraps_summary_client(self):
        agent = _make_agent()
        # First summary call returns empty so the retry branch runs.
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = {
            "choices": [{"message": {"content": ""}}]
        }
        agent._ensure_primary_openai_client.return_value = fake_client
        agent.max_iterations = 1
        agent.max_tokens = None
        agent._max_tokens_param.return_value = {}
        agent.api_mode = "chat_completions"
        agent.provider = "openai"
        agent.model = "gpt-4"
        agent.reasoning_config = None

        transport = MagicMock()
        transport.normalize_response.return_value.content = ""
        agent._get_transport.return_value = transport

        with patch(
            "agent.chat_completion_helpers.get_global_bucket"
        ) as mock_get_bucket:
            mock_get_bucket.return_value = _make_mock_bucket()
            cch.handle_max_iterations(agent, [], api_call_count=1)

        # Both the initial summary attempt and the retry are rate-controlled.
        assert mock_get_bucket.call_count == 2
        # Both the initial summary attempt and the retry invoke create().
        assert fake_client.chat.completions.create.call_count == 2
