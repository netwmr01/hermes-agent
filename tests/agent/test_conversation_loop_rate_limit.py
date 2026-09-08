"""Tests for rate-limit retry backoff in agent/conversation_loop.py."""
from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.conversation_loop import _get_rate_limit_retry_config


@pytest.fixture(autouse=True)
def _reset_rate_limit_retry_config_cache():
    """Clear the module-level cache before each test."""
    import agent.conversation_loop as cl

    cl._rate_limit_retry_config = None
    cl._rate_limit_retry_config_mtime = None
    yield
    cl._rate_limit_retry_config = None
    cl._rate_limit_retry_config_mtime = None


class TestGetRateLimitRetryConfig:
    """Tests for _get_rate_limit_retry_config config reader + cache."""

    def test_reads_base_delay_and_max_delay_from_config(self, tmp_path):
        with patch(
            "hermes_cli.config.load_config_readonly"
        ) as mock_load, patch(
            "hermes_cli.config.get_config_path",
            return_value=tmp_path / "config.yaml",
        ):
            mock_load.return_value = {
                "rate_limit": {
                    "base_delay": 240.0,
                    "max_delay": 420.0,
                }
            }
            cfg = _get_rate_limit_retry_config()
            assert cfg["base_delay"] == 240.0
            assert cfg["max_delay"] == 420.0

    def test_falls_back_to_defaults_when_keys_missing(self, tmp_path):
        with patch(
            "hermes_cli.config.load_config_readonly"
        ) as mock_load, patch(
            "hermes_cli.config.get_config_path",
            return_value=tmp_path / "config.yaml",
        ):
            mock_load.return_value = {"rate_limit": {"enabled": True}}
            cfg = _get_rate_limit_retry_config()
            assert cfg["base_delay"] == 60.0
            assert cfg["max_delay"] == 120.0

    def test_falls_back_when_rate_limit_section_missing(self, tmp_path):
        with patch(
            "hermes_cli.config.load_config_readonly"
        ) as mock_load, patch(
            "hermes_cli.config.get_config_path",
            return_value=tmp_path / "config.yaml",
        ):
            mock_load.return_value = {}
            cfg = _get_rate_limit_retry_config()
            assert cfg["base_delay"] == 60.0
            assert cfg["max_delay"] == 120.0

    def test_caches_on_mtime(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("rate_limit:\n  base_delay: 10.0\n")

        with patch(
            "hermes_cli.config.load_config_readonly"
        ) as mock_load, patch(
            "hermes_cli.config.get_config_path",
            return_value=config_path,
        ):
            mock_load.return_value = {
                "rate_limit": {"base_delay": 10.0, "max_delay": 20.0}
            }
            cfg1 = _get_rate_limit_retry_config()
            # Change the return value; same mtime means cache wins.
            mock_load.return_value = {
                "rate_limit": {"base_delay": 99.0, "max_delay": 99.0}
            }
            cfg2 = _get_rate_limit_retry_config()
            assert cfg1 is cfg2
            assert cfg2["base_delay"] == 10.0
            assert cfg2["max_delay"] == 20.0

    def test_refreshes_when_mtime_changes(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("rate_limit:\n  base_delay: 10.0\n")

        with patch(
            "hermes_cli.config.load_config_readonly"
        ) as mock_load, patch(
            "hermes_cli.config.get_config_path",
            return_value=config_path,
        ):
            mock_load.return_value = {
                "rate_limit": {"base_delay": 10.0, "max_delay": 20.0}
            }
            cfg1 = _get_rate_limit_retry_config()

            # Simulate config file edit by bumping mtime.
            time.sleep(0.01)
            config_path.touch()
            mock_load.return_value = {
                "rate_limit": {"base_delay": 55.0, "max_delay": 110.0}
            }
            cfg2 = _get_rate_limit_retry_config()
            assert cfg2["base_delay"] == 55.0
            assert cfg2["max_delay"] == 110.0
