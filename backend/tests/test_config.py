"""Tests for environment-based LLM configuration resolution."""
import pytest

import backend.config as config


@pytest.fixture(autouse=True)
def clear_llm_env(monkeypatch):
    for name in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    yield


def test_no_key_means_no_llm():
    assert config.get_llm_api_key() is None
    assert config.get_llm_base_url() is None


def test_deepseek_key_autofills_base_url_and_model(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    assert config.get_llm_api_key() == "sk-deepseek-test"
    assert config.get_llm_base_url() == "https://api.deepseek.com"
    assert config.get_llm_model() == "deepseek-chat"


def test_deepseek_explicit_overrides(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://custom.example.com/v1")
    assert config.get_llm_base_url() == "https://custom.example.com/v1"
    assert config.get_llm_model() == "deepseek-reasoner"


def test_openai_key_keeps_openai_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    assert config.get_llm_base_url() is None
    assert config.get_llm_model() == "gpt-4o-mini"


def test_deepseek_takes_precedence_over_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    assert config.get_llm_api_key() == "sk-deepseek-test"
    assert config.get_llm_base_url() == "https://api.deepseek.com"
    assert config.get_llm_model() == "deepseek-chat"


def test_openai_base_url_wins_over_deepseek_autofill(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
    assert config.get_llm_base_url() == "https://proxy.example.com/v1"
