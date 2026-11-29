import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_rejects_missing_llm_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="At least one real LLM API key"):
        Settings(_env_file=None, app_env="development")


def test_settings_accepts_valid_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_MODEL", raising=False)
    monkeypatch.delenv("REASONING_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-valid-key-123")
    cfg = Settings(_env_file=None, app_env="development")
    assert cfg.gemini_api_key == "test-valid-key-123"
    assert cfg.fast_model == "gemini-4-hydrogen"
    assert cfg.reasoning_model == "gemini-4-carbon"
    assert cfg.cors_origins_list == ["http://localhost:3000", "http://127.0.0.1:3000"]
