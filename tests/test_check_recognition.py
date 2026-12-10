"""Unit tests for scripts/check_recognition.py."""

import os
import wave
from unittest.mock import AsyncMock, patch

import pytest

from scripts import check_recognition as cr


def test_parse_only_targets_defaults_to_all():
    assert cr.parse_only_targets(None) == ["text", "voice", "vision"]
    assert cr.parse_only_targets([]) == ["text", "voice", "vision"]
    assert cr.parse_only_targets(["all"]) == ["text", "voice", "vision"]


def test_parse_only_targets_comma_and_repeated():
    assert cr.parse_only_targets(["vision"]) == ["vision"]
    assert cr.parse_only_targets(["text,vision", "vision"]) == ["text", "vision"]


def test_parse_only_targets_invalid():
    with pytest.raises(ValueError, match="Неизвестный тип проверки"):
        cr.parse_only_targets(["unknown"])


def test_model_is_installed_handles_latest_tag():
    installed = ["qwen3.8:27b-mlx", "qwen3-vl:32b", "llava:latest"]
    assert cr.model_is_installed("qwen3-vl:32b", installed) is True
    assert cr.model_is_installed("llava", installed) is True
    assert cr.model_is_installed("qwen3-vl:8b", installed) is False
    assert cr.model_is_installed("", installed) is False


def test_normalize_ollama_base_url_strips_api_suffixes(monkeypatch):
    monkeypatch.delenv("IN_DOCKER", raising=False)
    assert cr.normalize_ollama_base_url("http://127.0.0.1:11434/api/generate") == "http://127.0.0.1:11434"
    assert cr.normalize_ollama_base_url("http://127.0.0.1:11434/api/chat/") == "http://127.0.0.1:11434"


def test_generate_synthetic_wav_creates_valid_pcm(tmp_path):
    wav_path = str(tmp_path / "sample.wav")
    cr.generate_synthetic_wav(wav_path, duration_sec=0.5, sample_rate=16000)
    assert os.path.exists(wav_path)
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


@pytest.mark.asyncio
async def test_check_text_fails_when_model_not_installed(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
    monkeypatch.setenv("OLLAMA_MODEL", "missing-model:latest")

    with patch.object(
        cr,
        "fetch_ollama_models",
        new=AsyncMock(return_value=(True, ["qwen3.8:27b-mlx"], "")),
    ):
        res = await cr.check_text()

    assert res.name == "text"
    assert res.status == "FAIL"
    assert "missing-model:latest" in res.summary
    assert any("ollama pull missing-model:latest" in line for line in res.details)


@pytest.mark.asyncio
async def test_check_text_fails_when_ollama_unreachable(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.8:27b-mlx")

    with patch.object(
        cr,
        "fetch_ollama_models",
        new=AsyncMock(return_value=(False, [], "Connection refused")),
    ):
        res = await cr.check_text()

    assert res.status == "FAIL"
    assert "недоступен" in res.summary.lower()


@pytest.mark.asyncio
async def test_check_voice_skips_when_disabled(monkeypatch):
    import voice.config as vc

    monkeypatch.setattr(vc, "ASR_ENABLED", False)
    res = await cr.check_voice()
    assert res.name == "voice"
    assert res.status == "SKIP"


@pytest.mark.asyncio
async def test_check_voice_passes_with_mock_transcriber(monkeypatch):
    import voice.config as vc
    import voice.asr as va

    monkeypatch.setattr(vc, "ASR_ENABLED", True)
    with patch.object(va, "transcribe_voice", new=AsyncMock(return_value="")):
        res = await cr.check_voice()

    assert res.name == "voice"
    assert res.status == "PASS"


def test_main_returns_zero_when_all_pass():
    fake_results = [
        cr.CheckResult("text", "PASS", 0.5, "OK", []),
        cr.CheckResult("voice", "SKIP", 0.0, "Disabled", []),
        cr.CheckResult("vision", "PASS", 1.2, "OK", []),
    ]
    with patch.object(cr, "run_checks", new=AsyncMock(return_value=fake_results)):
        code = cr.main(["--only", "text,vision"])
    assert code == 0


def test_main_returns_one_when_any_fails():
    fake_results = [
        cr.CheckResult("text", "PASS", 0.5, "OK", []),
        cr.CheckResult("vision", "FAIL", 0.2, "Model not found", []),
    ]
    with patch.object(cr, "run_checks", new=AsyncMock(return_value=fake_results)):
        code = cr.main(["--only", "text,vision"])
    assert code == 1
