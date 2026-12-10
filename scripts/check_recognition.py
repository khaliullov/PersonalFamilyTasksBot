#!/usr/bin/env python3
"""
End-to-end diagnostic check for text (Ollama LLM), voice (faster-whisper ASR),
and image (Ollama Vision) recognition in FamilyTasksBot.

Usage:
    python scripts/check_recognition.py
    python scripts/check_recognition.py --only vision
    python scripts/check_recognition.py --only text,vision --verbose
    python scripts/check_recognition.py --only vision --image /path/to/photo.jpg
    python scripts/check_recognition.py --only voice --audio /path/to/voice.ogg
"""

import argparse
import asyncio
from dataclasses import dataclass, replace
import logging
import math
import os
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

# Ensure project root is importable even when executed via `python - < scripts/check_recognition.py`
_CWD = os.getcwd()
if _CWD not in sys.path:
    sys.path.insert(0, _CWD)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ""
if _SCRIPT_DIR:
    _PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

try:
    from dotenv import load_dotenv

    _dotenv_candidate = os.path.join(_CWD, ".env")
    if os.path.isfile(_dotenv_candidate):
        load_dotenv(dotenv_path=_dotenv_candidate)
    else:
        load_dotenv(dotenv_path=os.path.join(_PROJECT_ROOT, ".env") if _SCRIPT_DIR else _dotenv_candidate)
except ImportError:
    pass

import aiohttp

ALL_CHECKS = ("text", "voice", "vision")
DEFAULT_TEST_TEXT = "Надо завтра к 18:00 купить молоко и хлеб в магазине"


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS", "FAIL", "SKIP"
    duration_sec: float
    summary: str
    details: List[str]


def normalize_ollama_base_url(raw_url: str) -> str:
    """Normalizes Ollama URL to base host URL and adapts localhost inside Docker."""
    url = (raw_url or "http://127.0.0.1:11434").strip().rstrip("/")
    for suffix in ("/api/generate", "/api/chat", "/api/tags"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break

    if (os.path.exists("/.dockerenv") or os.getenv("IN_DOCKER") == "1") and (
        "localhost" in url or "127.0.0.1" in url
    ):
        url = url.replace("localhost", "host.docker.internal").replace(
            "127.0.0.1", "host.docker.internal"
        )
    return url


def model_is_installed(target: str, installed_names: Sequence[str]) -> bool:
    """Checks if target Ollama model (or target:latest) is in the installed list."""
    clean = (target or "").strip()
    if not clean:
        return False
    target_with_latest = clean if ":" in clean else f"{clean}:latest"
    installed_set = {name.strip() for name in installed_names if name}
    return clean in installed_set or target_with_latest in installed_set


async def fetch_ollama_models(
    base_url: str, timeout_seconds: float = 10.0
) -> Tuple[bool, List[str], str]:
    """Queries Ollama /api/tags and returns (ok, model_names, error_message)."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(tags_url) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:300].strip()
                    return False, [], f"HTTP {resp.status} от {tags_url}: {body}"
                payload = await resp.json()
    except asyncio.TimeoutError:
        return False, [], f"Таймаут подключения к Ollama ({tags_url})"
    except aiohttp.ClientError as exc:
        return False, [], f"Не удалось подключиться к Ollama ({tags_url}): {exc}"
    except Exception as exc:
        return False, [], f"Ошибка запроса к Ollama ({tags_url}): {type(exc).__name__}: {exc}"

    models = payload.get("models") if isinstance(payload, dict) else []
    names = sorted(
        {
            str(m.get("name", "")).strip()
            for m in (models or [])
            if isinstance(m, dict) and m.get("name")
        }
    )
    return True, names, ""


def generate_synthetic_wav(path: str, duration_sec: float = 1.5, sample_rate: int = 16000) -> str:
    """Generates a valid mono 16-bit PCM WAV file for ASR pipeline smoke testing."""
    num_samples = int(duration_sec * sample_rate)
    frames = bytearray()
    for i in range(num_samples):
        # Short soft tone in the middle, silence around it
        t = i / sample_rate
        if 0.3 <= t <= 0.9:
            val = int(4000 * math.sin(2.0 * math.pi * 440.0 * t))
        else:
            val = 0
        frames.extend(struct.pack("<h", val))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def generate_synthetic_image(path: str) -> str:
    """Generates a high-contrast PNG test image with readable text and shapes."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (800, 420), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Draw border and a colored marker box
    draw.rectangle([20, 20, 780, 400], outline=(30, 30, 30), width=4)
    draw.rectangle([45, 45, 165, 125], fill=(220, 50, 50), outline=(120, 20, 20), width=3)

    # Try to load a scalable font if available; fallback to default bitmap font
    font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if os.path.exists(candidate):
            try:
                font = ImageFont.truetype(candidate, 36)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    lines = [
        "SHOPPING LIST",
        "1. MILK 2L",
        "2. BREAD",
        "DEADLINE: 18:00",
    ]
    y = 60
    for line in lines:
        draw.text((200, y), line, fill=(10, 10, 10), font=font)
        y += 75

    img.save(path, format="PNG")
    return path


async def _diagnose_ollama_generate(
    ollama_url: str, model: str, prompt: str, timeout_seconds: int
) -> List[str]:
    """Performs a raw /api/generate call to surface exact HTTP/JSON errors on failure."""
    diag: List[str] = []
    payload = {"model": model, "prompt": prompt, "stream": False}
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(ollama_url, json=payload) as resp:
                raw_text = await resp.text()
                diag.append(f"HTTP статус Ollama (/api/generate): {resp.status}")
                if resp.status != 200:
                    diag.append(f"Тело ответа: {raw_text[:500].strip()}")
                else:
                    diag.append(f"Фрагмент сырого ответа: {raw_text[:500].strip()}")
    except Exception as exc:
        diag.append(f"Диагностический запрос к {ollama_url} завершился ошибкой: {type(exc).__name__}: {exc}")
    return diag


async def _diagnose_ollama_vision_chat(
    chat_url: str,
    model: str,
    image_b64: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: int,
) -> List[str]:
    """Performs a raw /api/chat call to expose exact HTTP status, Ollama error, or raw content."""
    diag: List[str] = []
    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": [image_b64]},
        ],
        "options": {"temperature": 0.1},
    }
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(chat_url, json=payload) as resp:
                raw_text = await resp.text()
                diag.append(f"HTTP статус Ollama (/api/chat): {resp.status}")
                if resp.status != 200:
                    diag.append(f"Ошибка Ollama: {raw_text[:600].strip()}")
                else:
                    try:
                        data = await resp.json(content_type=None)
                        content = ""
                        if isinstance(data, dict):
                            msg = data.get("message")
                            if isinstance(msg, dict):
                                content = str(msg.get("content") or "")
                            elif "response" in data:
                                content = str(data.get("response") or "")
                        snippet = (content or raw_text)[:600].strip()
                        diag.append(f"Сырой ответ Vision-модели (первые 600 символов): {snippet}")
                    except Exception:
                        diag.append(f"Сырой ответ (первые 600 символов): {raw_text[:600].strip()}")
    except asyncio.TimeoutError:
        diag.append(f"Диагностический запрос также превысил таймаут ({timeout_seconds} с).")
    except Exception as exc:
        diag.append(f"Диагностический запрос к {chat_url} завершился ошибкой: {type(exc).__name__}: {exc}")
    return diag


async def check_text(custom_text: Optional[str] = None, verbose: bool = False) -> CheckResult:
    """Verifies text recognition (Ollama LLM task extraction)."""
    t0 = time.perf_counter()
    details: List[str] = []

    raw_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    base_url = normalize_ollama_base_url(raw_url)
    generate_url = f"{base_url}/api/generate"
    model = os.getenv("OLLAMA_MODEL", "qwen3.8:27b-mlx").strip()
    timeout_sec = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

    details.append(f"URL: {generate_url} | Модель: {model} | Таймаут: {timeout_sec} с")

    ok_tags, installed, tags_err = await fetch_ollama_models(base_url)
    if not ok_tags:
        details.append(tags_err)
        return CheckResult(
            name="text",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Ollama недоступен",
            details=details,
        )

    if not model_is_installed(model, installed):
        details.append(f"Модель '{model}' не найдена в Ollama.")
        details.append(f"Установленные модели: {', '.join(installed) if installed else '(нет)'}")
        details.append(f"Установите модель: ollama pull {model}")
        return CheckResult(
            name="text",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary=f"Модель '{model}' не установлена",
            details=details,
        )

    test_msg = (custom_text or DEFAULT_TEST_TEXT).strip()
    details.append(f"Тестовый текст: «{test_msg}»")

    # Prefer the real bot pipeline if bot module can be imported
    bot_analyze = None
    bot_import_err: Optional[str] = None
    try:
        import bot as bot_module

        bot_analyze = bot_module.analyze_context_with_ollama
    except Exception as exc:
        bot_import_err = f"{type(exc).__name__}: {exc}"

    if bot_analyze is not None:
        recent_messages = [
            {
                "sender_name": "Жена",
                "text": test_msg,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        ]
        result = await bot_analyze(
            recent_messages=recent_messages,
            latest_task=None,
            ollama_url=generate_url,
            model=model,
        )
        elapsed = time.perf_counter() - t0

        if not result or not isinstance(result, dict):
            details.append("analyze_context_with_ollama вернул None (ошибка HTTP, таймаут или невалидный JSON).")
            if verbose:
                details.extend(
                    await _diagnose_ollama_generate(
                        generate_url,
                        model,
                        'Ответь строго JSON: {"ok": true}',
                        min(timeout_sec, 60),
                    )
                )
            return CheckResult(
                name="text",
                status="FAIL",
                duration_sec=elapsed,
                summary="Не удалось распознать текст через Ollama",
                details=details,
            )

        details.append(
            f"Результат: is_task={result.get('is_task')}, action={result.get('action')}, "
            f"title={result.get('title')!r}, deadline={result.get('deadline')!r}"
        )
        return CheckResult(
            name="text",
            status="PASS",
            duration_sec=elapsed,
            summary=f"OK ({elapsed:.1f} с) — is_task={result.get('is_task')}, title={result.get('title')!r}",
            details=details,
        )

    # Fallback: direct Ollama /api/generate smoke test when bot.py can't be imported locally
    details.append(f"Предупреждение: не удалось импортировать bot.py ({bot_import_err}); выполняю прямой запрос к Ollama.")
    payload = {
        "model": model,
        "prompt": f'Извлеки задачу из сообщения и верни JSON {{"is_task": true, "title": "..."}}: {test_msg}',
        "stream": False,
    }
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
            async with session.post(generate_url, json=payload) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:400].strip()
                    details.append(f"HTTP {resp.status}: {body}")
                    return CheckResult(
                        name="text",
                        status="FAIL",
                        duration_sec=time.perf_counter() - t0,
                        summary=f"Ollama вернул HTTP {resp.status}",
                        details=details,
                    )
                data = await resp.json()
                raw = str(data.get("response") or "").strip()
    except Exception as exc:
        details.append(f"Ошибка запроса: {type(exc).__name__}: {exc}")
        return CheckResult(
            name="text",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary=f"Ошибка запроса ({type(exc).__name__})",
            details=details,
        )

    elapsed = time.perf_counter() - t0
    if not raw:
        details.append("Ollama вернул пустой ответ.")
        return CheckResult(
            name="text",
            status="FAIL",
            duration_sec=elapsed,
            summary="Пустой ответ от Ollama",
            details=details,
        )

    details.append(f"Ответ (фрагмент): {raw[:200]}")
    return CheckResult(
        name="text",
        status="PASS",
        duration_sec=elapsed,
        summary=f"OK ({elapsed:.1f} с) — прямой запрос к Ollama",
        details=details,
    )


async def check_voice(audio_path: Optional[str] = None, verbose: bool = False) -> CheckResult:
    """Verifies voice recognition (local faster-whisper ASR)."""
    t0 = time.perf_counter()
    details: List[str] = []

    try:
        from voice.config import (
            ASR_COMPUTE_TYPE,
            ASR_DEVICE,
            ASR_ENABLED,
            ASR_LANGUAGE,
            ASR_MODEL_SIZE,
            ASR_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        details.append(f"Не удалось загрузить voice.config: {type(exc).__name__}: {exc}")
        return CheckResult(
            name="voice",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Ошибка импорта voice.config",
            details=details,
        )

    details.append(
        f"ASR_ENABLED={ASR_ENABLED} | Модель: {ASR_MODEL_SIZE} | "
        f"Device: {ASR_DEVICE} | Compute: {ASR_COMPUTE_TYPE} | Lang: {ASR_LANGUAGE} | "
        f"Таймаут: {ASR_TIMEOUT_SECONDS} с"
    )

    if not ASR_ENABLED:
        return CheckResult(
            name="voice",
            status="SKIP",
            duration_sec=time.perf_counter() - t0,
            summary="Отключено (ASR_ENABLED=false)",
            details=details,
        )

    try:
        import faster_whisper  # noqa: F401
    except ImportError as exc:
        details.append(f"Пакет 'faster-whisper' не установлен: {exc}")
        details.append("Установите зависимости: pip install -r requirements.txt (Python 3.9–3.12) или запустите в Docker.")
        return CheckResult(
            name="voice",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="faster-whisper не установлен",
            details=details,
        )

    temp_wav: Optional[str] = None
    target_path: str
    if audio_path:
        if not os.path.exists(audio_path):
            details.append(f"Указанный аудиофайл не найден: {audio_path}")
            return CheckResult(
                name="voice",
                status="FAIL",
                duration_sec=time.perf_counter() - t0,
                summary="Аудиофайл не найден",
                details=details,
            )
        target_path = audio_path
        details.append(f"Входной аудиофайл: {target_path}")
    else:
        fd, temp_wav = tempfile.mkstemp(prefix="check_asr_", suffix=".wav")
        os.close(fd)
        generate_synthetic_wav(temp_wav)
        target_path = temp_wav
        details.append("Сгенерирован синтетический WAV (1.5 с, 16 кГц) для проверки декодирования и инференса Whisper.")

    try:
        from voice.asr import transcribe_voice

        transcript = await transcribe_voice(target_path, language=ASR_LANGUAGE)
        elapsed = time.perf_counter() - t0
        if audio_path:
            details.append(f"Распознанный текст: «{transcript}»")
            summary = f"OK ({elapsed:.1f} с) — «{transcript[:60]}»" if transcript else f"OK ({elapsed:.1f} с) — пустая расшифровка"
        else:
            details.append(f"Инференс Whisper успешно завершен (синтетический сигнал, вывод={transcript!r}).")
            summary = f"OK ({elapsed:.1f} с) — модель '{ASR_MODEL_SIZE}' загружена и декодирует аудио"
        return CheckResult(
            name="voice",
            status="PASS",
            duration_sec=elapsed,
            summary=summary,
            details=details,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        details.append(f"Ошибка распознавания речи: {type(exc).__name__}: {exc}")
        return CheckResult(
            name="voice",
            status="FAIL",
            duration_sec=elapsed,
            summary=f"Ошибка ASR ({type(exc).__name__})",
            details=details,
        )
    finally:
        if temp_wav and os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass


async def check_vision(image_path: Optional[str] = None, verbose: bool = False) -> CheckResult:
    """Verifies image recognition (local Ollama Vision + Pillow preprocessing + Pydantic schema)."""
    t0 = time.perf_counter()
    details: List[str] = []

    try:
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        details.append(f"Пакет 'Pillow' не установлен: {exc}")
        details.append("Установите зависимости: pip install -r requirements.txt или запустите проверку в Docker.")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Pillow не установлен",
            details=details,
        )

    try:
        from vision.analyzer import OllamaVisionAnalyzer
        from vision.config import load_vision_config
        from vision.exceptions import (
            VisionModelNotFoundError,
            VisionParseError,
            VisionTimeoutError,
            VisionUnavailableError,
        )
        from vision.image_utils import encode_image_base64, preprocess_image_for_vision
        from vision.prompts import VISION_SYSTEM_PROMPT, build_vision_user_prompt
    except Exception as exc:
        details.append(f"Ошибка импорта модулей vision: {type(exc).__name__}: {exc}")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Ошибка импорта vision",
            details=details,
        )

    try:
        cfg = load_vision_config()
    except Exception as exc:
        details.append(f"Ошибка конфигурации Vision (.env): {exc}")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Некорректная конфигурация Vision",
            details=details,
        )

    details.append(
        f"VISION_ENABLED={cfg.enabled} | URL: {cfg.base_url} | Модель: {cfg.model} | "
        f"Таймаут: {cfg.timeout_seconds} с | OCR: {cfg.ocr_enabled} | TempDir: {cfg.temp_dir}"
    )

    if not cfg.enabled:
        return CheckResult(
            name="vision",
            status="SKIP",
            duration_sec=time.perf_counter() - t0,
            summary="Отключено (VISION_ENABLED=false)",
            details=details,
        )

    # 1. Check temp dir writability
    try:
        os.makedirs(cfg.temp_dir, exist_ok=True)
        probe_path = os.path.join(cfg.temp_dir, f".write_probe_{os.getpid()}")
        with open(probe_path, "wb") as f:
            f.write(b"ok")
        os.remove(probe_path)
    except Exception as exc:
        details.append(f"Не удалось записать во временную директорию VISION_TEMP_DIR ({cfg.temp_dir}): {exc}")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Нет доступа на запись в VISION_TEMP_DIR",
            details=details,
        )

    # 2. Check Ollama reachability and whether VISION_MODEL is actually installed
    ok_tags, installed, tags_err = await fetch_ollama_models(cfg.base_url)
    if not ok_tags:
        details.append(tags_err)
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary="Ollama недоступен",
            details=details,
        )

    if not model_is_installed(cfg.model, installed):
        details.append(f"Vision-модель '{cfg.model}' НЕ найдена в Ollama!")
        details.append(f"Установленные модели в Ollama: {', '.join(installed) if installed else '(нет)'}")
        details.append(f"Решение: выполните `ollama pull {cfg.model}` или укажите установленную vision-модель в VISION_MODEL (.env).")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=time.perf_counter() - t0,
            summary=f"Модель '{cfg.model}' не установлена в Ollama",
            details=details,
        )

    # 3. Prepare test image
    temp_img: Optional[str] = None
    if image_path:
        if not os.path.exists(image_path):
            details.append(f"Указанный файл изображения не найден: {image_path}")
            return CheckResult(
                name="vision",
                status="FAIL",
                duration_sec=time.perf_counter() - t0,
                summary="Файл изображения не найден",
                details=details,
            )
        target_path = image_path
        details.append(f"Входное изображение: {target_path}")
    else:
        fd, temp_img = tempfile.mkstemp(prefix="check_vision_", suffix=".png")
        os.close(fd)
        generate_synthetic_image(temp_img)
        target_path = temp_img
        details.append("Сгенерировано тестовое PNG-изображение со списком покупок (SHOPPING LIST / MILK / BREAD / 18:00).")

    # Single attempt in diagnostic mode so failures report quickly
    diag_cfg = replace(cfg, retry_max_attempts=1)
    analyzer = OllamaVisionAnalyzer(diag_cfg)
    caption = "Проверка распознавания фото"

    try:
        result = await analyzer.analyze_image(target_path, caption=caption)
        elapsed = time.perf_counter() - t0
        details.append(
            f"Категория: {result.category.value} | Confidence: {result.confidence:.2f} | "
            f"task_candidate: {result.task_candidate}"
        )
        details.append(f"Кратко: {result.short_summary}")
        if result.visible_text:
            details.append(f"OCR (visible_text): {', '.join(result.visible_text[:8])}")
        if verbose:
            details.append(f"Описание: {result.image_description}")
        return CheckResult(
            name="vision",
            status="PASS",
            duration_sec=elapsed,
            summary=f"OK ({elapsed:.1f} с) — {result.category.value}, OCR={len(result.visible_text)} строк",
            details=details,
        )
    except (
        VisionModelNotFoundError,
        VisionUnavailableError,
        VisionTimeoutError,
        VisionParseError,
    ) as exc:
        elapsed = time.perf_counter() - t0
        details.append(f"Ошибка Vision-анализа: {type(exc).__name__}: {exc}")

        # Run a raw diagnostic call for Unavailable/Parse errors to reveal exact Ollama HTTP body or raw output
        if isinstance(exc, (VisionUnavailableError, VisionParseError)):
            try:
                processed_bytes, _ = preprocess_image_for_vision(
                    target_path,
                    max_dimension=cfg.max_image_dimension,
                    ocr_max_dimension=cfg.ocr_min_dimension,
                    max_pixels=cfg.max_image_pixels,
                    jpeg_quality=cfg.jpeg_quality,
                )
                image_b64 = encode_image_base64(processed_bytes)
                user_prompt = build_vision_user_prompt(
                    caption=caption, ocr_enabled=cfg.ocr_enabled
                )
                details.extend(
                    await _diagnose_ollama_vision_chat(
                        analyzer.chat_url,
                        cfg.model,
                        image_b64,
                        VISION_SYSTEM_PROMPT,
                        user_prompt,
                        min(cfg.timeout_seconds, 90),
                    )
                )
            except Exception as diag_exc:
                details.append(f"Не удалось выполнить доп. диагностику: {type(diag_exc).__name__}: {diag_exc}")

        if isinstance(exc, VisionTimeoutError):
            details.append(
                f"Подсказка: модель '{cfg.model}' не успела ответить за {cfg.timeout_seconds} с. "
                "Попробуйте увеличить VISION_TIMEOUT_SECONDS в .env или выбрать более легкую vision-модель."
            )

        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=elapsed,
            summary=f"{type(exc).__name__}: {exc}",
            details=details,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        details.append(f"Непредвиденная ошибка Vision: {type(exc).__name__}: {exc}")
        return CheckResult(
            name="vision",
            status="FAIL",
            duration_sec=elapsed,
            summary=f"Ошибка ({type(exc).__name__})",
            details=details,
        )
    finally:
        await analyzer.close()
        if temp_img and os.path.exists(temp_img):
            try:
                os.remove(temp_img)
            except OSError:
                pass


def parse_only_targets(raw_only: Optional[List[str]]) -> List[str]:
    """Parses --only values (supports repeated flags and comma-separated lists)."""
    if not raw_only:
        return list(ALL_CHECKS)
    selected: List[str] = []
    for item in raw_only:
        for part in item.split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name == "all":
                return list(ALL_CHECKS)
            if name not in ALL_CHECKS:
                raise ValueError(
                    f"Неизвестный тип проверки: {name!r}. Допустимые значения: {', '.join(ALL_CHECKS)}"
                )
            if name not in selected:
                selected.append(name)
    return selected or list(ALL_CHECKS)


def print_result(res: CheckResult) -> None:
    icons = {"PASS": "✅", "FAIL": "❌", "SKIP": "⏭️"}
    labels = {"text": "ТЕКСТ (Ollama LLM)", "voice": "ГОЛОС (Whisper ASR)", "vision": "КАРТИНКИ (Ollama Vision)"}
    icon = icons.get(res.status, "•")
    label = labels.get(res.name, res.name.upper())
    print(f"\n{icon} [{res.status}] {label} — {res.summary}")
    for line in res.details:
        print(f"    {line}")


async def run_checks(
    targets: Sequence[str],
    *,
    custom_text: Optional[str] = None,
    audio_path: Optional[str] = None,
    image_path: Optional[str] = None,
    verbose: bool = False,
) -> List[CheckResult]:
    results: List[CheckResult] = []
    for target in targets:
        if target == "text":
            res = await check_text(custom_text=custom_text, verbose=verbose)
        elif target == "voice":
            res = await check_voice(audio_path=audio_path, verbose=verbose)
        elif target == "vision":
            res = await check_vision(image_path=image_path, verbose=verbose)
        else:
            continue
        print_result(res)
        results.append(res)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Проверка работоспособности распознавания текста, голоса и картинок."
    )
    parser.add_argument(
        "--only",
        action="append",
        help="Какие модули проверять: text, voice, vision (можно через запятую). По умолчанию — все.",
    )
    parser.add_argument(
        "--text",
        dest="custom_text",
        help="Свой текст для проверки распознавания задач.",
    )
    parser.add_argument(
        "--audio",
        dest="audio_path",
        help="Путь к аудиофайлу (.ogg/.wav/.mp3) для проверки ASR.",
    )
    parser.add_argument(
        "--image",
        dest="image_path",
        help="Путь к изображению (.jpg/.png/.webp) для проверки Vision.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Подробный вывод и логи.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        targets = parse_only_targets(args.only)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    env_mode = "Docker" if (os.path.exists("/.dockerenv") or os.getenv("IN_DOCKER") == "1") else "Host"
    print("=" * 70)
    print(f" Проверка распознавания FamilyTasksBot ({env_mode})")
    print(f" Модули: {', '.join(targets)}")
    print("=" * 70)

    results = asyncio.run(
        run_checks(
            targets,
            custom_text=args.custom_text,
            audio_path=args.audio_path,
            image_path=args.image_path,
            verbose=args.verbose,
        )
    )

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status == "SKIP")

    print("\n" + "=" * 70)
    print(f" Итог: PASS={passed}, FAIL={failed}, SKIP={skipped}")
    print("=" * 70)
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
