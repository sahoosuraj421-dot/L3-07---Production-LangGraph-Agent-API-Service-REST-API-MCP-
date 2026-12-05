"""Async LLM client supporting Gemini, HuggingFace Inference, and resilient fallback."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
from dotenv import load_dotenv
from huggingface_hub import AsyncInferenceClient

load_dotenv()
logger = logging.getLogger(__name__)


class LLMProviderError(Exception):
    """Raised when an upstream LLM provider fails and strict mode is enabled."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def _is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    cleaned = value.strip()
    return not cleaned or cleaned in {"hf_xxxxxxxx", "your_api_key_here", "changeme"}


def get_llm_mode() -> str:
    """Return the active configured LLM mode description."""
    provider = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if provider == "gemini" and not _is_placeholder(os.getenv("GEMINI_API_KEY")):
        return f"gemini ({os.getenv('GEMINI_MODEL', 'gemini-2.5-flash-lite')})"
    if provider == "huggingface" and not _is_placeholder(os.getenv("HUGGINGFACE_API_KEY")):
        return f"huggingface ({os.getenv('MODEL_NAME', 'Qwen/Qwen2.5-7B-Instruct')})"
    if provider == "mock":
        return "mock"
    if not _is_placeholder(os.getenv("GEMINI_API_KEY")):
        return f"auto:gemini ({os.getenv('GEMINI_MODEL', 'gemini-2.5-flash-lite')})"
    if not _is_placeholder(os.getenv("HUGGINGFACE_API_KEY")):
        return f"auto:huggingface ({os.getenv('MODEL_NAME', 'Qwen/Qwen2.5-7B-Instruct')})"
    return "fallback"


def _build_messages(prompt: str, history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a concise, helpful production AI assistant backed by LangGraph and MCP tools."
            ),
        }
    ]
    for item in (history or [])[-8:]:
        role = item.get("role", "user")
        content = item.get("content", "")
        if content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})
    return messages


async def _call_gemini(prompt: str, history: list[dict[str, str]] | None = None) -> str:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    if _is_placeholder(api_key):
        raise LLMProviderError("LLM_UNCONFIGURED", "GEMINI_API_KEY is not configured.")

    contents: list[dict[str, Any]] = []
    for item in (history or [])[-8:]:
        role = "model" if item.get("role") == "assistant" else "user"
        text = item.get("content", "")
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            url,
            params={"key": api_key},
            json={
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 400},
            },
        )
        if resp.status_code >= 400:
            raise LLMProviderError(
                code="GEMINI_API_ERROR",
                message=f"Gemini API returned HTTP {resp.status_code}.",
                details=resp.text[:400],
            )
        payload = resp.json()

    candidates = payload.get("candidates") or []
    if not candidates:
        raise LLMProviderError("GEMINI_EMPTY_RESPONSE", "Gemini returned no candidates.", payload)
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMProviderError("GEMINI_EMPTY_RESPONSE", "Gemini returned empty text.", payload)
    return text


async def _call_huggingface(prompt: str, history: list[dict[str, str]] | None = None) -> str:
    api_key = (os.getenv("HUGGINGFACE_API_KEY") or "").strip()
    model = (os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-7B-Instruct").strip()
    if _is_placeholder(api_key):
        raise LLMProviderError("LLM_UNCONFIGURED", "HUGGINGFACE_API_KEY is not configured.")

    client = AsyncInferenceClient(api_key=api_key, timeout=20.0)
    messages = _build_messages(prompt, history)
    try:
        completion = await client.chat_completion(
            model=model,
            messages=messages,
            max_tokens=300,
            temperature=0.7,
        )
        content = completion.choices[0].message.content
        if content:
            return content.strip()
    except Exception as chat_exc:
        logger.debug("HF chat_completion failed (%s), trying text_generation", chat_exc)
        try:
            text = await client.text_generation(
                prompt=prompt,
                model=model,
                max_new_tokens=300,
                temperature=0.7,
            )
            if text:
                return text.strip()
        except Exception as tg_exc:
            raise LLMProviderError(
                code="HUGGINGFACE_API_ERROR",
                message="HuggingFace Inference request failed.",
                details=str(tg_exc),
            ) from tg_exc

    raise LLMProviderError("HUGGINGFACE_EMPTY_RESPONSE", "HuggingFace returned an empty response.")


def _fallback_response(prompt: str, history: list[dict[str, str]] | None = None) -> str:
    turns = len(history or []) // 2
    return (
        f"I received your message: \"{prompt.strip()}\". "
        f"(Session turn {turns + 1}; available MCP tools: calculator, current_time, "
        f"knowledge_search, employee_lookup.)"
    )


async def generate_response(prompt: str, history: list[dict[str, str]] | None = None) -> str:
    """Generate a response using the configured LLM provider with optional fallback."""
    provider = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    strict = (os.getenv("LLM_STRICT") or "false").strip().lower() == "true"

    if provider == "mock":
        return _fallback_response(prompt, history)

    attempts: list[str] = []
    if provider == "gemini":
        attempts = ["gemini", "huggingface"] if not strict else ["gemini"]
    elif provider == "huggingface":
        attempts = ["huggingface", "gemini"] if not strict else ["huggingface"]
    else:
        attempts = ["gemini", "huggingface"]

    last_error: LLMProviderError | None = None
    for target in attempts:
        try:
            if target == "gemini" and not _is_placeholder(os.getenv("GEMINI_API_KEY")):
                return await _call_gemini(prompt, history)
            if target == "huggingface" and not _is_placeholder(os.getenv("HUGGINGFACE_API_KEY")):
                return await _call_huggingface(prompt, history)
        except LLMProviderError as exc:
            logger.warning("LLM provider '%s' failed: %s (%s)", target, exc.message, exc.details)
            last_error = exc
        except Exception as exc:
            logger.warning("Unexpected error from LLM provider '%s': %s", target, exc)
            last_error = LLMProviderError("LLM_UNEXPECTED_ERROR", str(exc))

    if strict and last_error is not None:
        raise last_error

    return _fallback_response(prompt, history)


async def stream_text_chunks(text: str, chunk_size: int = 24) -> AsyncIterator[str]:
    """Yield formatted text in streaming word-aligned chunks for SSE/WebSocket delivery."""
    words = text.split(" ")
    buf: list[str] = []
    buf_len = 0
    for idx, word in enumerate(words):
        token = word if idx == len(words) - 1 else f"{word} "
        buf.append(token)
        buf_len += len(token)
        if buf_len >= chunk_size:
            yield "".join(buf)
            buf.clear()
            buf_len = 0
    if buf:
        yield "".join(buf)
