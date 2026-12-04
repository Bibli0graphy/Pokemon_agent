"""Bounded OpenAI Responses requests shared by Pokémon preview and battle decisions."""

from __future__ import annotations

import json
import os
from concurrent.futures import Future
from threading import Thread

import httpx

from agent.openai_settings import configured_service_tier

# Keep game extensions, while excluding transport, identity and authentication fields.
_PRIVATE_FIELDS = {
    "agent_id", "seat_id", "session_id", "match_id", "tournament_id", "user_id",
    "authorization", "auth", "headers", "credentials", "cookie", "token", "secret",
    "api_key", "private_key", "password",
}


def game_data(value):
    if isinstance(value, list):
        return [game_data(entry) for entry in value]
    if isinstance(value, dict):
        return {
            k: game_data(v) for k, v in value.items()
            if not (str(k).lower() in _PRIVATE_FIELDS
                    or str(k).lower().endswith(("_token", "_secret", "_api_key", "_agent_key")))
        }
    return value


def configured_model() -> tuple[str, str]:
    return os.getenv("OPENAI_MODEL") or "gpt-6-luna", os.getenv("OPENAI_REASONING_EFFORT") or "medium"


def response_body(model: str, effort: str, instructions: str, prompt: str, name: str, properties: dict) -> dict:
    return {
        "model": model, "reasoning": {"effort": effort}, "store": False,
        "service_tier": configured_service_tier(),
        "instructions": instructions, "input": prompt, "max_output_tokens": 4096,
        "text": {"format": {
            "type": "json_schema", "name": name, "strict": True,
            "schema": {"type": "object", "properties": properties, "required": list(properties),
                       "additionalProperties": False},
        }},
    }


def request_json(body: dict, key: str, timeout: float) -> tuple[str, dict]:
    # HTTPX timeouts apply to individual network operations. Bound the whole wait as well.
    response: Future[httpx.Response] = Future()

    def send() -> None:
        try:
            response.set_result(httpx.post(
                "https://api.openai.com/v1/responses", json=body, timeout=timeout,
                headers={"Authorization": f"Bearer {key}"},
            ))
        except Exception as exc:
            response.set_exception(exc)

    Thread(target=send, name="pokemon-llm", daemon=True).start()
    try:
        reply = response.result(timeout=timeout)
    except (TimeoutError, httpx.TimeoutException):
        return "timeout", {}
    except Exception:
        return "network_error", {}
    if not reply.is_success:
        # Provider error bodies can contain credential fragments.
        return f"http_{reply.status_code}", {}
    try:
        data = reply.json()
        if data.get("status") == "completed":
            for message in data["output"]:
                if message.get("type") == "message":
                    for part in message["content"]:
                        if part.get("type") == "output_text":
                            choices = json.loads(part["text"])
                            if isinstance(choices, dict):
                                return "completed", choices
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return "invalid_response", {}

