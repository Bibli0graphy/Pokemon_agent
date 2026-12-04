"""Request settings shared by the starter's OpenAI clients."""

import os


def configured_service_tier() -> str:
    tier = os.getenv("OPENAI_SERVICE_TIER", "").strip().lower() or "fast"
    return "default" if tier == "standard" else tier
