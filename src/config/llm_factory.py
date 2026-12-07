"""Provider-agnostic CrewAI LLM factory and JSON extraction utilities."""

import os
import re
from typing import Optional

from crewai import LLM

from src.config.settings import get_settings


def get_crewai_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> LLM:
    """Build a configured ``crewai.LLM`` for ``gemini``, ``openai``, ``ollama``, or ``groq``.

    Args:
        provider: Optional override for ``settings.LLM_PROVIDER``.
        model: Optional override for ``settings.LLM_MODEL``.
        temperature: Sampling temperature for the LLM.

    Returns:
        Configured ``crewai.LLM`` instance.

    Raises:
        ValueError: If the provider is unsupported.
    """
    cfg = get_settings()
    active_provider = (provider or cfg.LLM_PROVIDER).strip().lower()
    active_model = (model or cfg.LLM_MODEL).strip()

    if active_provider == "ollama":
        ollama_model = (
            active_model
            if active_model.startswith("ollama/")
            else f"ollama/{active_model}"
        )
        return LLM(
            model=ollama_model,
            base_url=cfg.OLLAMA_BASE_URL,
            temperature=temperature,
        )

    if active_provider == "gemini":
        kwargs = {"model": active_model, "temperature": temperature}
        if cfg.GEMINI_API_KEY:
            kwargs["api_key"] = cfg.GEMINI_API_KEY
        return LLM(**kwargs)

    if active_provider == "openai":
        kwargs = {"model": active_model, "temperature": temperature}
        if cfg.OPENAI_API_KEY:
            kwargs["api_key"] = cfg.OPENAI_API_KEY
        return LLM(**kwargs)

    if active_provider == "groq":
        if not cfg.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY must be set when LLM_PROVIDER is 'groq'."
            )
        os.environ["GROQ_API_KEY"] = cfg.GROQ_API_KEY
        if not active_model:
            groq_model = "groq/openai/gpt-oss-20b"
        elif active_model.startswith("groq/"):
            groq_model = active_model
        else:
            groq_model = f"groq/{active_model}"
        return LLM(
            model=groq_model,
            api_key=cfg.GROQ_API_KEY,
            temperature=0.1,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{active_provider}'. "
        "Expected one of: 'gemini', 'openai', 'ollama', 'groq'."
    )


def extract_json_object(raw_text: str) -> str:
    """Strip markdown fences and extract the outermost ``{...}`` JSON object.

    Handles conversational preambles/postambles and braces inside JSON string
    literals so downstream ``json.loads`` or ``model_validate_json`` succeeds.

    Args:
        raw_text: Raw text returned by an LLM.

    Returns:
        The extracted JSON object substring.

    Raises:
        ValueError: If no balanced ``{...}`` JSON object is found.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Cannot extract JSON object from empty text.")

    cleaned = raw_text.strip()
    # Strip leading/trailing markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start_idx = cleaned.find("{")
    if start_idx == -1:
        raise ValueError("No JSON object opening brace '{' found in text.")

    depth = 0
    in_string = False
    escape_next = False

    for idx in range(start_idx, len(cleaned)):
        ch = cleaned[idx]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start_idx : idx + 1]

    raise ValueError("Unbalanced JSON braces: no matching closing '}' found.")
