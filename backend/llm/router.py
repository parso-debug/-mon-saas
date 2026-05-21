"""
LLMRouter — thin async wrapper that routes generation requests to Groq.

Falls back gracefully if the API key is missing or the call fails.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def _load_config() -> dict:
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        logger.warning("backend/llm/config.yaml not found; using defaults")
        return {}
    except Exception as exc:
        logger.warning("Failed to load llm config: %s", exc)
        return {}


class LLMRouter:
    """Route LLM generation requests to the configured provider (default: Groq)."""

    def __init__(self) -> None:
        self._config = _load_config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(self, prompt: str, task: str = "default") -> str:
        """
        Generate text for *prompt*.

        Parameters
        ----------
        prompt : str
            The full prompt (system + user content) to send to the model.
        task   : str
            Logical task name used for logging (e.g. ``'site'``).

        Returns
        -------
        str
            The model's text response, or an empty string on failure.
        """
        providers = self._config.get("providers", {})

        # Try Groq first if enabled
        groq_cfg = providers.get("groq", {})
        if groq_cfg.get("enabled", True):
            result = await self._call_groq(prompt, groq_cfg, task)
            if result is not None:
                return result

        logger.error("LLMRouter: all providers failed for task=%s", task)
        return ""

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    async def _call_groq(self, prompt: str, cfg: dict, task: str) -> Optional[str]:
        """Call the Groq API using the official groq-python SDK."""
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            logger.warning("GROQ_API_KEY not set; skipping Groq")
            return None

        model = cfg.get("model", "llama3-8b-8192")

        try:
            from groq import AsyncGroq  # type: ignore

            client = AsyncGroq(api_key=api_key)
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=cfg.get("temperature", 0.7),
                max_tokens=cfg.get("max_tokens", 4096),
            )
            text = response.choices[0].message.content or ""
            logger.info(
                "Groq response for task=%s (first 200 chars): %s",
                task,
                repr(text[:200]),
            )
            return text
        except Exception as exc:
            logger.error("Groq call failed for task=%s: %s", task, exc)
            return None
