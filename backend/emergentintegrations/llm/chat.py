import asyncio
import base64
import logging
from typing import List, Optional, Tuple, Any

logger = logging.getLogger(__name__)


class UserMessage:
    def __init__(self, text: str = ""):
        self.text = text


class LlmChat:
    """
    Thin async wrapper around Anthropic (Claude) and Google Gemini APIs.

    Parameters
    ----------
    api_key       : API key forwarded to the chosen vendor.
    session_id    : Arbitrary identifier for logging / tracing.
    system_message: System prompt sent to the model.
    model_vendor  : ``"anthropic"`` for Claude, ``"gemini"`` for Gemini.
    model_name    : Exact model string (e.g. ``"claude-sonnet-4-5-20250929"``).
    modalities    : List of output modalities, e.g. ``["text"]`` or
                    ``["image", "text"]``.  Only relevant for Gemini.
    """

    def __init__(
        self,
        api_key: str = "",
        session_id: str = "",
        system_message: str = "",
        model_vendor: str = "anthropic",
        model_name: str = "claude-sonnet-4-5-20250929",
        modalities: Optional[List[str]] = None,
    ):
        self.api_key = api_key
        self.session_id = session_id
        self.system_message = system_message
        self.model_vendor = model_vendor.lower()
        self.model_name = model_name
        self.modalities = modalities or ["text"]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def send_message(self, msg: "UserMessage") -> str:
        """Send *msg* to the configured LLM and return the text response."""
        if self.model_vendor == "anthropic":
            return await self._call_anthropic(msg.text)
        elif self.model_vendor == "gemini":
            text, _ = await self._call_gemini(msg.text)
            return text
        else:
            raise ValueError(f"Unsupported model_vendor: {self.model_vendor!r}")

    async def send_message_multimodal_response(
        self, msg: "UserMessage"
    ) -> Tuple[str, List[dict]]:
        """
        Send *msg* and return ``(text, images)`` where *images* is a list of
        dicts with keys ``"data"`` (base-64 string) and ``"mime_type"``.
        """
        if self.model_vendor == "gemini":
            return await self._call_gemini(msg.text)
        elif self.model_vendor == "anthropic":
            text = await self._call_anthropic(msg.text)
            return text, []
        else:
            raise ValueError(f"Unsupported model_vendor: {self.model_vendor!r}")

    # ------------------------------------------------------------------
    # Vendor implementations
    # ------------------------------------------------------------------

    async def _call_anthropic(self, user_text: str) -> str:
        """Call the Anthropic Claude API and return the text response."""
        raise ImportError(
            "The 'anthropic' package is not available in this Railway build."
        )

    async def _call_gemini(self, user_text: str) -> Tuple[str, List[dict]]:
        """
        Call the Google Gemini API and return ``(text, images)``.
        """
        raise ImportError(
            "The 'google-genai' package is not available in this Railway build."
        )
